"""Improved Severstal model: pretrained-encoder U-Net (segmentation_models_pytorch).

Reuses the repo's split file (outputs/run2/split.json, seed 42: 5,332 train /
666 val / 668 test), dataset class (256x512 resize, same masks) and the exact
per-(image, class) Dice of src/evaluate.py:
    dice = (2*inter + 1e-6) / (union + 1e-6)
Headline = unweighted mean over classes of the per-class mean Dice over rows
where the class is present in the ground truth (defect-only).

Everything is chosen on VALIDATION only: the epoch (best unweighted defect-only
val Dice at threshold 0.5), then per-class threshold and min-area (best per-class
all-rows val Dice, i.e. empty-vs-empty counted as 1.0, so that false positives on
clean rows are penalised; a defect-only criterion would just reward predicting
everywhere). The test split is read ONLY with --test, once per final run.

Usage (on the Colab VM, after download_data.py):
    python src/improve.py --data data --out outputs/improved/v1 --encoder resnet34
    python src/improve.py --data data --out outputs/improved/final_s0 --seed 0 --test ...
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import SteelDefectDataset  # noqa: E402
from train import dice_loss, seed_all  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
MIN_AREAS = [0, 100, 300, 600, 1000, 2000, 4000]  # pixels at 256x512


def load_split(data, ids):
    """Decode a split once into uint8 tensors (images N,3,H,W; masks N,4,H,W)."""
    ds = SteelDefectDataset(os.path.join(data, "train.csv"), os.path.join(data, "train_images"), ids)
    loader = DataLoader(ds, batch_size=64, num_workers=2)
    xs, ys = [], []
    for img, m, _ in loader:
        xs.append((img * 255).round().to(torch.uint8))
        ys.append(m.to(torch.uint8))
    return torch.cat(xs), torch.cat(ys)


def gpu_aug(x, y, mode):
    """x float 0..1 (B,3,H,W), y float (B,4,H,W). mode: none | flip | flipbright."""
    if mode == "none":
        return x, y
    if torch.rand(1).item() < 0.5:
        x, y = x.flip(3), y.flip(3)
    if torch.rand(1).item() < 0.5:
        x, y = x.flip(2), y.flip(2)
    if mode == "flipbright":
        b = x.size(0)
        a = 1 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.4   # contrast +-20%
        s = (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.2       # brightness +-0.1
        x = ((x - 0.5) * a + 0.5 + s).clamp(0, 1)
    return x, y


def norm(x, dev):
    return (x - MEAN.to(dev)) / STD.to(dev)


@torch.no_grad()
def predict(model, X, dev, bs=32, tta=False):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = norm(X[i:i + bs].to(dev).float() / 255, dev)
        with torch.autocast("cuda", enabled=dev == "cuda"):
            p = torch.sigmoid(model(xb).float())
            if tta:  # average with the horizontally flipped prediction
                p = (p + torch.sigmoid(model(xb.flip(3)).float()).flip(3)) / 2
            out.append(p.half().cpu())
    return torch.cat(out)


def row_dice(pred, gt):
    """pred, gt (N,4,H,W) bool -> dice, iou, pred_px, true_px each (N,4). Same formula as evaluate.py."""
    p, t = pred.float(), gt.float()
    inter = (p * t).sum((2, 3))
    union = p.sum((2, 3)) + t.sum((2, 3))
    dice = (2 * inter + 1e-6) / (union + 1e-6)
    iou = (inter + 1e-6) / (union - inter + 1e-6)
    return dice, iou, p.sum((2, 3)), t.sum((2, 3))


def binarize(prob, thr, minarea):
    """prob (N,4,H,W) half; thr, minarea: lists of 4. Image-class masks smaller than min-area become empty."""
    out = torch.stack([prob[:, c].float() > thr[c] for c in range(4)], 1)
    area = out.sum((2, 3))
    for c in range(4):
        out[area[:, c] < minarea[c], c] = False
    return out


def headline(dice, gt_px):
    has = gt_px > 0
    per = [float(dice[:, c][has[:, c]].mean()) if has[:, c].any() else float("nan") for c in range(4)]
    return float(np.nanmean(per)), per


def tune_postproc(prob, Y, crit="all"):
    """Per class, grid over (threshold, min-area). crit='all': maximise all-rows val Dice (empty-vs-empty = 1.0,
    penalises false positives; found to cut the defect-only headline). crit='defect': maximise defect-only val
    Dice with min-area fixed at 0. Returns thr, minarea lists."""
    gt = Y.bool()
    best_thr, best_ma = [], []
    for c in range(4):
        bs, bt, bm = -1, 0.5, 0
        for t in THRESHOLDS:
            base = prob[:, c].float() > t
            area = base.sum((1, 2))
            for m in (MIN_AREAS if crit == "all" else [0]):
                pred = base.clone()
                pred[area < m] = False
                p, g = pred.float(), gt[:, c].float()
                inter = (p * g).sum((1, 2))
                union = p.sum((1, 2)) + g.sum((1, 2))
                d = (2 * inter + 1e-6) / (union + 1e-6)
                s = float(d.mean() if crit == "all" else d[g.sum((1, 2)) > 0].mean())
                if s > bs:
                    bs, bt, bm = s, t, m
        best_thr.append(bt)
        best_ma.append(bm)
    return best_thr, best_ma


def to_frame(ids, pred, Y):
    d, iou, ppx, tpx = row_dice(pred, Y.bool())
    rows = []
    for i, im in enumerate(ids):
        for c in range(4):
            rows.append({"image": im, "class": c + 1, "dice": float(d[i, c]), "iou": float(iou[i, c]),
                         "has_defect": bool(tpx[i, c] > 0), "pred_px": int(ppx[i, c]), "true_px": int(tpx[i, c])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--split-file", default="outputs/run2/split.json")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--weights", default="imagenet", help="'imagenet' or 'none'")
    ap.add_argument("--aug", default="flipbright", choices=["none", "flip", "flipbright"])
    ap.add_argument("--loss", default="bce_dice", choices=["bce", "bce_dice"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tta", action="store_true", help="hflip TTA for the final val/test predictions")
    ap.add_argument("--test", action="store_true", help="also score the test split (final runs only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    seed_all(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    splits = json.load(open(a.split_file))
    assert [len(splits[k]) for k in ("train", "val", "test")] == [5332, 666, 668], "split changed"
    t0 = time.time()
    Xtr, Ytr = load_split(a.data, splits["train"])
    Xva, Yva = load_split(a.data, splits["val"])
    print(f"loaded train/val in {time.time()-t0:.0f}s", flush=True)

    model = smp.Unet(a.encoder, encoder_weights=None if a.weights == "none" else a.weights, in_channels=3, classes=4).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    bce = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(a.seed)

    hist, best = [], -1.0
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot = 0.0
        for i in range(0, len(perm) - a.batch + 1, a.batch):
            idx = perm[i:i + a.batch]
            x = Xtr[idx].to(dev).float() / 255
            y = Ytr[idx].to(dev).float()
            x, y = gpu_aug(x, y, a.aug)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                out = model(norm(x, dev))
            out = out.float()
            loss = bce(out, y) + (dice_loss(torch.sigmoid(out), y) if a.loss == "bce_dice" else 0)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(idx)
        sched.step()
        pv = predict(model, Xva, dev)
        d, _, _, tpx = row_dice(binarize(pv, [0.5] * 4, [0] * 4), Yva.bool())
        unw, per = headline(d, tpx)
        hist.append({"epoch": ep + 1, "train_loss": tot / len(perm), "val_defect_only_unweighted": unw,
                     **{f"val_c{c+1}": per[c] for c in range(4)}})
        pd.DataFrame(hist).to_csv(os.path.join(a.out, "history.csv"), index=False)
        print(hist[-1], flush=True)
        if unw > best:
            best = unw
            torch.save(model.state_dict(), os.path.join(a.out, "best_model.pt"))

    model.load_state_dict(torch.load(os.path.join(a.out, "best_model.pt"), map_location=dev))
    pv = predict(model, Xva, dev, tta=a.tta)
    thr, ma = tune_postproc(pv, Yva)
    summ = {"gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "args": vars(a), "best_epoch": int(np.argmax([h["val_defect_only_unweighted"] for h in hist])) + 1}

    def val_report(th, m):
        pred = binarize(pv, th, m)
        d, _, ppx, tpx = row_dice(pred, Yva.bool())
        unw, per = headline(d, tpx)
        clean = tpx == 0
        return {"defect_only_unweighted": unw, "per_class": per, "all_rows": float(d.mean()),
                "false_positive_rate_clean_rows": float((ppx[clean] > 0).float().mean())}
    summ["val_default_thr0.5_minarea0"] = val_report([0.5] * 4, [0] * 4)
    summ["postproc"] = {"threshold": thr, "min_area_px": ma}
    summ["val_tuned"] = val_report(thr, ma)
    thr2, ma2 = tune_postproc(pv, Yva, "defect")
    summ["postproc_defect"] = {"threshold": thr2, "min_area_px": ma2}
    summ["val_tuned_defect"] = val_report(thr2, ma2)
    print(json.dumps({k: summ[k] for k in ("val_default_thr0.5_minarea0", "val_tuned")}), flush=True)

    if a.test:
        del Xtr, Ytr
        Xte, Yte = load_split(a.data, splits["test"])
        pt = predict(model, Xte, dev, tta=a.tta)
        for name, th, m in (("default", [0.5] * 4, [0] * 4), ("tuned", thr, ma), ("tuned_defect", thr2, ma2)):
            df = to_frame(splits["test"], binarize(pt, th, m), Yte)
            df.to_csv(os.path.join(a.out, f"test_results_{name}.csv"), index=False)
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print("params(M):", sum(p.numel() for p in model.parameters()) / 1e6, "time(s):", round(time.time() - t0))


if __name__ == "__main__":
    main()

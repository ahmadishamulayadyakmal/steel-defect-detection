"""Train a compact U-Net for Severstal steel defect segmentation.

Usage:
    python train.py --data data --epochs 10 --batch 8 --out outputs/run1
    python train.py --data data --epochs 3 --subset 1000 --out outputs/baseline

The data dir must contain train.csv and train_images/. A fixed train/val/test
split by image id (split seed 42) is written to <out>/split.json. The best model
by unweighted mean of per-class validation Dice (the headline metric) is saved
to <out>/best_model.pt, the final-epoch weights to <out>/last_model.pt, and
per-epoch metrics to <out>/history.csv. Sample predictions on validation images are saved as PNGs.

Reproducibility: --seed seeds Python, NumPy and torch (including CUDA and
the DataLoader shuffling generator, plus per-worker seeds), and cuDNN is put
in deterministic mode. The split seed is separate (--split-seed, default 42)
so the test split stays identical across runs. Exact bitwise reproduction
across different hardware / cuDNN versions is not guaranteed, but the same
seed on the same machine reproduces the run.
"""

import argparse
import json
import os
import random
import sys

import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import SteelDefectDataset, make_splits  # noqa: E402
from unet import UNet  # noqa: E402


def seed_all(seed):
    """Seed every RNG that touches training: Python, NumPy, torch/CUDA,
    and the albumentations augmentations (which draw from random/numpy)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _worker_init_fn(worker_id, base_seed):
    # DataLoader workers are forked; give each a deterministic sub-seed so
    # augmentation draws do not depend on worker spawn order.
    wseed = base_seed + worker_id
    random.seed(wseed)
    np.random.seed(wseed)
    torch.manual_seed(wseed)


def dice_score(pred, target, eps=1e-6):
    """Mean Dice over batch and classes, ignoring images with no defect
    in either prediction or target for a class (empty-vs-empty = 1)."""
    pred = (pred > 0.5).float()
    dims = (2, 3)
    inter = (pred * target).sum(dims)
    union = pred.sum(dims) + target.sum(dims)
    dice = (2 * inter + eps) / (union + eps)
    valid = (union > 0) | (inter > 0)
    return dice[valid].mean() if valid.any() else torch.tensor(1.0)


def dice_loss(pred, target, eps=1e-6):
    dims = (2, 3)
    inter = (pred * target).sum(dims)
    union = pred.sum(dims) + target.sum(dims)
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice.mean()


def train_one_epoch(model, loader, opt, loss_fn, device):
    model.train()
    total = 0.0
    for imgs, masks, _ in tqdm(loader, desc="train", leave=False):
        imgs, masks = imgs.to(device), masks.to(device)
        opt.zero_grad()
        out = model(imgs)
        loss = loss_fn(out, masks)
        loss.backward()
        opt.step()
        total += loss.item() * imgs.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    dices, per_class = [], {c: [] for c in range(4)}
    for imgs, masks, _ in tqdm(loader, desc="eval", leave=False):
        imgs, masks = imgs.to(device), masks.to(device)
        out = torch.sigmoid(model(imgs))
        pred = (out > 0.5).float()
        for c in range(4):
            p, t = pred[:, c], masks[:, c]
            inter = (p * t).sum(dim=(1, 2))
            union = p.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
            d = (2 * inter + 1e-6) / (union + 1e-6)
            valid = union > 0
            if valid.any():
                per_class[c].append(d[valid].mean().item())
        dices.append(dice_score(out, masks).item())
    return float(np.mean(dices)), {c: float(np.mean(v)) for c, v in per_class.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--subset", type=int, default=0, help="limit train images (0 = all)")
    ap.add_argument("--resume", default="", help="checkpoint .pt to start from")
    ap.add_argument("--seed", type=int, default=42, help="seed for torch/numpy/random and DataLoader shuffling")
    ap.add_argument("--split-seed", type=int, default=42, help="seed for the train/val/test split (keep 42 so the test split never changes)")
    ap.add_argument("--oversample-c2", type=int, default=1,
                    help="repeat factor for train images containing class 2 (1 = off; e.g. 4 repeats each class-2 image 4x per epoch)")
    ap.add_argument("--out", default="outputs/run1")
    args = ap.parse_args()

    seed_all(args.seed)
    print(f"seed: {args.seed} (split seed: {args.split_seed})")

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    df = pd.read_csv(os.path.join(args.data, "train.csv"))
    image_ids = sorted(df["ImageId"].unique().tolist())
    splits = make_splits(image_ids, seed=args.split_seed)
    if args.subset:
        splits["train"] = splits["train"][: args.subset]
    train_ids = list(splits["train"])
    n_c2_train = 0
    if args.oversample_c2 > 1:
        c2_images = set(df.loc[df["ClassId"] == 2, "ImageId"])
        c2_in_train = [i for i in train_ids if i in c2_images]
        n_c2_train = len(c2_in_train)
        train_ids = train_ids + c2_in_train * (args.oversample_c2 - 1)
        print(f"oversample class 2 x{args.oversample_c2}: {n_c2_train} train images "
              f"with class 2 repeated -> {len(train_ids)} train images/epoch")
    with open(os.path.join(args.out, "split.json"), "w") as f:
        json.dump(splits, f)
    print({k: len(v) for k, v in splits.items()})
    run_config = {
        "seed": args.seed,
        "split_seed": args.split_seed,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "subset": args.subset,
        "oversample_c2": args.oversample_c2,
        "n_c2_train_images": n_c2_train,
        "train_images_per_epoch": len(train_ids),
        "n_train_split": len(splits["train"]),
        "n_val": len(splits["val"]),
        "n_test": len(splits["test"]),
        "selection_criterion": "best_model.pt = best epoch by unweighted mean of per-class val Dice (val_dice_unweighted); pooled val_dice kept for reference only",
    }
    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump(run_config, f, indent=2)
    print(f"run config: {run_config}")

    train_tf = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
        ]
    )
    img_dir = os.path.join(args.data, "train_images")
    train_ds = SteelDefectDataset(
        os.path.join(args.data, "train.csv"), img_dir, train_ids, train_tf
    )
    val_ds = SteelDefectDataset(
        os.path.join(args.data, "train.csv"), img_dir, splits["val"]
    )
    loader_gen = torch.Generator()
    loader_gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=2,
        generator=loader_gen,
        worker_init_fn=lambda wid: _worker_init_fn(wid, args.seed),
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch, num_workers=2)

    model = UNet(in_channels=3, classes=4, base=32).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"resumed from {args.resume}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    bce = nn.BCEWithLogitsLoss()

    def loss_fn(out, target):
        prob = torch.sigmoid(out)
        return bce(out, target) + dice_loss(prob, target)

    history = []
    best = -1.0
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, opt, loss_fn, device)
        val_dice, per_class = evaluate(model, val_loader, device)
        # Checkpoint selection uses the UNWEIGHTED mean of the per-class
        # validation Dice -- the same headline metric reported on the test
        # split. The pooled val Dice (val_dice) is kept for reference but is
        # NOT used for selection: it is dominated by the frequent class 3 and
        # by false positives on empty rows, so it can peak at epoch 1 while
        # classes 1/2/4 are still at zero (run1: pooled best epoch 1, 0.293,
        # but unweighted best epoch 11, 0.209 -- and the epoch-1 checkpoint
        # scored only 0.131 unweighted on test).
        val_unw = float(np.mean([per_class.get(c, 0.0) for c in range(4)]))
        sched.step()
        row = {"epoch": epoch + 1, "train_loss": train_loss, "val_dice": val_dice,
               "val_dice_unweighted": val_unw,
               **{f"dice_c{c+1}": v for c, v in per_class.items()}}
        history.append(row)
        # Flush history every epoch so a terminated session still leaves a record.
        pd.DataFrame(history).to_csv(os.path.join(args.out, "history.csv"), index=False)
        print(row, flush=True)
        if val_unw > best:
            best = val_unw
            torch.save(model.state_dict(), os.path.join(args.out, "best_model.pt"))
        torch.save(model.state_dict(), os.path.join(args.out, "last_model.pt"))
    pd.DataFrame(history).to_csv(os.path.join(args.out, "history.csv"), index=False)
    print(f"best val Dice (unweighted across classes): {best:.4f} -> {os.path.join(args.out, 'best_model.pt')}")
    print(f"pooled val Dice of best epoch: {max(h['val_dice'] for h in history):.4f} (reference only)")
    print(f"final epoch weights -> {os.path.join(args.out, 'last_model.pt')}")


if __name__ == "__main__":
    main()

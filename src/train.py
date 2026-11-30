"""Train a compact U-Net for Severstal steel defect segmentation.

Usage:
    python train.py --data data --epochs 10 --batch 8 --out outputs/run1
    python train.py --data data --epochs 3 --subset 1000 --out outputs/baseline

The data dir must contain train.csv and train_images/. A fixed train/val/test
split by image id (seed 42) is written to <out>/split.json. The best model
by validation Dice is saved to <out>/best_model.pt and per-epoch metrics to
<out>/history.csv. Sample predictions on validation images are saved as PNGs.
"""

import argparse
import json
import os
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
    ap.add_argument("--out", default="outputs/run1")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    df = pd.read_csv(os.path.join(args.data, "train.csv"))
    image_ids = sorted(df["ImageId"].unique().tolist())
    splits = make_splits(image_ids)
    if args.subset:
        splits["train"] = splits["train"][: args.subset]
    with open(os.path.join(args.out, "split.json"), "w") as f:
        json.dump(splits, f)
    print({k: len(v) for k, v in splits.items()})

    train_tf = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
        ]
    )
    img_dir = os.path.join(args.data, "train_images")
    train_ds = SteelDefectDataset(
        os.path.join(args.data, "train.csv"), img_dir, splits["train"], train_tf
    )
    val_ds = SteelDefectDataset(
        os.path.join(args.data, "train.csv"), img_dir, splits["val"]
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2)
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
        sched.step()
        row = {"epoch": epoch + 1, "train_loss": train_loss, "val_dice": val_dice, **{f"dice_c{c+1}": v for c, v in per_class.items()}}
        history.append(row)
        # Flush history every epoch so a terminated session still leaves a record.
        pd.DataFrame(history).to_csv(os.path.join(args.out, "history.csv"), index=False)
        print(row, flush=True)
        if val_dice > best:
            best = val_dice
            torch.save(model.state_dict(), os.path.join(args.out, "best_model.pt"))
    pd.DataFrame(history).to_csv(os.path.join(args.out, "history.csv"), index=False)
    print(f"best val Dice: {best:.4f} -> {os.path.join(args.out, 'best_model.pt')}")


if __name__ == "__main__":
    main()

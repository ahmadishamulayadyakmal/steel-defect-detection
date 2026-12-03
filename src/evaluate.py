"""Evaluate a trained U-Net checkpoint on one split (default: test).

Uses exactly the per-image, per-class Dice definition of Notebook 04:
    dice = (2*inter + 1e-6) / (union + 1e-6)
so an (image, class) row with no defect in either ground truth or
prediction scores 1.0 (empty-vs-empty). The headline is the UNWEIGHTED
mean of the four per-class means, each taken over the rows where that
class is present in the ground truth (n = 102 / 36 / 485 / 87 on the
test split). This is the same headline for every model compared here
(full run, baseline, class-2 experiment), so head-to-head numbers are
directly comparable.

NOTE on the validation Dice in src/train.py: val Dice EXCLUDES
empty-vs-empty rows (a row only counts when union > 0), while this
test evaluation INCLUDES them at 1.0 in the "all rows" mean. The
per-class means over defect rows are unaffected by that difference,
and the unweighted headline uses defect rows only -- so val Dice and
test headline must never be compared as if they were the same number.

Usage:
    python src/evaluate.py --checkpoint outputs/run1/best_model.pt \
        --split-file outputs/run1/split.json --split test \
        --out outputs/test_results.csv
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import SteelDefectDataset  # noqa: E402
from unet import UNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split-file", required=True, help="split.json produced by train.py")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out", default="outputs/test_results.csv")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    splits = json.load(open(args.split_file))
    print({k: len(v) for k, v in splits.items()})
    print(f"evaluating {args.checkpoint} on split '{args.split}' ({len(splits[args.split])} images)")

    ds = SteelDefectDataset(
        os.path.join(args.data, "train.csv"),
        os.path.join(args.data, "train_images"),
        splits[args.split],
    )
    loader = DataLoader(ds, batch_size=args.batch, num_workers=2)
    model = UNet(in_channels=3, classes=4, base=32)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device).eval()

    rows = []
    with torch.no_grad():
        for imgs, masks, ids in tqdm(loader, desc="eval"):
            out = torch.sigmoid(model(imgs.to(device)))
            pred = (out > 0.5).float().cpu()
            for i, image_id in enumerate(ids):
                for c in range(4):
                    p, t = pred[i, c], masks[i, c]
                    inter = (p * t).sum().item()
                    union = p.sum().item() + t.sum().item()
                    dice = (2 * inter + 1e-6) / (union + 1e-6)
                    iou = (inter + 1e-6) / (union - inter + 1e-6)
                    rows.append({
                        "image": image_id, "class": c + 1, "dice": dice,
                        "iou": iou, "has_defect": bool(t.sum() > 0),
                        "pred_px": int(p.sum()), "true_px": int(t.sum()),
                    })
    res = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    res.to_csv(args.out, index=False)
    print(f"saved {args.out} with {len(res)} rows")

    has = res[res["has_defect"]]
    summary = has.groupby("class").agg(
        mean_dice=("dice", "mean"), mean_iou=("iou", "mean"), n=("dice", "size")
    )
    print(summary.round(4).to_string())
    unweighted = float(summary["mean_dice"].mean())
    print(f"\nHEADLINE mean Dice (unweighted across classes): {unweighted:.4f}")
    print(f"HEADLINE mean Dice (defective images only, frequency-weighted): {has['dice'].mean():.4f}")
    print(f"HEADLINE mean Dice (all test images, incl. empty-class rows): {res['dice'].mean():.4f}")
    n_fp = int(((~res["has_defect"]) & (res["pred_px"] > 0)).sum())
    n_clean = int((~res["has_defect"]).sum())
    print(f"False positives: {n_fp} of {n_clean} clean (image, class) rows")


if __name__ == "__main__":
    main()

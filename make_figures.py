"""Build Springer-journal-style standalone figures for steel-defect-detection.

All numbers are recomputed from the local CSVs (data/train.csv,
outputs/test_results.csv -- the headline run's copy of
outputs/run2/test_results.csv -- outputs/run2/history.csv,
outputs/baseline/history.csv) and from fresh CPU inference with
vm_backup/best_model_run2_seed42.pt (the headline run's best checkpoint,
epoch 11 by unweighted val Dice). Nothing is hardcoded.

Run:  ~/workspace/.venvs/sdd-figures/bin/python make_figures.py
Output: figures/fig01_*.svg ... figures/fig05_*.svg
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
from rle import rle_decode, mask_area  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

# ---------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "black",
    "svg.fonttype": "none",   # keep text as selectable text in the SVG
    "savefig.bbox": "tight",
})
BLUE = "#2e5a88"    # dark blue
SLATE = "#5a6c7d"   # slate grey
TEAL = "#4a7c7a"    # muted teal
RED = "#a85b4a"     # muted brick red
LIGHT = "#c9d4dd"   # light blue-grey


def style_ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.8)


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path, format="svg")
    plt.close(fig)
    kb = os.path.getsize(path) / 1024
    print(f"saved {name}: {kb:.0f} KB")
    return path


# ---------------------------------------------------------------- data
train = pd.read_csv(os.path.join(ROOT, "data/train.csv"))
test = pd.read_csv(os.path.join(ROOT, "outputs/test_results.csv"))
run2 = pd.read_csv(os.path.join(ROOT, "outputs/run2/history.csv"))
base = pd.read_csv(os.path.join(ROOT, "outputs/baseline/history.csv"))

# Unweighted mean of per-class val Dice (the headline-consistent metric and
# the checkpoint-selection criterion). Computed from dice_c1..c4 so it works
# for histories written before the val_dice_unweighted column existed.
for _h in (run2, base):
    _h["val_unw"] = _h[["dice_c1", "dice_c2", "dice_c3", "dice_c4"]].mean(axis=1)

N_TRAIN_IMAGES = 12568
class_counts = train["ClassId"].value_counts().sort_index()
n_defect_images = train["ImageId"].nunique()
n_free = N_TRAIN_IMAGES - n_defect_images

train["area"] = train["EncodedPixels"].apply(mask_area)
med_area = train.groupby("ClassId")["area"].median()
med_share = med_area / (256 * 1600) * 100

has = test[test["has_defect"]]
per_class = has.groupby("class")["dice"].agg(["mean", "size"])
per_class_iou = has.groupby("class")["iou"].mean()
mean_dice = per_class["mean"].mean()

print("class counts:", class_counts.to_dict(), "| defect-free images:", n_free)
print("median mask area (px):", {int(k): float(v) for k, v in med_area.items()})
print("median share of image (%):", {int(k): round(float(v), 2) for k, v in med_share.items()})
print("per-class test Dice:", per_class["mean"].round(4).to_dict(),
      "| n:", per_class["size"].to_dict())
print("unweighted mean test Dice:", round(float(mean_dice), 4))
print("run2 val Dice (unweighted): best", round(float(run2["val_unw"].max()), 4),
      "at epoch", int(run2.loc[run2["val_unw"].idxmax(), "epoch"]),
      "| epoch 12:", round(float(run2["val_unw"].iloc[-1]), 4))
print("run2 val Dice (pooled, reference): best", round(float(run2["val_dice"].max()), 4),
      "at epoch", int(run2.loc[run2["val_dice"].idxmax(), "epoch"]))
print("baseline val Dice (unweighted) by epoch:", base["val_unw"].round(4).tolist())
print("baseline val Dice (pooled) by epoch:", base["val_dice"].round(4).tolist())

# ------------------------------------------------- Fig 1: class balance
fig, ax = plt.subplots(figsize=(5.2, 3.4))
labels = ["Class 1", "Class 2", "Class 3", "Class 4", "Defect-free"]
counts = [int(class_counts[c]) for c in (1, 2, 3, 4)] + [int(n_free)]
colors = [BLUE, BLUE, BLUE, BLUE, SLATE]
bars = ax.bar(labels, counts, color=colors, width=0.62, edgecolor="white", linewidth=0.5)
for b, v in zip(bars, counts):
    ax.text(b.get_x() + b.get_width() / 2, v + 120, f"{v:,}",
            ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Rows (image, class) / images")
ax.set_ylim(0, 6600)
ax.yaxis.set_major_formatter(lambda x, _: f"{int(x):,}")
style_ax(ax)
save(fig, "fig01_class_distribution.svg")

# ------------------------------------------- Fig 2: median mask area
fig, ax = plt.subplots(figsize=(5.2, 3.4))
x = np.arange(4)
vals = [float(med_area[c]) for c in (1, 2, 3, 4)]
bars = ax.bar(x, vals, color=[BLUE, BLUE, BLUE, TEAL], width=0.58,
              edgecolor="white", linewidth=0.5)
for b, v, c in zip(bars, vals, (1, 2, 3, 4)):
    ax.text(b.get_x() + b.get_width() / 2, v + 600, f"{v:,.0f}",
            ha="center", va="bottom", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([f"Class {c}\n(n = {int(class_counts[c]):,})" for c in (1, 2, 3, 4)])
ax.set_ylabel("Median mask area (pixels)")
ax.set_ylim(0, 29000)
ax.yaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
style_ax(ax)
save(fig, "fig02_mask_area.svg")

# ------------------------------------------- Fig 3: training curve
# Unweighted val Dice (the headline-consistent metric and the selection
# criterion) for the headline run (run2) and the baseline.
fig, ax = plt.subplots(figsize=(6.0, 3.6))
ax.plot(run2["epoch"], run2["val_unw"], color=BLUE, marker="o",
        markersize=4, linewidth=1.4,
        label="Compact U-Net (12 epochs, 5,332 images)")
ax.plot(base["epoch"], base["val_unw"], color=SLATE, marker="s",
        markersize=4, linewidth=1.2, linestyle="--",
        label="Small U-Net baseline (3 epochs, 1,000 images)")
best_ep = int(run2.loc[run2["val_unw"].idxmax(), "epoch"])
best_v = float(run2["val_unw"].max())
ax.plot([best_ep], [best_v], marker="*", color=RED, markersize=13,
        markeredgecolor="white", markeredgewidth=0.6, zorder=5)
ax.annotate(f"best: {best_v:.3f} (epoch {best_ep})",
            xy=(best_ep, best_v), xytext=(5.2, 0.23),
            fontsize=9, arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8))
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Dice (unweighted across classes)")
ax.set_xlim(0.5, 12.5)
ax.set_ylim(0, 0.26)
ax.set_xticks(range(1, 13))
ax.legend(frameon=False, loc="lower right")
style_ax(ax)
save(fig, "fig03_training_curve.svg")

# --------------------------------------- Fig 4: per-class test Dice
fig, ax = plt.subplots(figsize=(5.2, 3.6))
x = np.arange(4)
vals = [float(per_class.loc[c, "mean"]) for c in (1, 2, 3, 4)]
ns = [int(per_class.loc[c, "size"]) for c in (1, 2, 3, 4)]
bars = ax.bar(x, vals, color=[BLUE, RED, BLUE, BLUE], width=0.58,
              edgecolor="white", linewidth=0.5)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
            ha="center", va="bottom", fontsize=9)
ax.axhline(float(mean_dice), color=SLATE, linestyle="--", linewidth=1.0)
ax.plot([], [], color=SLATE, linestyle="--", linewidth=1.0,
        label=f"unweighted mean {float(mean_dice):.3f}")
ax.legend(frameon=False, loc="upper left")
ax.set_xticks(x)
ax.set_xticklabels([f"Class {c}\n(n = {n})" for c, n in zip((1, 2, 3, 4), ns)])
ax.set_ylabel("Mean Dice (test split)")
ax.set_ylim(0, 0.72)
style_ax(ax)
save(fig, "fig04_test_dice_per_class.svg")

print("figs 1-4 done")

# --------------------------- Fig 5: qualitative predictions (CPU inference)
import cv2
import torch
from unet import UNet  # noqa: E402

CASES = [
    # (image, class, note) — rows chosen from outputs/test_results.csv
    # (headline run2): best class-3 case, a good class-1 case, worst class-2.
    ("8313b4e90.jpg", 3, "Class 3, Dice 0.952"),
    ("e816d6d9a.jpg", 1, "Class 1, Dice 0.783"),
    ("c35fa49e2.jpg", 2, "Class 2, Dice 0.000"),
]

device = "cpu"
# NOTE: the headline run's best checkpoint (epoch 11, unweighted val Dice
# 0.211) was downloaded during training to
# vm_backup/best_model_run2_seed42.pt. The Dice assertion below verifies it
# reproduces outputs/test_results.csv exactly.
model = UNet(in_channels=3, classes=4, base=32)
model.load_state_dict(torch.load(os.path.join(ROOT, "vm_backup/best_model_run2_seed42.pt"),
                                 map_location=device))
model.eval()

IMG_DIR = os.path.join(ROOT, "data/train_images")
masks_lookup = {(r.ImageId, r.ClassId): r.EncodedPixels
                for r in train.itertuples(index=False)}

DISP_W, DISP_H = 800, 128  # downsampled display size (keeps the SVG small)


def load_gray(image_id):
    img = cv2.imread(os.path.join(IMG_DIR, image_id))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def predict_mask(image_id, cls):
    """Run the model the same way Notebook 04 computed test_results.csv:
    resize to 256x512, sigmoid, threshold 0.5. Returns (pred at 256x512,
    pred upsampled to full 256x1600 for display)."""
    img = load_gray(image_id)
    small = cv2.resize(img, (512, 256), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(small.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        prob = torch.sigmoid(model(t))[0, cls - 1].numpy()
    pred_small = (prob > 0.5).astype(np.uint8)
    pred_full = cv2.resize(pred_small, (1600, 256), interpolation=cv2.INTER_NEAREST)
    return pred_small, pred_full


def overlay(gray, mask, rgb):
    """Tint `mask` pixels of a grayscale image with colour `rgb` (0-1)."""
    g = gray.astype(np.float32) / 255.0
    out = np.stack([g, g, g], axis=-1)
    m = mask.astype(bool)
    a = 0.55
    for ch in range(3):
        out[..., ch] = np.where(m, (1 - a) * out[..., ch] + a * rgb[ch], out[..., ch])
    return out


def disp(arr):
    return cv2.resize(arr, (DISP_W, DISP_H), interpolation=cv2.INTER_AREA)


TEAL_RGB = (0.29, 0.49, 0.48)
RED_RGB = (0.66, 0.36, 0.29)

fig, axes = plt.subplots(3, 3, figsize=(10.0, 2.5))
fig.subplots_adjust(left=0.17, right=0.99, top=0.86, bottom=0.05,
                    wspace=0.04, hspace=0.35)
for r, (image_id, cls, note) in enumerate(CASES):
    img = load_gray(image_id)
    gt = rle_decode(masks_lookup.get((image_id, cls), ""))
    pred_small, pred = predict_mask(image_id, cls)
    # verify the re-run reproduces the CSV Dice at 256x512 (same grid as
    # Notebook 04; no up/down resampling round-trip in the check)
    t_small = cv2.resize(gt, (512, 256), interpolation=cv2.INTER_NEAREST)
    inter = int((pred_small & t_small).sum())
    union = int(pred_small.sum()) + int(t_small.sum())
    dice_check = (2 * inter + 1e-6) / (union + 1e-6)
    csv_dice = float(test.loc[(test["image"] == image_id) & (test["class"] == cls), "dice"].iloc[0])
    print(f"{image_id} class {cls}: re-run Dice {dice_check:.4f} vs CSV {csv_dice:.4f}")
    assert abs(dice_check - csv_dice) < 0.002, "inference does not reproduce test_results.csv"

    gray_disp = disp(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    gt_disp = disp(gt)
    pred_disp = disp(pred)
    axes[r, 0].imshow(gray_disp, cmap="gray", vmin=0, vmax=255)
    axes[r, 1].imshow(overlay(gray_disp, gt_disp, TEAL_RGB))
    axes[r, 2].imshow(overlay(gray_disp, pred_disp, RED_RGB))
    axes[r, 0].text(-0.03, 0.5, f"{image_id}\n{note}",
                    transform=axes[r, 0].transAxes, ha="right", va="center",
                    fontsize=9)
    for c in range(3):
        axes[r, c].set_xticks([])
        axes[r, c].set_yticks([])
        for s in axes[r, c].spines.values():
            s.set_color("black")
            s.set_linewidth(0.8)
axes[0, 0].set_title("Input image", fontsize=10)
axes[0, 1].set_title("Ground truth", fontsize=10)
axes[0, 2].set_title("Prediction", fontsize=10)
save(fig, "fig05_sample_predictions.svg")
print("all figures done")

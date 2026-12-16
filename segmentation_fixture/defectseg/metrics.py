"""Segmentation metrics (per-class Dice, not only a global average)."""

from __future__ import annotations

import numpy as np

from .data import DEFECT_CLASSES


def dice_per_class(y_true, y_pred, classes=None):
    """Return Dice = 2|A∩B| / (|A|+|B|) for each class, over all samples.

    If a class is absent from both ground truth and prediction the Dice is
    defined as 1.0 (the conventional empty-mask convention).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if classes is None:
        classes = tuple(range(int(max(y_true.max(), y_pred.max())) + 1))

    out = {}
    for cls in classes:
        a = y_true == cls
        b = y_pred == cls
        denom = a.sum() + b.sum()
        out[int(cls)] = 1.0 if denom == 0 else float(2 * np.logical_and(a, b).sum() / denom)
    return out


def mean_defect_dice(dice):
    """Unweighted mean Dice over defect classes only (background excluded)."""
    values = [dice[c] for c in DEFECT_CLASSES if c in dice]
    if not values:
        raise ValueError("no defect classes present in dice dict")
    return float(np.mean(values))

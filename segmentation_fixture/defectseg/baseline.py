"""Trivial non-learned baselines for comparison."""

from __future__ import annotations

import numpy as np


def predict_empty(shape):
    """Predict background everywhere — the trivial 'no defect found' mask."""
    return np.zeros(shape, dtype=np.int64)


def predict_intensity_threshold(image, bright=0.60, dark=0.30):
    """Fixed global grey-level thresholds; no training, no spatial context.

    Bright pixels (> ``bright``) -> scratch, dark pixels (< ``dark``) -> blob,
    everything else -> background. The two dark classes cannot be separated
    by intensity alone, so crack Dice is expected to be zero.
    """
    grey = np.asarray(image).reshape(image.shape[-2:])
    out = np.zeros(grey.shape, dtype=np.int64)
    out[grey > bright] = 1
    out[grey < dark] = 2
    return out

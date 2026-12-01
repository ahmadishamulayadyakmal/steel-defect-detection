"""Deterministic synthetic steel-surface data generator.

The images are *synthetic stand-ins* for open NEU-DET / Severstal-style
surface defects. They are NOT copies of any competition image and are not
plant data. One defect per image keeps the per-class counts exactly balanced.

Classes
-------
0  background
1  scratch : thin bright line (horizontal / vertical)
2  blob    : compact dark ellipse (rolling-scale inclusion)
3  crack   : thin dark, slightly kinked line

The train and test splits use disjoint RNG seeds, so no image appears in both.
"""

from __future__ import annotations

import numpy as np

IMAGE_SIZE = 48
TRAIN_SEED = 11
TEST_SEED = 29
CLASSES = {0: "background", 1: "scratch", 2: "blob", 3: "crack"}
DEFECT_CLASSES = (1, 2, 3)
NUM_CLASSES = len(CLASSES)


def _distance_to_segment(xx, yy, x0, y0, x1, y1):
    """Shortest distance from every grid point to a line segment."""
    vx, vy = x1 - x0, y1 - y0
    denom = vx * vx + vy * vy + 1e-9
    t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / denom, 0.0, 1.0)
    px, py = x0 + t * vx, y0 + t * vy
    return np.hypot(xx - px, yy - py)


def _draw_scratch(rng, size):
    """Thin bright line, either horizontal or vertical."""
    horizontal = bool(rng.integers(0, 2))
    cx, cy = rng.uniform(0.25, 0.75, size=2) * size
    length = rng.uniform(0.40, 0.70) * size
    width = float(rng.choice([0.9, 1.2, 1.6]))
    if horizontal:
        x0, x1 = cx - length / 2, cx + length / 2
        y0 = y1 = cy + rng.normal(0, 0.6)
    else:
        y0, y1 = cy - length / 2, cy + length / 2
        x0 = x1 = cx + rng.normal(0, 0.6)
    return x0, y0, x1, y1, width


def _draw_crack(rng, size):
    """Thin dark line with one kink (two joined segments)."""
    cx, cy = rng.uniform(0.3, 0.7, size=2) * size
    length = rng.uniform(0.35, 0.60) * size
    angle = rng.uniform(0, 2 * np.pi)
    mx, my = cx + length / 2 * np.cos(angle), cy + length / 2 * np.sin(angle)
    ex = cx + length * np.cos(angle + rng.normal(0, 0.4))
    ey = cy + length * np.sin(angle + rng.normal(0, 0.4))
    width = float(rng.choice([0.8, 1.0, 1.3]))
    return cx, cy, mx, my, ex, ey, width


def generate_split(n_per_class, seed, size=IMAGE_SIZE):
    """Return ``(images, labels)`` with exactly ``n_per_class`` of each defect.

    images : float32 array (N, 1, size, size), values roughly in [0, 1]
    labels : int64 array   (N, size, size), values in {0, 1, 2, 3}
    """
    rng = np.random.default_rng(seed)
    n = n_per_class * len(DEFECT_CLASSES)
    images = np.empty((n, 1, size, size), dtype=np.float32)
    labels = np.zeros((n, size, size), dtype=np.int64)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)

    for idx, cls in enumerate(k for k in DEFECT_CLASSES for _ in range(n_per_class)):
        base = 0.45 + rng.normal(0.0, 0.035) + rng.normal(0.0, 0.02, (size, size))
        if cls == 1:
            x0, y0, x1, y1, width = _draw_scratch(rng, size)
            mask = _distance_to_segment(xx, yy, x0, y0, x1, y1) <= width
            base = np.where(mask, 0.82 + rng.normal(0, 0.03, (size, size)), base)
        elif cls == 2:
            cx, cy = rng.uniform(0.3, 0.7, size=2) * size
            rx, ry = rng.uniform(4.0, 8.0, size=2)
            mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
            base = np.where(mask, 0.10 + rng.normal(0, 0.03, (size, size)), base)
        else:  # cls == 3
            cx, cy, mx, my, ex, ey, width = _draw_crack(rng, size)
            mask = (
                (_distance_to_segment(xx, yy, cx, cy, mx, my) <= width)
                | (_distance_to_segment(xx, yy, mx, my, ex, ey) <= width)
            )
            base = np.where(mask, 0.08 + rng.normal(0, 0.025, (size, size)), base)

        images[idx, 0] = np.clip(base, 0.0, 1.0).astype(np.float32)
        labels[idx][mask] = cls

    return images, labels


def load_splits(n_train_per_class=48, n_test_per_class=16, size=IMAGE_SIZE):
    """Load leak-free train/test splits (disjoint generator seeds)."""
    x_train, y_train = generate_split(n_train_per_class, seed=TRAIN_SEED, size=size)
    x_test, y_test = generate_split(n_test_per_class, seed=TEST_SEED, size=size)
    return {
        "train": (x_train, y_train),
        "test": (x_test, y_test),
        "classes": CLASSES,
        "defect_classes": DEFECT_CLASSES,
        "size": size,
    }

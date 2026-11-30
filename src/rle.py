"""Run-length encoding utilities for the Severstal steel defect dataset.

Masks are stored as RLE strings: pairs of (start, length) with 1-based
column-major (Fortran-order) indexing over a 256x1600 image.
"""

import numpy as np

HEIGHT = 256
WIDTH = 1600


def rle_decode(mask_rle, shape=(HEIGHT, WIDTH)):
    """Decode an RLE string to a binary mask of the given shape."""
    if mask_rle is None or (isinstance(mask_rle, float) and np.isnan(mask_rle)):
        return np.zeros(shape, dtype=np.uint8)
    s = np.fromstring(str(mask_rle), sep=" ", dtype=np.int64)
    starts, lengths = s[0::2] - 1, s[1::2]
    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for start, length in zip(starts, lengths):
        img[start : start + length] = 1
    return img.reshape(shape, order="F")


def rle_encode(mask):
    """Encode a binary mask (2D numpy array) to an RLE string."""
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def mask_area(mask_rle):
    """Pixel count of a mask from its RLE string without full decode."""
    if mask_rle is None or (isinstance(mask_rle, float) and np.isnan(mask_rle)):
        return 0
    s = np.fromstring(str(mask_rle), sep=" ", dtype=np.int64)
    return int(s[1::2].sum())

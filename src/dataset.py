"""PyTorch dataset for Severstal steel defect segmentation.

Each sample is one image with a 4-channel binary mask (one channel per
defect class 1-4). Images are resized to (256, 512) for training; masks are
resized with nearest-neighbour so labels stay binary.
"""

import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from rle import rle_decode

IMG_H, IMG_W = 256, 512


class SteelDefectDataset(Dataset):
    def __init__(self, csv_path, img_dir, image_ids, transform=None):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.image_ids = list(image_ids)
        self.transform = transform
        # (ImageId, ClassId) -> EncodedPixels, for fast lookup
        self.masks = {
            (row.ImageId, row.ClassId): row.EncodedPixels
            for row in self.df.itertuples(index=False)
        }

    def __len__(self):
        return len(self.image_ids)

    def _load_mask(self, image_id):
        mask = np.zeros((256, 1600, 4), dtype=np.uint8)
        for c in range(1, 5):
            rle = self.masks.get((image_id, c))
            if rle is not None and not (isinstance(rle, float) and np.isnan(rle)):
                mask[:, :, c - 1] = rle_decode(rle)
        return mask

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        img = cv2.imread(os.path.join(self.img_dir, image_id))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = self._load_mask(image_id)
        img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(
            mask, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST
        )
        if self.transform is not None:
            aug = self.transform(image=img, mask=mask)
            img, mask = aug["image"], aug["mask"]
        img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        mask = torch.from_numpy(mask.transpose(2, 0, 1)).float()
        return img, mask, image_id


def make_splits(image_ids, seed=42, train_frac=0.8, val_frac=0.1):
    """Deterministic train/val/test split by image id."""
    rng = np.random.RandomState(seed)
    ids = np.array(sorted(image_ids))
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return {
        "train": ids[:n_train].tolist(),
        "val": ids[n_train : n_train + n_val].tolist(),
        "test": ids[n_train + n_val :].tolist(),
    }

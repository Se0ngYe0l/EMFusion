"""Stage 3 dataset: refined mask image + morphological features + label.

Expected layout (what ``scripts/build_dataset.py`` writes)::

    <data_root>/
    ├── train.csv, test.csv     # name, target, and the 11 feature columns
    └── masks/<name>            # binary PNG (0/255), 900x1200

``target``: 0 = Normal (rCF >= 90, E. leei not detected), 1 = Emaciated
(80 <= rCF < 90), 2 = Severely Emaciated (rCF < 80).

Mask preprocessing for the image encoder (``preprocess``):

``paper``  (default) dorsal half of the mask (below the vertical centre of the
           bounding box set to 0), resized to 400x300 (H x W).
``full``   the full 900x1200 mask.
"""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .features import FEATURE_SETS, mask_bbox

PREPROCESS = ("paper", "full")
PAPER_SIZE = (400, 300)


def prepare_mask(mask, preprocess="paper"):
    """0/255 mask (PIL image or HxW array) -> 1xHxW float tensor for the image encoder."""
    arr = np.array(mask.convert("L") if isinstance(mask, Image.Image) else mask, dtype=np.uint8)
    if preprocess == "full":
        return transforms.ToTensor()(Image.fromarray(arr))
    if preprocess != "paper":
        raise ValueError(f"preprocess must be one of {PREPROCESS}")
    _, y1, _, y2 = mask_bbox(arr)
    arr = arr.copy()
    arr[int((y1 + y2) / 2):, :] = 0
    img = Image.fromarray(arr).resize(PAPER_SIZE[::-1], Image.BILINEAR)
    return transforms.ToTensor()(img)


class EmaciationDataset(Dataset):
    def __init__(self, csv_path, mask_dir, num_features=11, preprocess="paper"):
        self.data = pd.read_csv(csv_path)
        self.mask_dir = mask_dir
        self.cols = FEATURE_SETS[num_features]
        self.preprocess = preprocess

    @property
    def targets(self):
        return self.data["target"].astype(int).to_numpy()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        mask = prepare_mask(Image.open(os.path.join(self.mask_dir, row["name"])), self.preprocess)
        feats = torch.tensor(row[self.cols].to_numpy(dtype=np.float32))
        return mask, feats, torch.tensor(int(row["target"]), dtype=torch.long)

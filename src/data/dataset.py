
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

@dataclass
class Sample:
    image: torch.Tensor
    label: int
    mask: Optional[torch.Tensor]
    name: str

class SkinCsvDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        split: str = "train",
        image_size: int = 224,
        use_masks: bool = False,
        augment: bool = False,
        split_ratio=(0.7, 0.15, 0.15),
        seed: int = 42,
    ):
        self.root = Path(data_root)
        self.images_dir = self.root / "images"
        self.masks_dir = self.root / "masks"
        self.use_masks = use_masks and self.masks_dir.exists()

        df = pd.read_csv(self.root / "labels.csv")
        if "split" not in df.columns:
            # deterministic random split
            rng = np.random.default_rng(seed)
            idx = np.arange(len(df))
            rng.shuffle(idx)
            n = len(df)
            n_tr = int(split_ratio[0]*n)
            n_va = int(split_ratio[1]*n)
            tr = set(idx[:n_tr])
            va = set(idx[n_tr:n_tr+n_va])
            split_col = []
            for i in range(n):
                if i in tr: split_col.append("train")
                elif i in va: split_col.append("val")
                else: split_col.append("test")
            df["split"] = split_col

        df = df[df["split"].str.lower() == split.lower()].reset_index(drop=True)
        self.df = df

        # transforms
        base = [T.Resize((image_size, image_size)), T.ToTensor()]
        if augment:
            aug = [
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.2),
                T.RandomRotation(degrees=15),
                T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
            ]
            self.tf = T.Compose(aug + base)
        else:
            self.tf = T.Compose(base)

        self.mask_tf = T.Compose([T.Resize((image_size, image_size)), T.ToTensor()])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> Sample:
        row = self.df.iloc[i]
        img_path = self.images_dir / str(row["image"])
        img = Image.open(img_path).convert("RGB")
        x = self.tf(img)
        y = int(row["label"])
        m = None
        if self.use_masks:
            mask_path = self.masks_dir / (Path(str(row["image"])).stem + ".png")
            if mask_path.exists():
                mask = Image.open(mask_path).convert("L")
                m = self.mask_tf(mask)
                m = (m > 0.5).float()
        return Sample(image=x, label=y, mask=m, name=str(row["image"]))

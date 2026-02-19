
from __future__ import annotations
from typing import Tuple
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import SkinCsvDataset

def make_loaders(
    data_root: str,
    image_size: int,
    batch_size: int,
    num_workers: int = 4,
    use_masks: bool = False,
    stratified_batches: bool = True,
    class_balanced: bool = True,
    seed: int = 42,
):
    train_ds = SkinCsvDataset(data_root, split="train", image_size=image_size, use_masks=use_masks, augment=True, seed=seed)
    val_ds   = SkinCsvDataset(data_root, split="val", image_size=image_size, use_masks=use_masks, augment=False, seed=seed)
    test_ds  = SkinCsvDataset(data_root, split="test", image_size=image_size, use_masks=use_masks, augment=False, seed=seed)

    sampler = None
    if stratified_batches and class_balanced:
        labels = np.array([train_ds.df.iloc[i]["label"] for i in range(len(train_ds))], dtype=int)
        class_counts = np.bincount(labels)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        weights = class_weights[labels]
        sampler = WeightedRandomSampler(weights=torch.as_tensor(weights, dtype=torch.double),
                                        num_samples=len(weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=(sampler is None),
                              sampler=sampler, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader

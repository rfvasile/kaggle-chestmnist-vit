"""t0 dataset: each grayscale image as a (1, img_size, img_size) float tensor, augmented in training, then standardized."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, default_collate
from torchvision.transforms import InterpolationMode, v2

from data import prepare

ID_COL = prepare.ID_COL  # the runners read ds.ID_COL

CFG_KEYS = {
    "img_size",
    "pixel_mean",
    "pixel_std",
    "augment",
    "aug_degrees",
    "aug_translate",
    "aug_scale",
    "aug_brightness",
    "aug_contrast",
}


def load(cfg, split: str = "train") -> pd.DataFrame:
    prepare.build(cfg)
    return prepare.load(cfg, split)


def augmentation(cfg) -> v2.Compose:
    """Small shifts, rotations, zooms and exposure changes; add flips only where a mirror keeps the labels."""
    return v2.Compose(
        [
            v2.RandomAffine(
                degrees=cfg.aug_degrees,
                translate=(cfg.aug_translate, cfg.aug_translate),
                scale=tuple(cfg.aug_scale),
                interpolation=InterpolationMode.BILINEAR,
                fill=0,  # black borders
            ),
            v2.ColorJitter(brightness=cfg.aug_brightness, contrast=cfg.aug_contrast),
        ]
    )


# Torch dataset
class CustomDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg, mode: str = "train"):
        # Images: train and val rows index the train array, test rows the test array
        self.images = prepare.images(cfg, "test" if mode == "test" else "train")
        self.img_idx = df["img_idx"].to_numpy()
        self.resize = v2.Resize((cfg.img_size, cfg.img_size), antialias=True)

        # Targets: one 0/1 column per label; the test split has none
        self.labels = None
        if set(cfg.labels) <= set(df.columns):
            self.labels = torch.tensor(df[cfg.labels].to_numpy(), dtype=torch.float32)

        # Augment training batches only, so validation and test stay deterministic
        self.transform = augmentation(cfg) if mode == "train" and cfg.augment else None
        self.normalize = v2.Normalize(mean=[cfg.pixel_mean], std=[cfg.pixel_std])

    def __len__(self):
        return len(self.img_idx)

    def __getitem__(self, idx):
        image = torch.from_numpy(np.array(self.images[self.img_idx[idx]]))[None]  # a copy of the memory-mapped row

        # Pixels in [0, 1] -> jitter with implicit clamp -> normalize
        image = self.resize(image).float() / 255
        if self.transform is not None:
            image = self.transform(image)
        image = self.normalize(image)
        item = {"image": image, "idx": torch.tensor(idx, dtype=torch.long)}
        if self.labels is not None:
            item["target"] = self.labels[idx]
        return item


# Batching
tr_collate_fn = default_collate
val_collate_fn = default_collate


def batch_to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

"""Dataset and DataLoader factories for the calligraphy quality model."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
AUGMENTED_DIR = ROOT / "augmented_out"

# Original training CSV referenced absolute Windows paths like
# "D:\calligraphy\augmented_out\rot_GB390_001.jpg.png". We remap any such
# path to <repo>/augmented_out/<basename>, so the dataset works after the
# repo is moved.
_PATH_REMAPS = {
    r"D:\calligraphy\augmented_out": str(AUGMENTED_DIR),
}


def _remap_path(p: str) -> str:
    p = str(p)
    for old, new in _PATH_REMAPS.items():
        if p.startswith(old):
            return p.replace(old, new, 1)
    return p


def load_score_table(
    merged_csv: Optional[Path] = None,
    augmented_xlsx: Optional[Path] = None,
    drop_missing: bool = True,
) -> pd.DataFrame:
    """Load and merge the two source tables, remapping paths and dropping
    rows whose image file is missing on disk."""
    merged_csv = merged_csv or DATA_DIR / "merged_results.csv"
    augmented_xlsx = augmented_xlsx or DATA_DIR / "augmented_data.xlsx"

    frames = []
    if merged_csv.exists():
        frames.append(pd.read_csv(merged_csv))
    if augmented_xlsx.exists():
        frames.append(pd.read_excel(augmented_xlsx))
    if not frames:
        raise FileNotFoundError(f"No score table found in {DATA_DIR}")

    df = pd.concat(frames, ignore_index=True)
    df["src"] = df["src"].astype(str).map(_remap_path)

    if drop_missing:
        exists = df["src"].map(lambda p: os.path.isfile(p))
        if (~exists).any():
            missing = int((~exists).sum())
            print(f"[dataset] dropping {missing} rows with missing image files")
        df = df[exists].reset_index(drop=True)
    return df


class BWImageScalarDataset(Dataset):
    """Reads a grayscale image and 4 scalar features, returns (img, feats, score)."""

    SCALAR_COLS = ("f2", "f6", "f19", "f21")

    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        scalars = torch.tensor(
            [row[c] for c in self.SCALAR_COLS], dtype=torch.float32
        )
        image = Image.open(row["src"]).convert("L")
        if self.transform is not None:
            image = self.transform(image)
        score = torch.tensor(float(row["score"]), dtype=torch.float32)
        return image, scalars, score


def default_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.449], std=[0.226]),
        ]
    )


def build_dataset(
    df: Optional[pd.DataFrame] = None,
    transform=None,
) -> BWImageScalarDataset:
    if df is None:
        df = load_score_table()
    return BWImageScalarDataset(df, transform or default_transform())


def get_loaders(
    batch_size: int = 32,
    num_workers: int = 4,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    full = build_dataset()
    val_size = int(val_fraction * len(full))
    train_size = len(full) - val_size
    train_ds, val_ds = random_split(
        full,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader

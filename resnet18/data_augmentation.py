"""Build the augmented dataset and corresponding score table.

This is the script that produced augmented_out/ and data/augmented_data.xlsx.
Re-run only if you want to regenerate augmentations.

    python -m resnet18.data_augmentation --src-csv data/merged_results.csv \
        --out-dir augmented_out --out-table data/augmented_data.xlsx
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import torchvision.transforms as T
from PIL import Image

# Augmentations applied to every source image, keyed by output-name prefix.
AUGMENTATIONS = {
    "rot":        T.RandomRotation(5),
    "gaus":       T.GaussianBlur(7, 3),
    "gray":       T.Grayscale(num_output_channels=3),
    "bright":     T.ColorJitter(brightness=2),
    "contrast":   T.ColorJitter(contrast=2),
    "saturation": T.ColorJitter(saturation=15),
    "hue":        T.ColorJitter(hue=0.5),
}


def derive_fname(src_path: str) -> str:
    """Build a filesystem-friendly basename from the original src path."""
    parts = Path(src_path).parts
    # Original CSV used paths like  D:\calligraphy\CHAED\GB390\001.jpg
    # The relevant identifying parts are the last two path components.
    if len(parts) >= 2:
        return f"{parts[-2]}_{parts[-1]}"
    return Path(src_path).name


def augment_one(img_pil: Image.Image, op: T.Compose) -> Image.Image:
    return op(img_pil)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src-csv", required=True, help="CSV with columns src,score,f2,f6,f19,f21")
    p.add_argument("--out-dir", required=True, help="folder to write augmented PNGs")
    p.add_argument("--out-table", required=True, help="output XLSX")
    args = p.parse_args()

    df = pd.read_csv(args.src_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = {"src": [], "score": [], "f2": [], "f6": [], "f19": [], "f21": []}

    for _, row in df.iterrows():
        src = row["src"]
        if not os.path.isfile(src):
            print(f"[skip] missing {src}")
            continue
        fname = derive_fname(src)
        img_pil = Image.open(src).convert("RGB")
        for prefix, op in AUGMENTATIONS.items():
            aug = op(img_pil)
            out_path = out_dir / f"{prefix}_{fname}.png"
            aug.save(out_path)
            rows["src"].append(str(out_path))
            for col in ("score", "f2", "f6", "f19", "f21"):
                rows[col].append(row[col])
            print(f"wrote {out_path}")

    pd.DataFrame(rows).to_excel(args.out_table, index=False)
    print(f"saved table -> {args.out_table}")


if __name__ == "__main__":
    main()

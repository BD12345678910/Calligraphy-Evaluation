"""Evaluate a trained checkpoint: report MAE / MSE / RMSE on the val split.

    python -m resnet18.evaluate --weights checkpoints/best.pth
"""
from __future__ import annotations

import argparse
import json
import math
from multiprocessing import freeze_support
from pathlib import Path

import torch

from .dataset import get_loaders
from .inference import load_model

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def evaluate(weights: str, batch_size: int = 32, num_workers: int = 0):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(weights, device)
    _, val_loader = get_loaders(batch_size=batch_size, num_workers=num_workers)

    abs_err = sq_err = n = 0
    for imgs, feats, scores in val_loader:
        imgs = imgs.to(device); feats = feats.to(device); scores = scores.to(device).unsqueeze(1)
        preds = model(imgs, feats)
        diff = (preds - scores).flatten()
        abs_err += diff.abs().sum().item()
        sq_err += diff.pow(2).sum().item()
        n += imgs.size(0)

    mae = abs_err / max(n, 1)
    mse = sq_err / max(n, 1)
    rmse = math.sqrt(mse)
    out = {"n": n, "MAE": round(mae, 4), "MSE": round(mse, 4), "RMSE": round(rmse, 4)}
    print(json.dumps(out, indent=2))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "checkpoints" / "best.pth"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    args = p.parse_args()
    evaluate(args.weights, batch_size=args.batch_size, num_workers=args.num_workers)


if __name__ == "__main__":
    freeze_support()
    main()

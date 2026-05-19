"""Train ResNet18WithExtra on the merged calligraphy score dataset.

Run from the repo root, e.g.:

    python -m resnet18.train --epochs 50 --batch-size 32

Saves:
  checkpoints/best.pth          best-val checkpoint (model_state, optimizer_state, val_loss, epoch)
  outputs/training_history.json per-epoch train/val loss
  outputs/training_loss_curve.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
from multiprocessing import freeze_support
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from .dataset import get_loaders
from .model import ResNet18WithExtra

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "checkpoints"
OUT_DIR = ROOT / "outputs"


def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train() if training else model.eval()
    epoch_loss, n = 0.0, 0
    abs_err, sq_err = 0.0, 0.0

    for imgs, feats, scores in loader:
        imgs = imgs.to(device, non_blocking=True)
        feats = feats.to(device, non_blocking=True)
        scores = scores.to(device, non_blocking=True).unsqueeze(1)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            preds = model(imgs, feats)
            loss = criterion(preds, scores)
            if training:
                loss.backward()
                optimizer.step()

        bs = imgs.size(0)
        epoch_loss += loss.item() * bs
        n += bs
        with torch.no_grad():
            diff = (preds - scores).flatten()
            abs_err += diff.abs().sum().item()
            sq_err += diff.pow(2).sum().item()

    return {
        "loss": epoch_loss / max(n, 1),
        "mae": abs_err / max(n, 1),
        "rmse": math.sqrt(sq_err / max(n, 1)),
        "n": n,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    CKPT_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = ResNet18WithExtra(pretrained=not args.no_pretrained).to(device)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=args.patience // 2, factor=0.5)

    train_loader, val_loader = get_loaders(
        batch_size=args.batch_size, num_workers=args.num_workers
    )

    history = {"epoch": [], "train_loss": [], "val_loss": [],
               "train_mae": [], "val_mae": [], "train_rmse": [], "val_rmse": []}
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer, device, training=True)
        va = run_epoch(model, val_loader, criterion, optimizer, device, training=False)
        scheduler.step(va["loss"])

        history["epoch"].append(epoch)
        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(va["loss"])
        history["train_mae"].append(tr["mae"])
        history["val_mae"].append(va["mae"])
        history["train_rmse"].append(tr["rmse"])
        history["val_rmse"].append(va["rmse"])

        print(f"Epoch {epoch:03d} | "
              f"Train MSE: {tr['loss']:.4f}  MAE: {tr['mae']:.3f} | "
              f"Val MSE: {va['loss']:.4f}  MAE: {va['mae']:.3f}")

        if va["loss"] < best_val_loss:
            best_val_loss = va["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "val_loss": va["loss"],
                    "val_mae": va["mae"],
                    "val_rmse": va["rmse"],
                },
                CKPT_DIR / "best.pth",
            )

    with open(OUT_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["train_loss"], label="train loss", marker="o")
    plt.plot(history["epoch"], history["val_loss"], label="val loss", marker="s")
    plt.title("Training & Validation Loss (MSE)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "training_loss_curve.png", dpi=300)
    print("Best val MSE:", best_val_loss)
    print("Curve saved to", OUT_DIR / "training_loss_curve.png")


if __name__ == "__main__":
    freeze_support()
    main()

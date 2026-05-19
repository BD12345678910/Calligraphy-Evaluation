"""Dump per-sample predictions on the validation split as labeled image tiles.

    python -m resnet18.visualize_predictions --weights checkpoints/best.pth
"""
from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision.transforms.functional import to_pil_image

from .dataset import get_loaders
from .inference import load_model

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "test_samples"


def imshow(img_tensor, title, save_path):
    img = to_pil_image(img_tensor.cpu())
    plt.imshow(img, cmap="gray")
    plt.title(title, fontsize=9)
    plt.axis("off")
    plt.savefig(save_path)
    plt.close()


@torch.no_grad()
def visualize(weight_path, num_workers: int = 0, batch_size: int = 32):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(weight_path, device)
    _, test_loader = get_loaders(batch_size=batch_size, num_workers=num_workers)

    for idx, (imgs, feats, scores) in enumerate(test_loader):
        imgs, feats, scores = imgs.to(device), feats.to(device), scores.to(device)
        preds = model(imgs, feats).squeeze(1)
        for i in range(imgs.size(0)):
            sid = idx * imgs.size(0) + i
            title = (f"#{sid:04d}  GT={scores[i].item():.2f}  Pred={preds[i].item():.2f}")
            imshow(imgs[i], title, OUT_DIR / f"sample_{sid:04d}.png")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(ROOT / "checkpoints" / "best.pth"))
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    visualize(args.weights, num_workers=args.num_workers)

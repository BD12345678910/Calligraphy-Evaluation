"""Load a trained checkpoint and score arbitrary images."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import numpy as np
import torch
from PIL import Image

from .dataset import default_transform
from .model import ResNet18WithExtra

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "checkpoints" / "best.pth"


def load_model(weight_path: Union[str, Path] = DEFAULT_WEIGHTS,
               device: Union[str, torch.device] = None) -> ResNet18WithExtra:
    """Load a trained ResNet18WithExtra in eval mode."""
    weight_path = Path(weight_path)
    if not weight_path.exists():
        raise FileNotFoundError(weight_path)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ResNet18WithExtra(pretrained=False)
    ckpt = torch.load(weight_path, map_location=device, weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device).eval()
    model._device = torch.device(device)
    return model


def _compute_hand_features(img_pil: Image.Image) -> np.ndarray:
    """Approximate the (f2, f6, f19, f21) scalar features used during training.

    The originals were precomputed externally — we recompute lightweight proxies
    here so the model is usable on arbitrary inputs. The four features encode:
      f2  = mean horizontal gradient of the strokes (proxy for stroke balance)
      f6  = log-area of the foreground (proxy for character density)
      f19 = horizontal center-of-mass ratio (0~1)
      f21 = vertical   center-of-mass ratio (0~1)
    """
    arr = np.asarray(img_pil.convert("L"), dtype=np.float32) / 255.0
    bw = (arr < 0.5).astype(np.float32)
    s = bw.sum() + 1e-6
    h, w = arr.shape
    ys, xs = np.indices(arr.shape)
    f19 = float((xs * bw).sum() / s / max(w - 1, 1))
    f21 = float((ys * bw).sum() / s / max(h - 1, 1))
    gx = np.diff(arr, axis=1)
    f2 = float(gx.mean())
    f6 = float(np.log1p(s))
    return np.array([f2, f6, f19, f21], dtype=np.float32)


@torch.no_grad()
def predict_score(
    model: ResNet18WithExtra,
    image: Union[str, Path, Image.Image, np.ndarray],
    features: Sequence[float] = None,
) -> float:
    """Score a single image. Returns a scalar in roughly [0, 100]."""
    device = getattr(model, "_device", next(model.parameters()).device)
    transform = default_transform()

    if isinstance(image, (str, Path)):
        img = Image.open(image).convert("L")
    elif isinstance(image, np.ndarray):
        if image.ndim == 3:
            img = Image.fromarray(image).convert("L")
        else:
            img = Image.fromarray(image.astype(np.uint8)).convert("L")
    else:
        img = image.convert("L")

    feats = np.asarray(features, dtype=np.float32) if features is not None else _compute_hand_features(img)
    x_img = transform(img).unsqueeze(0).to(device)
    x_feat = torch.from_numpy(feats).unsqueeze(0).to(device)
    pred = model(x_img, x_feat).item()
    return float(pred)


@torch.no_grad()
def predict_scores(model: ResNet18WithExtra, images, features=None):
    """Batch helper. Returns a list of scalar scores."""
    return [predict_score(model, img, feat if features is not None else None)
            for img, feat in zip(images, features or [None] * len(images))]


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("image", help="path to image")
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    args = p.parse_args()
    m = load_model(args.weights)
    print(f"score = {predict_score(m, args.image):.2f}")

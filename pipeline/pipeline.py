"""Combined evaluation pipeline.

Given an image of a multi-character calligraphy piece, this:
  1. Detects each individual character (zhangfa.detect_words).
  2. Crops every character and runs the ResNet18 quality scorer on it,
     producing per-character scores. The average becomes the "word quality".
  3. Computes the 章法 (composition) score on the same detection result.
  4. Returns a single overall score and a visualisation.

Usage from the command line:

    python -m pipeline.pipeline tests/test_images/calligraphy_01.png \
        --weights checkpoints/best.pth --out outputs/result.png
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from resnet18.inference import load_model, predict_score
from zhangfa.word_detection import WordBox, detect_words, draw_boxes
from zhangfa.zhangfa_score import ZhangfaResult, zhangfa_score

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "checkpoints" / "best.pth"


@dataclass
class PipelineResult:
    overall: float
    word_quality: float
    composition: float
    per_word_scores: List[float] = field(default_factory=list)
    boxes: List[WordBox] = field(default_factory=list)
    zhangfa: Optional[ZhangfaResult] = None
    annotated: Optional[np.ndarray] = None

    def summary(self) -> str:
        lines = [
            f"Overall:     {self.overall:6.2f}",
            f"  Words:     {self.word_quality:6.2f}  (avg over {len(self.per_word_scores)} characters)",
            f"  章法:       {self.composition:6.2f}",
        ]
        if self.zhangfa is not None:
            z = self.zhangfa
            lines.append(f"             entropy={z.entropy_score:.1f}  "
                         f"spacing={z.spacing_score:.1f}  "
                         f"tilt={z.tilt_score:.1f}  size={z.size_score:.1f}")
        return "\n".join(lines)


def _crop(image: np.ndarray, box: WordBox, pad_frac: float = 0.08) -> np.ndarray:
    h, w = image.shape[:2]
    pad = int(max(box.w, box.h) * pad_frac)
    x0, y0 = max(box.x - pad, 0), max(box.y - pad, 0)
    x1, y1 = min(box.x + box.w + pad, w), min(box.y + box.h + pad, h)
    return image[y0:y1, x0:x1]


def _draw_scored(image: np.ndarray, boxes, scores) -> np.ndarray:
    out = image.copy()
    for b, s in zip(boxes, scores):
        color = (0, 180, 0) if s >= 70 else (0, 165, 255) if s >= 40 else (0, 0, 220)
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), color, 2)
        cv2.putText(out, f"{s:.0f}", (b.x, max(b.y - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return out


def evaluate(
    image: np.ndarray,
    model=None,
    weights_path: Optional[Path] = None,
    word_weight: float = 0.6,
    composition_weight: float = 0.4,
) -> PipelineResult:
    """Run the full evaluation pipeline on a BGR image."""
    if model is None:
        model = load_model(weights_path or DEFAULT_WEIGHTS)

    boxes = detect_words(image)
    zh = zhangfa_score(image, boxes=boxes)

    per_word: List[float] = []
    for b in boxes:
        crop = _crop(image, b)
        if crop.size == 0:
            continue
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        per_word.append(predict_score(model, pil))

    word_q = float(np.mean(per_word)) if per_word else 0.0
    overall = word_weight * word_q + composition_weight * zh.score

    annotated = _draw_scored(image, boxes, per_word) if per_word else draw_boxes(image, boxes)

    return PipelineResult(
        overall=round(overall, 2),
        word_quality=round(word_q, 2),
        composition=round(zh.score, 2),
        per_word_scores=[round(s, 2) for s in per_word],
        boxes=boxes,
        zhangfa=zh,
        annotated=annotated,
    )


def main():
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--out", default=None,
                   help="optional path to write the annotated image")
    args = p.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"could not read {args.image}")

    res = evaluate(img, weights_path=args.weights)
    print(res.summary())
    print()
    print(json.dumps({
        "overall": res.overall,
        "word_quality": res.word_quality,
        "composition": res.composition,
        "per_word_scores": res.per_word_scores,
        "zhangfa": res.zhangfa.to_dict() if res.zhangfa else None,
    }, indent=2, ensure_ascii=False))

    if args.out:
        cv2.imwrite(args.out, res.annotated)
        print("annotated image ->", args.out)


if __name__ == "__main__":
    main()

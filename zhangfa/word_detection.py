"""Detect individual characters (words) in a calligraphy image.

Returns a list of WordBox(x, y, w, h, cx, cy, area). Centers are pixel
coordinates of the bounding-box midpoint. Designed to be robust to:
  - black ink on white paper (Otsu) AND coloured paper (HSV black mask).
  - varying character size — area thresholds are inferred from the image
    instead of being hard-coded.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class WordBox:
    x: int
    y: int
    w: int
    h: int
    cx: int
    cy: int
    area: int


def _otsu_mask(gray: np.ndarray) -> np.ndarray:
    """Return a binary mask with strokes=255. Auto-flip if Otsu inverted wrong."""
    _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if m.mean() / 255 > 0.5:                       # ink can't be the majority
        m = cv2.bitwise_not(m)
    return m


def _adaptive_mask(gray: np.ndarray, block: int = 51, C: int = 10) -> np.ndarray:
    block = max(3, block | 1)
    m = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, C
    )
    if m.mean() / 255 > 0.5:
        m = cv2.bitwise_not(m)
    return m


def _filter_boxes(contours, img_area, min_area_frac, max_area_frac
                  ) -> List[WordBox]:
    boxes: List[WordBox] = []
    lo, hi = img_area * min_area_frac, img_area * max_area_frac
    for c in contours:
        a = cv2.contourArea(c)
        if a < lo or a > hi:
            continue
        x, y, w, h = cv2.boundingRect(c)
        ar = w / max(h, 1)
        if ar > 6 or ar < 1 / 6:
            continue
        boxes.append(WordBox(x, y, w, h, x + w // 2, y + h // 2, int(a)))
    return boxes


def detect_words(
    image: np.ndarray,
    min_area_frac: float = 5e-5,
    max_area_frac: float = 0.1,
    morph_frac: float = 0.005,
) -> List[WordBox]:
    """Detect characters in an image.

    Parameters
    ----------
    image
        BGR image (np.ndarray, shape HxWx3).
    min_area_frac, max_area_frac
        Reject contours whose area is outside [min_area_frac, max_area_frac]
        of the total image area. Defaults handle 10–10000 px characters in a
        typical scan.
    morph_frac
        Size of the morphological-close kernel as a fraction of min(H, W).
        Closes small gaps in strokes so each character is one component.
    """
    if image is None or image.ndim != 3:
        raise ValueError("image must be an HxWx3 BGR array")

    H, W = image.shape[:2]
    img_area = H * W
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def _strip_long_lines(mask: np.ndarray) -> np.ndarray:
        """Remove horizontal/vertical lines that span ≥25% of the image — i.e.
        grid lines, not character strokes."""
        line_len = max(40, int(min(H, W) * 0.25))
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_len))
        hlines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, hk)
        vlines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, vk)
        return cv2.subtract(mask, cv2.bitwise_or(hlines, vlines))

    def _detect(mask: np.ndarray, kfrac: float) -> List[WordBox]:
        k = max(3, int(min(H, W) * kfrac) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return _filter_boxes(contours, img_area, min_area_frac, max_area_frac)

    boxes = _detect(_otsu_mask(gray), morph_frac)

    # Fallbacks only when Otsu produced zero detections — this means every
    # connected component was either too tiny (noise) or larger than
    # max_area_frac of the image (grid lines fused everything together).
    if not boxes:
        fallbacks = (
            (_strip_long_lines(_otsu_mask(gray)),      morph_frac),
            (_strip_long_lines(_adaptive_mask(gray)),  morph_frac),
            (_adaptive_mask(gray),                     morph_frac),
        )
        for mask, kfrac in fallbacks:
            cand = _detect(mask, kfrac)
            if cand:
                boxes = cand
                break

    if boxes:
        median_h = float(np.median([b.h for b in boxes]))
        boxes.sort(key=lambda b: (round(b.cy / max(median_h, 1)), b.cx))
    return boxes


def draw_boxes(image: np.ndarray, boxes: List[WordBox],
               color: Tuple[int, int, int] = (0, 0, 255),
               with_index: bool = True) -> np.ndarray:
    out = image.copy()
    for i, b in enumerate(boxes):
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), color, 2)
        cv2.circle(out, (b.cx, b.cy), 4, color, -1)
        if with_index:
            cv2.putText(out, str(i + 1), (b.x, max(b.y - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def centers(boxes: List[WordBox]) -> np.ndarray:
    if not boxes:
        return np.empty((0, 2), dtype=np.int32)
    return np.array([[b.cx, b.cy] for b in boxes], dtype=np.int32)


if __name__ == "__main__":
    import argparse, os
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    img = cv2.imread(args.image)
    boxes = detect_words(img)
    print(f"detected {len(boxes)} words")
    out = args.out or os.path.splitext(args.image)[0] + "_boxes.png"
    cv2.imwrite(out, draw_boxes(img, boxes))
    print("wrote", out)

"""Compute a 章法 (composition) score for a calligraphy image.

The score lives in [0, 100]; higher is more orderly. It is a weighted
combination of four sub-metrics, each in [0, 100]:

  entropy : how evenly characters fill their row's 2-D position histogram.
            Low entropy → characters lie on a clean line → high score.
  spacing : uniformity of inter-character gaps (within rows) and
            inter-row gaps. Penalises gap stdev / mean (coefficient of
            variation, CV).
  tilt    : asymmetry between left/right and up/down nearest-neighbour
            distances per character. Penalises drift away from a grid.
  size    : coefficient of variation of character bounding-box areas.
            Penalises wildly inconsistent character sizes.

This is unsupervised — there are no labels to train on, so we report
MAE/MSE against an internal "ideal grid" reference per image when
`return_reference_errors=True`.

Note: row clustering is done by a simple 1-D gap split, so there is no
dependency on scikit-learn.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import math
import numpy as np

from .word_detection import WordBox, detect_words, centers as _centers


# -------- 1-D row clustering --------

def _cluster_rows(y: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """Greedy 1-D clustering by gap thresholding.

    Sort the y-coordinates; split whenever the gap to the next point exceeds
    alpha * the 70th-percentile gap. Returns integer row labels in original
    order.
    """
    n = len(y)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    order = np.argsort(y)
    ys = y[order].astype(float)
    if n < 2:
        labels = np.zeros(n, dtype=np.int32)
        return labels
    diffs = np.diff(ys)
    if diffs.size == 0:
        return np.zeros(n, dtype=np.int32)
    thresh = max(np.percentile(diffs, 70) * alpha, 1.0)

    out_sorted = np.zeros(n, dtype=np.int32)
    cur = 0
    for i in range(1, n):
        if ys[i] - ys[i - 1] > thresh:
            cur += 1
        out_sorted[i] = cur
    labels = np.empty(n, dtype=np.int32)
    labels[order] = out_sorted
    return labels


# -------- sub-metrics --------

def _entropy_score(centers: np.ndarray, row_labels: np.ndarray) -> float:
    """Per-row 2-D position entropy; lower H → higher score."""
    total_w = 0
    H_sum = 0.0
    for k in np.unique(row_labels):
        m = row_labels == k
        if m.sum() < 2:
            continue
        x = centers[m, 0].astype(float)
        y = centers[m, 1].astype(float)
        x_norm = (x - x.mean()) / (x.std() + 1e-6)
        y_norm = (y - y.mean()) / (y.std() + 1e-6)
        pts = np.stack([x_norm, y_norm], axis=1)
        hist, _ = np.histogramdd(pts, bins=[7, 7], range=[[-3, 3], [-3, 3]])
        p = hist / hist.sum()
        p = p[p > 0]
        H = -(p * np.log2(p)).sum()
        H_sum += m.sum() * H
        total_w += m.sum()
    if total_w == 0:
        return 100.0
    H_mean = H_sum / total_w
    return float(max(0.0, 100.0 * (1.0 - H_mean / np.log2(49))))


def _spacing_score(centers: np.ndarray, row_labels: np.ndarray) -> float:
    """Penalise high coefficient-of-variation in inter-row & intra-row gaps."""
    cvs: List[float] = []

    # row gaps
    uniq = np.unique(row_labels)
    if len(uniq) >= 2:
        row_means = np.array([centers[row_labels == k, 1].mean() for k in uniq])
        gaps = np.diff(np.sort(row_means))
        if gaps.size:
            cvs.append(float(gaps.std() / (gaps.mean() + 1e-6)))

    # intra-row gaps
    for k in uniq:
        m = row_labels == k
        if m.sum() < 3:
            continue
        x = centers[m, 0]
        gaps = np.diff(np.sort(x))
        if gaps.size:
            cvs.append(float(gaps.std() / (gaps.mean() + 1e-6)))

    if not cvs:
        return 100.0
    cv_mean = float(np.mean(cvs))
    # Sigmoid mapping centred so cv ≈ 0.25 ↦ ~50 points.
    return float(100.0 / (1.0 + math.exp(8.0 * (cv_mean - 0.25))))


def _tilt_score(centers: np.ndarray, row_labels: np.ndarray) -> float:
    """Per-row best-fit line slope ↔ tilt magnitude.

    Fits y = m·x + b on each row and converts |m| into a score. Pure
    horizontal → 100, very slanted → 0.
    """
    slopes: List[float] = []
    for k in np.unique(row_labels):
        m = row_labels == k
        if m.sum() < 2:
            continue
        x = centers[m, 0].astype(float)
        y = centers[m, 1].astype(float)
        if x.std() < 1e-3:
            continue
        slope, _ = np.polyfit(x, y, 1)
        slopes.append(abs(float(slope)))
    if not slopes:
        return 100.0
    avg_slope = float(np.mean(slopes))
    # 0.1 slope (≈ 6°) ↦ ~50 pts.
    return float(100.0 / (1.0 + math.exp(40.0 * (avg_slope - 0.1))))


def _size_score(boxes: List[WordBox]) -> float:
    """Penalise size variation across detected characters."""
    if len(boxes) < 2:
        return 100.0
    areas = np.array([b.area for b in boxes], dtype=float)
    cv = float(areas.std() / (areas.mean() + 1e-6))
    return float(100.0 / (1.0 + math.exp(6.0 * (cv - 0.4))))


# -------- public API --------

@dataclass
class ZhangfaResult:
    score: float
    entropy_score: float
    spacing_score: float
    tilt_score: float
    size_score: float
    n_words: int
    n_rows: int
    # Errors vs. an internal "ideal grid" reference (informational only).
    mae_to_grid: Optional[float] = None
    mse_to_grid: Optional[float] = None

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def _grid_reference_errors(centers_xy: np.ndarray, row_labels: np.ndarray):
    """Construct an 'ideal' grid (row mean-y + evenly spaced x per row) and
    return MAE/MSE between detected centers and the closest ideal positions."""
    if len(centers_xy) < 2:
        return None, None
    ideal_pts = []
    for k in np.unique(row_labels):
        m = row_labels == k
        if m.sum() < 1:
            continue
        xs = centers_xy[m, 0]
        ys = centers_xy[m, 1]
        ymean = float(ys.mean())
        order = np.argsort(xs)
        xs_sorted = xs[order]
        if len(xs_sorted) >= 2:
            ideal_x = np.linspace(xs_sorted[0], xs_sorted[-1], len(xs_sorted))
        else:
            ideal_x = xs_sorted.astype(float)
        for ix, iy in zip(ideal_x, [ymean] * len(ideal_x)):
            ideal_pts.append([ix, iy])
        # match back in same x-order
    ideal = np.array(ideal_pts, dtype=float)
    # Re-pair by row+sorted-x to keep correspondence stable.
    matched = []
    for k in np.unique(row_labels):
        m = row_labels == k
        idx = np.where(m)[0]
        if idx.size == 0:
            continue
        sub = centers_xy[m].astype(float)
        sub = sub[np.argsort(sub[:, 0])]
        matched.append(sub)
    matched = np.concatenate(matched, axis=0)
    diff = matched - ideal
    mae = float(np.abs(diff).mean())
    mse = float((diff ** 2).mean())
    return mae, mse


def zhangfa_score(
    image: np.ndarray,
    boxes: Optional[List[WordBox]] = None,
    weights: Optional[Dict[str, float]] = None,
    return_reference_errors: bool = True,
) -> ZhangfaResult:
    """Compute the composition score for a calligraphy image.

    Parameters
    ----------
    image : BGR HxWx3 image (cv2.imread output).
    boxes : optional pre-detected boxes. If None, runs `detect_words(image)`.
    weights : optional override, e.g. {'entropy': 0.4, 'spacing': 0.3,
              'tilt': 0.2, 'size': 0.1}. Must sum to ~1.
    """
    if boxes is None:
        boxes = detect_words(image)

    if len(boxes) < 2:
        return ZhangfaResult(
            score=100.0,
            entropy_score=100.0,
            spacing_score=100.0,
            tilt_score=100.0,
            size_score=100.0,
            n_words=len(boxes),
            n_rows=int(len(boxes) > 0),
            mae_to_grid=0.0,
            mse_to_grid=0.0,
        )

    cs = _centers(boxes)
    row_labels = _cluster_rows(cs[:, 1])

    entropy = _entropy_score(cs, row_labels)
    spacing = _spacing_score(cs, row_labels)
    tilt = _tilt_score(cs, row_labels)
    size = _size_score(boxes)

    w = weights or {"entropy": 0.4, "spacing": 0.3, "tilt": 0.2, "size": 0.1}
    total = (w["entropy"] * entropy + w["spacing"] * spacing
             + w["tilt"] * tilt + w["size"] * size)

    mae = mse = None
    if return_reference_errors:
        mae, mse = _grid_reference_errors(cs, row_labels)

    return ZhangfaResult(
        score=round(total, 2),
        entropy_score=round(entropy, 2),
        spacing_score=round(spacing, 2),
        tilt_score=round(tilt, 2),
        size_score=round(size, 2),
        n_words=len(boxes),
        n_rows=int(len(np.unique(row_labels))),
        mae_to_grid=None if mae is None else round(mae, 3),
        mse_to_grid=None if mse is None else round(mse, 3),
    )


if __name__ == "__main__":
    import argparse, cv2, json, os
    p = argparse.ArgumentParser()
    p.add_argument("image")
    args = p.parse_args()
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"could not read {args.image}")
    res = zhangfa_score(img)
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))

"""Extract individual grid cells from a piece of grid-paper calligraphy.

Useful when the image is e.g. 9-cell calligraphy paper with one character
per cell — each cell is warped to a square and saved as `cell_rR_cC.png`.

Usage:

    python -m zhangfa.cut_cells tests/test_images/calligraphy_01.png \
        --out-dir outputs/cells
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np


def cut_cells(image: np.ndarray, out_dir: Path) -> int:
    """Detect rectangular cells and warp each to a square. Returns count."""
    if image is None:
        raise ValueError("image is None")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = image.shape[:2]
    min_area = (h * w) / 100

    cells: List[np.ndarray] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            cells.append(approx)

    def cell_center(cell):
        M = cv2.moments(cell)
        if M["m00"] == 0:
            return (0, 0)
        return (int(M["m01"] / M["m00"]), int(M["m10"] / M["m00"]))

    rows: dict = {}
    for cell in cells:
        rows.setdefault(cell_center(cell)[0], []).append(cell)
    grid = [sorted(rows[y], key=lambda c: cell_center(c)[1]) for y in sorted(rows)]

    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for r, row in enumerate(grid, 1):
        for c, cell in enumerate(row, 1):
            pts = cell.reshape(4, 2).astype("float32")
            side = int(np.mean([
                np.linalg.norm(pts[0] - pts[1]),
                np.linalg.norm(pts[1] - pts[2]),
                np.linalg.norm(pts[2] - pts[3]),
                np.linalg.norm(pts[3] - pts[0]),
            ]))
            dst = np.array(
                [[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]],
                dtype="float32",
            )
            M = cv2.getPerspectiveTransform(pts, dst)
            warped = cv2.warpPerspective(image, M, (side, side))
            cv2.imwrite(str(out_dir / f"cell_r{r}_c{c}.png"), warped)
            n += 1
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--out-dir", default="cells")
    args = p.parse_args()
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"could not read {args.image}")
    n = cut_cells(img, Path(args.out_dir))
    print(f"wrote {n} cells to {args.out_dir}")


if __name__ == "__main__":
    main()

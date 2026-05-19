# Calligraphy Evaluation

End-to-end system for scoring Chinese calligraphy pictures. Two models work together:

1. **`resnet18/`** — a supervised per-character quality model (ResNet18 backbone +
   four hand-crafted scalar features → a single scalar score in roughly `[0, 100]`).
2. **`zhangfa/`** — an unsupervised composition (章法) model that scores how
   orderly the layout of multiple characters is.

A combined pipeline (`pipeline/pipeline.py`) detects each character, asks the
ResNet18 to score each one individually, computes the 章法 score on the layout,
and produces a single overall score. A Tkinter GUI (`pipeline/app.py`) lets you
point a webcam at a piece of calligraphy and see scores live.

---

## Directory layout

```
calligraphy/
├── README.md
├── requirements.txt
│
├── data/                          # supervised score tables
│   ├── merged_results.csv         # original (src,score,f2,f6,f19,f21)
│   └── augmented_data.xlsx        # 7× augmented version
│
├── augmented_out/                 # ~6 930 augmented training images
├── checkpoints/best.pth           # trained ResNet18 weights (50 epochs)
│
├── resnet18/                      # per-character quality model
│   ├── model.py                   # ResNet18WithExtra
│   ├── dataset.py                 # BWImageScalarDataset + DataLoaders
│   ├── data_augmentation.py       # builds augmented_out/ + augmented_data.xlsx
│   ├── train.py                   # training loop (also saves history + loss curve)
│   ├── evaluate.py                # MAE / MSE / RMSE on the val split
│   ├── inference.py               # load_model() + predict_score()
│   └── visualize_predictions.py   # dumps per-sample GT-vs-pred tiles
│
├── zhangfa/                       # composition (章法) model
│   ├── word_detection.py          # detect_words() → list[WordBox]
│   ├── zhangfa_score.py           # zhangfa_score() → ZhangfaResult
│   └── cut_cells.py               # extract individual cells from grid paper
│
├── pipeline/                      # combined pipeline + UI
│   ├── pipeline.py                # evaluate() — single image → PipelineResult
│   └── app.py                     # Tkinter webcam GUI
│
├── tests/test_images/             # sample inputs (one renamed per image)
└── outputs/                       # results + visualisations
    ├── resnet18_eval.json
    ├── zhangfa_results.json
    └── *_boxes.png                # per-character detections
```

---

## Setup

```bash
pip install -r requirements.txt
```

CUDA is auto-detected; pass `--no-pretrained` to `train.py` to skip the
ImageNet initialisation, or `--num-workers 0` on Windows if the DataLoader
hangs.

### Large files not in the repo

Two artefacts are gitignored because they exceed GitHub's per-file limit
or would bloat the repo:

* `checkpoints/best.pth` (~128 MB) — distribute via a GitHub Release
  attachment or Git LFS (`.gitattributes` has a commented-out LFS line ready
  to enable). Place it at `checkpoints/best.pth` before running inference.
* `augmented_out/` (~115 MB, ~6 930 images) — regenerate with
  `python -m resnet18.data_augmentation --src-csv data/merged_results.csv
  --out-dir augmented_out --out-table data/augmented_data.xlsx`.

---

## ResNet18 quality model

### What it does

For one cropped grayscale character (224×224, single channel) plus four
pre-computed scalar features `(f2, f6, f19, f21)`, the model predicts a
**single scalar quality score** between roughly 0 and 100.

* **Backbone:** `torchvision.models.resnet18` (`conv1` replaced with a 1-channel
  conv so it accepts grayscale) initialised from ImageNet.
* **Feature fusion:** the 512-D global-pool feature is concatenated with the 4
  hand-crafted features, then a single `Linear(516 → 1)` produces the score.
* **Loss:** MSE, Adam (lr=1e-3, wd=1e-4), `ReduceLROnPlateau`, 50 epochs.
* **Data:** the merged table (`data/merged_results.csv` +
  `data/augmented_data.xlsx`) — the latter is built by
  `resnet18/data_augmentation.py` and applies 7 augmentations per image
  (rotation, gaussian blur, grayscale, brightness, contrast, saturation, hue),
  giving ~6 930 training samples after the 80/20 split.

See `resnet18/model.py:7` for the network and `resnet18/train.py:32` for the
training loop.

### Training

```bash
python -m resnet18.train --epochs 50 --batch-size 32
```

This now also writes `outputs/training_history.json` and
`outputs/training_loss_curve.png` (the original `model.py` discarded the
loss history; the new trainer keeps it).

### Results on `checkpoints/best.pth`

The shipped checkpoint was trained for 50 epochs. The original training
history was not saved, but the checkpoint stores `epoch=50, val_loss=4.97`
(MSE).

Re-evaluating that checkpoint on the same 80/20 split (with the augmented
data still present locally; rows pointing to the unavailable D:\ images are
skipped) gives:

| n     | MAE    | MSE    | RMSE   |
| ----- | ------ | ------ | ------ |
| 1 386 | 0.3457 | 1.0372 | 1.0184 |

(See `outputs/resnet18_eval.json`. Re-run with `python -m resnet18.evaluate`.)

### Loss curve

`outputs/training_loss_curve.png` is regenerated whenever you re-run
`resnet18.train`. The previous training run did not persist its per-epoch
loss list, so the curve only exists for new runs from this point forward.

### Visualising predictions

```bash
python -m resnet18.visualize_predictions --weights checkpoints/best.pth
```

Writes one PNG per validation sample to `outputs/test_samples/` with title
`"#0123 GT=72.4 Pred=70.9"`.

---

## 章法 composition model

### What it does

Takes an image of several characters laid out on a page and returns a
**composition score in `[0, 100]`** — higher means more orderly. The model is
**unsupervised**: there are no labels to fit, so there is no loss curve. We
report MAE and MSE against an internal "ideal grid" reference per image as a
quantitative proxy.

The score is a weighted sum of four sub-metrics (`zhangfa/zhangfa_score.py:120`):

| sub-metric | what it captures                                          | weight |
| ---------- | --------------------------------------------------------- | ------ |
| `entropy`  | per-row 2-D position entropy — characters on a clean line | 0.4    |
| `spacing`  | CV of inter-row and intra-row gaps                        | 0.3    |
| `tilt`     | slope of a per-row best-fit line                          | 0.2    |
| `size`     | CV of character bounding-box areas                        | 0.1    |

Word detection (`zhangfa/word_detection.py:60`) is multi-strategy:

* Otsu thresholding with auto-flip if the inverted mask covers more than 50 %
  of the image (handles "light ink on dark paper").
* Morphological close at `0.5 %` of the shorter side to fuse strokes per
  character.
* If Otsu returns zero detections (grid lines fuse everything), retry with
  grid-line removal and adaptive Gaussian thresholding.

The original repo had four overlapping scripts (`final.py`, `finalv2.py`,
`v3.py`, `章法_*.py`); these have been merged into a **single
`zhangfa.zhangfa_score`** that combines entropy + spacing + tilt + size, drops
the `scikit-learn` dependency (1-D gap clustering replaces DBSCAN), and
returns per-component sub-scores so it is debuggable.

### Running

```bash
python -m zhangfa.zhangfa_score tests/test_images/calligraphy_01.png
```

Prints a JSON like:

```json
{
  "score": 76.35,
  "entropy_score": 67.94,
  "spacing_score": 85.08,
  "tilt_score": 93.75,
  "size_score": 49.00,
  "n_words": 14,
  "n_rows": 7,
  "mae_to_grid": 0.893,
  "mse_to_grid": 2.441
}
```

### Results on the sample images

| image                  | score | MAE   | MSE     | n_words |
| ---------------------- | ----- | ----- | ------- | ------- |
| calligraphy_01.png     | 76.35 | 0.893 |   2.441 | 14      |
| calligraphy_02.png     | 94.83 | 0.000 |   0.000 | 2       |
| calligraphy_03.png     | 57.33 | 6.205 | 314.667 | 368     |
| calligraphy_04.png     | 84.73 | 0.167 |   0.083 | 6       |
| calligraphy_bad.jpg    | 49.68 | 6.455 | 286.945 | 133     |
| calligraphy_poor.jpeg  | 84.24 | 6.333 | 120.333 | 3       |
| test1.png              | 91.68 | 0.000 |   0.000 | 2       |
| test2.png              | 100.0 | 0.000 |   0.000 | 1       |

(Stored in `outputs/zhangfa_results.json`. Box-overlay PNGs are at
`outputs/*_boxes.png`.)

The `bad.jpg` case correctly bottoms out (low spacing + low size scores).
The very-low-character handwriting samples (`calligraphy_poor`, `test2`)
under-detect — robust word detection on cluttered handwriting is itself a
research problem, so the model degrades gracefully but should not be trusted
when `n_words < 4`.

---

## Combined pipeline

```bash
python -m pipeline.pipeline tests/test_images/calligraphy_01.png \
    --weights checkpoints/best.pth --out outputs/result.png
```

Steps:

1. `zhangfa.detect_words(image)` finds per-character bounding boxes.
2. Each crop is passed through the ResNet18 → per-character score.
3. `word_quality = mean(per_word_scores)`.
4. `composition = zhangfa_score(image, boxes=boxes).score`.
5. `overall = 0.6 * word_quality + 0.4 * composition`.

The annotated output marks each character with its score (green / orange /
red for ≥70 / ≥40 / <40).

---

## GUI

```bash
python -m pipeline.app
```

Opens a Tkinter window with a live webcam preview on the left and the
result on the right. Press **Capture & Evaluate** to score the current
frame, or **Load file...** to score a file from disk.

Requirements:

* `cv2` must be able to open camera index 0 or 1. On Windows the app uses
  the `CAP_DSHOW` backend.
* On the first capture the ResNet18 checkpoint is loaded once and cached for
  later evaluations.

---

## Reproducing everything from scratch

```bash
# 1. (optional) regenerate augmented training data
python -m resnet18.data_augmentation \
    --src-csv data/merged_results.csv \
    --out-dir augmented_out \
    --out-table data/augmented_data.xlsx

# 2. train
python -m resnet18.train --epochs 50

# 3. evaluate
python -m resnet18.evaluate

# 4. run end-to-end
python -m pipeline.pipeline tests/test_images/calligraphy_01.png \
    --out outputs/result.png

# 5. open the GUI
python -m pipeline.app
```

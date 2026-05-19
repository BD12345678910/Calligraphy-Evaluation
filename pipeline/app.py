"""Tkinter GUI for calligraphy evaluation.

Left pane:  live webcam preview with "Capture" + "Load file..." buttons.
Right pane: the captured image (with per-character score overlay) and a
            text summary of overall / word / composition scores.

Run from the repo root:

    python -m pipeline.app

The first capture loads the trained ResNet18 checkpoint, so expect ~2s
warm-up on the first click.
"""
from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .pipeline import DEFAULT_WEIGHTS, evaluate
from resnet18.inference import load_model

PREVIEW_W, PREVIEW_H = 480, 360


class CalligraphyApp:
    def __init__(self, root: tk.Tk, weights_path: Path = DEFAULT_WEIGHTS):
        self.root = root
        self.root.title("Calligraphy Evaluator")
        self.weights_path = Path(weights_path)
        self.model = None
        self.cap = None
        self.preview_after_id = None
        self.last_frame = None

        self._build_ui()
        self._open_camera()
        self._update_preview()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------- UI ----------

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=8)
        outer.pack(fill=tk.BOTH, expand=True)

        left = ttk.LabelFrame(outer, text="Camera", padding=6)
        left.grid(row=0, column=0, sticky="nsew", padx=4)

        self.preview_label = ttk.Label(left)
        self.preview_label.pack()

        btns = ttk.Frame(left)
        btns.pack(pady=6)
        self.capture_btn = ttk.Button(btns, text="Capture & Evaluate", command=self._on_capture)
        self.capture_btn.pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Load file...", command=self._on_load).pack(side=tk.LEFT, padx=4)

        right = ttk.LabelFrame(outer, text="Result", padding=6)
        right.grid(row=0, column=1, sticky="nsew", padx=4)
        self.result_label = ttk.Label(right)
        self.result_label.pack()
        self.score_text = tk.Text(right, height=10, width=42, font=("Consolas", 10))
        self.score_text.pack(pady=6, fill=tk.X)

        outer.columnconfigure(0, weight=1)
        outer.columnconfigure(1, weight=1)

    # ---------- camera ----------

    def _open_camera(self):
        for idx in (0, 1):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                self.cap = cap
                return
        self.cap = None

    def _update_preview(self):
        if self.cap is not None:
            ok, frame = self.cap.read()
            if ok:
                self.last_frame = frame
                self._show_preview(frame)
        self.preview_after_id = self.root.after(33, self._update_preview)

    def _show_preview(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        scale = min(PREVIEW_W / w, PREVIEW_H / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(frame_bgr, (nw, nh))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.preview_label.configure(image=img)
        self.preview_label.image = img

    # ---------- actions ----------

    def _on_capture(self):
        if self.last_frame is None:
            messagebox.showwarning("No camera", "Camera not available — use 'Load file...' instead.")
            return
        self._evaluate_async(self.last_frame.copy())

    def _on_load(self):
        path = filedialog.askopenfilename(
            title="Choose calligraphy image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")],
        )
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Bad image", f"Could not read {path}")
            return
        self._evaluate_async(img)

    def _evaluate_async(self, frame_bgr: np.ndarray):
        self.capture_btn.configure(state=tk.DISABLED, text="Evaluating...")
        self.score_text.delete("1.0", tk.END)
        self.score_text.insert(tk.END, "Running pipeline...\n")
        threading.Thread(target=self._evaluate, args=(frame_bgr,), daemon=True).start()

    def _evaluate(self, frame_bgr: np.ndarray):
        try:
            if self.model is None:
                self.model = load_model(self.weights_path)
            result = evaluate(frame_bgr, model=self.model)
        except Exception as e:                                         # noqa: BLE001
            self.root.after(0, lambda: self._on_eval_error(e))
            return
        self.root.after(0, lambda: self._on_eval_done(result))

    def _on_eval_done(self, result):
        self.capture_btn.configure(state=tk.NORMAL, text="Capture & Evaluate")
        img = result.annotated
        h, w = img.shape[:2]
        scale = min(PREVIEW_W / w, PREVIEW_H / h)
        resized = cv2.resize(img, (int(w * scale), int(h * scale)))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tkimg = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.result_label.configure(image=tkimg)
        self.result_label.image = tkimg
        self.score_text.delete("1.0", tk.END)
        self.score_text.insert(tk.END, result.summary() + "\n")
        if result.per_word_scores:
            self.score_text.insert(
                tk.END, "\nPer-word: " + ", ".join(f"{s:.0f}" for s in result.per_word_scores)
            )

    def _on_eval_error(self, err: Exception):
        self.capture_btn.configure(state=tk.NORMAL, text="Capture & Evaluate")
        self.score_text.delete("1.0", tk.END)
        self.score_text.insert(tk.END, f"Error: {err}\n")
        messagebox.showerror("Evaluation failed", str(err))

    # ---------- cleanup ----------

    def _on_close(self):
        if self.preview_after_id is not None:
            self.root.after_cancel(self.preview_after_id)
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    args = p.parse_args()

    root = tk.Tk()
    CalligraphyApp(root, weights_path=Path(args.weights))
    root.mainloop()


if __name__ == "__main__":
    main()

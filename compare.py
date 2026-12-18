"""Compare the Custom CNN and the Transfer Learning model.

Both models use the same test set and the same segmentation pipeline.
Run:  python compare.py
Output: comparison_results.md
"""
import os, time
import numpy as np
import cv2
import segmentation as S
import tensorflow as tf
from tensorflow.keras.models import load_model
from segmentation import segment_digits

MODELS = {
    "Custom CNN": "cnn_digits_phase3.keras",
    "Transfer Learning (MobileNetV2)": "arabic_digits_transfer_learning.keras",
}
DATA = "data/arabic_digits_prepared_with_handwriting.npz"
N_NUMBERS = 150          # synthetic multi-digit numbers per condition
rng = np.random.default_rng(42)

data = np.load(DATA)
X_test = data["X_test"][..., None].astype("float32")
y_test = data["y_test"].astype("int64")
models = {n: load_model(f, compile=False) for n, f in MODELS.items()}


def make_number(length, angle=0.0, noise=0.0):
    """Place random TEST digits (white-on-black) onto a light page as dark ink."""
    idx = rng.integers(0, len(X_test), length)
    h, w = 80, 20 + length * 50
    page = np.full((h, w), 255, np.uint8)
    for k, i in enumerate(idx):
        img = (X_test[i, ..., 0] * 255).astype(np.uint8)
        page[26:54, 15 + 50 * k:43 + 50 * k] = 255 - img
    if angle:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        page = cv2.warpAffine(page, M, (w, h), borderValue=255)
    if noise:
        page = np.clip(page + rng.normal(0, noise, page.shape), 0, 255).astype(np.uint8)
    return np.stack([page] * 3, -1), y_test[idx]


def predict(model, digits):
    batch = np.stack(digits)[..., None].astype("float32")
    return model(batch, training=False).numpy().argmax(1)


rows = []
for name, model in models.items():
    path = MODELS[name]
    probs = model.predict(X_test, batch_size=256, verbose=0)
    acc = (probs.argmax(1) == y_test).mean()
    loss = float(-np.log(np.clip(probs[np.arange(len(y_test)), y_test], 1e-12, 1)).mean())

    one = X_test[:1]
    model(one, training=False)  # warm-up
    t = time.perf_counter()
    for i in range(200):
        model(X_test[i:i + 1], training=False)
    per_digit_ms = (time.perf_counter() - t) / 200 * 1000

    res = {"name": name, "size": os.path.getsize(path) / 1e6,
           "params": model.count_params(), "acc": acc * 100,
           "loss": loss, "ms_digit": per_digit_ms}

    # single digits passed through the segmentation pipeline (binary crop vs grayscale crop)
    r3 = np.random.default_rng(0)
    nb = ng = tot = 0
    for c in range(10):
        for i in r3.choice(np.where(y_test == c)[0], 30, replace=False):
            page = np.full((80, 80), 255, np.uint8)
            page[26:54, 26:54] = 255 - (X_test[i, ..., 0] * 255).astype(np.uint8)
            seg = S.segment_digits(np.stack([page] * 3, -1))
            if len(seg["digits"]) != 1:
                continue
            bx, by, bw, bh = seg["boxes"][0]
            g = cv2.normalize(255 - page[by:by + bh, bx:bx + bw], None, 0, 255, cv2.NORM_MINMAX)
            gray_crop = S._normalize_crop(g)
            tot += 1
            nb += int(predict(model, [seg["digits"][0]])[0] == c)
            ng += int(predict(model, [gray_crop])[0] == c)
    res["pipe_bin"] = nb / tot * 100
    res["pipe_gray"] = ng / tot * 100

    for cond, kw in {"clean": {}, "tilt": {"angle": 8}, "noise": {"noise": 20}}.items():
        correct, total_t = 0, 0.0
        r2 = np.random.default_rng(7)
        rng = r2  # same numbers for both models
        for _ in range(N_NUMBERS):
            img, truth = make_number(5, **kw)
            t0 = time.perf_counter()
            try:
                seg = segment_digits(img)
                pred = predict(model, seg["digits"])
                ok = len(pred) == len(truth) and (pred == truth).all()
            except Exception:
                ok = False
            total_t += time.perf_counter() - t0
            correct += ok
        res[f"num_{cond}"] = correct / N_NUMBERS * 100
        if cond == "clean":
            res["ms_number"] = total_t / N_NUMBERS * 1000
    rows.append(res)

lines = ["# Model comparison (same test set, same pipeline)\n",
         "| Metric | " + " | ".join(r["name"] for r in rows) + " |",
         "|---|" + "---|" * len(rows)]
def add(label, key, fmt):
    lines.append(f"| {label} | " + " | ".join(fmt.format(r[key]) for r in rows) + " |")
add("Test accuracy, single digits (9000 images) %", "acc", "{:.2f}")
add("Test loss", "loss", "{:.4f}")
add("Model file size (MB)", "size", "{:.2f}")
add("Parameters", "params", "{:,}")
add("Single digit via segmentation, binary crops (current app) %", "pipe_bin", "{:.1f}")
add("Single digit via segmentation, grayscale crops %", "pipe_gray", "{:.1f}")
add("Inference time per digit (ms)", "ms_digit", "{:.2f}")
add("Full pipeline time per 5-digit number (ms)", "ms_number", "{:.1f}")
add("Full-number accuracy, clean (150 numbers) %", "num_clean", "{:.1f}")
add("Full-number accuracy, tilted 8 degrees %", "num_tilt", "{:.1f}")
add("Full-number accuracy, added noise %", "num_noise", "{:.1f}")
lines += ["",
 "Notes:",
 "- Full numbers are synthetic: random digits from the TEST set placed side by side on a page, then passed through `segment_digits` (same pipeline for both models).",
 "- Both models were run on identical images. The segmentation step outputs binarized (black/white) crops; the Transfer Learning model is much less accurate on those than on grayscale crops, while the Custom CNN (trained with augmentation) performs the same on both.",
 "- Training time and training/validation curves come from the Colab notebooks (not computed here).",
 "- Real handwriting photos were not included in this script."]
open("comparison_results.md", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))

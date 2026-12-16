"""End-to-end baseline: train, evaluate, benchmark, write artefacts.

Run from the repository root:

    python -m pip install -r requirements.txt
    python -m defectseg.run --epochs 60

All artefact paths are relative to the repository root; there are no
absolute personal paths and no network access at run time.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from . import __version__
from .baseline import predict_empty, predict_intensity_threshold
from .data import CLASSES, TEST_SEED, TRAIN_SEED, load_splits
from .metrics import dice_per_class, mean_defect_dice
from .model import TinyUNet, add_gradients, new_grad_accumulator, softmax_cross_entropy


def train(model, x, y, epochs, batch_size, lr, momentum, seed):
    rng = np.random.default_rng(seed)
    history = []
    n = len(x)
    for epoch in range(epochs):
        order = rng.permutation(n)
        running = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            acc = new_grad_accumulator(model)
            batch_last_loss = 0.0
            for i in idx:
                logits, cache = model.forward(x[i])
                loss, dlogits = softmax_cross_entropy(logits, y[i])
                add_gradients(acc, model.backward(dlogits, cache))
                batch_last_loss = loss
            for key in acc:
                acc[key] /= len(idx)
            model.update(acc, lr=lr, momentum=momentum)
            running += batch_last_loss * len(idx)
        history.append(round(running / n, 6))
    return history


def predict(model, image):
    logits, _ = model.forward(image)
    return np.argmax(logits, axis=0).astype(np.int64)


def benchmark(model, images, repeats=20):
    """Wall-clock inference time on the declared CPU / NumPy device."""
    for image in images[:2]:
        predict(model, image)
    t0 = time.perf_counter()
    for _ in range(repeats):
        for image in images:
            predict(model, image)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ms_per_image": round(elapsed_ms / (repeats * len(images)), 4),
        "images_timed": int(repeats * len(images)),
        "device": f"CPU ({platform.processor() or 'generic x86_64'}), Python {platform.python_version()}, NumPy {np.__version__}",
    }


def _write_pgm(path, array):
    """Write an 8-bit grayscale PGM (P5) without any image dependency."""
    data = np.clip(array, 0, 255).astype(np.uint8).tobytes()
    height, width = array.shape
    path.write_bytes(f"P5\n{width} {height}\n255\n".encode("ascii") + data)


def write_error_gallery(folder, x, y, pred, per_image_dice):
    """Save the worst thin scratch and one representative failure as PGMs."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # worst scratch sample (thin defects are the known failure mode)
    scratch_scores = [(d.get(1, 0.0), i) for i, d in enumerate(per_image_dice)
                      if np.any(y[i] == 1)]
    if not scratch_scores:
        return None
    score, idx = min(scratch_scores)
    _write_pgm(folder / "worst_scratch_input.pgm", x[idx, 0] * 255)
    _write_pgm(folder / "worst_scratch_ground_truth.pgm", y[idx] * 70)
    _write_pgm(folder / "worst_scratch_prediction.pgm", pred[idx] * 70)
    return {"sample_index": int(idx), "scratch_dice": round(float(score), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="artifacts")
    args = ap.parse_args()

    data = load_splits()
    x_train, y_train = data["train"]
    x_test, y_test = data["test"]

    model = TinyUNet(seed=args.seed)
    history = train(model, x_train, y_train, args.epochs, args.batch_size,
                    args.lr, args.momentum, args.seed)

    preds = np.stack([predict(model, image) for image in x_test])
    empty = np.stack([predict_empty(y_test[i].shape) for i in range(len(y_test))])
    thresh = np.stack([predict_intensity_threshold(image) for image in x_test])

    scores = {
        "unet": dice_per_class(y_test, preds, classes=range(4)),
        "empty_mask": dice_per_class(y_test, empty, classes=range(4)),
        "intensity_threshold": dice_per_class(y_test, thresh, classes=range(4)),
    }
    for key in scores:
        scores[key]["mean_defect"] = mean_defect_dice(scores[key])

    per_image = [dice_per_class(y_test[i], preds[i], classes=range(4))
                 for i in range(len(y_test))]
    repetition = benchmark(model, x_test)
    gallery = write_error_gallery(Path(args.out) / "error_gallery",
                                  x_test, y_test, preds, per_image)

    results = {
        "version": __version__,
        "seed": args.seed,
        "epochs": args.epochs,
        "train_loss_first": history[0] if history else None,
        "train_loss_last": history[-1] if history else None,
        "n_train": int(len(x_train)),
        "n_test": int(len(y_test)),
        "image_size": data["size"],
        "train_test_seeds": [TRAIN_SEED, TEST_SEED],
        "class_names": CLASSES,
        "dice": {k: {str(c): round(float(v), 4) for c, v in d.items()}
                 for k, d in scores.items()},
        "benchmark": repetition,
        "error_gallery_worst_scratch": gallery,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n",
                                          encoding="utf-8")

    print(f"train loss: {results['train_loss_first']} -> {results['train_loss_last']}")
    print(f"{'class':<12}{'U-Net':>10}{'threshold':>12}{'empty':>10}")
    for c in range(4):
        print(f"{CLASSES[c]:<12}{scores['unet'][c]:>10.3f}"
              f"{scores['intensity_threshold'][c]:>12.3f}"
              f"{scores['empty_mask'][c]:>10.3f}")
    print(f"{'mean defect':<12}{scores['unet']['mean_defect']:>10.3f}"
          f"{scores['intensity_threshold']['mean_defect']:>12.3f}"
          f"{scores['empty_mask']['mean_defect']:>10.3f}")
    print(f"inference: {repetition['ms_per_image']} ms/image on {repetition['device']}")
    print(f"artefacts: {out_dir}/results.json, {out_dir}/error_gallery/")
    return results


if __name__ == "__main__":
    main()

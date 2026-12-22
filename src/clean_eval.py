"""Evaluate a trained improve.py model on defect AND clean (defect-free) images.

Run after `python src/improve.py ... --out DIR` (needs DIR/best_model.pt). Everything is chosen on
validation (666 defect + 666 clean): of three post-processing configs, the one with the best
validation all-images Dice. The test split (668 defect + 668 clean) is scored once.

Configs: default (thr 0.5, no filter); global (one threshold and one min-area for all 4 classes, so an
image is an alarm only if some class mask has at least that many pixels); perclass (improve.tune_postproc).
Writes DIR/clean_summary.json and DIR/clean_test_<config>.csv (per image and class).
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_split import make_clean_split  # noqa: E402
from improve import MIN_AREAS, THRESHOLDS, binarize, load_split, predict, row_dice, to_frame, tune_postproc  # noqa: E402


def stats(pred, Y, is_clean):
    d, _, ppx, tpx = row_dice(pred, Y.bool())
    alarm = (ppx > 0).any(1)
    return {"all_images_dice": float(d.mean()),
            "false_alarm_rate_clean": float(alarm[is_clean].float().mean()),
            "recall_defect_images": float(alarm[~is_clean].float().mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="efficientnet-b3")
    ap.add_argument("--split-file", default="outputs/run2/split.json")
    ap.add_argument("--clean-split-out", default="outputs/clean_eval/clean_split.json")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    splits = json.load(open(a.split_file))
    all_ids = [f for f in os.listdir(os.path.join(a.data, "train_images")) if f.endswith(".jpg")]
    defect_ids = set(pd.read_csv(os.path.join(a.data, "train.csv"))["ImageId"])
    cs = make_clean_split(all_ids, defect_ids)
    assert not set(cs["val"] + cs["test"]) & defect_ids
    os.makedirs(os.path.dirname(a.clean_split_out), exist_ok=True)
    json.dump({"seed": 42, "n_images_total": len(all_ids), "n_defect_images": len(defect_ids),
               "n_clean_total": cs["n_clean_total"], "val": sorted(cs["val"]), "test": sorted(cs["test"])},
              open(a.clean_split_out, "w"))

    model = smp.Unet(a.encoder, encoder_weights=None, in_channels=3, classes=4).to(dev)
    model.load_state_dict(torch.load(os.path.join(a.out, "best_model.pt"), map_location=dev))

    def probs(defect, clean):
        ids = list(defect) + list(clean)
        X, Y = load_split(a.data, ids)
        is_clean = torch.tensor([False] * len(defect) + [True] * len(clean))
        return ids, predict(model, X, dev), Y, is_clean

    _, pv, Yv, cv = probs(splits["val"], cs["val"])
    assert not Yv[cv].any() and Yv[~cv].any(), "clean/defect labels inconsistent"

    g_best = (-1, 0.5, 0)
    for t in THRESHOLDS:
        for m in MIN_AREAS:
            s = row_dice(binarize(pv, [t] * 4, [m] * 4), Yv.bool())[0].mean().item()
            if s > g_best[0]:
                g_best = (s, t, m)
    pc_thr, pc_ma = tune_postproc(pv, Yv, "all")
    configs = {"default": ([0.5] * 4, [0] * 4), "global": ([g_best[1]] * 4, [g_best[2]] * 4),
               "perclass": (pc_thr, pc_ma)}
    summ = {"configs": {k: {"threshold": v[0], "min_area_px": v[1]} for k, v in configs.items()}, "val": {}}
    for k, (th, ma) in configs.items():
        summ["val"][k] = stats(binarize(pv, th, ma), Yv, cv)
    summ["selected"] = max(summ["val"], key=lambda k: summ["val"][k]["all_images_dice"])
    summ["n"] = {"val_defect": int((~cv).sum()), "val_clean": int(cv.sum())}
    del pv, Yv

    ids, pt, Yt, ct = probs(splits["test"], cs["test"])
    summ["n"].update({"test_defect": int((~ct).sum()), "test_clean": int(ct.sum())})
    for k, (th, ma) in configs.items():
        pred = binarize(pt, th, ma)
        df = to_frame(ids, pred, Yt)
        df["group"] = np.where(df["image"].isin(set(cs["test"])), "clean", "defect")
        df.to_csv(os.path.join(a.out, f"clean_test_{k}.csv"), index=False)
    summ["gpu"] = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    json.dump(summ, open(os.path.join(a.out, "clean_summary.json"), "w"), indent=2)
    print(json.dumps({"selected": summ["selected"], "val": summ["val"]}), flush=True)


if __name__ == "__main__":
    main()

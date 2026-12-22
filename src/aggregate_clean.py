"""Aggregate the clean-image evaluation (3 seeds) into outputs/clean_eval/clean_summary.json (the README block is rendered from it by render()).

Inputs per seed s: outputs/clean_eval/effb3_seed{s}/clean_test_{config}.csv (per image and class, column `group`
= defect | clean) and clean_summary.json (validation-selected config). Needs only pandas and numpy.
Metrics on the test split (668 defect + 668 clean images):
- false-alarm rate: share of clean images with at least one predicted pixel in any class
- recall: share of defect images with at least one predicted pixel in any class (image level, ignores where)
- defect Dice: src/report_metrics.py headline on defect images (unweighted mean over classes, defect rows only)
- all-images Dice: mean Dice over every (image, class) row of all 1,336 images; empty prediction on an empty mask counts as 1
Usage: python src/aggregate_clean.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_metrics import summarize  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "outputs", "clean_eval")
CONFIGS = ("default", "global", "perclass")
KEYS = ("false_alarm_rate_clean", "recall_defect_images", "defect_dice", "all_images_dice")


def metrics(df):
    per_img = df.groupby("image").agg(alarm=("pred_px", lambda s: bool((s > 0).any())), group=("group", "first"))
    defect = df[df["group"] == "defect"]
    return {"false_alarm_rate_clean": float(per_img[per_img.group == "clean"].alarm.mean()),
            "recall_defect_images": float(per_img[per_img.group == "defect"].alarm.mean()),
            "defect_dice": summarize(defect)["defect_only_unweighted"],
            "all_images_dice": float(df["dice"].mean()),
            "n_defect_images": int((per_img.group == "defect").sum()),
            "n_clean_images": int((per_img.group == "clean").sum())}


def render(out):
    """Markdown table for the README, built only from the summary dict."""
    f = lambda m: f"{m['mean']:.4f} ± {m['std']:.4f}"  # noqa: E731
    head = "| Config (test: 668 defect + 668 clean images, mean ± std over 3 seeds) | False-alarm rate, clean images | Recall, defect images | Dice, defect images | Dice, all images |\n|---|---|---|---|---|\n"
    rows = [("**Selected on validation per seed (" + ", ".join(out["selected"]["configs"]) + ")**", out["selected"])]
    rows += [(c, out["configs"][c]) for c in CONFIGS]
    return head + "\n".join("| " + n + " | " + " | ".join(f(r[k]) for k in KEYS) + " |" for n, r in rows) + "\n"


def main():
    out = {"configs": {}, "selected_per_seed": {}}
    sel = {}
    for s in (0, 1, 2):
        sj = json.load(open(f"{D}/effb3_seed{s}/clean_summary.json"))
        sel[s] = sj["selected"]
        out["selected_per_seed"][str(s)] = {"config": sj["selected"], "params": sj["configs"][sj["selected"]],
                                            "val": sj["val"][sj["selected"]]}
    for c in CONFIGS:
        runs = {s: metrics(pd.read_csv(f"{D}/effb3_seed{s}/clean_test_{c}.csv")) for s in (0, 1, 2)}
        row = {"per_seed": {str(s): r for s, r in runs.items()}}
        for k in KEYS:
            v = [runs[s][k] for s in runs]
            row[k] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
        out["configs"][c] = row
    # headline = the config each seed selected on validation (reported as per-seed picks, then pooled over seeds)
    sel_runs = [out["configs"][sel[s]]["per_seed"][str(s)] for s in (0, 1, 2)]
    out["selected"] = {k: {"mean": float(np.mean([r[k] for r in sel_runs])),
                           "std": float(np.std([r[k] for r in sel_runs], ddof=1))} for k in KEYS}
    out["selected"]["configs"] = [sel[s] for s in (0, 1, 2)]
    json.dump(out, open(f"{D}/clean_summary.json", "w"), indent=2)
    print(json.dumps({k: out["selected"][k] for k in KEYS}, indent=1), out["selected"]["configs"])
    print(render(out))


if __name__ == "__main__":
    main()

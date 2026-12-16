"""Recompute the headline Dice variants from a per-(image, class) results CSV.

Needs only pandas. Input columns: image, class, dice, has_defect, pred_px.
Usage: python src/report_metrics.py outputs/run2/test_results.csv
"""

import sys

import pandas as pd


def summarize(res: pd.DataFrame) -> dict:
    defect = res[res["has_defect"]]
    clean = res[~res["has_defect"]]
    per_class = defect.groupby("class")["dice"].agg(["mean", "size"])
    return {
        "n_images": int(res["image"].nunique()),
        "n_rows": int(len(res)),
        "n_defect_rows": int(len(defect)),
        "n_clean_rows": int(len(clean)),
        # Headline: unweighted mean over classes, defect rows only (no empty-vs-empty rows).
        "defect_only_unweighted": float(per_class["mean"].mean()),
        "defect_only_pooled": float(defect["dice"].mean()),
        # Counts empty-vs-empty rows as ~1.0, so it is inflated.
        "all_rows": float(res["dice"].mean()),
        "n_empty_both_rows": int((~res["has_defect"] & (res["pred_px"] == 0)).sum()),
        "n_false_positive_rows": int((~res["has_defect"] & (res["pred_px"] > 0)).sum()),
        "per_class_mean": {int(k): float(v) for k, v in per_class["mean"].items()},
        "per_class_n": {int(k): int(v) for k, v in per_class["size"].items()},
    }


if __name__ == "__main__":
    for k, v in summarize(pd.read_csv(sys.argv[1])).items():
        print(k, v)

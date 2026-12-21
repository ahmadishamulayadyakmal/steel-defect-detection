"""Aggregate test results of the improved model (3 seeds) and the baselines into outputs/final_summary.json.

Every number is recomputed from the per-(image, class) CSVs with src/report_metrics.py.
Usage: python src/aggregate_results.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_metrics import summarize  # noqa: E402

O = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
out = {"baseline_run2_original": summarize(pd.read_csv(f"{O}/run2/test_results.csv")),
       "baseline_retrain_seed42": summarize(pd.read_csv(f"{O}/baseline_retrain/test_results.csv"))}
for variant in ("default", "tuned", "tuned_defect"):
    runs = {s: summarize(pd.read_csv(f"{O}/final/effb3_seed{s}/test_results_{variant}.csv")) for s in (0, 1, 2)}
    row = {"per_seed": runs}
    for key in ("defect_only_unweighted", "defect_only_pooled", "all_rows", "n_false_positive_rows"):
        v = [runs[s][key] for s in runs]
        row[key] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
    out[f"effb3_{variant}"] = row
json.dump(out, open(f"{O}/final_summary.json", "w"), indent=2)
for k, v in out.items():
    if "per_seed" in v:
        print(k, {m: round(v[m]["mean"], 4) for m in v if m != "per_seed"}, {m: round(v[m]["std"], 4) for m in v if m != "per_seed"})
    else:
        print(k, round(v["defect_only_unweighted"], 4), round(v["all_rows"], 4), v["n_false_positive_rows"])

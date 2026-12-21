import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from report_metrics import summarize  # noqa: E402


def _runs():
    return [summarize(pd.read_csv(f"{ROOT}/outputs/final/effb3_seed{s}/test_results_default.csv"))
            for s in (0, 1, 2)]


def test_improved_headline_matches_committed_csvs():
    vals = _runs()
    assert all(v["n_images"] == 668 and v["n_defect_rows"] == 710 for v in vals)
    h = [v["defect_only_unweighted"] for v in vals]
    assert abs(np.mean(h) - 0.6326) < 5e-4
    assert abs(np.std(h, ddof=1) - 0.0196) < 5e-4


def test_readme_numbers_match_final_summary():
    """Every number quoted in the README table is recomputed from the CSVs and compared with
    final_summary.json; a copy slip in the README fails here."""
    vals = _runs()
    s = json.load(open(f"{ROOT}/outputs/final_summary.json"))["effb3_default"]
    readme = open(f"{ROOT}/README.md", encoding="utf-8").read()
    for key in ("defect_only_unweighted", "defect_only_pooled", "all_rows", "n_false_positive_rows"):
        v = [r[key] for r in vals]
        assert abs(np.mean(v) - s[key]["mean"]) < 1e-9
        assert abs(np.std(v, ddof=1) - s[key]["std"]) < 1e-9
    for key, nd in (("defect_only_unweighted", 4), ("defect_only_pooled", 4), ("all_rows", 4)):
        cell = f"{s[key]['mean']:.{nd}f} ± {s[key]['std']:.4f}"
        assert cell in readme, cell
    assert f"{s['n_false_positive_rows']['mean']:.1f} ± {s['n_false_positive_rows']['std']:.1f}" in readme
    for c in "1234":
        pc = [r["per_class_mean"][int(c)] for r in vals]
        assert f"{np.mean(pc):.4f} ± {np.std(pc, ddof=1):.4f}" in readme

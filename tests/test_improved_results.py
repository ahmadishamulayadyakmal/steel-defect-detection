import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from report_metrics import summarize  # noqa: E402


def test_improved_headline_matches_committed_csvs():
    vals = [summarize(pd.read_csv(f"{ROOT}/outputs/final/effb3_seed{s}/test_results_default.csv"))
            for s in (0, 1, 2)]
    assert all(v["n_images"] == 668 and v["n_defect_rows"] == 710 for v in vals)
    h = [v["defect_only_unweighted"] for v in vals]
    assert abs(np.mean(h) - 0.6326) < 5e-4
    assert abs(np.std(h, ddof=1) - 0.0196) < 5e-4

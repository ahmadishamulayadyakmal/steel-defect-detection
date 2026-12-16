import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from report_metrics import summarize  # noqa: E402


def test_empty_both_rows_inflate_all_rows_mean():
    res = pd.DataFrame({
        "image": ["a", "a", "b", "b"],
        "class": [1, 2, 1, 2],
        "dice": [0.5, 1.0, 1.0, 1.0],
        "has_defect": [True, False, False, False],
        "pred_px": [10, 0, 0, 0],
    })
    s = summarize(res)
    assert s["defect_only_unweighted"] == 0.5
    assert s["all_rows"] == pytest.approx(0.875)
    assert s["n_empty_both_rows"] == 3
    assert s["n_false_positive_rows"] == 0


def test_published_run2_numbers_match_committed_csv():
    s = summarize(pd.read_csv(os.path.join(ROOT, "outputs", "run2", "test_results.csv")))
    assert s["n_images"] == 668
    assert s["per_class_n"] == {1: 102, 2: 36, 3: 485, 4: 87}
    assert round(s["defect_only_unweighted"], 3) == 0.564
    assert round(s["defect_only_pooled"], 3) == 0.637
    assert round(s["all_rows"], 3) == 0.516
    assert s["n_empty_both_rows"] == 927
    assert s["n_false_positive_rows"] == 1035


def test_split_files_do_not_overlap():
    import json
    sp = json.load(open(os.path.join(ROOT, "outputs", "run2", "split.json")))
    assert not set(sp["train"]) & set(sp["test"])
    assert not set(sp["val"]) & set(sp["test"])
    assert len(sp["test"]) == 668

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from aggregate_clean import render  # noqa: E402
from clean_split import make_clean_split  # noqa: E402

SUMMARY = f"{ROOT}/outputs/clean_eval/clean_summary.json"


def test_clean_split_is_seeded_disjoint_and_leaves_defects_out():
    all_ids = [f"i{n}.jpg" for n in range(100)]
    defect = set(all_ids[:30])
    a = make_clean_split(all_ids, defect, n_val=10, n_test=12)
    b = make_clean_split(list(reversed(all_ids)), defect, n_val=10, n_test=12)
    assert a == b  # input order does not matter
    assert not set(a["val"]) & set(a["test"])
    assert not (set(a["val"]) | set(a["test"])) & defect
    assert (len(a["val"]), len(a["test"]), a["n_clean_total"]) == (10, 12, 70)


def test_readme_clean_table_matches_summary_json():
    block = render(json.load(open(SUMMARY)))
    readme = open(f"{ROOT}/README.md", encoding="utf-8").read()
    assert block in readme, "README clean-image table differs from outputs/clean_eval/clean_summary.json"

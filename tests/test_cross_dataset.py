import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/outputs/cross_dataset"


def test_readme_cross_table_matches_summary():
    s = json.load(open(f"{OUT}/cross_inclusion_summary.json"))
    readme = open(f"{ROOT}/README.md", encoding="utf-8").read()
    assert len(s) == 4
    for k, v in s.items():
        for m in ("auc", "ap", "f1"):
            cell = f"{v[m]['mean']:.3f} ± {v[m]['std']:.3f}"
            assert cell in readme, (k, m, cell)
        assert f"| {v['n_test']} | {v['prevalence']:.3f} |" in readme


def test_summary_matches_per_seed_runs():
    import numpy as np
    runs = json.load(open(f"{OUT}/cross_inclusion_runs.json"))
    s = json.load(open(f"{OUT}/cross_inclusion_summary.json"))
    for k, v in s.items():
        a, b = k.replace("train_", "").split("__test_")
        r = [runs[f"train_{a}_seed{i}"][f"test_{b}"] for i in (0, 1, 2)]
        for m in ("auc", "ap", "f1"):
            x = [t[m] for t in r]
            assert abs(np.mean(x) - v[m]["mean"]) < 1e-9
            assert abs(np.std(x, ddof=1) - v[m]["std"]) < 1e-9


def test_splits_share_no_gc10_coil_token():
    sp = json.load(open(f"{OUT}/cross_inclusion_split.json"))["gc10"]
    assert sp["token_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    tok = {s: {i.split("/")[1].split("_")[2] for i in sp[s]["ids"]} for s in ("train", "val", "test")}
    assert not (tok["train"] & tok["val"]) and not (tok["train"] & tok["test"]) and not (tok["val"] & tok["test"])

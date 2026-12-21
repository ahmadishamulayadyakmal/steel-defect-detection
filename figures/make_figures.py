"""Springer-style figures for steel-defect-detection, drawn from committed results only.\n\nInputs: outputs/*/test_results.csv, outputs/*/history.csv, outputs/c2_*/test_summary.json.\nEvery plotted number is asserted against the value the README reports.\nRun from the repo root:  python figures/make_figures.py\nOutput: figures/png/*.png (600 dpi) and figures/pdf/*.pdf (vector).\n"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from style import OI, SINGLE, new_fig, save  # noqa: E402
from report_metrics import summarize  # noqa: E402


def csv(p):
    return pd.read_csv(os.path.join(ROOT, p))


def near(a, b, tol=0.0006):
    assert abs(a - b) <= tol, (a, b)


res = csv("outputs/run2/test_results.csv")
S = summarize(res)
CLS = [1, 2, 3, 4]

# ---- fig01: three Dice definitions of the same run ------------------------
near(S["defect_only_unweighted"], 0.564)
near(S["defect_only_pooled"], 0.637)
near(S["all_rows"], 0.516)
assert S["n_defect_rows"] == 710 and S["n_rows"] == 2672
fig, ax = new_fig(SINGLE, 52)
labels = ["Defect rows,\nclass-mean\n(headline)", "Defect rows,\npooled", "All rows,\nempty = 1.0"]
vals = [S["defect_only_unweighted"], S["defect_only_pooled"], S["all_rows"]]
ns = [S["n_defect_rows"], S["n_defect_rows"], S["n_rows"]]
cols = [OI["blue"], OI["sky"], OI["orange"]]
b = ax.bar(range(3), vals, color=cols, width=0.62)
for i, (v, n) in enumerate(zip(vals, ns)):
    ax.text(i, v + 0.015, f"{v:.3f}", ha="center", va="bottom")
    ax.text(i, 0.02, f"n = {n:,}", ha="center", va="bottom", color="white", fontsize=6.5)
ax.set_xticks(range(3)); ax.set_xticklabels(labels)
ax.set_ylabel("Mean Dice coefficient (\u2013)"); ax.set_ylim(0, 0.8)
save(fig, HERE, "fig01_dice_definitions")

# ---- fig02: per-class Dice, defect rows -----------------------------------
readme_c = {1: 0.509, 2: 0.362, 3: 0.671, 4: 0.714}
pc, pn = S["per_class_mean"], S["per_class_n"]
for c in CLS:
    near(pc[c], readme_c[c])
assert [pn[c] for c in CLS] == [102, 36, 485, 87]
fig, ax = new_fig(SINGLE, 50)
ax.bar(range(4), [pc[c] for c in CLS], color=OI["blue"], width=0.6)
ax.axhline(S["defect_only_unweighted"], color=OI["vermillion"], lw=0.8, ls="--", label="Class mean 0.564")

for i, c in enumerate(CLS):
    ax.text(i, pc[c] - 0.02, f"{pc[c]:.3f}", ha="center", va="top", color="white")
    ax.text(i, 0.02, f"n = {pn[c]}", ha="center", va="bottom", color="white", fontsize=6.5)
ax.set_xticks(range(4)); ax.set_xticklabels([f"Class {c}" for c in CLS])
ax.set_ylabel("Mean Dice coefficient (\u2013)"); ax.set_ylim(0, 0.9)
ax.legend(loc="upper left", handlelength=1.6)
save(fig, HERE, "fig02_dice_per_class")

# ---- fig03: Dice distribution per class (defect rows) ---------------------
d = res[res["has_defect"]]
fig, ax = new_fig(SINGLE, 52)
data = [d[d["class"] == c]["dice"].values for c in CLS]
bp = ax.boxplot(data, positions=range(4), widths=0.5, showfliers=False, patch_artist=True,
                medianprops=dict(color="black", lw=0.8), whiskerprops=dict(lw=0.5),
                capprops=dict(lw=0.5), boxprops=dict(lw=0.5))
for p in bp["boxes"]:
    p.set_facecolor(OI["sky"])
rng = np.random.default_rng(0)  # jitter only, for display
for i, v in enumerate(data):
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=1.2, color=OI["blue"], alpha=0.35, lw=0, zorder=3)
ax.set_xticks(range(4)); ax.set_xticklabels([f"Class {c}\n(n = {len(v)})" for c, v in zip(CLS, data)])
ax.set_ylabel("Per-image Dice coefficient (\u2013)"); ax.set_ylim(-0.02, 1.02)
save(fig, HERE, "fig03_dice_distribution")

# ---- fig04: training curve of the headline run ----------------------------
h = csv("outputs/run2/history.csv")
best = h.loc[h["val_dice_unweighted"].idxmax()]
assert int(best["epoch"]) == 11
near(best["val_dice_unweighted"], 0.211, 0.0006)
fig, ax = new_fig(SINGLE, 54)
ccol = {1: OI["blue"], 2: OI["vermillion"], 3: OI["green"], 4: OI["orange"]}
for c in CLS:
    ax.plot(h["epoch"], h[f"dice_c{c}"], color=ccol[c], lw=0.8, label=f"Class {c}")
ax.plot(h["epoch"], h["val_dice_unweighted"], color="black", lw=1.4, label="Class mean")
ax.axvline(int(best["epoch"]), color=OI["grey"], lw=0.6, ls=":")
ax.text(best["epoch"] - 0.2, 0.33, "best epoch 11", ha="right", color="black")
ax.set_xlabel("Training epoch"); ax.set_ylabel("Validation Dice (\u2013)")
ax.set_xlim(1, len(h)); ax.set_ylim(0, 0.7)
ax.legend(ncol=5, loc="lower left", columnspacing=0.7, handlelength=1.1, handletextpad=0.4, bbox_to_anchor=(-0.02, 1.0))
ax.set_xticks(range(1, 13))
save(fig, HERE, "fig04_training_curve")

# ---- fig05: all committed runs on the same test split ---------------------
runs = [
    ("baseline", "Baseline\n(3 ep.)", 0.132, OI["grey"]),
    ("run1", "Run 1\n(pooled-\nselected)", 0.131, OI["grey"]),
    ("run2", "Run 2\n(headline)", 0.564, OI["blue"]),
    ("c2_seed42", "Class-2\nover-\nsampling,\nseed 42", 0.604, OI["sky"]),
    ("c2_seed123b", "Class-2\nover-\nsampling,\nseed 123*", 0.485, OI["sky"]),
]
vals = []
for key, _, rep, _ in runs:
    s = summarize(csv(f"outputs/{key}/test_results.csv"))
    near(s["defect_only_unweighted"], rep, 0.0006)
    assert s["n_rows"] == 2672
    vals.append(s["defect_only_unweighted"])
for key, rep in (("c2_seed42", 0.6043), ("c2_seed123b", 0.4847)):
    j = json.load(open(os.path.join(ROOT, f"outputs/{key}/test_summary.json")))
    near(j["headline_unweighted_mean_dice"], rep, 0.00006)
fig, ax = new_fig(SINGLE, 56)
ax.bar(range(len(runs)), vals, color=[r[3] for r in runs], width=0.65)
for i, v in enumerate(vals):
    ax.text(i, v + 0.015, f"{v:.3f}", ha="center", va="bottom")
ax.set_xticks(range(len(runs))); ax.set_xticklabels([r[1] for r in runs], fontsize=6.5)
ax.set_ylabel("Class-mean Dice, defect rows (\u2013)"); ax.set_ylim(0, 0.75)
save(fig, HERE, "fig05_run_comparison")

# ---- fig06: false positives on clean rows, per class ----------------------
clean = res[~res["has_defect"]]
fp = [(int(((clean["class"] == c) & (clean["pred_px"] > 0)).sum())) for c in CLS]
ok = [(int(((clean["class"] == c) & (clean["pred_px"] == 0)).sum())) for c in CLS]
assert sum(fp) == 1035 and sum(ok) == 927 and sum(fp) + sum(ok) == 1962
fig, ax = new_fig(SINGLE, 54)
x = np.arange(4)
ax.bar(x, ok, color=OI["green"], width=0.6, label="Empty mask predicted")
ax.bar(x, fp, bottom=ok, color=OI["vermillion"], width=0.6, label="False positive")
for i in range(4):
    ax.text(i, ok[i] + fp[i] / 2, f"{100 * fp[i] / (fp[i] + ok[i]):.0f}%", ha="center", va="center", color="white")
ax.set_xticks(x); ax.set_xticklabels([f"Class {c}" for c in CLS])
ax.set_ylabel("Defect-free (image, class) rows (count)")
ax.set_ylim(0, max(np.add(ok, fp)) * 1.3)
ax.legend(loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.2)
save(fig, HERE, "fig06_false_positives")
print("ok")



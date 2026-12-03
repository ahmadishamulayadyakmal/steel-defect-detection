# Figures — Steel Defect Detection

Publication-style figures for the results reported in the README and in
`docs/model-card.md`. All numbers are recomputed from the data and result
files (`data/train.csv`, `outputs/test_results.csv` — the headline run's
copy of `outputs/run2/test_results.csv` — `outputs/run2/history.csv`,
`outputs/baseline/history.csv`); the qualitative panel (Figure 5) is fresh
CPU inference with the headline checkpoint
(`vm_backup/best_model_run2_seed42.pt`, epoch 11 — verified to reproduce
the Dice scores in `outputs/test_results.csv` exactly). Figures are vector
SVG (Springer journal style: serif type, thin axes, muted palette).

## Figure 1. Class distribution

![Class distribution](../figures/fig01_class_distribution.svg)

**Figure 1.** Number of labelled (image, class) rows per defect class in
`train.csv` (7,095 rows over 6,666 images), alongside the 5,902 training
images with no defect. Class 3 dominates the labelled data (5,150 rows,
72.6%), while class 2 is rare (247 rows, 3.5%). The imbalance shapes
everything that follows: the model sees class 3 about twenty times more
often than class 2.

## Figure 2. Median defect size per class

![Median mask area](../figures/fig02_mask_area.svg)

**Figure 2.** Median ground-truth mask area per class, in pixels, over all
7,095 labelled rows (image size 256 x 1600 = 409,600 pixels). Class 3
dominates in count, but class 4 defects are the largest on average (median
25,357 px, 6.2% of the image), followed by class 3 (11,954 px, 2.9%).
Classes 1 and 2 are small defects (medians 3,326 and 2,944 px, under 1% of
the image), which partly explains why they are harder to segment.

## Figure 3. Training curve (validation Dice, unweighted)

![Training curve](../figures/fig03_training_curve.svg)

**Figure 3.** Unweighted mean of per-class validation Dice per epoch for
the headline run (run2: compact U-Net, full training split, 12 epochs,
seed 42) and for the small U-Net baseline (1,000 images, 3 epochs). The
headline run improves through training and peaks late — Dice 0.211 at
epoch 11 (marked) — so the epoch-11 checkpoint is the one evaluated on the
test split. The baseline reaches only 0.102 (epoch 3) on the same metric.
Note the pooled validation Dice behaves differently (run2 best 0.297 at
epoch 6) and must not be read off this figure: it is dominated by class 3
and by false positives on empty rows, which is why it is no longer used
for checkpoint selection (see the model card).

## Figure 4. Test Dice per class (headline result)

![Test Dice per class](../figures/fig04_test_dice_per_class.svg)

**Figure 4.** Mean Dice per class on the held-out test split (668 images,
mean over rows where the class is present in the ground truth). The
unweighted mean across the four classes is 0.564 (dashed line). Class 4 is
the strongest result (0.714, n = 87), followed by class 3 (0.671,
n = 485) and class 1 (0.509, n = 102). Class 2 is weakest (0.362,
n = 36) — improved from 0.000 in the original run, but still limited by
having only 247 training rows.

## Figure 5. Sample predictions

![Sample predictions](../figures/fig05_sample_predictions.svg)

**Figure 5.** Three test images with ground-truth and predicted masks
overlaid (teal: ground truth; brick red: prediction). Top: a class-3 defect
segmented well (Dice 0.952, image `8313b4e90.jpg`). Middle: a class-1
defect, largely recovered (Dice 0.783, image `e816d6d9a.jpg`). Bottom: the
worst class-2 case — the model predicts class 2 now (1,149 px) but in the
wrong place, so the overlap is zero (Dice 0.000, image `c35fa49e2.jpg`,
ground truth 1,266 px). The panel is the visual counterpart of Figure 4:
the method works well where it predicts, and class 2 remains the hard case.

## Notes on numbers

- Medians in Figure 2 are computed over all 7,095 labelled rows. Notebook
  01 reports slightly different medians (3,353 / 2,963 / 12,627 / 22,855 px)
  because it used only the first 200 rows per class as a preview; the
  full-data values used here supersede them.
- The Dice scores in Figures 3–5 are the values in `outputs/test_results.csv`
  (headline run2), `outputs/run2/history.csv` and
  `outputs/baseline/history.csv`, rounded to three decimals. The unweighted
  test mean (0.564) is the mean of the four per-class means; the
  frequency-weighted mean over defect rows is 0.637 and the mean over all
  (image, class) rows including correctly empty ones is 0.516 — see the
  README for why the unweighted mean is the headline.
- The original November run (unseeded, pooled-val selection) scored 0.337
  on test, and the seeded rerun with the same pooled selection (run1)
  scored 0.131 — both are superseded by run2 (0.564) and documented in the
  model card; their artifacts are kept under `outputs/run1/`. The figures
  show the headline run only.
- The headline model fires false positives on 1,035 of 1,962 clean
  (image, class) rows (53%); the test headline (defect rows only) does not
  penalise those, so read the two numbers together.

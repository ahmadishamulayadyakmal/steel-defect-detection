# Figures — Steel Defect Detection

Publication-style figures for the results reported in the README and in
`docs/model-card.md`. All numbers are recomputed from the data and result
files (`data/train.csv`, `outputs/test_results.csv`,
`outputs/run1/history.csv`, `outputs/baseline/history.csv`); the
qualitative panel (Figure 5) is fresh CPU inference with the best checkpoint
(`vm_backup/best_model.pt`, epoch 3 — the run's `outputs/run1/best_model.pt`
lived only on the Colab VM), verified to reproduce the Dice scores in
`outputs/test_results.csv`. Figures are vector SVG (Springer journal style:
serif type, thin axes, muted palette).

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

## Figure 3. Training curve (validation Dice)

![Training curve](../figures/fig03_training_curve.svg)

**Figure 3.** Validation Dice per epoch for the compact U-Net trained on the
full training split (5,332 images, 12 epochs) and for the small U-Net
baseline (1,000 images, 3 epochs). The full run peaks early — Dice 0.258 at
epoch 3 (marked) — and then plateaus around 0.22–0.26, ending at 0.257 in
epoch 12, so the epoch-3 checkpoint is the one evaluated on the test split.
The baseline reaches a higher validation Dice (0.316) only because it
learns class 3 alone and ignores the other classes.

## Figure 4. Test Dice per class (headline result)

![Test Dice per class](../figures/fig04_test_dice_per_class.svg)

**Figure 4.** Mean Dice per class on the held-out test split (668 images,
mean over rows where the class is present in the ground truth). The
unweighted mean across the four classes is 0.337 (dashed line). Class 3 is
the only strong result (0.604, n = 485); classes 1 and 4 are moderate
(0.402 and 0.340). Class 2 scores 0.000 — the model never predicts it
(0 of 36 test rows get any predicted pixels), a direct consequence of having
only 247 class-2 rows to learn from.

## Figure 5. Sample predictions

![Sample predictions](../figures/fig05_sample_predictions.svg)

**Figure 5.** Three test images with ground-truth and predicted masks
overlaid (teal: ground truth; brick red: prediction). Top: a class-3 defect
segmented well (Dice 0.930, image `c2bce72b1.jpg`). Middle: a small class-1
defect, largely recovered but with ragged edges (Dice 0.742, image
`bc73f75a5.jpg`). Bottom: a class-2 defect the model misses entirely — the
prediction panel is empty while the ground truth shows a clear defect
(Dice 0.000, image `ebdc35de8.jpg`). The panel is the visual counterpart of
Figure 4: the method works where data is plentiful and fails where it is not.

## Notes on numbers

- Medians in Figure 2 are computed over all 7,095 labelled rows. Notebook
  01 reports slightly different medians (3,353 / 2,963 / 12,627 / 22,855 px)
  because it used only the first 200 rows per class as a preview; the
  full-data values used here supersede them.
- The Dice scores in Figures 3–5 are the values in `outputs/test_results.csv`
  and `outputs/run1/history.csv`, rounded to three decimals. The unweighted
  test mean (0.337) is the mean of the four per-class means; the
  frequency-weighted mean over defect rows is 0.512 and the mean over all
  (image, class) rows including correctly empty ones is 0.591 — see the
  README for why the unweighted mean is the headline.

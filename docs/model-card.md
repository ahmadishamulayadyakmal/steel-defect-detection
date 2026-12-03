# Model Card — Steel Defect Detection

## Case
Find and map surface defects on steel sheets from photos, so bad sheets can
be flagged automatically on a production line.

## Data
- **Source:** Severstal Steel Defect Detection, Kaggle competition 2019.
- **Train images:** 12,568 (256x1600 px). `train.csv`: 7,095 rows over 6,666
  images that have at least one defect; ~5,900 images are defect-free and do
  not appear in the CSV.
- **Classes:** 1 (897 rows), 2 (247), 3 (5,150), 4 (801). Heavy imbalance:
  class 3 dominates, class 2 is rare (247 rows).
- **Masks:** run-length encoded, 1-based, column-major. Mask areas range from
  a few hundred pixels to ~45% of the image.
- **Split:** by image id, split seed 42 — 80% train / 10% validation / 10% test
  (5,332 / 666 / 668 images). The test split was never used for training or
  model selection, and is identical in every run below.
- **License/terms:** Kaggle competition data; download requires accepting the
  competition rules. Not redistributed in this repo.

## Method
- Compact U-Net (hand-written, no model zoo), 4 output channels.
- Loss: BCE + Dice. Optimizer: Adam (lr 1e-3) with cosine schedule.
- Input resized to 256x512; masks resized with nearest-neighbour.
- Augmentation: horizontal flip, brightness/contrast.
- Training is seeded: `--seed 42` sets Python, NumPy, torch/CUDA seeds, the
  DataLoader shuffling generator and per-worker seeds, and cuDNN
  deterministic mode (`src/train.py`). The split seed is separate and stays
  42.
- **Checkpoint selection:** best epoch by the **unweighted mean of per-class
  validation Dice** — the same metric as the test headline. The pooled
  validation Dice is reported for reference but is not used for selection
  (see "Selection finding" below). The final-epoch weights are also saved
  as `last_model.pt`.
- Baseline: no-defect floor (Dice 0.000) and a small U-Net (3 epochs, 1,000
  images) in Notebook 02 — now also evaluated on the test split with the
  headline metric (see below).
- Class-2 experiment (Notebook 05): oversampling images containing class 2
  (repeat factor 4 per epoch: 186 train images with class 2 → 5,890
  images/epoch), 12 epochs, seeds 42 and 123.

## Metrics (held-out test split, 668 images)

Headline metric: **mean Dice, unweighted across classes** (per-class means
over rows where the class is present in the ground truth).

### Headline run — run2 (seed 42, 12 epochs, best checkpoint epoch 11)
- **Mean Dice, unweighted across classes: 0.564**
- Per class: class 1 — 0.509 (IoU 0.370, n=102); class 2 — 0.362
  (IoU 0.254, n=36); class 3 — 0.671 (IoU 0.534, n=485); class 4 — 0.714
  (IoU 0.575, n=87).
- Frequency-weighted mean Dice over defect rows: 0.637; over all rows
  (including correctly-empty): 0.516. Full per-image results:
  `outputs/test_results.csv` (2,672 rows; copy of
  `outputs/run2/test_results.csv`).
- Training history (12 epochs): unweighted val Dice 0.101 → 0.211 (best,
  epoch 11) → 0.209 (epoch 12); pooled val Dice best 0.297 (epoch 6).
- Robustness checks on the same run: the best checkpoint scores 0.574
  (unweighted) on the validation split with the same per-image estimator,
  and the last-epoch checkpoint scores 0.571 on test — the headline is not
  a one-epoch fluke.
- False positives: 1,035 of 1,962 clean (image, class) rows get a
  prediction (53%). The model predicts aggressively; read the headline
  together with this rate.

### Baseline, head-to-head on the test split (seed 42, best epoch 3)
- **Mean Dice, unweighted across classes: 0.132**
- Per class: class 1 — 0.000 (n=102); class 2 — 0.000 (n=36);
  class 3 — 0.527 (n=485); class 4 — 0.000 (n=87). False positives:
  177 of 1,962 clean rows. Full results:
  `outputs/baseline/test_results.csv`. The full model (0.564) beats the
  baseline clearly, including on class 2.

### Earlier runs (for the record)
- **Original run, Nov 2026 (unseeded, pooled-val selection, epoch 3):**
  test mean Dice 0.337 (c1 0.402, c2 0.000, c3 0.604, c4 0.340); val Dice
  best 0.258 (epoch 3); false positives 746/1,962. That number is
  superseded — see "Selection finding".
- **Run1, Dec 2026 (seed 42, pooled-val selection, epoch 1):** test mean
  Dice 0.131 (c1 0.000, c2 0.000, c3 0.516, c4 0.006); pooled val Dice best
  0.293 (epoch 1); false positives 268/1,962. Artifacts:
  `outputs/run1/` (history, split, run config, test results).

### Selection finding (why run1 and run2 differ so much)
Pooled validation Dice is dominated by the frequent class 3 and by false
positives on empty rows, so it can peak at epoch 1 — before classes 1/2/4
are learned at all — while the unweighted per-class val Dice keeps rising
to epoch 11. Run1 (pooled selection, epoch 1) scored 0.131 on test; run2
(unweighted selection, epoch 11) scored 0.564, from the same training
setup and seed. Checkpoint selection must use the metric you report.

### Class-2 experiment (Notebook 05)
- Seed 42, oversampling x4, 12 epochs, complete: best unweighted val Dice
  0.231 (epoch 11), vs 0.211 for run2 without oversampling; val class-2
  Dice 0.065 (epoch 11) vs 0.027 for run2. Per-class val at epoch 11:
  c1 0.095, c2 0.065, c3 0.527, c4 0.238. History, split and run config:
  `outputs/c2_seed42/`.
- Seed 123, oversampling x4, 8 of 12 epochs (the Colab session died):
  best unweighted val Dice 0.203 (epoch 7); val class-2 Dice 0.038.
  Partial history is kept in the working files, not committed.
- **Test verdict (seed 42): 0.604 on test.** The seed-42 oversampled checkpoint (`vm_backup/best_model_c2_seed42.pt`, best epoch by unweighted val Dice) was evaluated locally on CPU (2026-12-03, `src/evaluate.py`, test split n=668): per-class Dice c1 0.5203 (n=102) / c2 0.5243 (n=36) / c3 0.6742 (n=485) / c4 0.6982 (n=87); unweighted mean **0.6043**; frequency-weighted 0.6475; false positives 882/1,962 clean rows. Full per-image results: `outputs/c2_seed42/test_results.csv` (+ `test_summary.json`). Oversampling x4 improves test Dice over run2 (0.564), including class 2 (0.5243 vs 0.3615). Seed 123 still has no test number — its run is being re-run to 12 epochs; Notebook 05's comparison table will be filled once both checkpoints are evaluated.

## Dice definitions — read this before comparing numbers
- **Test headline** (Notebook 04, `src/evaluate.py`): per-image, per-class
  Dice = (2·inter + 1e-6) / (union + 1e-6); a row with no defect in either
  ground truth or prediction scores 1.0 (empty-vs-empty). Per-class means
  are taken over rows where the class is present; the headline is the
  unweighted mean of the four per-class means. The "all rows" mean (0.516
  for run2) includes correctly-empty rows at 1.0, and the
  frequency-weighted mean (0.637) weights classes by row count — neither
  is the headline.
- **Validation Dice in `history.csv`:** `val_dice` is the pooled mean over
  batch and classes, **excluding** empty-vs-empty rows (a row counts only
  when union > 0). `val_dice_unweighted` is the mean of the four per-class
  val Dice values (each itself a mean of per-batch means, also excluding
  empty rows). Neither val number equals the test headline, and val numbers
  must never be compared with test numbers as if they were the same metric.
  (This is also why the old "baseline val 0.316 vs full-model test 0.337"
  comparison was retired: different splits, different definitions.)

## Reproducibility
- Every run records its seed, split seed, epochs, subset, oversampling
  factor and selection criterion in `<out>/run_config.json`, and its
  per-epoch metrics in `<out>/history.csv`.
- **Seeds do not give bitwise-identical results on CUDA.** Two baseline
  runs with the same seed 42 gave best pooled val Dice 0.309 (epoch 2) vs
  0.328 (epoch 3) and test means 0.124 vs 0.132. The U-Net uses
  transposed convolutions and BatchNorm, whose backward passes are not
  bit-deterministic on CUDA even with cuDNN deterministic mode. Treat a
  seed as fixing the run's distribution, not its exact bits; expect
  ±0.01 on the headline across identical-seed repeats.

## Weights
- Trained weights (`best_model.pt`, `last_model.pt`, ~31 MB each) are
  **not stored in this repo**: they are binary, and the GitHub tooling
  available here cannot publish a Release asset (the connector only
  lists/gets releases; there is no create-release or upload-asset
  operation). Local copies are kept in `vm_backup/`
  (`best_model_run2_seed42.pt` is the headline checkpoint). The committed
  text artifacts (histories, splits, run configs, per-image test results)
  plus the code and seeds are sufficient to retrain and to verify every
  number in this card.

## Limitations
- Class 2 has only 247 training rows; even with oversampling it stays the
  weakest class — see Notebook 05.
- The headline model predicts aggressively (53% false-positive rate on
  clean rows); a production deployment would need a per-class threshold
  or a false-positive budget, neither of which is tuned here.
- Tiny defects (a few hundred pixels) are the hardest to detect.
- Images are resized to 256x512 for training, so fine detail is lost.
- The model was trained on Severstal's imaging setup; other cameras/lines
  will need re-validation.

## Cost
Training ran on a Colab T4 GPU (1.24 compute units/hour). The December
2026 re-run lane used **13.39 compute units** in total (balance 220.08 →
206.69), against a 4–5.7-unit estimate — the overrun came from four Colab
session deaths (two at ~20 min, one at ~9.5 h, one at ~1.5 h), ~4 h of idle
burn during hung calls, and the class-2 re-runs. Per run, a 12-epoch
training takes ~1 h on T4 (~1.24 units); evaluation is a few minutes.

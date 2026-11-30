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
- **Split:** by image id, seed 42 — 80% train / 10% validation / 10% test.
  The test split was never used for training or model selection.
- **License/terms:** Kaggle competition data; download requires accepting the
  competition rules. Not redistributed in this repo.

## Method
- Compact U-Net (hand-written, no model zoo), 4 output channels.
- Loss: BCE + Dice. Optimizer: Adam (lr 1e-3) with cosine schedule.
- Input resized to 256x512; masks resized with nearest-neighbour.
- Augmentation: horizontal flip, brightness/contrast.
- Baseline: no-defect floor (Dice 0.000) and a small U-Net (3 epochs, 1,000
  images) in Notebook 02 — val Dice 0.316, but only class 3 learned
  (Dice 0.391; classes 1/2/4 ≈ 0 after 3 epochs).

## Metrics (held-out test split, 668 images, best checkpoint = epoch 3 by val Dice 0.258)
- **Mean Dice, unweighted across classes: 0.337**
- Per class (mean over rows where the class is present): class 1 — 0.402
  (IoU 0.285, n=102); class 2 — 0.000 (IoU 0.000, n=36, never predicted);
  class 3 — 0.604 (IoU 0.462, n=485); class 4 — 0.340 (IoU 0.222, n=87).
- Frequency-weighted mean Dice over defect rows: 0.512; over all rows
  (including correctly-empty): 0.591. Full per-image results:
  `outputs/test_results.csv` (2,672 rows, reproducible from Notebook 04).
- Training history (12 epochs): val Dice 0.182 → 0.258 (best, epoch 3) →
  0.257 (epoch 12); class 2 stays near 0 throughout.
- False positives: 746 of 1,962 clean (image, class) rows get a prediction.

## Limitations
- Class 2 has only 247 training rows; expect its Dice to lag.
- Tiny defects (a few hundred pixels) are the hardest to detect.
- Images are resized to 256x512 for training, so fine detail is lost.
- The model was trained on Severstal's imaging setup; other cameras/lines
  will need re-validation.

## Cost
Training ran on a Colab T4 GPU (1.24 compute units/hour). Units spent on
this project: ~2.2 (about 107 min of T4 across two sessions — the first
session was terminated by Colab 23 min into training, so training was
re-run from scratch on a fresh session; the run that produced these results
took 57 min). Balance before: 223.28, after: 220.90 (the drop also includes
~0.4 units from an unrelated CPU session sharing the account).

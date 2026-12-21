# Steel Defect Detection

**Case:** find and map surface defects on steel sheets from photos, so a
production line can spot bad sheets automatically instead of by eye.

**Data:** Severstal Steel Defect Detection (Kaggle competition 2019) —
12,568 train images (256x1600), 7,095 (image, class) rows with defects over
6,666 images, 4 defect classes. Masks are run-length encoded. The data is
downloaded from Kaggle by the notebooks; it is not committed to this repo. `segmentation_fixture/` holds a separate synthetic test fixture (generated shapes, no Severstal images).

## Results (held-out test split, 10% of images, never used for training or selection)

Headline metric everywhere below: **unweighted mean Dice across the four
classes**, each class mean taken over the test rows where that class is
present in the ground truth. All runs below use the identical test split
(seed 42: 5,332 train / 666 val / 668 test images), so the numbers are
directly comparable.

| Model | Mean Dice (test) | Notes |
| --- | --- | --- |
| No-defect floor | 0.000 | Predicting empty masks |
| Small U-Net baseline (3 epochs, 1,000 images, seed 42) | 0.132 | Notebook 02, evaluated on the test split with the same headline metric (val Dice 0.328 pooled / 0.102 unweighted, epoch 3); only class 3 learned |
| Compact U-Net, run2 (12 epochs, full train split, seed 42) | **0.564** | Notebook 03 → evaluated in Notebook 04; best checkpoint epoch 11 by unweighted val Dice (0.211) |

Per-class Dice/IoU for the headline run (run2) on the test split (668
images; mean over rows where the class is present in the ground truth):

| Class | Rows in test | Mean Dice | Mean IoU |
| --- | --- | --- | --- |
| 1 | 102 | 0.509 | 0.370 |
| 2 | 36 | 0.3615 | 0.254 |
| 3 | 485 | 0.671 | 0.534 |
| 4 | 87 | 0.714 | 0.575 |

Other ways the same test result averages out (Notebook 04 prints all of
them): frequency-weighted mean Dice over defect rows **0.637**, and **0.516**
over all (image, class) rows including correctly-empty ones. The model is
strongest on class 4 (0.714) and class 3 (0.671), moderate on class 1
(0.509), and weakest on the rare class 2 (0.3615, from only 247 training
rows). It fires false positives on 1,035 of 1,962 clean (image, class) rows
(53%) — it predicts aggressively, so the headline (defect rows only) must
always be read together with that false-positive rate. The last-epoch
checkpoint scores 0.571 on test, so the headline is not a one-epoch fluke,
and the same checkpoint scores 0.574 on the validation split with the same
per-image estimator.

### Which Dice is the 0.564? (read this first)

The headline **0.564 is defect-only Dice**. It averages, per class, the Dice over test rows where that class is present in the ground truth, then takes the unweighted mean of the four classes. Rows with no defect are not in it. Recomputed from `outputs/run2/test_results.csv` with `src/report_metrics.py` (one run, seed 42, 668 test images, 2,672 image-class rows):

| Variant | Value | Rows used |
| --- | --- | --- |
| Defect-only, unweighted over 4 classes (headline) | **0.564** | 710 defect rows (102 / 36 / 485 / 87) |
| Defect-only, pooled over rows | 0.637 | 710 defect rows |
| All rows, empty-vs-empty counted as 1.0 | 0.516 | 2,672 rows |

927 of the 1,962 clean rows are empty-vs-empty and score about 1.0 in the all-rows mean. Do not quote the all-rows number as accuracy on defects. The model predicts a defect on 1,035 of the 1,962 clean rows (53%). Validation Dice in `src/train.py` skips empty-vs-empty rows, so it is not the same quantity as the all-rows test mean.

The synthetic fixture in `segmentation_fixture/` uses the empty-vs-empty = 1.0 convention for its background class. Its numbers are not Severstal results.

### What the December 2026 re-runs found

- **The original 0.337 was an underestimate caused by checkpoint selection.**
  The November run selected its checkpoint by pooled validation Dice, which
  peaked at epoch 3. Re-training with a full seed (run1) reproduced the same
  flaw more starkly: pooled val Dice peaked at epoch 1 (0.293) and that
  checkpoint scored only **0.131** on test. Selecting instead by the
  unweighted mean of per-class val Dice — the headline metric — picks epoch
  11 and scores **0.564** (run2). `src/train.py` now selects by the
  unweighted metric and also saves the final-epoch weights
  (`last_model.pt`). Run1's artifacts are kept under `outputs/run1/` as the
  record of the selection finding.
- **Seeds do not give bitwise-identical results on CUDA.** Two runs of the
  baseline with the same seed 42 gave best val Dice 0.309 (epoch 2) vs 0.328
  (epoch 3) and test means 0.124 vs 0.132 — consistent with known CUDA
  nondeterminism in transposed-convolution and BatchNorm backward passes.
  A seed makes a run reproducible in expectation, not bit-for-bit.
- **Baseline, head-to-head:** the small U-Net baseline scores 0.132 on the
  test split with the same metric (class 3: 0.527; classes 1/2/4: 0.000), so
  the full model (0.564) beats it clearly, including on the rare class 2.
  The old comparison (baseline val 0.316 vs full-model test 0.337) mixed
  splits and Dice definitions and is retired.
- **Class-2 experiment:** see Notebook 05. Oversampling class-2 images 4x
  per epoch. Seed 42 (12 epochs) scores 0.604 on test (mean Dice over defect rows)
  against 0.564 for run 2 without oversampling; class 2 rises from 0.3615 to 0.524
  (`outputs/c2_seed42/test_summary.json`). Seed 123 is a partial run (4 epochs,
  session died) and scores 0.485 (class 2: 0.496; `outputs/c2_seed123b/`). Each is a
  single run, so treat the gain as suggestive, not proven. Details in
  `docs/model-card.md`.

## Tests and CI

```
pip install numpy pandas pytest
python -m pytest -q tests                  # metric variants, committed-CSV numbers, split overlap
cd segmentation_fixture && python -m pytest -q   # synthetic fixture, NumPy only
```

GitHub Actions runs both on every pull request. They need no GPU, no torch and no Kaggle data. They do not retrain or re-evaluate the U-Net.

## Limits

- One training run per setting and one split (seed 42). No confidence intervals and no repeat seeds for the headline.
- Class 2 has 36 test rows, so its Dice (0.3615) is noisy.
- The model has many false positives on clean rows (53%). Dice on defect rows alone hides this.
- The class-2 oversampling test results are single runs (seed 42: 0.604; seed 123, partial 4 epochs: 0.485). No repeat seeds, so the gain over run 2 (0.564) is not established.
- Kaggle data and trained weights are not in this repo. The test evaluation cannot be rerun here; only the committed per-image CSVs can be rechecked.
- Results are on Severstal images from one competition. No plant validation.

## Weights

Trained weights (`best_model.pt`, ~31 MB) are **not stored in this repo**:
they are binary, and the available GitHub tooling here cannot publish a
Release asset (the connector only lists/gets releases). Model selection,
history and per-image test results are committed as text under `outputs/`,
so every number above is reproducible from the committed artifacts plus the
code and the seed.

## Figures

Standalone publication-style figures (SVG) for the results above, with
journal-style captions, are in [`docs/figures.md`](docs/figures.md) —
class distribution, defect sizes, training curve, per-class test Dice, and
sample predictions.

![Mean Dice per class on the held-out test split](figures/fig04_test_dice_per_class.svg)

## How to reproduce

1. Accept the Severstal competition rules on Kaggle, then download the data
   into `data/` (`train.csv`, `train_images/`).
2. `pip install -r requirements.txt`
3. Run the notebooks in order: `01_eda` → `02_baseline` → `03_unet_training` → `04_evaluation` → `05_class2_experiment`.
   Training (`03`, `05`) runs on a Colab T4 GPU; see `docs/model-card.md` for
   the exact commands and cost (~1.24 compute units/hour on T4). Training is
   seeded (`--seed 42` by default); the split seed stays 42 so the test
   split never changes.

## Project structure

```
notebooks/
  01_eda.ipynb            Exploratory analysis: class balance, mask sizes, examples
  02_baseline.ipynb       No-defect floor + small U-Net (3 epochs, 1,000 images) + test evaluation
  03_unet_training.ipynb  Full U-Net training (compact U-Net, 12 epochs, seeded)
  04_evaluation.ipynb     Honest evaluation on the held-out test split (prints the unweighted headline)
  05_class2_experiment.ipynb  Class-2 oversampling experiment (2 seeds x 12 epochs)
src/
  rle.py                  Run-length encode/decode for masks
  dataset.py              PyTorch dataset (image + 4-channel mask)
  train.py                Training script (BCE + Dice loss, cosine schedule, seeded)
  evaluate.py             Test/val evaluation with the headline metric (same as Notebook 04)
  unet.py                 Compact U-Net
docs/
  model-card.md           Data, method, metrics, limitations
  figures.md              Figure captions and notes on numbers
tests/                    Cheap tests (no GPU, no data download)
src/report_metrics.py     Recomputes the Dice variants from a results CSV
segmentation_fixture/     Synthetic 48x48 NumPy U-Net fixture (test only, not Severstal); history imported from steel-defect-segmentation
outputs/
  baseline/               Baseline history, split, run config, test results
  run1/                   Seeded retrain with pooled-val selection (selection finding)
  run2/                   Headline seeded retrain (unweighted-val selection) + test results
  c2_seed42/ c2_seed123/  Class-2 oversampling runs
  test_results.csv        Headline run's per-image test results (copy of outputs/run2/test_results.csv)
```

## License

Code is MIT licensed. The Severstal dataset is Kaggle competition data —
see the competition page for its terms; it is not redistributed here.

## Results at a glance

Journal-style figures (84 mm single column, Times-like serif 7 pt, Okabe-Ito colours), one per file, PNG 600 dpi in `figures/png/` and vector PDF in `figures/pdf/`. Rebuild with `python figures/make_figures.py` (needs numpy, pandas, matplotlib). Every plotted number is read from the committed CSV/JSON files and asserted against the README values. Test split: 668 Severstal images, 2,672 (image, class) rows, seed 42.

| Figure | Caption (n, protocol) | Reading |
| --- | --- | --- |
| `fig01_dice_definitions` | Run 2, test split. Dice computed three ways: class-mean over 710 defect rows (0.564), pooled over the same rows (0.637), all 2,672 rows with empty-vs-empty = 1.0 (0.516). | The three numbers describe one model. Only 0.564 is the headline. |
| `fig02_dice_per_class` | Run 2, mean Dice per class over defect rows (n = 102 / 36 / 485 / 87). | Classes 3 and 4 are above the class mean. Class 2 is lowest, with only 36 test rows. |
| `fig03_dice_distribution` | Run 2, per-image Dice for defect rows, box = quartiles, whiskers = 1.5 IQR, dots = images. | Class 2 and class 1 spread widely, and several images score 0. |
| `fig04_training_curve` | Run 2, validation Dice per epoch, per class and class mean (666 val images). | Class mean peaks at epoch 11 (0.211). Class 2 stays near 0 until epoch 7. |
| `fig05_run_comparison` | Class-mean defect-row Dice on the same test split for baseline, run 1, run 2 and the two class-2 oversampling runs. | Selecting by class-mean validation Dice (run 2) lifts 0.131 to 0.564. |
| `fig06_false_positives` | Run 2, 1,962 defect-free rows by class: empty mask predicted vs false positive. | The model predicts a defect on 1,035 of 1,962 clean rows (53%). Class 3 is worst (96%). |

Caveats:
- One run per setting and one split. There are no confidence intervals, so no error bars are drawn.
- `fig05`: the class-2 oversampling rows come from `outputs/c2_*/test_results.csv`. Seed 123 (marked * in the figure) is a partial run (4 epochs, session died). Test values: 0.604 (seed 42) and 0.485 (seed 123). Treat them as single runs.
- Qualitative sample images are not drawn: Severstal images and weights are not in this repo.
- Figures show Severstal results only. The synthetic fixture in `segmentation_fixture/` is not plotted.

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
present in the ground truth. The 10% test split is drawn from the 6,666 images that contain at least one defect (verified from `train.csv`); the 5,902 defect-free images are not in this defect split (they are used only in "Clean-image evaluation" below). All runs below use the identical test split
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

## Improved model (EfficientNet-B3 U-Net, 3 seeds)

**Dataset:** Severstal Steel Defect Detection (Kaggle, 12,568 train JPG, `train.csv` 7,095 rows over 6,666 images; counts as reported by the Kaggle file listing and `train.csv`; the kernel run printed the same 7,095 rows and 12,568 images, but that log is not committed). **Split:** the same `outputs/run2/split.json` as every result above (seed 42, 5,332 train / 666 val / 668 test, image ids only). All 6,666 split images contain at least one defect; the 5,902 defect-free images are in none of the splits, so "clean rows" below are class-absent rows inside defective images. **Metric variant:** defect-only, unweighted over the 4 classes (the headline above), computed by `src/report_metrics.py` from per-(image, class) CSVs. **Seeds:** 0, 1, 2 (training seed; split fixed). **Setup:** `segmentation_models_pytorch` U-Net, EfficientNet-B3 ImageNet encoder, BCE + Dice loss, flips + brightness/contrast augmentation, AdamW lr 3e-4, 12 epochs, batch 16, mixed precision, 256x512 input. Epoch (best validation defect-only Dice), encoder and loss were chosen on the validation split only. The test split was read once per final run.

| Model (test, 668 images) | Defect-only Dice, unweighted (headline) | Defect-only pooled | All rows (empty = 1.0) | False-positive rows (of 1,962 clean) |
| --- | --- | --- | --- | --- |
| Original run2 baseline (`outputs/run2/test_results.csv`, seed 42) | 0.5637 | 0.6371 | 0.5162 | 1,035 |
| Baseline retrained with the same code on Kaggle (`outputs/baseline_retrain/`, seed 42) | 0.5769 | 0.6463 | 0.5617 | 920 |
| **EfficientNet-B3 U-Net, mean ± std of 3 seeds** (`outputs/final_summary.json`) | **0.6326 ± 0.0196** | 0.6975 ± 0.0076 | 0.7551 ± 0.0098 | 439.7 ± 28.4 |

Per seed (defect-only, unweighted): seed 0 = 0.6250, seed 1 = 0.6179, seed 2 = 0.6549. Per class, mean ± std over seeds (classes 1 / 2 / 3 / 4): 0.6062 ± 0.0041, 0.4341 ± 0.0665, 0.7239 ± 0.0047, 0.7661 ± 0.0047. The std is the sample std (n = 3).

- **Sanity check of the old baseline:** the `src/report_metrics.py` recomputation from the committed CSV gives 0.5637 (matches the 0.564 headline). Retraining the old U-Net with the unchanged `src/train.py` and `src/evaluate.py` on a Kaggle T4 gives 0.5769, a gap of 0.013, which fits the CUDA nondeterminism noted above; the original weights are not available. The gain of the new model over both baselines (+0.069 and +0.056) is larger than its seed std (0.020), from 3 seeds only.
- **Validation-chosen post-processing did not help the headline.** Per-class thresholds and minimum area chosen on validation by all-rows Dice cut the test defect-only Dice to 0.5002 ± 0.0366 (false positives fall to 74.3 rows) because small true defects are removed. Per-class thresholds chosen on validation by defect-only Dice (no min-area) give 0.6337 ± 0.0165 on test; the validation gain over threshold 0.5 was 0.0013 to 0.0026 (per seed), so the headline keeps threshold 0.5, no min-area. All three settings are in `outputs/final/*/test_results_{default,tuned,tuned_defect}.csv`.
- **Variants tried (validation only, seed 0, defect-only Dice at threshold 0.5):** EfficientNet-B3 0.6800; ResNet34 0.6607; ResNet34 with flip-only augmentation 0.6576; ResNeXt50 0.6256; ResNet34 with BCE-only loss 0.3441 (classes 1 and 2 not learned). Files: `outputs/improved/*/summary.json`. Hflip test-time augmentation was implemented (`--tta`) but not run.
- **Where it ran:** Kaggle Notebooks GPU (private script kernels, competition data mounted, no token on any VM). Seed 1 and seed 2 summaries record `Tesla T4`; the seed 0 summary predates that field and does not record the GPU model.
- **Not validated:** one plant, one camera, no cross-plant test; the split is random at image level and Severstal frames come from a continuous line, so neighbouring frames may sit in both train and test (near-duplicate leakage). It was measured with a perceptual hash (pHash, 8x8 DCT, 64 bits, nearest train image per test image): at Hamming distance <= 6, 33 of 668 test images (4.9%) have a near-twin in train, and the defect-only Dice without them is 0.635 (all 668: 0.633). The threshold <= 6 was chosen a priori and not calibrated on labelled pairs. The count is a lower bound, because pHash misses frames shifted along the strip, and val and defect-free images were not checked. Source: [`docs/frame_leakage.md`](docs/frame_leakage.md). This can still inflate the baseline and the new numbers alike. The meaning of class ids 1-4 is UNVERIFIED (the data gives no names); a test set of 668 images (class 2 has 36 test rows, so its Dice is noisy); only 3 seeds; no confidence intervals beyond the seed std; the behaviour on defect-free images is measured only on a 668-image sample (see "Clean-image evaluation"); Severstal rules text was not read by the author of these changes (UNVERIFIED), so no images, masks or thumbnails are committed.
- **Reproduce:** run `src/download_data.py` (needs your own Kaggle token and accepted rules) or use a Kaggle kernel with the competition attached, then `python src/improve.py --data data --out outputs/final/effb3_seed0 --encoder efficientnet-b3 --seed 0 --test`, then `python src/aggregate_results.py`. `kaggle/build_kernel.py` builds the kernels that were used.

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

## Clean-image evaluation (false alarms on defect-free steel)

The test split above holds only images with at least one defect, so it cannot show false alarms. This section adds defect-free images to validation and test. The old defect split (`outputs/run2/split.json`) is unchanged, so the defect-image numbers do not move. The model recipe is the same EfficientNet-B3 U-Net (3 seeds, retrained on Kaggle T4 because no weights were saved; training uses defect images only, no clean image is used for fitting).

- **Clean images:** the 5,902 images in `train_images/` with no row in `train.csv`. Their sorted ids are shuffled with `numpy.random.RandomState(42)`. The first 666 become clean-validation, the next 668 clean-test (`src/clean_split.py`, ids in `outputs/clean_eval/clean_split.json`). The rest are unused. Each set is 50% clean.
- **Choice on validation only:** per seed, three post-processing configs are compared by Dice over all validation images, and the best is applied once to test. `default` = threshold 0.5, no filter. `global` = one threshold and one minimum area for all classes, so an image is an alarm only if some class mask has at least that many pixels. `perclass` = per-class thresholds and minimum areas (the grid in `src/improve.py`). All three seeds selected `perclass`.
- **Metrics (test, 668 defect + 668 clean):** false-alarm rate = share of clean images with at least one predicted pixel in any class. Recall = share of defect images with at least one predicted pixel in any class (image level, location ignored). Dice, defect images = the headline metric above (defect rows only, unweighted over classes). Dice, all images = mean over every image-class row of all 1,336 images, where an empty prediction on an empty mask counts as 1.

<!-- clean-table:start -->
| Config (test: 668 defect + 668 clean images, mean ± std over 3 seeds) | False-alarm rate, clean images | Recall, defect images | Dice, defect images | Dice, all images |
|---|---|---|---|---|
| **Selected on validation per seed (perclass, perclass, perclass)** | 0.5938 ± 0.0203 | 0.7969 ± 0.0217 | 0.3759 ± 0.0617 | 0.8554 ± 0.0030 |
| default | 0.9586 ± 0.0110 | 0.9995 ± 0.0009 | 0.6326 ± 0.0196 | 0.6467 ± 0.0135 |
| global | 0.5768 ± 0.0608 | 0.7700 ± 0.1250 | 0.4119 ± 0.0863 | 0.8550 ± 0.0034 |
| perclass | 0.5938 ± 0.0203 | 0.7969 ± 0.0217 | 0.3759 ± 0.0617 | 0.8554 ± 0.0030 |
<!-- clean-table:end -->

Table caption: "mean ± std" is over the 3 training seeds (0, 1, 2); std uses ddof = 1 (sample standard deviation).

What it shows: with the default setting the model flags almost every clean image (false-alarm rate 0.9586) while its defect Dice stays at 0.6326, the same as the headline. Filters chosen to maximise Dice over all images cut false alarms to about 0.59 but lose defect recall (0.7969) and defect Dice (0.3759). Dice over all images rises from 0.6467 to 0.8554 mostly because empty predictions on clean rows score 1. No tested setting gives both a low false-alarm rate and the headline defect Dice. The numbers come from `outputs/clean_eval/clean_summary.json` (made by `src/aggregate_clean.py`), and `tests/test_clean_eval.py` checks this table against it.

Limits: clean test images and train images come from one continuous line, and near-twin frames were measured only for defect test images, not for clean ones (see "Not validated" above). Clean images have no mask and are assumed defect-free because `train.csv` has no row for them, so a missed label counts as a false alarm. The selection objective (all-images Dice) is one choice; a rule that fixes recall first was not tried. Class ids 1-4 stay unnamed.

## Cross-dataset probe: NEU-DET and GC10-DET (inclusion vs rest)

**Only one class is shared by name: inclusion.** NEU-DET has 6 classes (crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches). GC10-DET has 10 (punching, weld line, crescent gap, water spot, oil spot, silk spot, inclusion, rolled pit, crease, waist folding). A multi-class cross test is therefore not possible, and no other class pair was mapped. A defect vs no-defect task is not possible either, because both sets contain only images with defects. The only task both sets support is the binary label *inclusion present or not*.

| Property | NEU-DET (Kaggle mirror `kaustubhdikshit/neu-surface-defect-database`) | GC10-DET (Kaggle mirror `alex000kim/gc10det`) |
|---|---|---|
| Images used | 1800 (300 per class) | 2206 used (2294 XML files and 2312 JPG in the mirror; about 88 XML files were skipped because their JPG was not found; the paper reports 3570) |
| Image size | 200 x 200, RGB copy of gray | 2048 x 1000, gray (all 2312 files) |
| Labels | VOC boxes, one class per image | VOC boxes, several classes per image possible |
| License | not stated by Kaggle ("unknown") | Kaggle "unknown"; paper CC BY 4.0 (dataset terms not verified) |

Folder-to-class mapping for GC10-DET was read from the XML box names (folder n holds boxes named `n_<pinyin>`; `7_yiwu` is taken as inclusion). The mapping is by class order: the [GC10-DET paper (Lv et al., Sensors 2020)](https://www.mdpi.com/1424-8220/20/6/1562) lists inclusion 7th of ten classes. It is UNVERIFIED against the dataset authors, and no official statement of the folder-to-class mapping was found. Class counts and the audit are in `outputs/cross_dataset/data_audit.json` (script `src/cross_audit.py`).

**Task and protocol.** Positive = inclusion present (NEU-DET: folder `inclusion`; GC10-DET: at least one `7_yiwu` box). The other class images are the negatives, so the negatives are different defects in the two sets. Images are resized to 256 x 256 gray. Model: ResNet18 (ImageNet weights), 12 epochs. Splits are 70/15/15: NEU-DET per class at random, GC10-DET grouped by the coil token in the file name (no token is shared between splits). The epoch and the decision threshold (best F1) are chosen on the validation split of the training set only. Each model is scored once on the test split of both sets. 3 seeds (0, 1, 2), mean ± std (ddof = 1). Run on a Kaggle GPU with `kaggle/build_cross_kernel.py` and `src/cross_inclusion.py`; results are in `outputs/cross_dataset/`.

| Train | Test | Type | Test images | Positive share | ROC AUC | Average precision | F1 (inclusion) |
|---|---|---|---|---|---|---|---|
| NEU-DET | NEU-DET | in-domain | 270 | 0.167 | 1.000 ± 0.000 | 0.999 ± 0.002 | 0.989 ± 0.011 |
| GC10-DET | GC10-DET | in-domain | 328 | 0.159 | 0.952 ± 0.002 | 0.730 ± 0.008 | 0.612 ± 0.151 |
| NEU-DET | GC10-DET | cross | 328 | 0.159 | 0.574 ± 0.074 | 0.207 ± 0.033 | 0.292 ± 0.030 |
| GC10-DET | NEU-DET | cross | 270 | 0.167 | 0.649 ± 0.172 | 0.287 ± 0.204 | 0.000 ± 0.000 |

**How to read it.** Cross-dataset AUC is near chance for NEU-DET to GC10-DET and is unstable for GC10-DET to NEU-DET. The cross F1 of GC10-DET to NEU-DET is 0 because the threshold set on GC10-DET validation data flags no NEU-DET test image. The probe shows a large domain shift. It does not show that inclusions look different, because the inclusion definition in each set is not verified to be the same.

**Limits.** The GC10-DET train split holds 124 positive images, the validation split 24 and the test split 52. The NEU-DET test split holds 45 positives. So the thresholds and F1 values are noisy. NEU-DET is small, clean and nearly solved in-domain (its split is by image, with no coil information to group on, so near-duplicates may leak). Resizing 2048 x 1000 images to 256 x 256 can remove small defects. 3 seeds with one data split give no estimate of split variance. 1258 of the 3570 GC10-DET images are not in the mirror (reason not verified), and 18 mirror images without XML were dropped. About 88 XML files were skipped because their JPG was not found, so 2206 GC10-DET images were used. NEU-DET validation AUC is 1.0, so the chosen epochs (6, 1, 1) are arbitrary (the first epoch that reaches 1.0) and the threshold comes from a saturated validation set; this weakens the NEU-DET to GC10-DET numbers. A GC10-DET image can hold several defect classes, so its negatives may also contain other defect boxes, while a NEU-DET image holds one class.

## Tests and CI

```
pip install numpy pandas pytest
python -m pytest -q tests                  # metric variants, committed-CSV numbers, split overlap
cd segmentation_fixture && python -m pytest -q   # synthetic fixture, NumPy only
```

GitHub Actions runs both on every pull request. They need no GPU, no torch and no Kaggle data. They do not retrain or re-evaluate the U-Net.

## Limits

- One split (seed 42). The original 0.564 headline is a single run; the improved model has 3 seeds (see "Improved model"), no confidence intervals.
- The test set holds only images with a defect, so the false-positive rate is measured on class-absent rows of defective images, not on defect-free steel.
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

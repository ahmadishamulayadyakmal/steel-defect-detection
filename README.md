# Steel Defect Detection

**Case:** find and map surface defects on steel sheets from photos, so a
production line can spot bad sheets automatically instead of by eye.

**Data:** Severstal Steel Defect Detection (Kaggle competition 2019) —
12,568 train images (256x1600), 7,095 (image, class) rows with defects over
6,666 images, 4 defect classes. Masks are run-length encoded. The data is
downloaded from Kaggle by the notebooks; it is not committed to this repo.

## Results (held-out test split, 10% of images, never used for training or selection)

| Model | Mean Dice | Notes |
| --- | --- | --- |
| No-defect floor | 0.000 | Predicting empty masks |
| Small U-Net (3 epochs, 1,000 images) | 0.316 | Notebook 02 (val split; only class 3 learned — Dice 0.391, classes 1/2/4 ≈ 0) |
| Compact U-Net (12 epochs, full train split) | **0.337** | Notebook 03 → evaluated in Notebook 04; unweighted mean across the 4 classes on defect rows (see below) |

Per-class Dice/IoU on the test split (668 images; mean over rows where the
class is present in the ground truth):

| Class | Rows in test | Mean Dice | Mean IoU |
| --- | --- | --- | --- |
| 1 | 102 | 0.402 | 0.285 |
| 2 | 36 | 0.000 | 0.000 |
| 3 | 485 | 0.604 | 0.462 |
| 4 | 87 | 0.340 | 0.222 |

Other ways the same test result averages out (Notebook 04 prints both):
frequency-weighted mean Dice over defect rows **0.512**, and **0.591** over
all (image, class) rows including correctly-empty ones. The honest headline
is the per-class table: the model is useful on class 3 (0.604), moderate on
classes 1 and 4, and never predicts class 2 — only 247 class-2 rows exist in
the training data. It also fires false positives on 746 of 1,962 clean
(image, class) rows (38%).

## Figures

Standalone publication-style figures (SVG) for the results above, with
journal-style captions, are in [`docs/figures.md`](docs/figures.md) —
class distribution, defect sizes, training curve, per-class test Dice, and
sample predictions including the class-2 failure case.

![Mean Dice per class on the held-out test split](figures/fig04_test_dice_per_class.svg)

## How to reproduce

1. Accept the Severstal competition rules on Kaggle, then download the data
   into `data/` (`train.csv`, `train_images/`).
2. `pip install -r requirements.txt`
3. Run the notebooks in order: `01_eda` → `02_baseline` → `03_unet_training` → `04_evaluation`.
   Training (`03`) runs on a Colab T4 GPU; see `docs/model-card.md` for the
   exact command and cost (~1.24 compute units/hour on T4).

## Project structure

```
notebooks/
  01_eda.ipynb            Exploratory analysis: class balance, mask sizes, examples
  02_baseline.ipynb       No-defect floor + small U-Net (3 epochs, 1,000 images)
  03_unet_training.ipynb  Full U-Net training (compact U-Net, 12 epochs)
  04_evaluation.ipynb     Honest evaluation on the held-out test split
src/
  rle.py                  Run-length encode/decode for masks
  dataset.py              PyTorch dataset (image + 4-channel mask)
  train.py                Training script (BCE + Dice loss, cosine schedule)
docs/
  model-card.md           Data, method, metrics, limitations
```

## License

Code is MIT licensed. The Severstal dataset is Kaggle competition data —
see the competition page for its terms; it is not redistributed here.

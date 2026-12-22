# P2 near-duplicate leakage (Severstal train vs test)

Split: `outputs/run2/split.json` (5,332 train / 666 val / 668 test). Val was not compared.

## Method
- Kaggle CPU kernel `p2-leak-check` (private, no GPU, competition data mounted).
- For each of the 668 test images, find the closest of the 5,332 train images by:
  1. pHash: 32x32 gray, DCT, top-left 8x8, 64 bits, Hamming distance.
  2. Thumbnail cosine: 100x16 gray, mean removed, cosine.
- Raw output and analysis script were produced in the kernel and are not committed.

## Result (test images with a near-duplicate in train)
| Rule | Images | Share of 668 |
|---|---|---|
| pHash Hamming = 0 | 6 | 0.9% |
| pHash <= 4 | 16 | 2.4% |
| **pHash <= 6 (main threshold)** | **33** | **4.9%** |
| pHash <= 8 | 79 | 11.8% |
| pHash <= 10 | 175 | 26.2% |
| cosine >= 0.99 | 103 | 15.4% |

Median nearest pHash distance is 12 of 64 bits. So most test frames have no close twin by this measure.
Threshold <= 6 was picked a priori as "visually the same frame". It is not calibrated on labelled pairs.

## Dice without duplicates
Predictions exist: `outputs/final/effb3_seed{0,1,2}/test_results_default.csv`. Metric is the README defect-only unweighted Dice. Mean of 3 seeds. All-image value is 0.6326, which matches the README 0.633.

| Rule | Dice, all | Dice, without duplicates | Dice, duplicates only | Dup. defect rows |
|---|---|---|---|---|
| pHash <= 4 | 0.633 | 0.637 | 0.539 | 17 |
| pHash <= 6 | 0.633 | 0.635 | 0.627 | 34 |
| pHash <= 8 | 0.633 | 0.641 | 0.596 | 82 |
| cosine >= 0.99 | 0.633 | 0.643 | 0.560 | 110 |

Dropping duplicates does not lower Dice. It goes up by 0.002 to 0.010. No sign that the 0.633 comes from leaked frames.

## Limits
- pHash misses frames that overlap but are shifted along the strip. Shifted overlap was not searched, so the count is a lower bound.
- The thumbnail cosine is weak. Steel frames look alike, and 439 images pass 0.95. Treat it as a rough check only.
- Dice for the duplicate group rests on 17 to 110 rows, so it is noisy (class 2 has few rows).
- Severstal ids are hashed, so coil groups cannot be used. Val and the 5,902 defect-free images were not checked.
- Sensitivity of 0.0 on a hand-checked pair set was not done.
- Colab was not used.

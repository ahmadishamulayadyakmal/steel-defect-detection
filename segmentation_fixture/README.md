# Surface-defect detection on a hot-rolling line (C06)

## Industrial problem

Severstal deployed high-frequency cameras on a production line and needed pixel-level localisation and classification of surface defects; manual inspection misses faint and small defects.

**Why it happens.** Severe class imbalance, low contrast, thin/small defects, and real-time throughput constraints.

## Data (no plant data)

Open data only: Kaggle Severstal Steel Defect Detection (D03/Y2R14, public under competition terms) and NEU-DET (D02). Raw images are NOT redistributed in this repository.

> Only open datasets and published literature are used. No plant or proprietary data are held here; plant numbers quoted from papers are external literature, not independently reproduced results.

The runnable experiment uses **deterministic synthetic stand-ins** generated in `defectseg/data.py`, not downloads. Each 48×48 px image contains one defect: class 1 thin bright *scratch*, class 2 dark *blob*, class 3 thin dark *crack*, plus background (class 0). Train seed 11 (144 images) and test seed 29 (48 images) are disjoint, so no image appears in both splits. Dataset provenance and competition terms are in `data/SOURCES.md`.

## Tool chain

NumPy-only two-level U-Net-style encoder/decoder (1→8→16 channels, skip connections, 1×1 classifier head) trained with hand-written backpropagation; per-class Dice; fixed-threshold and empty-mask baselines; wall-clock inference timing; PGM error gallery. No PyTorch/TensorFlow and no network access at run time.

## Method

- Forward: 3×3 conv + ReLU → 2×2 max-pool → 3×3 conv + ReLU → max-pool → bottleneck → nearest-neighbour upsample + skip concatenation → 3×3 conv + ReLU → upsample + skip → 3×3 conv + ReLU → 1×1 conv → per-pixel softmax.
- Optimisation: SGD with momentum 0.9, learning rate 0.02, batch 8, 60 epochs, seed 7. Cross-entropy loss over 4 classes.
- Metrics: Dice = 2·|A∩B|/(|A|+|B|) computed per class over all 48 test images; empty-both convention = 1.0. Mean defect Dice averages classes 1–3 only (background excluded).

## Reproduction

From the repository root, with Python 3.11+:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
# or: .venv/bin/python -m pip install -r requirements.txt  # Linux/macOS
.venv/Scripts/python -m defectseg.run --epochs 60         # ~105 s on declared CPU
.venv/Scripts/python -m pytest -q                         # 9 tests
```

All paths are relative to the repository root. Results are written to `artifacts/results.json`; a worst-case gallery to `artifacts/error_gallery/` (P5 PGM, viewable with any image viewer). No absolute personal paths, hidden kernel state, or large downloads are involved.

## Results (computed locally, this repository)

Config: 144 train images, 48 test images, 48×48 px, seed 7, 60 epochs.
Dice is dimensionless (0–1, higher is better).

| Class | U-Net (this run) | Global-threshold baseline | Empty-mask baseline |
|---|---|---|---|
| background | 0.997 | 1.000 | 0.984 |
| scratch (1) | 0.852 | 1.000 | 0.000 |
| blob (2) | 0.887 | 0.829 | 0.000 |
| crack (3) | **0.499** | 0.000 | 0.000 |
| **mean defect Dice** | **0.746** | **0.610** | **0.000** |

Training cross-entropy fell from 0.945 to 0.019. Inference: **3.754 ms per 48×48 image** (960 timed images) on the declared device: CPU `AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD`, Python 3.13.14, NumPy 2.5.5. Full numbers in `artifacts/results.json`. These are local measurements on synthetic data, **not** production-line or competition scores.

## Failure mode analysis

The thin dark *crack* class has the lowest Dice (0.499 vs 0.852 for the bright thin scratch and 0.887 for the compact blob). Cracks occupy very few pixels and are dark like the blob class and like background texture, so a small positional error removes the whole object and Dice collapses. The worst scratch sample (index 15) reaches Dice 0.389; Input/Ground-truth/Prediction PGMs are in `artifacts/error_gallery/`. A fixed intensity threshold detects the bright scratch perfectly (Dice 1.000) but cannot separate the two dark classes (crack Dice 0.000), which is why it trails the learned model on mean defect Dice.

## Validation & claims

Per-class metrics (not only mean Dice) are reported above; timing is measured on one declared device; the failure mode is analysed qualitatively. Split is by disjoint synthetic RNG seed, not a random image split, so there is no image overlap. Any Severstal/NEU-DET numbers in the references below are external literature with sources, not independently reproduced here.

## Journal references

- **Y2R11** ([DOI](https://doi.org/10.1145/3376067.3376113)) — real-time semantic-segmentation methodology; Dice figures there are external literature, not reproduced here.
- **Y2R14** ([source](https://www.kaggle.com/competitions/severstal-steel-defect-detection)) — Severstal competition data, rules and evaluation metric.
- **D02** ([source](https://scholar.google.com/)) — NEU-DET provenance and licence.
- **D03** ([source](https://www.kaggle.com/competitions/severstal-steel-defect-detection)) — Kaggle Severstal competition terms.

## Limitations

- The model is trained on simple synthetic shapes, so scores do not transfer to real NEU-DET or Severstal images; no production accuracy or latency is claimed without the same hardware and data.
- Thin dark defects are the weak class; sub-pixel localisation and class imbalance are not specifically addressed (no class weighting or focal loss).
- Pure NumPy inference is for verification, not a deployment path; on-device latency would require the target camera/edge hardware.
- Competition terms forbid redistributing raw images; none are included.

## Repository layout

- `README.md` — case summary, data policy, method, results and limitations.
- `defectseg/` — data generator, model, metrics, baselines, runnable pipeline.
- `tests/` — metric, data-integrity, backprop and pipeline tests.
- `artifacts/` — computed results JSON and PGM error gallery.
- `data/SOURCES.md` — open-data provenance and terms.
- `CONTRIBUTING.md` — how to propose changes.
- `docs/index.md`, `docs/model_card.md`, `docs/vv_template.md` — documentation templates.
- `.github/workflows/ci.yml` — installs requirements and runs pytest on push/PR.

Only open data and published literature are used. No plant or proprietary data
are included. All artefacts are written in English.

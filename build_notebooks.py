"""Build the four project notebooks as .ipynb files (nbformat).

Notebooks are written to notebooks/ and later executed on the Colab T4
session (they need the data + torch + segmentation-models-pytorch there).
"""

import nbformat as nbf

NB_DIR = "/home/hatch/workspace/steel-defect-detection/notebooks"


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = cells
    return n


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


# ---------------------------------------------------------------- 01 EDA
n1 = nb(
    [
        md("# 01 — Exploratory Data Analysis\n\n**Case:** find and map defects on steel sheets from photos (segmentation).\n\n**Data:** Severstal Steel Defect Detection (Kaggle competition 2019). "
           "`train.csv` lists one row per (image, defect class) pair that has a defect; "
           "masks are run-length encoded (RLE), 1-based, column-major, over 256x1600 images. "
           "Images without any defect do not appear in `train.csv`.\n\n**Data note:** the competition data is downloaded from Kaggle by "
           "Notebook 01's setup step is NOT part of this notebook — the files live in "
           "`data/` (train.csv + train_images/) and are not committed to git."),
        code(
            "import os\n"
            "# Find the project root (dir containing data/ and src/) and cd there.\n"
            "# The Colab kernel starts in /content; locally it may be notebooks/.\n"
            "for _cand in ['.', '..', '/content']:\n"
            "    if os.path.isdir(os.path.join(_cand, 'data')) and os.path.isdir(os.path.join(_cand, 'src')):\n"
            "        os.chdir(_cand)\n"
            "        break\n"
            "print('project root:', os.getcwd())\n"
        ),
        code(
            "import sys\n"
            "sys.path.insert(0, 'src')\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from rle import rle_decode, mask_area\n"
            "\n"
            "df = pd.read_csv('data/train.csv')\n"
            "print('shape:', df.shape)\n"
            "print(df.head())\n"
            "print('unique images:', df['ImageId'].nunique())\n"
            "print('duplicate (ImageId, ClassId):', int(df.duplicated(['ImageId', 'ClassId']).sum()))\n"
            "print('images with >1 class:', int((df.groupby('ImageId')['ClassId'].nunique() > 1).sum()))"
        ),
        code(
            "print('rows per class:')\n"
            "print(df['ClassId'].value_counts().sort_index())\n"
            "print('\\nshare of rows:')\n"
            "print((df['ClassId'].value_counts(normalize=True).sort_index() * 100).round(1))\n"
            "df['ClassId'].value_counts().sort_index().plot(kind='bar', title='Rows per defect class')\n"
            "plt.xlabel('ClassId'); plt.ylabel('rows'); plt.show()"
        ),
        code(
            "# RLE decode check: decode one mask per class and verify the pixel counts\n"
            "for c in [1, 2, 3, 4]:\n"
            "    rle = df.loc[df['ClassId'] == c, 'EncodedPixels'].iloc[0]\n"
            "    m = rle_decode(rle)\n"
            "    print(f'class {c}: shape {m.shape}, pixels {int(m.sum())}, area_fn {mask_area(rle)}, values {sorted(np.unique(m).tolist())}')\n"
        ),
        code(
            "# Mask-area statistics per class (first 200 rows per class, decoding is slow in pure Python)\n"
            "rows = []\n"
            "for c in [1, 2, 3, 4]:\n"
            "    sub = df[df['ClassId'] == c].head(200)\n"
            "    areas = np.array([mask_area(r) for r in sub['EncodedPixels']])\n"
            "    rows.append({'class': c, 'n': len(sub), 'min': areas.min(),\n"
            "                 'median': int(np.median(areas)), 'max': areas.max(),\n"
            "                 'median_share_of_image': round(float(np.median(areas)) / (256 * 1600), 4)})\n"
            "area_df = pd.DataFrame(rows)\n"
            "print(area_df.to_string(index=False))"
        ),
        code(
            "# Sample images with their defect masks overlaid (one per class)\n"
            "import cv2\n"
            "fig, axes = plt.subplots(4, 2, figsize=(14, 12))\n"
            "for i, c in enumerate([1, 2, 3, 4]):\n"
            "    row = df[df['ClassId'] == c].iloc[0]\n"
            "    img = cv2.imread(f'data/train_images/{row.ImageId}')\n"
            "    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)\n"
            "    mask = rle_decode(row.EncodedPixels)\n"
            "    axes[i, 0].imshow(img); axes[i, 0].set_title(f'class {c}: {row.ImageId}'); axes[i, 0].axis('off')\n"
            "    axes[i, 1].imshow(mask, cmap='Reds'); axes[i, 1].set_title(f'class {c} mask, {int(mask.sum())} px'); axes[i, 1].axis('off')\n"
            "plt.tight_layout(); plt.show()"
        ),
        code(
            "# Split plan: by image id, seed 42, 80/10/10 train/val/test\n"
            "import json, os\n"
            "from dataset import make_splits\n"
            "splits = make_splits(sorted(df['ImageId'].unique()))\n"
            "print({k: len(v) for k, v in splits.items()})\n"
            "os.makedirs('outputs', exist_ok=True)\n"
            "json.dump(splits, open('outputs/split.json', 'w'))\n"
            "print('saved outputs/split.json')"
        ),
        md("## Findings\n\n- 7,095 (image, class) rows over 6,666 images; 427 images carry more than one defect class.\n"
           "- Heavy class imbalance: class 3 dominates (5,150 rows), class 2 is rare (247 rows).\n"
           "- Masks vary from a few hundred pixels to ~45% of the image — the model must handle tiny defects.\n"
           "- Images without defects are absent from `train.csv`; the 12,568 train images include ~5,900 clean ones, which the dataset loader treats as all-zero masks."),
    ]
)

# ---------------------------------------------------------------- 02 baseline
n2 = nb(
    [
        md("# 02 — Baseline\n\nTwo floors before the real model:\n\n1. **No-defect floor:** predict an empty mask for every image. Dice is 0 on any image that has a defect, so the floor is 0.000 — reported to make the scale explicit.\n2. **Small U-Net:** the same architecture as Notebook 03, trained only 3 epochs on a 1,000-image subset. This is the number Notebook 03 must beat."),
        code(
            "import os\n"
            "# Find the project root (dir containing data/ and src/) and cd there.\n"
            "# The Colab kernel starts in /content; locally it may be notebooks/.\n"
            "for _cand in ['.', '..', '/content']:\n"
            "    if os.path.isdir(os.path.join(_cand, 'data')) and os.path.isdir(os.path.join(_cand, 'src')):\n"
            "        os.chdir(_cand)\n"
            "        break\n"
            "print('project root:', os.getcwd())\n"
        ),
        code(
            "import os\n"
            "os.environ.setdefault('BASELINE_EPOCHS', '3')\n"
            "os.environ.setdefault('BASELINE_SUBSET', '1000')\n"
            "print('No-defect floor: predicting empty masks gives Dice = 0.000 on every image with a defect.')\n"
            "print('The model must beat this, and the small-U-Net number below, on the validation split.')"
        ),
        code(
            "# Train the small U-Net via src/train.py (runs on the Colab T4 when executed there)\n"
            "import subprocess, sys\n"
            "epochs = os.environ['BASELINE_EPOCHS']\n"
            "subset = os.environ['BASELINE_SUBSET']\n"
            "cmd = [sys.executable, 'src/train.py', '--data', 'data', '--epochs', epochs,\n"
            "       '--subset', subset, '--batch', '8', '--out', 'outputs/baseline']\n"
            "print('running:', ' '.join(cmd))\n"
            "r = subprocess.run(cmd, capture_output=False)\n"
            "assert r.returncode == 0, 'baseline training failed'\n"
            "print('baseline training finished')"
        ),
        code(
            "import pandas as pd\n"
            "hist = pd.read_csv('outputs/baseline/history.csv')\n"
            "print(hist.to_string(index=False))\n"
            "print(f\"\\nBaseline (3 epochs, 1,000 images): best val Dice = {hist['val_dice'].max():.4f}\")"
        ),
        md("## Findings\n\n- No-defect floor: Dice 0.000.\n- Small U-Net result is in the table above; Notebook 03 (full data, more epochs) must beat it clearly, especially on the rare class 2."),
    ]
)

# ---------------------------------------------------------------- 03 training
n3 = nb(
    [
        md("# 03 — U-Net Segmentation (full training)\n\nCompact U-Net (4 output channels, one per defect class), "
           "loss = BCE + Dice, Adam + cosine schedule. Trained on the full 80% train split on the Colab T4. "
           "Best checkpoint by validation Dice is saved to `outputs/run1/best_model.pt`."),
        code(
            "import os\n"
            "# Find the project root (dir containing data/ and src/) and cd there.\n"
            "# The Colab kernel starts in /content; locally it may be notebooks/.\n"
            "for _cand in ['.', '..', '/content']:\n"
            "    if os.path.isdir(os.path.join(_cand, 'data')) and os.path.isdir(os.path.join(_cand, 'src')):\n"
            "        os.chdir(_cand)\n"
            "        break\n"
            "print('project root:', os.getcwd())\n"
        ),
        code(
            "import os, subprocess, sys\n"
            "epochs = os.environ.get('EPOCHS', '12')\n"
            "resume = os.environ.get('RESUME', '')\n"
            "out = os.environ.get('OUT', 'outputs/run1')\n"
            "cmd = [sys.executable, 'src/train.py', '--data', 'data', '--epochs', epochs,\n"
            "       '--batch', '8', '--lr', '0.001', '--out', out]\n"
            "if resume:\n"
            "    cmd += ['--resume', resume]\n"
            "print('running:', ' '.join(cmd), flush=True)\n"
            "r = subprocess.run(cmd)\n"
            "assert r.returncode == 0, 'training failed'\n"
            "print('training finished')"
        ),
        code(
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "hist = pd.read_csv(os.path.join(os.environ.get('OUT', 'outputs/run1'), 'history.csv'))\n"
            "print(hist.to_string(index=False))\n"
            "fig, ax = plt.subplots(1, 2, figsize=(12, 4))\n"
            "hist.plot(x='epoch', y='train_loss', ax=ax[0], title='Train loss')\n"
            "hist.plot(x='epoch', y='val_dice', ax=ax[1], title='Validation Dice')\n"
            "plt.show()\n"
            "print(f\"Best val Dice: {hist['val_dice'].max():.4f} at epoch {hist.loc[hist['val_dice'].idxmax(), 'epoch']}\")"
        ),
        md("## Findings\n\n- Training curve and best validation Dice are above. Per-class validation Dice is in `history.csv` (columns `dice_c1`–`dice_c4`). "
           "Notebook 04 evaluates the best checkpoint on the held-out test split — that is the honest number."),
    ]
)

# ---------------------------------------------------------------- 04 evaluation
n4 = nb(
    [
        md("# 04 — Honest Evaluation (held-out test split)\n\nThe best checkpoint from Notebook 03 is evaluated on the 10% test split that was never used for training or model selection. "
           "Headline metric: **mean Dice per class on the test split**. IoU is reported alongside. "
           "Failure examples (worst-Dice images) are shown last."),
        code(
            "import os\n"
            "# Find the project root (dir containing data/ and src/) and cd there.\n"
            "# The Colab kernel starts in /content; locally it may be notebooks/.\n"
            "for _cand in ['.', '..', '/content']:\n"
            "    if os.path.isdir(os.path.join(_cand, 'data')) and os.path.isdir(os.path.join(_cand, 'src')):\n"
            "        os.chdir(_cand)\n"
            "        break\n"
            "print('project root:', os.getcwd())\n"
        ),
        code(
            "import sys, json, os\n"
            "sys.path.insert(0, 'src')\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import torch\n"
            "from unet import UNet\n"            "from torch.utils.data import DataLoader\n"
            "from dataset import SteelDefectDataset\n"
            "\n"
            "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "print('device:', device)\n"
            "splits = json.load(open('outputs/run1/split.json'))\n"
            "print({k: len(v) for k, v in splits.items()})\n"
            "test_ds = SteelDefectDataset('data/train.csv', 'data/train_images', splits['test'])\n"
            "test_loader = DataLoader(test_ds, batch_size=8, num_workers=2)\n"
            "model = UNet(in_channels=3, classes=4, base=32)\n"
            "model.load_state_dict(torch.load('outputs/run1/best_model.pt', map_location=device))\n"
            "model.to(device).eval()"
        ),
        code(
            "# Per-image, per-class Dice and IoU on the test split\n"
            "import torch\n"
            "from tqdm import tqdm\n"
            "rows = []\n"
            "with torch.no_grad():\n"
            "    for imgs, masks, ids in tqdm(test_loader):\n"
            "        out = torch.sigmoid(model(imgs.to(device)))\n"
            "        pred = (out > 0.5).float().cpu()\n"
            "        for i, image_id in enumerate(ids):\n"
            "            for c in range(4):\n"
            "                p, t = pred[i, c], masks[i, c]\n"
            "                inter = (p * t).sum().item()\n"
            "                union = p.sum().item() + t.sum().item()\n"
            "                dice = (2 * inter + 1e-6) / (union + 1e-6)\n"
            "                iou = (inter + 1e-6) / (union - inter + 1e-6)\n"
            "                rows.append({'image': image_id, 'class': c + 1, 'dice': dice,\n"
            "                             'iou': iou, 'has_defect': bool(t.sum() > 0),\n"
            "                             'pred_px': int(p.sum()), 'true_px': int(t.sum())})\n"
            "res = pd.DataFrame(rows)\n"
            "res.to_csv('outputs/test_results.csv', index=False)\n"
            "print('saved outputs/test_results.csv with', len(res), 'rows')"
        ),
        code(
            "# Headline: mean Dice/IoU per class over images that actually have that defect\n"
            "has = res[res['has_defect']]\n"
            "summary = has.groupby('class').agg(mean_dice=('dice', 'mean'), mean_iou=('iou', 'mean'), n=('dice', 'size'))\n"
            "print(summary.round(4).to_string())\n"
            "print(f\"\\nHEADLINE mean Dice (defective images only): {has['dice'].mean():.4f}\")\n"
            "print(f\"HEADLINE mean Dice (all test images, incl. empty-class rows): {res['dice'].mean():.4f}\")"
        ),
        code(
            "# Worst cases: lowest-Dice defective images per class\n"
            "worst = has.sort_values('dice').groupby('class').head(3)\n"
            "print(worst[['image', 'class', 'dice', 'iou', 'pred_px', 'true_px']].round(4).to_string(index=False))"
        ),
        code(
            "# Visual: best and worst test predictions side by side with ground truth\n"
            "import cv2\n"
            "import matplotlib.pyplot as plt\n"
            "from rle import rle_decode\n"
            "df = pd.read_csv('data/train.csv')\n"
            "masks_lookup = {(r.ImageId, r.ClassId): r.EncodedPixels for r in df.itertuples(index=False)}\n"
            "\n"
            "def show_case(image_id, cls, ax_row, title):\n"
            "    img = cv2.imread(f'data/train_images/{image_id}')\n"
            "    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)\n"
            "    with torch.no_grad():\n"
            "        t = torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0\n"
            "        pred = (torch.sigmoid(model(t))[0, cls - 1].cpu().numpy() > 0.5).astype(np.uint8)\n"
            "    true = rle_decode(masks_lookup.get((image_id, cls), ''))\n"
            "    ax_row[0].imshow(img); ax_row[0].set_title(f'{title}'); ax_row[0].axis('off')\n"
            "    ax_row[1].imshow(true, cmap='Reds'); ax_row[1].set_title('ground truth'); ax_row[1].axis('off')\n"
            "    ax_row[2].imshow(pred, cmap='Blues'); ax_row[2].set_title('prediction'); ax_row[2].axis('off')\n"
            "\n"
            "best_row = has.sort_values('dice', ascending=False).iloc[0]\n"
            "worst_row = has.sort_values('dice').iloc[0]\n"
            "fig, axes = plt.subplots(2, 3, figsize=(15, 8))\n"
            "show_case(best_row['image'], int(best_row['class']), axes[0], f\"best Dice {best_row['dice']:.3f} (class {int(best_row['class'])})\")\n"
            "show_case(worst_row['image'], int(worst_row['class']), axes[1], f\"worst Dice {worst_row['dice']:.3f} (class {int(worst_row['class'])})\")\n"
            "plt.tight_layout(); plt.show()"
        ),
        md("## Findings\n\n- Headline numbers are in the tables above (test split, never used for training or selection).\n"
           "- Compare against the Notebook 02 baseline: the full model must beat the small U-Net clearly, including on rare class 2.\n"
           "- Worst cases show where the model still fails (tiny defects, class confusion) — see the visual panel."),
    ]
)

import os

os.makedirs(NB_DIR, exist_ok=True)
for name, n in [
    ("01_eda.ipynb", n1),
    ("02_baseline.ipynb", n2),
    ("03_unet_training.ipynb", n3),
    ("04_evaluation.ipynb", n4),
]:
    path = os.path.join(NB_DIR, name)
    nbf.write(n, path)
    print("wrote", path)

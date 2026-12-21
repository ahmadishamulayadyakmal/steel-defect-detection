"""Download Severstal from Kaggle into <dest> (default: data). Run it where you train (e.g. a Colab VM).

Needs the Kaggle CLI, a Kaggle token (~/.kaggle/access_token or KAGGLE_API_TOKEN) and
the competition rules accepted on Kaggle. The data is NOT redistributed by this repo.
Only train.csv and train_images/ are used.
"""

import os
import subprocess
import sys
import zipfile

dest = sys.argv[1] if len(sys.argv) > 1 else "data"
os.makedirs(dest, exist_ok=True)
subprocess.run(["kaggle", "competitions", "download", "-c", "severstal-steel-defect-detection", "-p", dest], check=True)
z = os.path.join(dest, "severstal-steel-defect-detection.zip")
with zipfile.ZipFile(z) as f:
    f.extractall(dest)
os.remove(z)
n_img = len(os.listdir(os.path.join(dest, "train_images")))
n_rows = sum(1 for _ in open(os.path.join(dest, "train.csv"))) - 1
print(f"train_images: {n_img} (expect 12568); train.csv rows: {n_rows} (expect 7095)")

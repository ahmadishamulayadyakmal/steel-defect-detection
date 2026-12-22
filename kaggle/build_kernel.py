"""Build a self-contained Kaggle script kernel (script.py + kernel-metadata.json).

A pushed kernel can carry only one code file, so the repo sources and the split
(image ids only) are embedded as base64 and written to /kaggle/working/repo at run time.
The competition data is mounted by Kaggle at /kaggle/input/severstal-steel-defect-detection
(no token, no download). Nothing from the dataset is written to the outputs except
result CSV/JSON (image ids, numbers).

Usage: python kaggle/build_kernel.py <name> <jobs.json> <outdir>
  jobs.json: list of shell commands run in order from /kaggle/working/repo; {D} = data dir.
"""

import base64
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["src/dataset.py", "src/rle.py", "src/train.py", "src/unet.py", "src/evaluate.py",
         "src/improve.py", "src/report_metrics.py", "src/clean_split.py", "src/clean_eval.py", "outputs/run2/split.json"]

name, jobs_path, outdir = sys.argv[1:4]
jobs = json.load(open(jobs_path, encoding="utf-8-sig"))
blobs = {f: base64.b64encode(open(os.path.join(ROOT, f), "rb").read()).decode() for f in FILES}
script = f'''import base64, os, subprocess, sys, time, shutil
BLOBS = {json.dumps(blobs)}
JOBS = {json.dumps(jobs)}
import glob
_c = glob.glob("/kaggle/input/**/train.csv", recursive=True)
print("input dirs:", os.listdir("/kaggle/input"), "train.csv found:", _c, flush=True)
D = os.path.dirname(_c[0])
R = "/kaggle/working/repo"
for f, b in BLOBS.items():
    p = os.path.join(R, f); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(base64.b64decode(b))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation_models_pytorch"], check=False)
print("train.csv rows:", sum(1 for _ in open(D + "/train.csv")) - 1, "images:", len(os.listdir(D + "/train_images")), flush=True)
t0 = time.time()
for j in JOBS:
    cmd = j.replace("{{D}}", D)
    print("=== JOB:", cmd, "elapsed_min", round((time.time() - t0) / 60, 1), flush=True)
    r = subprocess.run(cmd, shell=True, cwd=R)
    print("=== exit", r.returncode, flush=True)
    # keep only small result files in the kernel output; model weights are dropped
    for dp, dn, fn in os.walk(R + "/outputs"):
        for x in fn:
            if x.endswith(".pt"):
                os.remove(os.path.join(dp, x))
shutil.copytree(R + "/outputs", "/kaggle/working/results", dirs_exist_ok=True)
shutil.rmtree(R)
print("DONE total_min", round((time.time() - t0) / 60, 1))
'''
os.makedirs(outdir, exist_ok=True)
open(os.path.join(outdir, "script.py"), "w", encoding="utf-8").write(script)
meta = {"id": f"ahmadishamul/{name}", "title": name, "code_file": "script.py",
        "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true",
        "enable_internet": "true", "dataset_sources": [], "competition_sources": ["severstal-steel-defect-detection"],
        "kernel_sources": []}
json.dump(meta, open(os.path.join(outdir, "kernel-metadata.json"), "w"), indent=2)
print("built", outdir, len(script), "bytes")

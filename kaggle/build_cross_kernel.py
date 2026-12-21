"""Build a Kaggle script kernel for src/cross_inclusion.py (NEU-DET + GC10-DET mounted as Kaggle datasets).
usage: python kaggle/build_cross_kernel.py <name> <outdir> [kaggle_username]  (or set KAGGLE_USERNAME)
"""
import base64
import glob as _g
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name, outdir = sys.argv[1:3]
user = sys.argv[3] if len(sys.argv) > 3 else os.environ["KAGGLE_USERNAME"]
blob = base64.b64encode(open(os.path.join(ROOT, "src/cross_inclusion.py"), "rb").read()).decode()
script = f'''import base64, glob, os, subprocess, sys, shutil
open("cross_inclusion.py", "wb").write(base64.b64decode("{blob}"))
neu = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/NEU-DET/train/images", recursive=True)[0]))
gcx = glob.glob("/kaggle/input/**/lable", recursive=True)[0]
gc = os.path.dirname(gcx)
print("neu", neu, "gc10", gc, flush=True)
os.makedirs("/kaggle/working/results", exist_ok=True)
r = subprocess.run([sys.executable, "cross_inclusion.py", "--neu", neu, "--gc10", gc, "--out", "/kaggle/working/results"])
print("exit", r.returncode)
'''
os.makedirs(outdir, exist_ok=True)
open(os.path.join(outdir, "script.py"), "w", encoding="utf-8").write(script)
meta = {"id": f"{user}/{name}", "title": name, "code_file": "script.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "dataset_sources": ["alex000kim/gc10det", "kaustubhdikshit/neu-surface-defect-database"],
        "competition_sources": [], "kernel_sources": []}
json.dump(meta, open(os.path.join(outdir, "kernel-metadata.json"), "w"), indent=2)
print("built", outdir)

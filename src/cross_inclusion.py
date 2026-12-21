"""Cross-dataset probe: 'inclusion vs everything else' on NEU-DET and GC10-DET.

Only 'inclusion' exists in both datasets (see outputs/cross_dataset/data_audit.json), so the
only honest shared task is a binary image label: positive = inclusion present.
  NEU-DET : positive = image of folder 'inclusion' (one class per image).
  GC10-DET: positive = XML has at least one '7_yiwu' box (yiwu = foreign matter, paper name 'inclusion').
            Images with no XML are dropped. Split is grouped by the coil token in the file name.
The negatives are NOT the same defects in the two sets (different 'rest' classes). Read the results as a
domain-shift probe, not as a score on a common defect set.

Protocol: train on A (train split), pick the epoch and the decision threshold on A's validation split only,
then score the test split of A (in-domain) and of B (cross). 3 seeds. Metrics: ROC AUC, average
precision (AP), F1 of the positive class at the validation threshold. Prevalence is reported, since AP depends on it.

usage: python src/cross_inclusion.py --neu <NEU-DET root> --gc10 <gc10 root> --out <dir> [--seeds 0 1 2] [--splits-only]
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

SIZE = 256
SPLIT_SEED = 0  # fixed data split; training seeds differ


def split_idx(n_items, groups, y, rng):
    """70/15/15 split. groups: list of group ids (unique per image if no grouping)."""
    ug = sorted(set(groups))
    rng.shuffle(ug)
    gcount = {g: 0 for g in ug}
    for g in groups:
        gcount[g] += 1
    tot, acc, assign = n_items, 0, {}
    for g in ug:
        frac = acc / tot
        assign[g] = "train" if frac < 0.70 else ("val" if frac < 0.85 else "test")
        acc += gcount[g]
    return np.array([assign[g] for g in groups])


def neu_list(root):
    items = []
    for sp in ("train", "validation"):
        base = f"{root}/{sp}/images"
        for cls in sorted(os.listdir(base)):
            for f in sorted(os.listdir(f"{base}/{cls}")):
                items.append((f"{base}/{cls}/{f}", f"{cls}/{f}", int(cls == "inclusion")))
    return items


def gc10_list(root):
    items = []
    for x in sorted(os.listdir(f"{root}/lable")):
        r = ET.parse(f"{root}/lable/{x}").getroot()
        folder = r.findtext("folder")
        fn = r.findtext("filename")
        p = f"{root}/{folder}/{fn}"
        if not os.path.exists(p):
            continue
        pos = int(any((o.findtext("name") or "") == "7_yiwu" for o in r.findall("object")))
        items.append((p, f"{folder}/{fn}", pos))
    return items


def build(name, items, group_fn):
    rng = np.random.RandomState(SPLIT_SEED)
    ids = [i[1] for i in items]
    y = np.array([i[2] for i in items])
    groups = [group_fn(i) for i in ids]
    if name == "neu":  # no coil info: stratify by class folder via per-class split
        sp = np.empty(len(items), dtype=object)
        cls = np.array([i.split("/")[0] for i in ids])
        for c in sorted(set(cls)):
            idx = np.where(cls == c)[0]
            sp[idx] = split_idx(len(idx), [ids[j] for j in idx], y[idx], rng)
    else:
        sp = split_idx(len(items), groups, y, rng)
    return ids, y, sp


def load(paths):
    out = np.zeros((len(paths), SIZE, SIZE), np.uint8)
    for k, p in enumerate(paths):
        with Image.open(p) as im:
            out[k] = np.asarray(im.convert("L").resize((SIZE, SIZE), Image.BILINEAR))
    return out


def metrics(y, s, thr):
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    return {"auc": float(roc_auc_score(y, s)), "ap": float(average_precision_score(y, s)),
            "f1": float(f1_score(y, s >= thr, zero_division=0)), "n": int(len(y)),
            "n_pos": int(y.sum()), "prevalence": float(y.mean())}


def best_thr(y, s):
    from sklearn.metrics import f1_score
    cands = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    f = [f1_score(y, s >= t, zero_division=0) for t in cands]
    return float(cands[int(np.argmax(f))])


def run(args):
    import torch
    import torch.nn as nn
    import torchvision
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sets = {}
    for name, items, gf in (("neu", neu_list(args.neu), lambda i: i),
                            ("gc10", gc10_list(args.gc10), lambda i: i.split("/")[1].split("_")[2])):
        ids, y, sp = build(name, items, gf)
        X = load([i[0] for i in items])
        sets[name] = {"ids": ids, "y": y, "sp": sp, "X": X}
    mean, std = 0.449, 0.226

    def tens(X):
        t = torch.from_numpy(X).float().div(255).sub(mean).div(std)
        return t[:, None].repeat(1, 3, 1, 1)

    def predict(m, X):
        m.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 128):
                out.append(torch.sigmoid(m(tens(X[i:i + 128]).to(dev)).squeeze(1)).cpu().numpy())
        return np.concatenate(out)

    results = {}
    for seed in args.seeds:
        for A in ("neu", "gc10"):
            torch.manual_seed(seed)
            np.random.seed(seed)
            d = sets[A]
            tr, va = d["sp"] == "train", d["sp"] == "val"
            Xtr, ytr, Xva, yva = d["X"][tr], d["y"][tr], d["X"][va], d["y"][va]
            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            m.fc = nn.Linear(512, 1)
            m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
            pw = torch.tensor((1 - ytr.mean()) / ytr.mean(), device=dev).float()
            lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
            best, best_state = -1, None
            for ep in range(args.epochs):
                m.train()
                perm = np.random.permutation(len(Xtr))
                for i in range(0, len(perm), 32):
                    b = perm[i:i + 32]
                    xb = Xtr[b].copy()
                    if np.random.rand() < 0.5:
                        xb = xb[:, :, ::-1].copy()
                    if np.random.rand() < 0.5:
                        xb = xb[:, ::-1, :].copy()
                    xb = tens(xb).to(dev)
                    yb = torch.from_numpy(ytr[b]).float().to(dev)
                    opt.zero_grad()
                    lossf(m(xb).squeeze(1), yb).backward()
                    opt.step()
                from sklearn.metrics import roc_auc_score
                a = roc_auc_score(yva, predict(m, Xva))
                if a > best:
                    best, best_state, best_ep = a, {k: v.clone() for k, v in m.state_dict().items()}, ep
            m.load_state_dict(best_state)
            thr = best_thr(yva, predict(m, Xva))
            rec = {"val_auc": float(best), "epoch": int(best_ep), "thr": thr}
            for B in ("neu", "gc10"):
                te = sets[B]["sp"] == "test"
                rec[f"test_{B}"] = metrics(sets[B]["y"][te], predict(m, sets[B]["X"][te]), thr)
            results[f"train_{A}_seed{seed}"] = rec
            print(A, seed, json.dumps(rec), flush=True)
            del m
            torch.cuda.empty_cache()
    json.dump(results, open(f"{args.out}/cross_inclusion_runs.json", "w"), indent=1)
    summ = {}
    for A in ("neu", "gc10"):
        for B in ("neu", "gc10"):
            r = [results[f"train_{A}_seed{s}"][f"test_{B}"] for s in args.seeds]
            summ[f"train_{A}__test_{B}"] = {k: {"mean": float(np.mean([x[k] for x in r])),
                                                "std": float(np.std([x[k] for x in r], ddof=1))}
                                            for k in ("auc", "ap", "f1")}
            summ[f"train_{A}__test_{B}"]["n_test"] = r[0]["n"]
            summ[f"train_{A}__test_{B}"]["prevalence"] = r[0]["prevalence"]
    json.dump(summ, open(f"{args.out}/cross_inclusion_summary.json", "w"), indent=1)


def save_splits(args):
    out = {}
    for name, items, gf in (("neu", neu_list(args.neu), lambda i: i),
                            ("gc10", gc10_list(args.gc10), lambda i: i.split("/")[1].split("_")[2])):
        ids, y, sp = build(name, items, gf)
        out[name] = {s: {"n": int((sp == s).sum()), "n_pos": int(y[sp == s].sum()),
                         "ids": [i for i, t in zip(ids, sp) if t == s]} for s in ("train", "val", "test")}
        if name == "gc10":
            tok = {s: {i.split("/")[1].split("_")[2] for i, t in zip(ids, sp) if t == s} for s in ("train", "val", "test")}
            out[name]["token_overlap"] = {"train_val": len(tok["train"] & tok["val"]),
                                          "train_test": len(tok["train"] & tok["test"]),
                                          "val_test": len(tok["val"] & tok["test"])}
    json.dump(out, open(f"{args.out}/cross_inclusion_split.json", "w"))
    for k, v in out.items():
        print(k, {s: (v[s]["n"], v[s]["n_pos"]) for s in ("train", "val", "test")}, v.get("token_overlap"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--neu", required=True)
    ap.add_argument("--gc10", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--splits-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    save_splits(a)
    if not a.splits_only:
        run(a)

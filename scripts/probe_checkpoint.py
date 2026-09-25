"""Score a checkpoint on HCP-YA cognition under the windowed protocol.

    python scripts/probe_checkpoint.py --ckpt <run>/checkpoint_step<N>.pth \
        --out results/pretrain_probes

Reads $FCPOWER_DATA/hcp_windows/: hcp_ya_cognition_450.zarr holds every
subject's 200-volume (144 s) windows at Schaefer-450, meta_{train,test}.csv
carry subject, label, Family_ID and the window's row (stride_idx). Window
embeddings are averaged per subject, never per family, and scored with the
linear-kernel ridge on 20x10 family-aware folds. Writes
<out>/<run>_step<N>.json and caches the embeddings under <out>/features/ for
scripts/select_step.py.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fcpower.encoder import load_checkpoint  # noqa: E402

H = f"{os.environ.get('FCPOWER_DATA', 'data')}/hcp_windows"
Z = f"{H}/hcp_ya_cognition_450.zarr"


def load_meta():
    parts = []
    for split in ("train", "test"):
        d = pd.read_csv(f"{H}/meta_{split}.csv")
        d["_split"] = split
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def encode(model, dev, meta, batch=None):
    batch = batch or int(os.environ.get("PROBE_BATCH", 32))
    root = zarr.open(Z, mode="r")
    feats, subs = [], []
    for split in ("train", "test"):
        arr = root[f"hcp_ya_cognition_450_{split}_raw"]
        m = meta[meta["_split"] == split]
        for sub, g in m.groupby("subject", sort=True):
            # stride_idx is the row in the zarr; window_index only counts a
            # window's position within its own subject (0..23), so indexing with
            # it hands every subject the same first rows and the probe reads as
            # chance rather than as broken.
            idx = np.sort(g["stride_idx"].to_numpy())
            idx = idx[(idx >= 0) & (idx < arr.shape[0])]
            if len(idx) == 0:
                continue
            embs = []
            with torch.no_grad():
                for i in range(0, len(idx), batch):
                    w = np.asarray(arr[idx[i:i + batch]], dtype=np.float32)
                    x = torch.from_numpy(w).to(dev)
                    with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                        embs.append(model(x).float().cpu())
            feats.append(torch.cat(embs).mean(0).numpy())   # per subject
            subs.append(str(sub))
    return np.stack(feats), np.array(subs)


def linkern(X):
    Xz = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-8)
    return (Xz @ Xz.T) / Xz.shape[1]


def folds(groups, k, seed):
    rng = np.random.RandomState(seed)
    uf = np.array(sorted(set(groups))); rng.shuffle(uf)
    m = {g: i % k for i, g in enumerate(uf)}
    return np.array([m[g] for g in groups])


def krr(K, y, groups, reps=20, k=10, ridges=(1e-2, 1e-1, 1, 10, 100)):
    yz = (y - y.mean()) / (y.std() + 1e-8)
    pool, per = [], []
    for rep in range(reps):
        fa = folds(groups, k, rep); pred = np.full(len(y), np.nan)
        for f in range(k):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0:
                continue
            itr, iva = tr[: int(0.8 * len(tr))], tr[int(0.8 * len(tr)):]
            best = (1e9, ridges[0])
            for lam in ridges:
                al = np.linalg.solve(K[np.ix_(itr, itr)] + lam * np.eye(len(itr)), yz[itr])
                e = np.mean((K[np.ix_(iva, itr)] @ al - yz[iva]) ** 2)
                if e < best[0]:
                    best = (e, lam)
            al = np.linalg.solve(K[np.ix_(tr, tr)] + best[1] * np.eye(len(tr)), yz[tr])
            p = K[np.ix_(te, tr)] @ al; pred[te] = p
            if len(te) > 2 and np.std(p) > 1e-9:
                per.append(float(np.corrcoef(p, yz[te])[0, 1]))
        m = ~np.isnan(pred)
        pool.append(float(np.corrcoef(pred[m], yz[m])[0, 1]))
    return float(np.mean(pool)), float(np.std(per))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and os.environ.get("PROBE_MEM_FRACTION"):
        # training holds most of the card; take a slice and fail fast
        torch.cuda.set_per_process_memory_fraction(
            float(os.environ["PROBE_MEM_FRACTION"]))
    d = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = load_checkpoint(a.ckpt, device=dev)
    n_rois = model.n_rois

    meta = load_meta()
    X, subs = encode(model, dev, meta)
    per_sub = meta.drop_duplicates("subject").set_index("subject")
    keep = [i for i, s in enumerate(subs) if int(s) in per_sub.index]
    X = X[keep]; subs = subs[keep]
    y = np.array([float(per_sub.loc[int(s), "label"]) for s in subs])
    groups = np.array([str(per_sub.loc[int(s), "Family_ID"]) for s in subs])

    if len(np.unique(np.round(X, 6), axis=0)) < 0.9 * len(X):
        sys.exit("encoded features are largely duplicated across subjects; "
                 "the window index is wrong")
    r, sd = krr(linkern(X), y, groups)
    res = {"ckpt": a.ckpt, "step": d.get("step"), "loss": d.get("loss"),
           "n": len(subs), "n_rois": n_rois, "dim": int(X.shape[1]),
           "cognition_r": r, "std": sd}
    print(json.dumps(res), flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        run = os.path.basename(os.path.dirname(a.ckpt))
        with open(os.path.join(a.out, f"{run}_step{res['step']}.json"), "w") as fh:
            json.dump(res, fh)
        cache = os.path.join(a.out, "features")
        os.makedirs(cache, exist_ok=True)
        np.savez_compressed(os.path.join(cache, f"{run}_step{res['step']}.npz"),
                            X=X.astype(np.float32), subjects=subs,
                            y=y, groups=groups)


if __name__ == "__main__":
    main()

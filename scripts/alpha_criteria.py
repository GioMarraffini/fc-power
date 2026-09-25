"""Does any criterion other than cross-validated r pick alpha = 0.35?

Three curves over the exponent, on HCP-YA Schaefer-400:

  1. Centred kernel-target alignment (Cortes et al. 2012) between the
     subject-by-subject correlation kernel of vec(FC^alpha) and the cognitive
     composite. Label-aware but fit-free: no ridge, no penalty selection.
     Computed inside training folds only, then averaged, so it never sees the
     folds it would be credited for.
  2. Split-half kernel reliability. Build the kernel from each half of the
     recording and correlate the two sets of off-diagonal entries. Entirely
     label-free.
  3. Heat-trace effective rank PR(alpha) = Z(alpha)^2 / Z(2 alpha), with
     Z(t) = sum_i lambda_i^t. Descriptive only, to show where each criterion
     sits, not offered as a selection rule.

Each subject's correlation matrix is eigendecomposed once and reused across the
whole grid, so the curves are exactly comparable and the cost is one pass.
"""
from __future__ import annotations
import json, os, sys

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fcpower.readout import outer_folds

from fcpower.cohorts import data_root
ROOT = str(data_root() / "hcp_cognition")
TS = f"{ROOT}/parcellated/schaefer400"
OUT = str(Path(__file__).resolve().parents[1] / "results" / "alpha_criteria.json")
ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60,
          0.75, 0.90, 1.00]
REPS, K = 20, 10
P = 400
IU = np.triu_indices(P, 1)
SQRT2 = np.sqrt(2.0)


def eig_of(ts):
    z = (ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-8)
    C = np.nan_to_num(np.corrcoef(z))
    w, V = np.linalg.eigh(C)
    return np.clip(w, 1e-8, None), V


def vec_pow(w, V, alpha):
    C = (V * w ** alpha) @ V.T
    return (C[IU] * SQRT2).astype(np.float32)


def corr_kernel(X):
    Xc = X - X.mean(1, keepdims=True)
    Xc /= np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12
    return Xc @ Xc.T


def centred_alignment(Kmat, y):
    """<Kc, yc yc'> / (||Kc|| ||yc yc'||), both centred."""
    n = len(y)
    H = np.eye(n) - np.ones((n, n)) / n
    Kc = H @ Kmat @ H
    yc = y - y.mean()
    T = np.outer(yc, yc)
    Tc = H @ T @ H
    den = np.linalg.norm(Kc) * np.linalg.norm(Tc)
    return float((Kc * Tc).sum() / den) if den > 0 else float("nan")


def main():
    fam = {str(r["participant_id"]).split(".")[0]: str(r["Family_ID"])
           for _, r in pd.read_csv(f"{ROOT}/family_ids.csv").iterrows()}
    tgt = {}
    for sp in ("train", "test"):
        for _, r in pd.read_csv(f"{ROOT}/{sp}/cognition_scores.csv").iterrows():
            tgt[str(r["participant_id"]).split(".")[0]] = float(r["cognition_factor"])
    sids = sorted(s for s in tgt if s in fam and any(
        os.path.exists(f"{TS}/{sp}/{s}_schaefer400.npy") for sp in ("train", "test")))
    y = np.array([tgt[s] for s in sids])
    groups = np.array([fam[s] for s in sids])
    print(f"[alpha] {len(sids)} subjects", flush=True)

    # one eigendecomposition per subject for the full recording and each half
    eig_full, eig_h1, eig_h2 = [], [], []
    for i, s in enumerate(sids):
        p = next(q for q in (f"{TS}/{sp}/{s}_schaefer400.npy"
                             for sp in ("train", "test")) if os.path.exists(q))
        ts = np.load(p).astype(np.float64)
        if ts.shape[0] != P:
            ts = ts.T
        T = ts.shape[1]
        eig_full.append(eig_of(ts))
        eig_h1.append(eig_of(ts[:, : T // 2]))
        eig_h2.append(eig_of(ts[:, T // 2:]))
        if (i + 1) % 200 == 0:
            print(f"  eig {i+1}/{len(sids)}", flush=True)

    folds = [outer_folds(len(y), groups, rep, k=K) for rep in range(REPS)]
    res = {"alphas": ALPHAS, "n": len(sids), "alignment": [], "alignment_std": [],
           "split_half_kernel_r": [], "effective_rank": []}

    for a in ALPHAS:
        X = np.stack([vec_pow(w, V, a) for w, V in eig_full])
        Kmat = corr_kernel(X.astype(np.float64))

        # 1. alignment inside training folds only
        vals = []
        for rep in range(REPS):
            for test in folds[rep]:
                tr = np.setdiff1d(np.arange(len(y)), test)
                vals.append(centred_alignment(Kmat[np.ix_(tr, tr)], y[tr]))
        vals = np.asarray([v for v in vals if np.isfinite(v)])

        # 2. split-half kernel reliability, no labels
        K1 = corr_kernel(np.stack([vec_pow(w, V, a) for w, V in eig_h1]).astype(np.float64))
        K2 = corr_kernel(np.stack([vec_pow(w, V, a) for w, V in eig_h2]).astype(np.float64))
        off = ~np.eye(len(y), dtype=bool)
        rel = float(np.corrcoef(K1[off], K2[off])[0, 1])

        # 3. heat-trace effective rank, descriptive
        pr = float(np.mean([(np.sum(w ** a) ** 2) / np.sum(w ** (2 * a))
                            for w, _ in eig_full]))

        res["alignment"].append(float(vals.mean()))
        res["alignment_std"].append(float(vals.std()))
        res["split_half_kernel_r"].append(rel)
        res["effective_rank"].append(pr)
        print(f"  alpha={a:.2f}  alignment {vals.mean():.4f}  "
              f"split-half {rel:.4f}  eff.rank {pr:.1f}", flush=True)

    for k in ("alignment", "split_half_kernel_r"):
        i = int(np.argmax(res[k]))
        res[f"argmax_{k}"] = ALPHAS[i]
        print(f"[peak] {k}: alpha = {ALPHAS[i]}", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()

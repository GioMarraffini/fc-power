"""Extra Table 1 rows: any full-length parcellation, same protocol as Table 1.

Correlation-kernel KRR, penalty chosen by inner 5-fold, 20 x 10 outer folds,
family-aware on HCP-YA and subject-level on AOMIC. Per-fold r is saved for both
exponents so the paired Nadeau-Bengio test is computed the same way as the rest
of the table rather than re-derived from summary statistics.
"""
from __future__ import annotations
import argparse, glob, json, os, sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fcpower.readout import correlation_kernel, outer_folds, select_penalty, _fit
from fcpower.readout import nadeau_bengio

REPS, FOLDS = 20, 10
SQRT2 = np.sqrt(2.0)


def features(paths, alpha, n_rois=None):
    rows = []
    n = None
    for p in paths:
        ts = np.load(p).astype(np.float64)
        if n_rois is not None:
            if ts.shape[0] != n_rois:
                ts = ts.T
            assert ts.shape[0] == n_rois, f"{p}: no axis of length {n_rois}"
        elif ts.shape[0] > ts.shape[1]:
            ts = ts.T
        if n is None:
            n = ts.shape[0]
            iu = np.triu_indices(n, 1)
        z = (ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-8)
        C = np.nan_to_num(np.corrcoef(z))
        w, V = np.linalg.eigh(C)
        C = (V * np.clip(w, 1e-8, None) ** alpha) @ V.T
        rows.append((C[iu] * SQRT2).astype(np.float32))
    return np.stack(rows), n


def per_fold(K, y, groups):
    out = []
    for rep in range(REPS):
        for test in outer_folds(len(y), groups, rep, k=FOLDS):
            tr = np.setdiff1d(np.arange(len(y)), test)
            lam = select_penalty(K[np.ix_(tr, tr)], y[tr], rep=rep)
            a, b = _fit(K[np.ix_(tr, tr)], y[tr], lam, True)
            p = K[np.ix_(test, tr)] @ a + b
            out.append(float(np.corrcoef(p, y[test])[0, 1]) if p.std() > 1e-9 else 0.0)
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=["hcp", "aomic"], required=True)
    ap.add_argument("--name", required=True, help="row label, e.g. NextBrain-528")
    ap.add_argument("--glob", required=True, help="one pattern with {split}")
    ap.add_argument("--strip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=None, help="data root (else $FCPOWER_DATA)")
    ap.add_argument("--n-rois", type=int, default=None, help="number of parcels; required when a recording has fewer volumes than parcels")
    a = ap.parse_args()

    from fcpower.cohorts import data_root
    root = str(data_root(a.data) / ("hcp_cognition" if a.cohort == "hcp" else "aomic_cognition"))
    tgt = {}
    for sp in ("train", "test"):
        f = f"{root}/{sp}/cognition_scores.csv"
        for _, r in pd.read_csv(f).iterrows():
            tgt[str(r["participant_id"]).split(".")[0]] = float(r["cognition_factor"])
    fam = {}
    ff = f"{root}/family_ids.csv"
    if os.path.exists(ff):
        for _, r in pd.read_csv(ff).iterrows():
            fam[str(r["participant_id"]).split(".")[0]] = str(r["Family_ID"])

    paths = {}
    for sp in ("train", "test"):
        for p in glob.glob(a.glob.format(split=sp)):
            sid = os.path.basename(p).replace(a.strip, "")
            paths[sid] = p
    sids = sorted(s for s in paths if s in tgt)
    if fam:
        sids = [s for s in sids if s in fam]
    print(f"[{a.name}] {len(sids)} subjects", flush=True)
    y = np.array([tgt[s] for s in sids])
    groups = np.array([fam[s] for s in sids]) if fam else np.array(sids)
    files = [paths[s] for s in sids]

    res = {"name": a.name, "cohort": a.cohort, "n": len(sids)}
    folds = {}
    for alpha, tag in ((1.0, "alpha1"), (0.35, "alpha035")):
        X, nroi = features(files, alpha, a.n_rois)
        r = per_fold(correlation_kernel(X), y, groups)
        folds[tag] = r
        res[tag] = {"mean": float(r.mean()), "std": float(r.std())}
        res["n_parcels"] = int(nroi)
        print(f"  alpha={alpha}: {r.mean():.4f} +- {r.std():.4f}  ({nroi} parcels)", flush=True)
    d = folds["alpha035"] - folds["alpha1"]
    t, p, _ = nadeau_bengio(folds["alpha035"], folds["alpha1"])
    res["delta"] = float(d.mean()); res["p_nb"] = float(p)
    res["wins"] = int((d > 0).sum()); res["n_folds"] = int(len(d))
    print(f"  delta={d.mean():+.4f}  p_NB={p:.2e}  wins {int((d>0).sum())}/{len(d)}", flush=True)
    res["per_fold"] = {k: v.tolist() for k, v in folds.items()}
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()

"""Paired corrected resampled t-tests on the exact per-fold r of the AOMIC scorer (cognition)."""
import json, sys, os, glob
import numpy as np, pandas as pd
import score_aomic as R
from paths import VERIFY
from fcpower.readout import nadeau_bengio
OUT = f"{VERIFY}/paired_aomic.json"
NAMES = ("BrainMass", "Brain-Semantoks", "CKA-small", "CKA-big", "FC-144s", "FC^0.35-144s", "CKA-small-144s", "CKA-big-144s", "BrainLM-111M", "BrainHarmonix", "Brain-JEPA", "BrainLM-650M", "Brain-Semantoks-160s")

def krr_folds(K, y, groups, reps=R.NREPS_REG, folds=R.NFOLDS):
    yz = (y - y.mean()) / (y.std() + 1e-8); pool, per = [], []
    for rep in range(reps):
        fa = R._folds(groups, folds, rep); pred = np.full(len(y), np.nan)
        for f in range(folds):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0: continue
            itr, iva = tr[: int(0.8 * len(tr))], tr[int(0.8 * len(tr)):]
            best = (1e9, R.RIDGES[0])
            for lam in R.RIDGES:
                al = np.linalg.solve(K[np.ix_(itr, itr)] + lam * np.eye(len(itr)), yz[itr])
                e = np.mean((K[np.ix_(iva, itr)] @ al - yz[iva]) ** 2)
                if e < best[0]: best = (e, lam)
            al = np.linalg.solve(K[np.ix_(tr, tr)] + best[1] * np.eye(len(tr)), yz[tr])
            p = K[np.ix_(te, tr)] @ al; pred[te] = p
            per.append(float(np.corrcoef(p, yz[te])[0, 1]) if (len(te) > 2 and np.std(p) > 1e-9) else 0.0)
        m = ~np.isnan(pred); pool.append(float(np.corrcoef(pred[m], yz[m])[0, 1]))
    return np.array(per), float(np.mean(pool))

pt = pd.read_csv(R.PART, sep="\t").set_index("participant_id")
tgt = {}
for sp in ("train", "test"):
    f = f"{R.TS}/{sp}/cognition_scores.csv"
    if os.path.exists(f):
        for _, r in pd.read_csv(f).iterrows():
            tgt[str(r["participant_id"])] = float(r["cognition_factor"])
have_ts = {os.path.basename(q).replace("_schaefer400.npy", "") for sp in ("train", "test")
           for q in glob.glob(f"{R.TS}/parcellated/schaefer400/{sp}/*_schaefer400.npy")}
feats = {}
for name, path, key in R.FM:
    if not os.path.exists(path):
        print(f"[skip {name}] no {path}", flush=True); continue
    d = np.load(path, allow_pickle=True)
    sid = np.concatenate([d["train_subjects"], d["test_subjects"]]).astype(str)
    X = np.concatenate([np.asarray(d[f"train_{key}"]), np.asarray(d[f"test_{key}"])]).astype(np.float32)
    feats[name] = {s: X[i] for i, s in enumerate(sid)}
common = sorted(have_ts & set(tgt) & set(pt.index) & set.intersection(*[set(v) for v in feats.values()]))
print(f"[aomic] common cohort n={len(common)}", flush=True)
y = np.array([tgt[s] for s in common]); groups = np.array(common)
reps = {"FC": R.fc_features(common, 1.0), "FC^0.35": R.fc_features(common, 0.35)}
for n in NAMES:
    if n in feats: reps[n] = np.stack([feats[n][s] for s in common])
per, pooled = {}, {}
for nm, X in reps.items():
    K = R.linkern(np.asarray(X, np.float32))
    per[nm], pooled[nm] = krr_folds(K, y, groups)
    print(f"  {nm:18s} pool={pooled[nm]:.4f} fold={per[nm].mean():.4f} +/- {per[nm].std():.4f}", flush=True)
from paired import nb_tests
res = nb_tests(per, 1.0 / 9.0)
json.dump({"n": len(common), "pooled": pooled, "fold_mean": {k: float(v.mean()) for k, v in per.items()}, "fold_std": {k: float(v.std()) for k, v in per.items()},
           "per_fold": {k: v.tolist() for k, v in per.items()}, "tests": res}, open(OUT, "w"), indent=1)

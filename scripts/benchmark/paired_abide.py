"""Per-fold autism AUC of the ABIDE scorer on the all-model cohort, paired tests."""
import sys, os, glob
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
import score_abide as R
from paths import VERIFY
from paired import nb_tests, dump
OUT = f"{VERIFY}/paired_abide.json"
NAMES = ["FC", "FC^0.35", "CKA-big", "CKA-small", "Brain-Semantoks", "BrainMass", "FC-144s", "FC^0.35-144s", "BrainLM", "BrainHarmonix", "Brain-JEPA", "BrainLM-650M", "CKA-small-144s", "CKA-big-144s", "Brain-Semantoks-160s"]
ALIAS = {"BrainLM": "BrainLM-111M"}

def clf_folds(K, y, site, reps=R.NREPS, folds=R.NFOLDS):
    f_auc = []
    for rep in range(reps):
        fa = R._folds(site, folds, rep)
        for f in range(folds):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0 or len(set(y[tr])) < 2: continue
            m = SVC(kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr]); d = m.decision_function(K[np.ix_(te, tr)])
            if len(set(y[te])) > 1: f_auc.append(roc_auc_score(y[te], d))
    return np.array(f_auc)

lab = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R.D}/abide/labels_chunk*.csv")], ignore_index=True).drop_duplicates("file_id").set_index("file_id")
cohort_names = R.CONFIGS["n158_ours"]
fmaps = {}
for n in set(cohort_names) | set(NAMES):
    try: fmaps[n] = R.featmap(n)
    except Exception as e: print(f"[skip {n}] {e}", flush=True)
common = set(lab.index)
for n in cohort_names:
    if n in fmaps: common &= set(fmaps[n])
common = sorted(common)
dx = np.array([int(lab.loc[s, "dx"]) for s in common]); site = np.array([str(lab.loc[s, "site"]) for s in common])
print(f"[abide] n={len(common)} sites={len(set(site))}", flush=True)
out = {"n": len(common), "autism": {"per_fold": {}, "mean": {}}}
for n in NAMES:
    if n not in fmaps: continue
    X = np.stack([fmaps[n][s] for s in common]).astype(np.float32); K = R.linkern(X); a = ALIAS.get(n, n)
    fa_ = clf_folds(K, dx, site); out["autism"]["per_fold"][a] = fa_.tolist(); out["autism"]["mean"][a] = float(fa_.mean())
    print(f"  {a:18s} AUC fold-mean={fa_.mean():.4f}+/-{fa_.std():.4f} ({len(fa_)} folds)", flush=True)
out["autism"]["tests"] = nb_tests(out["autism"]["per_fold"], 1.0 / 4.0)
dump(OUT, out)

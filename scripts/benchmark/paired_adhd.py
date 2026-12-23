"""Per-fold ADHD AUC of the ADHD scorer on the shared subjects of the scorable encoders, paired tests."""
import sys, os
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
import score_adhd as R
from paths import VERIFY
from paired import nb_tests, dump
OUT = f"{VERIFY}/paired_adhd.json"
NAMES = ["FC^0.35", "FC", "CKA-small", "CKA-big", "Brain-Semantoks", "Brain-JEPA", "BrainLM-111M", "BrainLM-650M", "FC-144s", "FC^0.35-144s", "CKA-small-144s", "CKA-big-144s", "Brain-Semantoks-160s"]

def clf_folds(K, y, site, reps=R.NREPS, folds=R.NFOLDS):
    f_auc = []
    for rep in range(reps):
        fa = R._folds(site, folds, rep)
        for f in range(min(folds, len(set(site)))):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0 or len(set(y[tr])) < 2: continue
            m = SVC(kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr]); d = m.decision_function(K[np.ix_(te, tr)])
            if len(set(y[te])) > 1: f_auc.append(roc_auc_score(y[te], d))
    return np.array(f_auc)

lab = pd.read_csv(f"{R.D}/adhd/labels.csv").drop_duplicates("file_id").set_index("file_id")
fm = {n: R.featmap(n) for n in NAMES}
common = set(lab.index)
for n in NAMES: common &= set(fm[n])
common = sorted(common)
dx = np.array([int(lab.loc[s, "dx"]) for s in common]); site = np.array([str(lab.loc[s, "site"]) for s in common])
print(f"[adhd] n={len(common)} sites={len(set(site))}", flush=True)
out = {"n": len(common), "adhd": {"per_fold": {}, "mean": {}}}
for n in NAMES:
    X = np.stack([fm[n][s] for s in common]).astype(np.float32); K = R.linkern(X)
    fa_ = clf_folds(K, dx, site); out["adhd"]["per_fold"][n] = fa_.tolist(); out["adhd"]["mean"][n] = float(fa_.mean())
    print(f"  {n:18s} AUC fold-mean={fa_.mean():.4f}+/-{fa_.std():.4f} ({len(fa_)} folds)", flush=True)
out["adhd"]["tests"] = nb_tests(out["adhd"]["per_fold"], 1.0)
dump(OUT, out)

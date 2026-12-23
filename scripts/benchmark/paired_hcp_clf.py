"""Per-fold sex and age AUC of the Table 2 scorer on HCP-YA, paired tests."""
import sys, os
import numpy as np, pandas as pd
from sklearn.svm import SVC
import score_hcp as R
from paths import VERIFY
from paired import nb_tests, dump
OUT = f"{VERIFY}/paired_hcp_clf.json"
NAMES = ("FC^0.35", "FC", "CKA-big-full", "CKA-small-full", "Brain-Semantoks", "BrainMass", "FC^0.35-144s", "FC-144s", "CKA-small-144s", "CKA-big-144s", "Brain-Semantoks-160s", "BrainHarmony-17n", "BrainLM-111M", "Brain-JEPA", "BrainLM-650M")
ALIAS = {"CKA-big-full": "CKA-big", "CKA-small-full": "CKA-small", "BrainHarmony-17n": "BrainHarmonix"}

def svm_folds(K, yc, groups, reps=R.NREPS_CLF, folds=R.NFOLDS):
    classes = sorted(set(yc)); nC = len(classes); cmap = {c: j for j, c in enumerate(classes)}
    fold_auc, pool_auc = [], []
    for rep in range(reps):
        fa = R._folds(groups, folds, 1000 + rep)
        pred = np.full(len(yc), -1); score = np.zeros((len(yc), nC))
        for f in range(folds):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0 or len(set(yc[tr])) < 2: continue
            clf = SVC(kernel="precomputed", decision_function_shape="ovr").fit(K[np.ix_(tr, tr)], yc[tr])
            pred[te] = clf.predict(K[np.ix_(te, tr)]); df = clf.decision_function(K[np.ix_(te, tr)])
            if nC == 2: score[te, 1] = df; score[te, 0] = -df
            else:
                for j, c in enumerate(clf.classes_): score[te, cmap[c]] = df[:, j]
            a = R._macro_ovr_auc(yc[te], score[te], nC); fold_auc.append(a if not np.isnan(a) else 0.5)
        m = pred >= 0; pool_auc.append(R._macro_ovr_auc(yc[m], score[m], nC))
    return np.array(fold_auc), float(np.nanmean(pool_auc))

fam = {str(r["participant_id"]).split(".")[0]: str(r["Family_ID"]) for _, r in pd.read_csv(f"{R.HCP}/family_ids.csv").iterrows()}
enc = {nm: (k, p, ky) for nm, k, p, ky in R.ENCODERS if nm in NAMES and os.path.exists(p)}
print("no feature file:", sorted(set(NAMES) - set(enc)), flush=True)
common = set(fam)
for nm, (k, p, ky) in enc.items(): common &= set(R._subjects(k, p, ky))
common = sorted(common); g = np.array([fam[s] for s in common])
demo = pd.read_csv(R.DEMO); demo["Subject"] = demo["Subject"].astype(str)
gender = dict(zip(demo["Subject"], demo["Gender"])); ageyr = dict(zip(demo["Subject"], pd.to_numeric(demo["Age_in_Yrs"], errors="coerce")))
sex = np.array([{"M": 0, "F": 1}.get(gender.get(s), -1) for s in common]); vs = np.where(sex >= 0)[0]
agev = np.array([ageyr.get(s, np.nan) for s in common]); va = np.where(~np.isnan(agev))[0]
ya = np.asarray(pd.qcut(agev[va], 4, labels=False, duplicates="drop"))
print(f"{len(common)} subjects, sex {len(vs)}, age {len(va)}", flush=True)
out = {"n": len(common), "sex": {"per_fold": {}, "pooled": {}}, "age": {"per_fold": {}, "pooled": {}}}
for nm, (k, p, ky) in enc.items():
    fm = R._featmap(k, p, ky); X = np.stack([fm[s] for s in common]).astype(np.float32); K = R.linkern(X)
    a = ALIAS.get(nm, nm)
    fs, ps = svm_folds(K[np.ix_(vs, vs)], sex[vs], g[vs]); fa_, pa = svm_folds(K[np.ix_(va, va)], ya, g[va])
    out["sex"]["per_fold"][a] = fs.tolist(); out["sex"]["pooled"][a] = ps
    out["age"]["per_fold"][a] = fa_.tolist(); out["age"]["pooled"][a] = pa
    print(f"  {a:22s} sex pool={ps:.4f} fold={fs.mean():.4f}+/-{fs.std():.4f}   age pool={pa:.4f} fold={fa_.mean():.4f}+/-{fa_.std():.4f}", flush=True)
for t in ("sex", "age"):
    print(f"== {t}", flush=True); out[t]["tests"] = nb_tests(out[t]["per_fold"], 1.0 / 9.0)
dump(OUT, out)

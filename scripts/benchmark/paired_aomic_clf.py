"""Per-fold sex and age AUC of the AOMIC scorer, paired tests."""
import sys, os, glob
import numpy as np, pandas as pd
from sklearn.svm import SVC
import score_aomic as R
from paths import VERIFY
from paired import nb_tests, dump
OUT = f"{VERIFY}/paired_aomic_clf.json"
NAMES = ("BrainMass", "Brain-Semantoks", "CKA-small", "CKA-big", "FC-144s", "FC^0.35-144s", "CKA-small-144s", "CKA-big-144s", "BrainLM-111M", "BrainHarmonix", "Brain-JEPA", "BrainLM-650M", "Brain-Semantoks-160s")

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

pt = pd.read_csv(R.PART, sep="\t").set_index("participant_id")
tgt = {}
for sp in ("train", "test"):
    f = f"{R.TS}/{sp}/cognition_scores.csv"
    if os.path.exists(f):
        for _, r in pd.read_csv(f).iterrows(): tgt[str(r["participant_id"])] = float(r["cognition_factor"])
have_ts = {os.path.basename(q).replace("_schaefer400.npy", "") for sp in ("train", "test") for q in glob.glob(f"{R.TS}/parcellated/schaefer400/{sp}/*_schaefer400.npy")}
feats = {}
for name, path, key in R.FM:
    if not os.path.exists(path): print(f"[skip {name}]", flush=True); continue
    d = np.load(path, allow_pickle=True); sid = np.concatenate([d["train_subjects"], d["test_subjects"]]).astype(str)
    X = np.concatenate([np.asarray(d[f"train_{key}"]), np.asarray(d[f"test_{key}"])]).astype(np.float32); feats[name] = {s: X[i] for i, s in enumerate(sid)}
common = sorted(have_ts & set(tgt) & set(pt.index) & set.intersection(*[set(v) for v in feats.values()]))
sex = np.array([0 if str(pt.loc[s, "sex"]).startswith("m") else 1 for s in common]); age = np.array([float(pt.loc[s, "age"]) for s in common])
age4 = np.digitize(age, np.quantile(age, [0.25, 0.5, 0.75])); groups = np.array(common)
print(f"[aomic] n={len(common)}", flush=True)
reps = {"FC": R.fc_features(common, 1.0), "FC^0.35": R.fc_features(common, 0.35)}
for n in NAMES:
    if n in feats: reps[n] = np.stack([feats[n][s] for s in common])
out = {"n": len(common), "sex": {"per_fold": {}, "pooled": {}}, "age": {"per_fold": {}, "pooled": {}}}
for nm, X in reps.items():
    K = R.linkern(np.asarray(X, np.float32))
    fs, ps = svm_folds(K, sex, groups); fa_, pa = svm_folds(K, age4, groups)
    out["sex"]["per_fold"][nm] = fs.tolist(); out["sex"]["pooled"][nm] = ps; out["age"]["per_fold"][nm] = fa_.tolist(); out["age"]["pooled"][nm] = pa
    print(f"  {nm:18s} sex pool={ps:.4f} fold={fs.mean():.4f}   age pool={pa:.4f} fold={fa_.mean():.4f}", flush=True)
for t in ("sex", "age"):
    print(f"== {t}", flush=True); out[t]["tests"] = nb_tests(out[t]["per_fold"], 1.0 / 9.0)
dump(OUT, out)

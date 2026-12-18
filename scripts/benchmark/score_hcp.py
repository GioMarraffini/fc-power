"""Table 2, HCP-YA columns: one encoder per task through the frozen linear probe.

Linear kernel on z-scored features, kernel ridge for the continuous targets and
an SVC for the categorical ones. Regression uses 20x10 family-aware folds,
classification 10x10. The point estimate is the pooled out-of-fold metric
averaged over repetitions; the std is over the per-fold values.

    python scripts/benchmark/score_hcp.py --idx <i>      # ENCODERS[i]

Writes results/benchmark/hcp_<idx>_<encoder>.json with, per target:
  reg: r_pool, r_fold_mean, r_fold_std, n_folds
  clf: bacc_pool, auc_pool, *_fold_mean, *_fold_std
The common cohort (the intersection of every encoder's subjects) is recomputed
identically in every task, so the table is internally consistent.
BENCH_SCH400=1 scores the FC rows at Schaefer-400, as in the paper.
"""
from __future__ import annotations
import sys, os, json, argparse, time
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from paths import BENCH, DEMO, FMF, HCP, NATIVE, RESULTS

OURS = (f"{BENCH}/feats_hcp_cog_sch400.npz" if os.environ.get("BENCH_SCH400")
        else f"{BENCH}/feats_hcp_cog.npz")
OUT = RESULTS

NREPS_REG, NREPS_CLF, NFOLDS = 20, 10, 10
RIDGES = (1e-2, 1e-1, 1, 10, 100)
REG_TARGETS = ["cognition_factor", "PMAT24_A_CR", "ReadEng_Unadj", "PicVocab_Unadj"]

# (name, kind, path, key)  kind: ours | fm2 (train_<key>) | bert (train_pooled_embeddings)
#                           | native (subjects, X__<key>: scripts/benchmark/native/)
# BrainLM, Brain-JEPA and BrainHarmonix read the inputs their released code prepares
# (regional BOLD level kept, the rows and scaling of that code) and, for BrainLM, the
# checkpoint tensors verified one by one; README, "Published encoders".
ENCODERS = [
    ("FC^0.35",        "ours", OURS, "fcp"),
    ("FC",             "ours", OURS, "fc"),
    ("BrainMass",      "fm2",  f"{HCP}/brainmass_features.npz", "representations"),
    ("BrainLM-111M",   "native", f"{NATIVE}/hcp/brainlm_111M.npz", "robust_raw-ysort-div"),
    ("BrainLM-650M",   "native", f"{NATIVE}/hcp/brainlm_650M.npz", "robust_raw-ysort-div"),
    ("Brain-JEPA",     "native", f"{NATIVE}/hcp/brainjepa.npz", "robust-native-stride3"),
    ("BrainHarmony",   "fm2",  f"{HCP}/brainharmony_features.npz", "pooled_embeddings"),
    ("BrainHarmony-17n", "native", f"{NATIVE}/hcp/brainharmonix.npz", "robust"),
    ("Brain-Semantoks", "bert", f"{FMF}/semantoks_features.npz", None),
    ("CKA-small-144s", "bert", f"{FMF}/ckasmall_144s.npz", None),
    ("CKA-small-full", "bert", f"{FMF}/ckasmall_full.npz", None),
    ("KL-small-144s", "bert", f"{FMF}/klsmall_144s.npz", None),
    ("KL-small-full", "bert", f"{FMF}/klsmall_full.npz", None),
    ("CKA-big-144s", "bert", f"{FMF}/ckabig_144s.npz", None),
    ("CKA-big-full", "bert", f"{FMF}/ckabig_full.npz", None),
    ("KL-big-144s", "bert", f"{FMF}/klbig_144s.npz", None),
    ("KL-big-full", "bert", f"{FMF}/klbig_full.npz", None),
    ("Brain-Semantoks-200s", "bert", f"{FMF}/semantoks_features_1crop.npz", None),
    ("CKA-small-120s", "bert", f"{FMF}/ckasmall_120s.npz", None),
    ("CKA-big-120s", "bert", f"{FMF}/ckabig_120s.npz", None),
    ("Brain-Semantoks-120s", "bert", f"{FMF}/semantoks_features_120s.npz", None),
    ("Brain-Semantoks-160s", "bert", f"{FMF}/semantoks_features_160s.npz", None),
    ("FC-144s", "bert", f"{FMF}/FC_144s.npz", None),
    ("FC^0.35-144s", "bert", f"{FMF}/FCp035_144s.npz", None),
]


def _corr_kernel(X):
    Xc = X - X.mean(1, keepdims=True)
    Xc /= (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12)
    return Xc @ Xc.T


def linkern(X):
    X = np.asarray(X, np.float64)
    if os.environ.get("BENCH_KERNEL", "lin") == "corr":
        return _corr_kernel(X)
    Xz = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-8)
    return (Xz @ Xz.T) / Xz.shape[1]


def _subjects(kind, path, key):
    d = np.load(path, allow_pickle=True, mmap_mode="r")
    if kind == "ours":
        return [str(s) for s in d["sids"]]
    if kind == "native":
        return [str(s) for s in d["subjects"]]
    return list(np.concatenate([d["train_subjects"], d["test_subjects"]]).astype(str))


def _featmap(kind, path, key):
    d = np.load(path, allow_pickle=True, mmap_mode="r")
    if kind == "ours":
        sids = [str(s) for s in d["sids"]]; X = np.asarray(d[key], np.float32)
    elif kind == "native":
        sids = [str(s) for s in d["subjects"]]; X = np.asarray(d[f"X__{key}"], np.float32)
    else:
        stem = key if kind == "fm2" else "pooled_embeddings"
        sids = np.concatenate([d["train_subjects"], d["test_subjects"]]).astype(str)
        X = np.concatenate([np.asarray(d[f"train_{stem}"]), np.asarray(d[f"test_{stem}"])]).astype(np.float32)
    return {s: X[i] for i, s in enumerate(sids)}


def _folds(groups, folds, seed):
    rng = np.random.RandomState(seed)
    uf = np.array(sorted(set(groups))); rng.shuffle(uf)
    fmap = {g: i % folds for i, g in enumerate(uf)}
    return np.array([fmap[g] for g in groups])


def krr_robust(K, y, groups, reps=NREPS_REG, folds=NFOLDS, ridges=RIDGES):
    yz = (y - y.mean()) / (y.std() + 1e-8)
    pool_rs, fold_rs = [], []
    for rep in range(reps):
        fa = _folds(groups, folds, rep)
        pred = np.full(len(y), np.nan)
        for f in range(folds):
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
            p = K[np.ix_(te, tr)] @ al
            pred[te] = p
            if len(te) > 2 and np.std(p) > 1e-9:
                fold_rs.append(float(np.corrcoef(p, yz[te])[0, 1]))
        m = ~np.isnan(pred)
        pool_rs.append(float(np.corrcoef(pred[m], yz[m])[0, 1]))
    return dict(r_pool=float(np.mean(pool_rs)), r_fold_mean=float(np.mean(fold_rs)),
                r_fold_std=float(np.std(fold_rs)), n_folds=len(fold_rs))


def _macro_ovr_auc(y, score, nC):
    """Macro one-vs-rest AUC from raw decision scores (no sum-to-1 requirement).
    score: (n, nC). Binary -> AUC on score[:,1]. Returns nan if not computable."""
    try:
        if nC == 2:
            return float(roc_auc_score(y, score[:, 1]))
        aucs = [roc_auc_score((y == c).astype(int), score[:, c]) for c in range(nC) if (y == c).any() and (y != c).any()]
        return float(np.mean(aucs)) if aucs else float("nan")
    except Exception:
        return float("nan")


def svm_robust(K, yc, groups, reps=NREPS_CLF, folds=NFOLDS):
    classes = sorted(set(yc)); nC = len(classes); cmap = {c: j for j, c in enumerate(classes)}
    fold_bacc, fold_auc = [], []
    pool_bacc, pool_auc = [], []
    for rep in range(reps):
        fa = _folds(groups, folds, 1000 + rep)
        pred = np.full(len(yc), -1); score = np.zeros((len(yc), nC))
        for f in range(folds):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0 or len(set(yc[tr])) < 2:
                continue
            clf = SVC(kernel="precomputed", decision_function_shape="ovr").fit(K[np.ix_(tr, tr)], yc[tr])
            pr = clf.predict(K[np.ix_(te, tr)]); pred[te] = pr
            df = clf.decision_function(K[np.ix_(te, tr)])
            if nC == 2:
                score[te, 1] = df; score[te, 0] = -df
            else:
                for j, c in enumerate(clf.classes_):
                    score[te, cmap[c]] = df[:, j]
            fold_bacc.append(balanced_accuracy_score(yc[te], pr))
            a = _macro_ovr_auc(yc[te], score[te], nC)
            if not np.isnan(a):
                fold_auc.append(a)
        m = pred >= 0
        pool_bacc.append(balanced_accuracy_score(yc[m], pred[m]))
        pool_auc.append(_macro_ovr_auc(yc[m], score[m], nC))
    return dict(
        bacc_pool=float(np.mean(pool_bacc)), auc_pool=float(np.nanmean(pool_auc)),
        bacc_fold_mean=float(np.mean(fold_bacc)), bacc_fold_std=float(np.std(fold_bacc)),
        auc_fold_mean=float(np.mean(fold_auc)) if fold_auc else float("nan"),
        auc_fold_std=float(np.std(fold_auc)) if fold_auc else float("nan"),
    )


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--idx", type=int, required=True); a = ap.parse_args()
    name, kind, path, key = ENCODERS[a.idx]
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    # deterministic common cohort across ALL encoders (+ family)
    fam = {str(r["participant_id"]).split(".")[0]: str(r["Family_ID"])
           for _, r in pd.read_csv(f"{HCP}/family_ids.csv").iterrows()}
    common = set(fam)
    for nm, k, p, ky in ENCODERS:
        common &= set(_subjects(k, p, ky))
    common = sorted(common)
    g = np.array([fam[s] for s in common])

    # labels
    cogfac = {}
    for sp in ("train", "test"):
        for _, r in pd.read_csv(f"{HCP}/{sp}/cognition_scores.csv").iterrows():
            cogfac[str(r["participant_id"]).split(".")[0]] = float(r["cognition_factor"]) if pd.notna(r["cognition_factor"]) else np.nan
    raw = pd.read_csv(f"{HCP}/all_subjects_raw.csv"); raw["participant_id"] = raw["participant_id"].astype(str).str.split(".").str[0]
    lut = {r["participant_id"]: r for _, r in raw.iterrows()}
    demo = pd.read_csv(DEMO); demo["Subject"] = demo["Subject"].astype(str)
    gender = dict(zip(demo["Subject"], demo["Gender"]))
    ageyr = dict(zip(demo["Subject"], pd.to_numeric(demo.get("Age_in_Yrs", pd.Series(dtype=float)), errors="coerce")))

    def yreg(t):
        if t == "cognition_factor":
            return np.array([cogfac.get(s, np.nan) for s in common])
        return np.array([float(lut[s][t]) if s in lut and pd.notna(lut[s].get(t, np.nan)) else np.nan for s in common])

    # this encoder's features on the common cohort
    fm = _featmap(kind, path, key)
    X = np.stack([fm[s] for s in common]).astype(np.float32)
    K = linkern(X)
    print(f"[{name}] n={len(common)} dim={X.shape[1]}  building results...", flush=True)

    res = {"encoder": name, "idx": a.idx, "n_common": len(common), "dim": int(X.shape[1]), "reg": {}, "clf": {}}
    for t in REG_TARGETS:
        y = yreg(t); val = np.where(~np.isnan(y))[0]
        res["reg"][t] = krr_robust(K[np.ix_(val, val)], y[val], g[val])
        print(f"  reg {t:18s} r_pool={res['reg'][t]['r_pool']:.3f} fold={res['reg'][t]['r_fold_mean']:.3f}±{res['reg'][t]['r_fold_std']:.3f}", flush=True)

    yf = yreg("cognition_factor"); vf = np.where(~np.isnan(yf))[0]
    yc = np.asarray(pd.qcut(yf[vf], 4, labels=False, duplicates="drop"))
    res["clf"]["cog4"] = svm_robust(K[np.ix_(vf, vf)], yc, g[vf])
    sex = np.array([{"M": 0, "F": 1}.get(gender.get(s), -1) for s in common]); vs = np.where(sex >= 0)[0]
    res["clf"]["sex"] = svm_robust(K[np.ix_(vs, vs)], sex[vs], g[vs])
    agev = np.array([ageyr.get(s, np.nan) for s in common]); va = np.where(~np.isnan(agev))[0]
    if len(va) > 100:
        ya = np.asarray(pd.qcut(agev[va], 4, labels=False, duplicates="drop"))
        res["clf"]["age4"] = svm_robust(K[np.ix_(va, va)], ya, g[va])
    for t, r in res["clf"].items():
        print(f"  clf {t:6s} bacc_pool={r['bacc_pool']:.3f}±{r['bacc_fold_std']:.3f} auc_pool={r['auc_pool']:.3f}±{r['auc_fold_std']:.3f}", flush=True)

    res["secs"] = round(time.time() - t0, 1)
    fn = f"{OUT}/hcp_{a.idx:02d}_{name.replace('^','').replace('/','').replace(' ','')}.json"
    json.dump(res, open(fn, "w"), indent=2)
    print(f"[done {name}] {res['secs']}s -> {fn}", flush=True)


if __name__ == "__main__":
    main()

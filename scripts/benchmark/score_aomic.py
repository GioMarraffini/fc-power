"""Table 2's AOMIC-ID1000 columns, under the same frozen probe as HCP-YA.

Same readout as score_hcp: z-score the features, linear kernel, kernel ridge
for the continuous target and an SVC for the categorical ones, 20x10 replicated
CV. AOMIC participants are unrelated, so folds are plain subject-level rather
than family-aware; everything else matches.

Our FC rows are Schaefer-400 over the full 290-volume recording. The published
encoders keep their own released parcellation, exactly as on HCP-YA, so a row
is comparable down a column but not across encoders' input shapes.
"""
from __future__ import annotations
import os, sys, glob, json, time
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from paths import AOMIC, FMF, NATIVE, RESULTS

A = TS = AOMIC
PART = f"{AOMIC}/participants.tsv"
OUT = RESULTS
NREPS_REG, NREPS_CLF, NFOLDS = 20, 10, 10
RIDGES = (1e-2, 1e-1, 1, 10, 100)
SQRT2 = np.sqrt(2.0)

FM = [("BrainMass", f"{A}/brainmass_features.npz", "representations"),
      ("BrainLM-111M", f"{NATIVE}/cohorts/aomic/fm/aomic_brainlm_native.npz", "pooled_embeddings"),
      ("BrainLM-650M", f"{NATIVE}/cohorts/aomic/fm/aomic_brainlm650_native.npz", "pooled_embeddings"),
      ("Brain-JEPA", f"{NATIVE}/cohorts/aomic/fm/aomic_brainjepa_native.npz", "pooled_embeddings"),
      ("BrainHarmonix", f"{NATIVE}/cohorts/aomic/fm/aomic_brainharmonix_native.npz", "pooled_embeddings"),
      ("Brain-Semantoks", f"{FMF}/aomic_semantoks.npz", "pooled_embeddings"),
      ("CKA-small", f"{FMF}/aomic_ckasmall.npz", "pooled_embeddings"),
      ("KL-small", f"{FMF}/aomic_klsmall.npz", "pooled_embeddings"),
      ("CKA-big", f"{FMF}/aomic_ckabig.npz", "pooled_embeddings"),
      ("KL-big", f"{FMF}/aomic_klbig.npz", "pooled_embeddings"),
      ("FC-144s", f"{FMF}/aomic_fc144s.npz", "pooled_embeddings"),
      ("FC^0.35-144s", f"{FMF}/aomic_fcp035144s.npz", "pooled_embeddings"),
      ("CKA-small-144s", f"{FMF}/aomic_ckasmall144s.npz", "pooled_embeddings"),
      ("CKA-big-144s", f"{FMF}/aomic_ckabig144s.npz", "pooled_embeddings"),
      ("Brain-Semantoks-160s", f"{FMF}/aomic_semantoks160s.npz", "pooled_embeddings")]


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


def _folds(groups, folds, seed):
    rng = np.random.RandomState(seed)
    uf = np.array(sorted(set(groups))); rng.shuffle(uf)
    fmap = {g: i % folds for i, g in enumerate(uf)}
    return np.array([fmap[g] for g in groups])


def krr_robust(K, y, groups, reps=NREPS_REG, folds=NFOLDS):
    yz = (y - y.mean()) / (y.std() + 1e-8); pool, per = [], []
    for rep in range(reps):
        fa = _folds(groups, folds, rep); pred = np.full(len(y), np.nan)
        for f in range(folds):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0: continue
            itr, iva = tr[: int(0.8 * len(tr))], tr[int(0.8 * len(tr)):]
            best = (1e9, RIDGES[0])
            for lam in RIDGES:
                al = np.linalg.solve(K[np.ix_(itr, itr)] + lam * np.eye(len(itr)), yz[itr])
                e = np.mean((K[np.ix_(iva, itr)] @ al - yz[iva]) ** 2)
                if e < best[0]: best = (e, lam)
            al = np.linalg.solve(K[np.ix_(tr, tr)] + best[1] * np.eye(len(tr)), yz[tr])
            p = K[np.ix_(te, tr)] @ al; pred[te] = p
            if len(te) > 2 and np.std(p) > 1e-9:
                per.append(float(np.corrcoef(p, yz[te])[0, 1]))
        m = ~np.isnan(pred); pool.append(float(np.corrcoef(pred[m], yz[m])[0, 1]))
    return dict(r_pool=float(np.mean(pool)), r_fold_std=float(np.std(per)), n_folds=len(per))


def _macro_ovr_auc(y, score, nC):
    """Macro one-vs-rest AUC from raw decision scores (no sum-to-one needed)."""
    try:
        if nC == 2:
            return float(roc_auc_score(y, score[:, 1]))
        aucs = [roc_auc_score((y == c).astype(int), score[:, c])
                for c in range(nC) if (y == c).any() and (y != c).any()]
        return float(np.mean(aucs)) if aucs else float("nan")
    except Exception:
        return float("nan")


def svm_robust(K, yc, groups, reps=NREPS_CLF, folds=NFOLDS):
    nC = len(set(yc)); f_auc, p_auc = [], []
    for rep in range(reps):
        fa = _folds(groups, folds, rep)
        sc = np.full((len(yc), nC), np.nan)
        for f in range(folds):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0 or len(set(yc[tr])) < 2: continue
            m = SVC(kernel="precomputed", decision_function_shape="ovr").fit(
                K[np.ix_(tr, tr)], yc[tr])
            d = m.decision_function(K[np.ix_(te, tr)])
            d = np.c_[-d, d] if d.ndim == 1 else d
            if d.shape[1] != nC:
                continue
            sc[te] = d
            if len(set(yc[te])) > 1:
                v = _macro_ovr_auc(yc[te], d, nC)
                if np.isfinite(v):
                    f_auc.append(v)
        ok = ~np.isnan(sc[:, 0])
        v = _macro_ovr_auc(yc[ok], sc[ok], nC)
        if np.isfinite(v):
            p_auc.append(v)
    return dict(auc_pool=float(np.mean(p_auc)) if p_auc else float("nan"),
                auc_fold_std=float(np.std(f_auc)) if f_auc else float("nan"))


def fc_features(sids, alpha):
    iu = np.triu_indices(400, 1); rows = []
    for s in sids:
        p = None
        for sp in ("train", "test"):
            q = f"{TS}/parcellated/schaefer400/{sp}/{s}_schaefer400.npy"
            if os.path.exists(q): p = q; break
        ts = np.load(p).astype(np.float64)
        z = (ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-8)
        C = np.nan_to_num(np.corrcoef(z))
        w, V = np.linalg.eigh(C)
        C = (V * np.clip(w, 1e-8, None) ** alpha) @ V.T
        rows.append((C[iu] * SQRT2).astype(np.float32))
    return np.stack(rows)


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    pt = pd.read_csv(PART, sep="\t").set_index("participant_id")
    tgt = {}
    for sp in ("train", "test"):
        f = f"{TS}/{sp}/cognition_scores.csv"
        if os.path.exists(f):
            for _, r in pd.read_csv(f).iterrows():
                tgt[str(r["participant_id"])] = float(r["cognition_factor"])
    have_ts = {os.path.basename(q).replace("_schaefer400.npy", "")
               for sp in ("train", "test")
               for q in glob.glob(f"{TS}/parcellated/schaefer400/{sp}/*_schaefer400.npy")}

    feats = {}
    for name, path, key in FM:
        if not os.path.exists(path):
            print(f"[skip {name}] no {path}", flush=True); continue
        d = np.load(path, allow_pickle=True)
        sid = np.concatenate([d["train_subjects"], d["test_subjects"]]).astype(str)
        X = np.concatenate([np.asarray(d[f"train_{key}"]), np.asarray(d[f"test_{key}"])]).astype(np.float32)
        feats[name] = {s: X[i] for i, s in enumerate(sid)}
        print(f"[{name}] {len(sid)} subjects, dim {X.shape[1]}", flush=True)

    common = sorted(have_ts & set(tgt) & set(pt.index) &
                    set.intersection(*[set(v) for v in feats.values()]) if feats
                    else have_ts & set(tgt) & set(pt.index))
    print(f"[aomic] common cohort n={len(common)}", flush=True)
    y_cog = np.array([tgt[s] for s in common])
    sex = np.array([0 if str(pt.loc[s, "sex"]).startswith("m") else 1 for s in common])
    age = np.array([float(pt.loc[s, "age"]) for s in common])
    qs = np.quantile(age, [0.25, 0.5, 0.75])
    age4 = np.digitize(age, qs)
    groups = np.array(common)

    res = {"n": len(common), "models": {}}
    reps = {"FC": fc_features(common, 1.0), "FC^0.35": fc_features(common, 0.35)}
    for name, R in list(reps.items()) + [(n, np.stack([feats[n][s] for s in common]))
                                         for n in feats]:
        X = R if isinstance(R, np.ndarray) else R
        K = linkern(np.asarray(X, np.float32))
        cog = krr_robust(K, y_cog, groups)
        sx = svm_robust(K, sex, groups)
        ag = svm_robust(K, age4, groups)
        res["models"][name] = {"cognition_r": cog["r_pool"], "cognition_std": cog["r_fold_std"],
                               "sex_auc": sx["auc_pool"], "sex_auc_std": sx["auc_fold_std"],
                               "age_auc": ag["auc_pool"], "age_auc_std": ag["auc_fold_std"]}
        r = res["models"][name]
        print(f"  {name:16s} cog {r['cognition_r']:.3f}+-{r['cognition_std']:.3f}  "
              f"sex {r['sex_auc']:.3f}+-{r['sex_auc_std']:.3f}  "
              f"age {r['age_auc']:.3f}+-{r['age_auc_std']:.3f}", flush=True)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(f"{OUT}/aomic.json", "w"), indent=2)
    print(f"[done aomic] {res['secs']}s", flush=True)


if __name__ == "__main__":
    main()

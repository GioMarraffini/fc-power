"""ABIDE-I autism diagnosis under the frozen linear probe, site-grouped CV.

10 repetitions of 5 site-grouped folds; the point estimate is the per-fold mean
(scores pooled across sites are not comparable) and the std is over folds.
Several cohorts are scored, each the intersection of the listed encoders'
subjects; the paper's column is `n158_ours`, the all-model intersection.
Writes results/benchmark/abide.json.
"""
from __future__ import annotations
import sys, os, glob, json, time
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from paths import BENCH, FMF, NATIVE, RESULTS

D = BENCH
OURS = (f"{D}/feats_abide_sch400.npz" if os.environ.get("BENCH_SCH400")
        else f"{D}/feats_abide.npz")
OUT = RESULTS
NREPS, NFOLDS = 10, 5
RIDGES = (1e-2, 1e-1, 1, 10, 100)

OURKEY = {"FC": "fc", "FC^0.35": "fcp", }
FM = {
      "Brain-JEPA": f"{NATIVE}/cohorts/abide/fm/abide_brainjepa_native.npz",
      "BrainMass": "abide_brainmass.npz",
      "BrainLM": f"{NATIVE}/cohorts/abide/fm/abide_brainlm_native.npz",
      "BrainHarmonix": f"{NATIVE}/cohorts/abide/fm/abide_brainharmonix_native.npz",
      "BrainLM-650M": f"{NATIVE}/cohorts/abide/fm/abide_brainlm650_native.npz",
      "Brain-Semantoks": "abide_semantoks.npz",
      "CKA-small": "abide_ckasmall.npz",
      "KL-small": "abide_klsmall.npz",
      "CKA-big": "abide_ckabig.npz",
      "KL-big": "abide_klbig.npz",
      "FC-144s": "abide_fc144s.npz",
      "FC^0.35-144s": "abide_fcp035144s.npz",
      "CKA-small-144s": "abide_ckasmall144s.npz",
      "CKA-big-144s": "abide_ckabig144s.npz",
      "Brain-Semantoks-160s": "abide_semantoks160s.npz"}
CONFIGS = {
    "full": ["FC", "FC^0.35"],
    "n357": ["FC", "FC^0.35", "Brain-JEPA"],
    "n158": ["FC", "FC^0.35", "Brain-JEPA", "BrainMass", "BrainLM", "BrainHarmonix", "BrainLM-650M"],
    "n158_bs": ["FC", "FC^0.35", "Brain-JEPA", "BrainMass", "BrainLM", "BrainHarmonix", "BrainLM-650M",
             "Brain-Semantoks"],
    "n158_ours": ["FC", "FC^0.35", "Brain-JEPA", "BrainMass", "BrainLM", "BrainHarmonix", "BrainLM-650M",
             "Brain-Semantoks", "CKA-small", "KL-small", "CKA-big", "KL-big", "FC-144s", "FC^0.35-144s", "CKA-small-144s", "CKA-big-144s", "Brain-Semantoks-160s"],
}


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


def featmap(name):
    if name in OURKEY:
        d = np.load(OURS, allow_pickle=True, mmap_mode="r"); sids = [str(s) for s in d["sids"]]
        X = np.asarray(d[OURKEY[name]], np.float32); return {s: X[i] for i, s in enumerate(sids)}
    p = FM[name] if os.path.isabs(FM[name]) or FM[name].startswith(NATIVE) else f"{FMF}/{FM[name]}"
    d = np.load(p, allow_pickle=True, mmap_mode="r")
    sids = np.concatenate([d["train_subjects"], d["test_subjects"]]).astype(str)
    X = np.concatenate([np.asarray(d["train_pooled_embeddings"]), np.asarray(d["test_pooled_embeddings"])]).astype(np.float32)
    return {s: X[i] for i, s in enumerate(sids)}


def _folds(groups, folds, seed):
    rng = np.random.RandomState(seed); uf = np.array(sorted(set(groups))); rng.shuffle(uf)
    fmap = {g: i % folds for i, g in enumerate(uf)}; return np.array([fmap[g] for g in groups])


def clf_robust(K, y, site, reps=NREPS, folds=NFOLDS):
    f_auc, f_bacc, p_auc, p_bacc = [], [], [], []
    for rep in range(reps):
        fa = _folds(site, folds, rep); sc = np.full(len(y), np.nan); pr = np.full(len(y), -1)
        for f in range(folds):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0 or len(set(y[tr])) < 2:
                continue
            m = SVC(kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr])
            d = m.decision_function(K[np.ix_(te, tr)]); sc[te] = d; pr[te] = m.predict(K[np.ix_(te, tr)])
            if len(set(y[te])) > 1:
                f_auc.append(roc_auc_score(y[te], d))
            f_bacc.append(balanced_accuracy_score(y[te], pr[te]))
        ok = pr >= 0
        if len(set(y[ok])) > 1:
            p_auc.append(roc_auc_score(y[ok], sc[ok]))
        p_bacc.append(balanced_accuracy_score(y[ok], pr[ok]))
    # site-stratified: per-fold MEAN is the point estimate (pooling scores across
    # heterogeneous sites is not comparable); pooled kept only for reference.
    return dict(auc=float(np.mean(f_auc)) if f_auc else float("nan"),
                auc_std=float(np.std(f_auc)) if f_auc else float("nan"),
                bacc=float(np.mean(f_bacc)) if f_bacc else float("nan"),
                bacc_std=float(np.std(f_bacc)),
                auc_pool=float(np.mean(p_auc)) if p_auc else float("nan"))


def krr_robust(K, y, groups, reps=NREPS, folds=NFOLDS, ridges=RIDGES):
    yz = (y - y.mean()) / (y.std() + 1e-8); pool, fold = [], []
    for rep in range(reps):
        fa = _folds(groups, folds, rep); pred = np.full(len(y), np.nan)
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
            p = K[np.ix_(te, tr)] @ al; pred[te] = p
            if len(te) > 2 and np.std(p) > 1e-9:
                fold.append(float(np.corrcoef(p, yz[te])[0, 1]))
        m = ~np.isnan(pred); pool.append(float(np.corrcoef(pred[m], yz[m])[0, 1]))
    return dict(r_pool=float(np.mean(pool)), r_std=float(np.std(fold)))


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    lab = pd.concat([pd.read_csv(f) for f in glob.glob(f"{D}/abide/labels_chunk*.csv")], ignore_index=True)
    lab = lab.drop_duplicates("file_id").set_index("file_id")
    allres = {}
    for cfg, names in CONFIGS.items():
        fmaps = {}
        for n in names:
            try: fmaps[n] = featmap(n)
            except Exception as e: print(f"[skip {n}] {e}", flush=True)
        order = [n for n in names if n in fmaps]
        common = set(lab.index)
        for n in order:
            common &= set(fmaps[n])
        common = sorted(common)
        dx = np.array([int(lab.loc[s, "dx"]) for s in common])
        sex = np.array([0 if int(lab.loc[s, "sex"]) == 1 else 1 for s in common])
        age = np.array([float(lab.loc[s, "age"]) for s in common])
        site = np.array([str(lab.loc[s, "site"]) for s in common])
        print(f"\n[{cfg}] n={len(common)} ASD={int((dx==1).sum())} sites={len(set(site))} models={order}", flush=True)
        allres[cfg] = {"n": len(common), "models": {}}
        for n in order:
            X = np.stack([fmaps[n][s] for s in common]).astype(np.float32); K = linkern(X)
            asd = clf_robust(K, dx, site); sx = clf_robust(K, sex, site); ag = krr_robust(K, age, site)
            allres[cfg]["models"][n] = {"ASD_auc": asd["auc"], "ASD_auc_std": asd["auc_std"],
                                        "ASD_bacc": asd["bacc"], "ASD_bacc_std": asd["bacc_std"],
                                        "sex_auc": sx["auc"], "sex_auc_std": sx["auc_std"],
                                        "age_r": ag["r_pool"], "age_r_std": ag["r_std"]}
            r = allres[cfg]["models"][n]
            print(f"  {n:16s} ASD {r['ASD_auc']:.3f}±{r['ASD_auc_std']:.3f}  sex {r['sex_auc']:.3f}±{r['sex_auc_std']:.3f}  age {r['age_r']:.3f}±{r['age_r_std']:.3f}", flush=True)
    allres["secs"] = round(time.time() - t0, 1)
    json.dump(allres, open(f"{OUT}/abide.json", "w"), indent=2)
    print(f"\n[done abide] {allres['secs']}s", flush=True)


if __name__ == "__main__":
    main()

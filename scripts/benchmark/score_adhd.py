"""ADHD-200 diagnosis under the frozen linear probe, site-grouped CV, one cohort
per encoder (the labelled scans it covers). Encoders whose scans come from a
single site cannot be scored. Writes results/benchmark/adhd.json.
"""
from __future__ import annotations
import os, json, time
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from paths import BENCH, FMF, NATIVE, RESULTS

D = BENCH
OURS = f"{D}/feats_adhd.npz"
OUT = RESULTS
NREPS, NFOLDS = 10, 5
OURKEY = {"FC": "fc", "FC^0.35": "fcp", }
FM = {"Brain-JEPA": f"{NATIVE}/cohorts/adhd/fm/adhd_brainjepa_native.npz",
      "BrainMass": "adhd_brainmass.npz",
      "BrainLM-111M": f"{NATIVE}/cohorts/adhd/fm/adhd_brainlm_native.npz",
      "BrainLM-650M": f"{NATIVE}/cohorts/adhd/fm/adhd_brainlm650_native.npz",
      "Brain-Semantoks": "adhd_semantoks.npz",
      "CKA-small": "adhd_ckasmall.npz",
      "KL-small": "adhd_klsmall.npz",
      "CKA-big": "adhd_ckabig.npz",
      "KL-big": "adhd_klbig.npz",
      "FC-144s": "adhd_fc144s.npz",
      "FC^0.35-144s": "adhd_fcp035144s.npz",
      "CKA-small-144s": "adhd_ckasmall144s.npz",
      "CKA-big-144s": "adhd_ckabig144s.npz",
      "Brain-Semantoks-160s": "adhd_semantoks160s.npz"}
ORDER = ["FC^0.35", "FC", "Brain-JEPA", 
         "BrainMass", "BrainLM-111M", "BrainLM-650M", "Brain-Semantoks", "CKA-small", "KL-small", "CKA-big", "KL-big", "FC-144s", "FC^0.35-144s", "CKA-small-144s", "CKA-big-144s", "Brain-Semantoks-160s"]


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


def _usable(y, site, folds):
    """Enough subjects, both classes present, and more groups than a single fold."""
    import numpy as _np
    return (len(y) >= 40 and len(set(y)) > 1 and len(set(site)) >= 2)


def clf_robust(K, y, site, reps=NREPS, folds=NFOLDS):
    f_auc, f_bacc, p_auc, p_bacc = [], [], [], []
    for rep in range(reps):
        fa = _folds(site, folds, rep); sc = np.full(len(y), np.nan); pr = np.full(len(y), -1)
        for f in range(min(folds, len(set(site)))):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0 or len(set(y[tr])) < 2:
                continue
            m = SVC(kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr])
            sc[te] = m.decision_function(K[np.ix_(te, tr)]); pr[te] = m.predict(K[np.ix_(te, tr)])
            if len(set(y[te])) > 1:
                f_auc.append(roc_auc_score(y[te], sc[te]))
            f_bacc.append(balanced_accuracy_score(y[te], pr[te]))
        ok = pr >= 0
        if ok.sum() < 2 or len(set(y[ok])) < 2:
            continue
        if len(set(y[ok])) > 1:
            p_auc.append(roc_auc_score(y[ok], sc[ok]))
        p_bacc.append(balanced_accuracy_score(y[ok], pr[ok]))
    # site-grouped: the per-fold mean is the point estimate, since scores pooled
    # across sites with different scales are not comparable.
    return dict(auc=float(np.mean(f_auc)) if f_auc else float("nan"),
                auc_std=float(np.std(f_auc)) if f_auc else float("nan"),
                bacc=float(np.mean(f_bacc)) if f_bacc else float("nan"),
                bacc_std=float(np.std(f_bacc)),
                n_folds=len(f_auc))


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    lab = pd.read_csv(f"{D}/adhd/labels.csv").drop_duplicates("file_id").set_index("file_id")
    res = {}
    print(f"[adhd] labeled={len(lab)}", flush=True)
    for n in ORDER:
        try: fm = featmap(n)
        except Exception as e: print(f"[skip {n}] {e}", flush=True); continue
        subj = sorted(s for s in fm if s in lab.index)
        if len(subj) < 50:
            print(f"  {n:16s} n={len(subj)} (too few — short-scan/site mismatch)", flush=True); continue
        dx = np.array([int(lab.loc[s, "dx"]) for s in subj]); site = np.array([str(lab.loc[s, "site"]) for s in subj])
        X = np.stack([fm[s] for s in subj]).astype(np.float32); K = linkern(X)
        if not _usable(dx, site, NFOLDS):
            print(f"  {n:16s} n={len(subj)} sites={len(set(site))} "
                  "cannot support a site-grouped split", flush=True)
            continue
        r = clf_robust(K, dx, site)
        res[n] = {"n": len(subj), "sites": len(set(site)), "n_folds": r["n_folds"],
                  "ADHD_auc": r["auc"], "ADHD_auc_std": r["auc_std"], "bacc": r["bacc"], "bacc_std": r["bacc_std"]}
        print(f"  {n:16s} n={len(subj)} sites={len(set(site))} ADHD {r['auc']:.3f}±{r['auc_std']:.3f} bacc {r['bacc']:.3f}±{r['bacc_std']:.3f}", flush=True)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(f"{OUT}/adhd.json", "w"), indent=2)
    print(f"[done adhd] {res['secs']}s", flush=True)


if __name__ == "__main__":
    main()

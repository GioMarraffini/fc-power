"""Learning curves under the Table 2 probe (linear kernel on z-scored features, ridge chosen on an 80/20 split of each training fold, family-aware 10-fold CV, 20 repetitions; pooled out-of-fold r averaged over repetitions, std over the per-fold r).
Tasks 0-47: training-subject curve, one (encoder, N) each. Tasks 48-61: FC and FC^0.35 from the first T volumes of each recording, one (alpha, T) each."""
import sys, os, json, glob, re
import numpy as np, pandas as pd
from paths import BENCH, FMF, HCP, REPO
SEG = f"{HCP}/temporal_segments/schaefer400"
OUT = str(REPO / "figures" / "data_duration" / "curves")
NREPS, NFOLDS, RIDGES = 20, 10, (1e-2, 1e-1, 1, 10, 100)
NGRID = [50, 100, 150, 250, 350, 500, 700, 0]
TGRID = [100, 200, 400, 800, 1600, 3200, 4800]
ENCODERS = [("FC^0.35", "ours", f"{BENCH}/feats_hcp_cog_sch400.npz", "fcp"), ("FC", "ours", f"{BENCH}/feats_hcp_cog_sch400.npz", "fc"),
            ("F-BERT-1M", "bert", f"{FMF}/ckasmall_full.npz", None), ("F-BERT-8M", "bert", f"{FMF}/ckabig_full.npz", None),
            ("Brain-Semantoks", "bert", f"{FMF}/semantoks_features.npz", None),
            ("BrainMass", "fm2", f"{HCP}/brainmass_features.npz", "representations")]

def featmap(kind, path, key):
    d = np.load(path, allow_pickle=True, mmap_mode="r")
    if kind == "ours":
        sids = [str(s) for s in d["sids"]]; X = np.asarray(d[key], np.float32)
    else:
        stem = key if kind == "fm2" else "pooled_embeddings"
        sids = np.concatenate([d["train_subjects"], d["test_subjects"]]).astype(str)
        X = np.concatenate([np.asarray(d[f"train_{stem}"]), np.asarray(d[f"test_{stem}"])]).astype(np.float32)
    return {s: X[i] for i, s in enumerate(sids)}

def linkern(X):
    X = np.asarray(X, np.float64); Xz = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-8)
    return (Xz @ Xz.T) / Xz.shape[1]

def folds(groups, seed):
    rng = np.random.RandomState(seed); uf = np.array(sorted(set(groups))); rng.shuffle(uf)
    m = {g: i % NFOLDS for i, g in enumerate(uf)}; return np.array([m[g] for g in groups])

def krr_one_rep(K, y, groups, seed):
    yz = (y - y.mean()) / (y.std() + 1e-8); fa = folds(groups, seed); pred = np.full(len(y), np.nan); per = []
    for f in range(NFOLDS):
        te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
        if len(te) == 0: continue
        itr, iva = tr[: int(0.8 * len(tr))], tr[int(0.8 * len(tr)):]
        best = (1e9, RIDGES[0])
        for lam in RIDGES:
            al = np.linalg.solve(K[np.ix_(itr, itr)] + lam * np.eye(len(itr)), yz[itr])
            e = np.mean((K[np.ix_(iva, itr)] @ al - yz[iva]) ** 2)
            if e < best[0]: best = (e, lam)
        al = np.linalg.solve(K[np.ix_(tr, tr)] + best[1] * np.eye(len(tr)), yz[tr]); p = K[np.ix_(te, tr)] @ al; pred[te] = p
        if len(te) > 2 and np.std(p) > 1e-9: per.append(float(np.corrcoef(p, yz[te])[0, 1]))
    m = ~np.isnan(pred); return float(np.corrcoef(pred[m], yz[m])[0, 1]), per

def labels():
    cog = {}
    for sp in ("train", "test"):
        for _, r in pd.read_csv(f"{HCP}/{sp}/cognition_scores.csv").iterrows():
            cog[str(r["participant_id"]).split(".")[0]] = float(r["cognition_factor"])
    fam = {str(r["participant_id"]).split(".")[0]: str(r["Family_ID"]) for _, r in pd.read_csv(f"{HCP}/family_ids.csv").iterrows()}
    return cog, fam

def load_series(sid):
    files = sorted(glob.glob(f"{SEG}/*/{sid}_seg*.npy"), key=lambda p: int(re.search(r"_seg(\d+)\.npy$", p).group(1)))
    parts = []
    for f in files:
        a = np.asarray(np.load(f, mmap_mode="r"), np.float32); parts.append(a if a.shape[0] == 400 else a.T)   # segments are stored rois x time
    return np.concatenate(parts, axis=1) if parts else None

def fc_power(ts, alpha):
    z = (ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-8); C = np.nan_to_num(np.corrcoef(z))
    if alpha != 1.0:
        w, V = np.linalg.eigh(C); C = (V * np.clip(w, 1e-8, None) ** alpha) @ V.T
    iu = np.triu_indices(C.shape[0], 1); return C[iu].astype(np.float32)

def main(task):
    os.makedirs(OUT, exist_ok=True); cog, fam = labels()
    if task < 48:
        ei, ni = divmod(task, len(NGRID)); name, kind, path, key = ENCODERS[ei]
        common = set(fam) & {s for s, v in cog.items() if not np.isnan(v)}
        for _, k, p, kk in ENCODERS: common &= set(featmap(k, p, kk))
        common = sorted(common); F = featmap(kind, path, key)
        X = np.stack([F[s] for s in common]); y = np.array([cog[s] for s in common]); g = np.array([fam[s] for s in common]); K = linkern(X)
        N = NGRID[ni] or len(common); pools, per = [], []
        for rep in range(NREPS):
            rng = np.random.RandomState(1000 * rep + N)
            idx = np.sort(rng.choice(len(common), size=N, replace=False)) if N < len(common) else np.arange(len(common))
            pr, pf = krr_one_rep(K[np.ix_(idx, idx)], y[idx], g[idx], rep); pools.append(pr); per += pf
        res = dict(encoder=name, axis="subjects", N=int(N), n_common=len(common), r_pool=float(np.mean(pools)), r_pool_std=float(np.std(pools)), r_pools=pools, r_fold_mean=float(np.mean(per)), r_fold_std=float(np.std(per)), n_folds=len(per))
        fn = f"{OUT}/subj_{name.replace('^','p')}_N{N}.json"
    else:
        pi, ti = divmod(task - 48, len(TGRID)); alpha, T = (1.0, 0.35)[pi], TGRID[ti]
        sids = sorted(s for s in fam if s in cog and not np.isnan(cog[s])); X, keep = [], []
        for s in sids:
            ts = load_series(s)
            if ts is None or ts.shape[1] < T: continue
            X.append(fc_power(ts[:, :T], alpha)); keep.append(s)
        X = np.stack(X); y = np.array([cog[s] for s in keep]); g = np.array([fam[s] for s in keep]); K = linkern(X); pools, per = [], []
        for rep in range(NREPS):
            pr, pf = krr_one_rep(K, y, g, rep); pools.append(pr); per += pf
        name = "FC" if alpha == 1.0 else "FC^0.35"
        res = dict(encoder=name, axis="duration", T=T, minutes=T * 0.72 / 60, n=len(keep), r_pool=float(np.mean(pools)), r_fold_mean=float(np.mean(per)), r_fold_std=float(np.std(per)), n_folds=len(per))
        fn = f"{OUT}/dur_{name.replace('^','p')}_T{T}.json"
    json.dump(res, open(fn, "w")); print(res, flush=True)

if __name__ == "__main__":
    main(int(sys.argv[1]))

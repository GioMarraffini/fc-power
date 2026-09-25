"""Duration x subjects grid under the Table 2 probe, 20 x 10 family-aware CV, per-fold r kept.
Stage 'feat' (14 tasks): FC and FC^0.35 from the first T volumes, one file per (alpha, T).
Stage 'cell' (224 tasks): one (encoder, T, N) cell; subjects are the intersection of the four
encoders at that T, subsampled with the same seeds as curves.py."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from curves import (featmap, linkern, krr_one_rep, labels, load_series, fc_power, NREPS, TGRID, NGRID)
from paths import BENCH, REPO

OUT = str(REPO / "results" / "grid_full")
FEAT = f"{OUT}/features"
FB = dict(zip(TGRID, ["T100", "144s", "T400", "T800", "T1600", "T3200", "full"]))
ENC = ["FC", "FC^0.35", "F-BERT-1M", "F-BERT-8M"]


def fc_file(name, T):
    return f"{FEAT}/{name.replace('^', 'p')}_T{T}.npz"


def stage_feat(task):
    os.makedirs(FEAT, exist_ok=True); cog, fam = labels()
    alpha, T = (1.0, 0.35)[task // len(TGRID)], TGRID[task % len(TGRID)]
    name = "FC" if alpha == 1.0 else "FC^0.35"
    sids = sorted(s for s in fam if s in cog and not np.isnan(cog[s])); X, keep = [], []
    for s in sids:
        ts = load_series(s)
        if ts is None or ts.shape[1] < T: continue
        X.append(fc_power(ts[:, :T], alpha)); keep.append(s)
    np.savez(fc_file(name, T), sids=np.array(keep), X=np.stack(X)); print(name, T, len(keep), flush=True)


def feats(name, T):
    if name in ("FC", "FC^0.35"):
        d = np.load(fc_file(name, T)); return {str(s): x for s, x in zip(d["sids"], d["X"])}
    stem = "ckasmall" if name == "F-BERT-1M" else "ckabig"
    return featmap("bert", f"{BENCH}/fm_features/{stem}_{FB[T]}.npz", None)


def stage_cell(task):
    os.makedirs(OUT, exist_ok=True); cog, fam = labels()
    ei, rest = divmod(task, len(TGRID) * len(NGRID)); ti, ni = divmod(rest, len(NGRID))
    name, T = ENC[ei], TGRID[ti]
    F = feats(name, T)
    common = set(F) & set(fam) & {s for s, v in cog.items() if not np.isnan(v)}
    for other in ENC:
        if other != name: common &= set(feats(other, T))
    common = sorted(common)
    X = np.stack([F[s] for s in common]); y = np.array([cog[s] for s in common]); g = np.array([fam[s] for s in common]); K = linkern(X)
    N = NGRID[ni] or len(common)
    if N > len(common): N = len(common)
    pools, per = [], []
    for rep in range(NREPS):
        rng = np.random.RandomState(1000 * rep + N)
        idx = np.sort(rng.choice(len(common), size=N, replace=False)) if N < len(common) else np.arange(len(common))
        pr, pf = krr_one_rep(K[np.ix_(idx, idx)], y[idx], g[idx], rep); pools.append(pr); per += pf
    res = dict(encoder=name, T=int(T), minutes=T * 0.72 / 60, N=int(N), n_common=len(common), r_pool=float(np.mean(pools)),
               r_pool_std=float(np.std(pools)), r_pools=pools, r_fold_mean=float(np.mean(per)), r_fold_std=float(np.std(per)),
               n_folds=len(per), r_folds=per)
    json.dump(res, open(f"{OUT}/{name.replace('^', 'p')}_T{T}_N{N}.json", "w"))
    print(name, T, N, len(common), round(res["r_pool"], 3), round(res["r_fold_mean"], 3), flush=True)


if __name__ == "__main__":
    {"feat": stage_feat, "cell": stage_cell}[sys.argv[1]](int(sys.argv[2]))

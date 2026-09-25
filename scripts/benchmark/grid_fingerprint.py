"""CoRR fingerprint over scan length x subjects. FC and FC^0.35 from the first s seconds of each
scan (TR 2 s); encoders from feats/fm_features/corr_{ckasmall,ckabig}_s{sec}.npz. Per cell: 20 random
subsets of N subjects with two scans (same seed for every encoder), nearest-neighbour ID accuracy each."""
import sys, os, glob, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_corr import spd_pow, subj_of
from paths import BENCH, FMF, REPO

CORR = f"{BENCH}/corr"
OUT = str(REPO / "results" / "grid_fp")
SECS = [40, 80, 120, 160, 240, 360, 0]
NS = [50, 100, 150, 200, 250, 300, 0]
ENC = ["FC", "FC^0.35", "F-BERT-1M", "F-BERT-8M"]
NREPS = 20


def fc_feats(alpha, sec):
    n = 400; iu = np.triu_indices(n, 0); off = iu[0] != iu[1]; X, ids = [], []
    for f in sorted(glob.glob(f"{CORR}/*_timeseries.pt")):
        d = torch.load(f, weights_only=False); ts = np.asarray(d["timeseries"], np.float32)
        if ts.shape[0] != 450: ts = ts.T
        lo, hi = d.get("schaefer_slice", (0, 400)); ts = ts[lo:hi]
        need = sec // 2 if sec else 40
        if ts.shape[0] != n or ts.shape[1] < need: continue
        if sec: ts = ts[:, :need]
        z = (ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-8)
        X.append(spd_pow(np.corrcoef(z), alpha, iu, off)); ids.append(os.path.basename(f).split("_atlas-")[0])
    return {i: x for i, x in zip(ids, X)}


def enc_feats(name, sec):
    stem = "ckasmall" if name == "F-BERT-1M" else "ckabig"
    d = np.load(f"{FMF}/corr_{stem}_s{sec}.npz", allow_pickle=True)
    ids = np.concatenate([d["train_subjects"], d["test_subjects"]]).astype(str)
    X = np.concatenate([d["train_pooled_embeddings"], d["test_pooled_embeddings"]]).astype(np.float32)
    return {i: x for i, x in zip(ids, X)}


def feats(name, sec):
    return fc_feats({"FC": 1.0, "FC^0.35": 0.35}[name], sec) if name.startswith("FC") else enc_feats(name, sec)


def idacc(X, subs):
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-8); C = np.corrcoef(Xz); np.fill_diagonal(C, -np.inf)
    return float(np.mean(subs[C.argmax(1)] == subs))


def main(task):
    os.makedirs(OUT, exist_ok=True)
    ei, rest = divmod(task, len(SECS) * len(NS)); si, ni = divmod(rest, len(NS))
    name, sec = ENC[ei], SECS[si]
    F = {e: feats(e, sec) for e in ENC}
    ids = sorted(set.intersection(*[set(v) for v in F.values()]))
    subs = np.array([subj_of(i) for i in ids]); ids = np.array(ids)
    counts = {s: int(np.sum(subs == s)) for s in set(subs)}
    keep = np.array([counts[s] >= 2 for s in subs]); ids, subs = ids[keep], subs[keep]
    usub = np.array(sorted(set(subs))); N = NS[ni] or len(usub); N = min(N, len(usub))
    X = np.stack([F[name][i] for i in ids]); accs = []
    for rep in range(NREPS):
        rng = np.random.RandomState(1000 * rep + N)
        pick = set(rng.choice(usub, size=N, replace=False)) if N < len(usub) else set(usub)
        m = np.array([s in pick for s in subs]); accs.append(idacc(X[m], subs[m]))
    res = dict(encoder=name, seconds=sec or int(os.environ.get("FULL_SEC", 0)), N=int(N), n_subjects=len(usub), n_scans=len(ids),
               acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)), accs=accs)
    json.dump(res, open(f"{OUT}/{name.replace('^','p')}_s{sec}_N{N}.json", "w"))
    print(name, sec, N, len(usub), round(res["acc_mean"], 3), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))

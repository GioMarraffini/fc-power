"""CoRR test-retest: rho = between/(between+within) identity variance, Idiff =
self-correlation minus other-correlation, ID-acc = nearest-neighbour
fingerprinting. Point estimate on the full cohort; std over 200 subsamples of
80% of the subjects with at least two scans. BENCH_SCH400=1 builds the FC rows
at Schaefer-400, as in the paper. Writes results/benchmark/corr.json.
"""
from __future__ import annotations
import sys, os, glob, json, time
import numpy as np, torch
from paths import BENCH, FMF, NATIVE, RESULTS

CORR = f"{BENCH}/corr"
FMDIR = FMF
OUT = RESULTS
SQRT2 = np.sqrt(2.0); NBOOT = 200
SCH400 = bool(os.environ.get("BENCH_SCH400"))


def spd_pow(C, a, iu, off):
    w, V = np.linalg.eigh(np.nan_to_num(C, nan=0.0)); w = np.clip(w, 1e-8, None) ** a
    v = ((V * w) @ V.T)[iu].astype(np.float32).copy(); v[off] *= SQRT2
    return v


def subj_of(scan_id):
    return scan_id.split("_ses")[0].split("_task")[0]


def _metrics(X, subs):
    """rho, Idiff, ID-acc on a scan set (subjects with >=2 scans already filtered)."""
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-8)
    grand = Xz.mean(0); between = np.zeros(Xz.shape[1]); within = np.zeros(Xz.shape[1])
    for s in set(subs):
        Xi = Xz[subs == s]; mu = Xi.mean(0)
        between += (mu - grand) ** 2 * len(Xi); within += Xi.var(0) * len(Xi)
    between /= len(Xz); within /= len(Xz)
    rho = float(np.mean(between / (between + within + 1e-12)))
    C = np.corrcoef(Xz); same = subs[:, None] == subs[None, :]; np.fill_diagonal(same, False)
    offdiag = ~np.eye(len(Xz), dtype=bool)
    idiff = float(C[same].mean() - C[offdiag & ~same].mean())
    Cn = C.copy(); np.fill_diagonal(Cn, -np.inf); nn = Cn.argmax(1)
    idacc = float(np.mean(subs[nn] == subs))
    return rho, idiff, idacc


def reliability(X, subs):
    subs = np.asarray(subs)
    uniq, counts = np.unique(subs, return_counts=True); keep = set(uniq[counts >= 2])
    m = np.array([s in keep for s in subs]); X, subs = X[m], subs[m]
    pt = _metrics(X, subs)
    # subsample bootstrap over subjects (80%, no replacement) for std
    us = np.array(sorted(set(subs))); rng = np.random.RandomState(0); boots = []
    for _ in range(NBOOT):
        sel = set(rng.choice(us, size=max(2, int(0.8 * len(us))), replace=False))
        mm = np.array([s in sel for s in subs])
        try: boots.append(_metrics(X[mm], subs[mm]))
        except Exception: pass
    b = np.array(boots)
    return pt, (float(b[:, 0].std()), float(b[:, 1].std()), float(b[:, 2].std())), int(m.sum()), len(set(subs))


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    n = 400 if SCH400 else 450
    iu = np.triu_indices(n, 0); off = iu[0] != iu[1]

    pts = sorted(glob.glob(f"{CORR}/*_timeseries.pt"))
    fcp, fcraw, ids = [], [], []
    for i, f in enumerate(pts):
        try:
            _d = torch.load(f, weights_only=False)
            ts = np.asarray(_d["timeseries"], np.float32)
            if ts.shape[0] != 450: ts = ts.T
            if SCH400:
                lo, hi = _d.get("schaefer_slice", (0, 400)); ts = ts[lo:hi]
            if ts.shape[0] != n:
                continue
            if ts.shape[1] < 40: continue
            z = (ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-8)
            C = np.corrcoef(z)
            fcp.append(spd_pow(C, 0.35, iu, off))
            fcraw.append(spd_pow(C, 1.0, iu, off))
            ids.append(os.path.basename(f).split("_atlas-")[0])
        except Exception: continue
        if (i + 1) % 200 == 0: print(f"  {i+1}/{len(pts)}", flush=True)
    ids = np.array(ids); subs = np.array([subj_of(x) for x in ids])
    reps = {"FC^0.35": np.stack(fcp), "FC": np.stack(fcraw)}

    for name, fn in [("Brain-JEPA", f"{NATIVE}/cohorts/corr/fm/corr_brainjepa_native.npz"),
                     ("BrainMass", "corr_brainmass.npz"),
                     ("BrainLM-111M", f"{NATIVE}/cohorts/corr/fm/corr_brainlm_native.npz"),
                     ("BrainLM-650M", f"{NATIVE}/cohorts/corr/fm/corr_brainlm650_native.npz"),
                     ("BrainHarmonix", f"{NATIVE}/cohorts/corr/fm/corr_brainharmonix_native.npz"),
                     ("Brain-Semantoks", "corr_semantoks.npz"),
                     ("CKA-small", "corr_ckasmall.npz"),
                     ("KL-small", "corr_klsmall.npz"),
                     ("CKA-big", "corr_ckabig.npz"),
                     ("KL-big", "corr_klbig.npz"),
                     ("FC-144s", "corr_fc144s.npz"),
                     ("FC^0.35-144s", "corr_fcp035144s.npz"),
                     ("CKA-small-144s", "corr_ckasmall144s.npz"),
                     ("CKA-big-144s", "corr_ckabig144s.npz")]:
        p = fn if fn.startswith(NATIVE) or os.path.isabs(fn) else f"{FMDIR}/{fn}"
        if not os.path.exists(p): continue
        d = np.load(p, allow_pickle=True)
        sid = np.concatenate([d["train_subjects"], d["test_subjects"]]).astype(str)
        X = np.concatenate([d["train_pooled_embeddings"], d["test_pooled_embeddings"]]).astype(np.float32)
        reps[name] = {s: X[i] for i, s in enumerate(sid)}

    print(f"\n[corr] {len(ids)} scans, {len(set(subs))} subjects\n", flush=True)
    res = {}
    for name, R in reps.items():
        if isinstance(R, dict):
            m = np.array([s in R for s in ids]); X = np.stack([R[s] for s in ids[m]]); sb = subs[m]
        else:
            X, sb = R, subs
        (rho, idiff, idacc), (rs, is_, as_), nx, ns = reliability(X, sb)
        res[name] = {"rho": rho, "rho_std": rs, "idiff": idiff, "idiff_std": is_,
                     "idacc": idacc, "idacc_std": as_, "n_scan": nx, "n_subj": ns}
        print(f"  {name:16s} rho {rho:.3f}±{rs:.3f}  Idiff {idiff:.3f}±{is_:.3f}  ID-acc {idacc:.3f}±{as_:.3f}  (n={nx})", flush=True)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(f"{OUT}/corr.json", "w"), indent=2)
    print(f"[done corr] {res['secs']}s", flush=True)


if __name__ == "__main__":
    main()

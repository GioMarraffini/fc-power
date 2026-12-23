"""Per-scan fingerprint hits on CoRR for every encoder, McNemar tests. FC rows at Schaefer-400 (BENCH_SCH400=1)."""
import sys, os, glob
import numpy as np, torch
import score_corr as R
from paths import VERIFY
from paired import mcnemar_tests, dump
OUT = f"{VERIFY}/paired_corr.json"
FILES = [("CKA-big", "corr_ckabig.npz"), ("CKA-small", "corr_ckasmall.npz"), ("Brain-Semantoks", "corr_semantoks.npz"), ("BrainMass", "corr_brainmass.npz"),
         ("FC-144s", "corr_fc144s.npz"), ("FC^0.35-144s", "corr_fcp035144s.npz"), ("CKA-small-144s", "corr_ckasmall144s.npz"), ("CKA-big-144s", "corr_ckabig144s.npz"),
         ("BrainHarmonix", f"{R.NATIVE}/cohorts/corr/fm/corr_brainharmonix_native.npz"), ("BrainLM-111M", f"{R.NATIVE}/cohorts/corr/fm/corr_brainlm_native.npz"),
         ("Brain-JEPA", f"{R.NATIVE}/cohorts/corr/fm/corr_brainjepa_native.npz"), ("BrainLM-650M", f"{R.NATIVE}/cohorts/corr/fm/corr_brainlm650_native.npz"),
         ("Brain-Semantoks-160s", "corr_semantoks160s.npz")]
assert R.SCH400, "set BENCH_SCH400=1"
n = 400; iu = np.triu_indices(n, 0); off = iu[0] != iu[1]
fcp, fcraw, ids = [], [], []
for f in sorted(glob.glob(f"{R.CORR}/*_timeseries.pt")):
    try:
        _d = torch.load(f, weights_only=False); ts = np.asarray(_d["timeseries"], np.float32)
        if ts.shape[0] != 450: ts = ts.T
        lo, hi = _d.get("schaefer_slice", (0, 400)); ts = ts[lo:hi]
        if ts.shape[0] != n or ts.shape[1] < 40: continue
        z = (ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-8); C = np.corrcoef(z)
        fcp.append(R.spd_pow(C, 0.35, iu, off)); fcraw.append(R.spd_pow(C, 1.0, iu, off)); ids.append(os.path.basename(f).split("_atlas-")[0])
    except Exception: continue
ids = np.array(ids); subs = np.array([R.subj_of(x) for x in ids])
reps = {"FC^0.35": {s: v for s, v in zip(ids, fcp)}, "FC": {s: v for s, v in zip(ids, fcraw)}}
for name, fn in FILES:
    p = fn if fn.startswith(R.NATIVE) or os.path.isabs(fn) else f"{R.FMDIR}/{fn}"
    if not os.path.exists(p): print(f"[skip {name}]", flush=True); continue
    d = np.load(p, allow_pickle=True); sid = np.concatenate([d["train_subjects"], d["test_subjects"]]).astype(str)
    X = np.concatenate([d["train_pooled_embeddings"], d["test_pooled_embeddings"]]).astype(np.float32); reps[name] = {s: X[i] for i, s in enumerate(sid)}
common = [s for s in ids if all(s in r for r in reps.values())]
sb = np.array([R.subj_of(s) for s in common]); uniq, counts = np.unique(sb, return_counts=True); keep = set(uniq[counts >= 2])
common = [s for s, u in zip(common, sb) if u in keep]; sb = np.array([R.subj_of(s) for s in common])
print(f"[corr] {len(common)} scans, {len(set(sb))} subjects on every encoder", flush=True)
hits, acc, std = {}, {}, {}
us = np.array(sorted(set(sb)))
for name, r in reps.items():
    X = np.stack([r[s] for s in common]).astype(np.float64); Xz = (X - X.mean(0)) / (X.std(0) + 1e-8)
    C = np.corrcoef(Xz); np.fill_diagonal(C, -np.inf); nn = C.argmax(1); h = sb[nn] == sb
    hits[name] = h.tolist(); acc[name] = float(h.mean())
    rng = np.random.RandomState(0); boots = []
    for _ in range(200):
        sel = set(rng.choice(us, size=int(0.8 * len(us)), replace=False)); mm = np.array([u in sel for u in sb])
        Xb = Xz[mm]; Xb = (Xb - Xb.mean(0)) / (Xb.std(0) + 1e-8); Cb = np.corrcoef(Xb); np.fill_diagonal(Cb, -np.inf)
        boots.append(float((sb[mm][Cb.argmax(1)] == sb[mm]).mean()))
    std[name] = float(np.std(boots)); print(f"  {name:22s} ID-acc={h.mean():.4f} +/- {std[name]:.4f}", flush=True)
out = {"n_scan": len(common), "n_subj": len(set(sb)), "idacc": acc, "idacc_std": std, "hits": hits}
out["tests"] = mcnemar_tests(hits)
dump(OUT, out)

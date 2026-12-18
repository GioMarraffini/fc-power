#!/usr/bin/env python3
"""BrainLM, Brain-JEPA and BrainHarmonix embeddings of AOMIC, ABIDE-I, ADHD-200 and CoRR,
from the inputs their released code prepares, written in the format of the paper's scorers.

Reviewer fpJF, Q2. Reads $FCPOWER_DATA/native/cohorts/<cohort>/raw/<scan>.npz from
native_cohort_parcellate.py. Per scan, the stored fMRIPrep confounds (24 motion parameters,
white matter, CSF) are regressed out with an intercept, so each region keeps its mean BOLD
level; ABIDE's C-PAC output is already nuisance-regressed and is used as is. Then, as on
HCP-YA (native_encode.py, native_harmonix.py):

  Brain-JEPA     50 Tian-S3 regions, then Schaefer-400 in 17-network order; robust scaling by
                 the median and IQR, across the cohort's scans, of each region's temporal mean;
                 160 frames, at temporal stride 3 when TR < 1 s (as for UK Biobank and HCP-YA)
                 and consecutive otherwise (as for ADNI in the Brain-JEPA paper); target
                 encoder, mean over tokens
  BrainLM        A424 regions sorted by y coordinate; robust scaling by the median and IQR of
                 each region over the first 200 volumes of every scan; divided by 5.6430855;
                 200 volumes; CLS token; checkpoint tensors verified one by one
  BrainHarmonix  Schaefer-400, 17-network order; robust scaling as for Brain-JEPA; patch length
                 round(48 * 0.735 / TR); up to 18 patches, zero padding and attention mask;
                 encoder_ema weights; attention-masked mean over tokens
  mean level     each region's temporal mean (A424 and the 450 Brain-JEPA regions), no model

Scans shorter than a model's window are padded with their last volume (Brain-JEPA, BrainLM).
Before any of this, each scan is scaled so that its whole-brain mean (the mean of the A424
regional means) is 10000, the grand-mean scaling the UK Biobank (FSL) and HCP pipelines apply
and fMRIPrep and C-PAC do not; without it the robust scaling across subjects measures scanner gain.

    python native_cohort_encode.py --cohort corr --models brainjepa brainlm_111M brainlm_650M brainharmonix control
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import BFM, OUT  # noqa: E402
import numpy as np, torch  # noqa: E402
import native_encode as E  # noqa: E402

STANDARD_TIME = 48 * 0.735
N_PATCHES = 18
GRAND_MEAN = 10000.0     # UK Biobank and HCP volumes are scaled to a whole-brain mean of 10000; fMRIPrep and C-PAC outputs are not


def load_cohort(cohort):
    files = sorted(f for f in glob.glob(f"{OUT}/cohorts/{cohort}/raw/*.npz") if not f.endswith(".tmp.npz"))
    scans = []
    for f in files:
        d = np.load(f)
        x = {k: d[k].astype(np.float64) for k in ("sch17", "tian", "a424")}
        C = d["confounds"].astype(np.float64)
        T = x["a424"].shape[1]
        if C.size and len(C) == T:                       # regress confounds with an intercept: the mean stays
            Cc = C - C.mean(0, keepdims=True)
            for k in x:
                beta, *_ = np.linalg.lstsq(Cc, (x[k] - x[k].mean(1, keepdims=True)).T, rcond=None)
                x[k] = x[k] - (Cc @ beta).T
        tr = float(d["tr"])
        tr = tr / 1000.0 if tr > 20 else tr             # some CoRR headers store the TR in milliseconds
        g = float(np.mean([v.mean() for v in x["a424"]]))
        for k in x:                                     # grand-mean scaling to 10000, as the UK Biobank (FSL) and HCP pipelines do
            x[k] = x[k] * (GRAND_MEAN / g)
        scans.append(dict(id=os.path.basename(f)[:-4], tr=tr, T=T, grand_mean_before=g, **x))
    return scans


def robust_level(blocks):
    """Median and IQR across scans of each region's temporal mean (Brain-JEPA, BrainHarmonix)."""
    m = np.stack([b.mean(1) for b in blocks])
    return np.median(m, 0), np.percentile(m, 75, 0) - np.percentile(m, 25, 0)


def fit_len(x, n):
    return x[:, :n] if x.shape[1] >= n else np.concatenate([x, np.repeat(x[:, -1:], n - x.shape[1], 1)], 1)


def jepa_inputs(scans):
    R = [np.concatenate([s["tian"], s["sch17"]], 0) for s in scans]
    med, iqr = robust_level(R)
    out = []
    for s, r in zip(scans, R):
        z = (r - med[:, None]) / iqr[:, None]
        if s["tr"] < 1.0 and z.shape[1] >= 160:
            idx = E.official_index(0.0, 480, 160, z.shape[1])
            out.append(z[:, idx])
        else:
            out.append(fit_len(z, 160))
    return np.stack(out).astype(np.float32)


def brainlm_inputs(scans):
    P = np.concatenate([s["a424"][:, :200].T for s in scans], 0)
    med = np.median(P, 0); iqr = np.percentile(P, 75, 0) - np.percentile(P, 25, 0)
    o = E.ysort()
    return np.stack([fit_len(((s["a424"] - med[:, None]) / iqr[:, None])[o], 200) / E.MAXV for s in scans]).astype(np.float32)


@torch.no_grad()
def harmonix_embed(scans, dev):
    import models.brainharmony.inference as BH
    med, iqr = robust_level([s["sch17"] for s in scans])
    model, cfg = BH.load_model(tr=0.72, device=dev, num_patches=N_PATCHES)
    out = np.zeros((len(scans), 768), np.float32)
    groups = {}
    for i, s in enumerate(scans):
        groups.setdefault(int(round(STANDARD_TIME / s["tr"])), []).append(i)
    for ps, idx in sorted(groups.items()):
        tp = ps * N_PATCHES
        print(f"  BrainHarmonix: {len(idx)} scans with patch length {ps} (TR {scans[idx[0]]['tr']:.3f} s)", flush=True)
        for j in range(0, len(idx), 1):          # one scan per pass: up to 7200 tokens with full attention
            b = idx[j:j + 1]; xb = np.zeros((len(b), 1, 400, tp), np.float32); masks = []
            for k, i in enumerate(b):
                z = (scans[i]["sch17"] - med[:, None]) / iqr[:, None]; n = min(z.shape[1], tp)
                xb[k, 0, :, :n] = z[:, :n]
                m1 = torch.zeros(N_PATCHES, dtype=torch.int); m1[:int(np.ceil(n / ps))] = 1; masks.append(m1.repeat(400))
            x = torch.from_numpy(xb).to(dev); m = torch.stack(masks).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model(x, ps, attention_mask=m)
            h = h.float(); w = m.to(h.dtype).unsqueeze(-1)
            out[b] = ((h * w).sum(1) / w.sum(1).clamp(min=1)).cpu().numpy()
    return out


def save_fm(cohort, name, ids, X):
    d = f"{OUT}/cohorts/{cohort}/fm"; os.makedirs(d, exist_ok=True)
    np.savez(f"{d}/{cohort}_{name}.npz", train_subjects=np.array(ids), test_subjects=np.array([], dtype=str),
             train_pooled_embeddings=X.astype(np.float32), test_pooled_embeddings=np.zeros((0, X.shape[1]), np.float32))
    print(f"[saved] {d}/{cohort}_{name}.npz  {X.shape}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["corr", "adhd", "abide", "aomic"])
    ap.add_argument("--models", nargs="+", default=["brainjepa", "brainlm_111M", "brainlm_650M", "brainharmonix", "control"])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time(); scans = load_cohort(a.cohort); ids = [s["id"] for s in scans]
    trs = sorted(set(round(s["tr"], 3) for s in scans)); Ts = np.array([s["T"] for s in scans])
    gm = np.array([s["grand_mean_before"] for s in scans])
    print(f"[{a.cohort}] grand mean before scaling: median {np.median(gm):.1f}, 5-95% {np.percentile(gm, 5):.1f}..{np.percentile(gm, 95):.1f}, "
          f"max / min {gm.max() / gm.min():.1f}", flush=True)
    lvl = np.median([np.median(s["a424"].mean(1)) for s in scans])
    print(f"[{a.cohort}] {len(scans)} scans ({time.time() - t0:.0f}s); TRs {trs}; volumes {Ts.min()}..{Ts.max()} (median {int(np.median(Ts))}); "
          f"median regional BOLD level {lvl:.1f}", flush=True)
    for m in a.models:
        t1 = time.time()
        if m == "control":
            save_fm(a.cohort, "meanlevel_a424", ids, np.stack([s["a424"].mean(1) for s in scans]))
            save_fm(a.cohort, "meanlevel_450", ids, np.stack([np.concatenate([s["tian"], s["sch17"]]).mean(1) for s in scans]))
        elif m == "brainjepa":
            model, _ = E.load_jepa("brainjepa", dev)
            X, _ = E.jepa_forward(model, None, jepa_inputs(scans), dev)
            save_fm(a.cohort, "brainjepa_native", ids, X); del model
        elif m.startswith("brainlm"):
            size = m.split("_")[1]; enc = E.load_brainlm(size, dev, 0.0, True)
            save_fm(a.cohort, f"brainlm{'' if size == '111M' else '650'}_native", ids, E.brainlm_cls(enc, brainlm_inputs(scans), dev)); del enc
        elif m == "brainharmonix":
            save_fm(a.cohort, "brainharmonix_native", ids, harmonix_embed(scans, dev))
        torch.cuda.empty_cache()
        print(f"[{a.cohort}] {m} done ({time.time() - t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

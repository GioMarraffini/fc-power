#!/usr/bin/env python3
"""Table: the same top-k eigenvectors with raw and with flattened eigenvalues.

    python scripts/table_matched.py --render     # from results/matched_topk.json
    python scripts/table_matched.py --compute    # from the HCP-YA timeseries

Each subject's Ledoit-Wolf shrunk covariance is eigendecomposed once. For k in
{1, 5, 10, 20, 40, 100, 400} the matrix is rebuilt from the top-k eigenvectors
with eigenvalues lambda (alpha = 1) or lambda^0.35, vectorised, and scored with
the correlation-kernel KRR on family-aware folds. The eigenvectors are identical
in both columns, so the difference is the eigenvalue weighting alone.

Cohort: HCP-YA Schaefer-400 subjects with all 4800 volumes (939). Folds: 3
repetitions of 10 family-aware folds; mean and std over the 30 fold values.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from decimal import Decimal, ROUND_HALF_UP


def r3(x):
    """Round half up to 3 decimals (the stored summaries are 4-decimal)."""
    return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "matched_topk.json"
P = 400
ALPHA = 0.35
KS = (1, 5, 10, 20, 40, 100, 400)
ROWS = [(1, "top-1"), (20, "top-20"), (40, "top-40"), (400, "all 400")]


def compute(data_root, out=OUT, reps=3):
    import pandas as pd
    import torch

    HCP = f"{data_root}/hcp_cognition"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    I = torch.eye(P, device=dev)
    TIU = torch.triu_indices(P, P, 0).to(dev)
    SQ2 = torch.where(TIU[0] != TIU[1], torch.sqrt(torch.tensor(2.0, device=dev)),
                      torch.tensor(1.0, device=dev))

    def b_eigh_desc(M):
        w, V = torch.linalg.eigh((M + M.transpose(-1, -2)) / 2)
        return w.clamp_min(1e-7).flip(-1), V.flip(-1)

    def lw_shrink(Z):
        Pp, T = Z.shape; S = (Z @ Z.T) / T; mu = torch.trace(S) / Pp
        d2 = torch.sum((S - mu * I) ** 2) / Pp
        n2 = (Z * Z).sum(0); quad = (Z * (S @ Z)).sum()
        b2 = ((n2 ** 2).sum() - 2 * quad + T * torch.sum(S * S)) / (Pp * T * T)
        lam = (torch.clamp(b2, max=d2) / (d2 + 1e-12)).clamp(0, 1)
        return lam * mu * I + (1 - lam) * S

    def zscore(ts):
        ts = ts - ts.mean(1, keepdim=True); return ts / (ts.std(1, keepdim=True) + 1e-6)

    def vsym(M): return M[..., TIU[0], TIU[1]] * SQ2

    def pk(X):
        X = X - X.mean(1, keepdims=True); n = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / (n + 1e-8); return X @ X.T

    def band_feat(w, V, lo, hi, a):
        Vb = V[:, :, lo:hi]; wb = w[:, lo:hi]
        return vsym(Vb @ torch.diag_embed(wb.pow(a)) @ Vb.transpose(-1, -2))

    def fold_r(K, y, tr, te):
        cut = int(len(tr) * 0.8); it = tr[:cut]; yi = y[it]; ba, br = 1.0, -2
        for al in (0.01, 0.1, 1, 10, 100):
            c = np.linalg.solve(K[np.ix_(it, it)] + al * np.eye(len(it)), yi - yi.mean())
            pv = K[np.ix_(tr[cut:], it)] @ c + yi.mean()
            v = np.corrcoef(pv, y[tr[cut:]])[0, 1] if pv.std() > 1e-9 else -2
            if v > br: br, ba = v, al
        c = np.linalg.solve(K[np.ix_(tr, tr)] + ba * np.eye(len(tr)), y[tr] - y[tr].mean())
        pred = K[np.ix_(te, tr)] @ c + y[tr].mean()
        return np.corrcoef(pred, y[te])[0, 1] if pred.std() > 1e-9 else 0.0

    def cv_r(Kmat, y, g):
        rs = []
        for rep in range(reps):
            uniq = np.array(sorted(set(g))); r0 = np.random.default_rng(rep); r0.shuffle(uniq)
            g2f = {gg: i for i, gr in enumerate(np.array_split(uniq, 10)) for gg in gr}
            fo = np.array([g2f[x] for x in g])
            for ff in range(10):
                tr, te = np.where(fo != ff)[0], np.where(fo == ff)[0]
                if len(te) < 3 or len(tr) < 20: continue
                rs.append(fold_r(Kmat, y, tr, te))
        return round(float(np.mean(rs)), 4), round(float(np.std(rs)), 4)

    fam = {str(r["participant_id"]).split(".")[0]: str(r["Family_ID"])
           for _, r in pd.read_csv(f"{HCP}/family_ids.csv").iterrows()}
    Z, y, g = [], [], []
    for split in ("train", "test"):
        for _, r in pd.read_csv(f"{HCP}/{split}/cognition_scores.csv").iterrows():
            sid = str(r["participant_id"]).split(".")[0]
            f = f"{HCP}/parcellated/schaefer400/{split}/{sid}_schaefer400.npy"
            if not os.path.exists(f): continue
            a = np.load(f).astype(np.float32)
            if a.shape[0] != P: a = a.T
            if a.shape[0] != P or a.shape[1] != 4800 or not np.isfinite(a).all(): continue
            Z.append(torch.from_numpy(a).to(dev)); y.append(float(r["cognition_factor"]))
            g.append(fam.get(sid, "_s" + sid))
    N = len(y); y = np.array(y); g = np.array(g); print(f"N={N}", flush=True)
    Wf = torch.empty(N, P, device=dev); Vf = torch.empty(N, P, P, device=dev)
    for s in range(N):
        w, V = b_eigh_desc(lw_shrink(zscore(Z[s]))); Wf[s] = w; Vf[s] = V
    res = {}
    for a in (1.0, ALPHA):
        for k in KS:
            X = band_feat(Wf, Vf, 0, k, a).cpu().numpy().astype(np.float64)
            m, sd = cv_r(pk(X), y, g); res[f"a{a}_top{k}"] = [m, sd]
            print(f"alpha={a} top-{k}: r={m}+/-{sd}", flush=True)
    json.dump(res, open(out, "w"), indent=2)


def render(path=OUT):
    d = json.loads(Path(path).read_text())
    for k, lab in ROWS:
        raw, pw = d[f"a1.0_top{k}"], d[f"a{ALPHA}_top{k}"]
        print(f"{lab} & ${r3(raw[0])} \\pm {r3(raw[1])}$ & ${r3(pw[0])} \\pm {r3(pw[1])}$ \\\\")
    print()
    print("cumulative, lambda^0.35: " + ", ".join(f"top-{k} {d[f'a{ALPHA}_top{k}'][0]:.3f}" for k in KS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--data", default=os.environ.get("FCPOWER_DATA", "data"))
    a = ap.parse_args()
    if a.compute:
        compute(a.data)
    if a.render or not a.compute:
        render()


if __name__ == "__main__":
    main()

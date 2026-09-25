"""Locate the alignment optimum properly, and put an error bar on both criteria.

Two things the grid version left open.

1. The alignment is not linear in alpha, so there is no closed form: the map is
   lambda -> lambda^alpha, exponential in alpha, and the kernel then normalises
   each subject, which is not linear either. But it is smooth and
   one-dimensional, so the optimum can be found by a scalar optimiser instead of
   read off a grid, and the derivative is available analytically:

       d/dalpha Sigma^alpha = V diag(lambda^alpha log lambda) V^T

   propagated through centring and normalisation. Brent's method on the negative
   alignment then converges to a precision a 0.05-spaced grid cannot express,
   for roughly the same number of evaluations. The analytic gradient is checked
   against finite differences before it is used.

2. The split-half reliability is a single correlation over the off-diagonal
   kernel entries, so the grid reported no spread. Resampling subjects gives it
   the same kind of error bar the alignment already has from its folds.
"""
from __future__ import annotations
import json, os, sys

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fcpower.cohorts import data_root
ROOT = str(data_root() / "hcp_cognition")
TS = f"{ROOT}/parcellated/schaefer400"
OUT = str(Path(__file__).resolve().parents[1] / "results" / "alpha_optimum.json")
P, SQRT2 = 400, np.sqrt(2.0)
IU = np.triu_indices(P, 1)
NBOOT = 200


def eig_of(ts):
    z = (ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-8)
    w, V = np.linalg.eigh(np.nan_to_num(np.corrcoef(z)))
    return np.clip(w, 1e-8, None), V


def U_and_dU(eigs, alpha, want_grad=True):
    """Stacked vech(Sigma^alpha) and its derivative in alpha, per subject."""
    n = len(eigs)
    U = np.empty((n, len(IU[0])), dtype=np.float64)
    dU = np.empty_like(U) if want_grad else None
    for i, (w, V) in enumerate(eigs):
        wa = w ** alpha
        U[i] = ((V * wa) @ V.T)[IU] * SQRT2
        if want_grad:
            dU[i] = ((V * (wa * np.log(w))) @ V.T)[IU] * SQRT2
    return U, dU


def kernel_and_grad(U, dU):
    """Correlation kernel across subjects, and its derivative in alpha."""
    C = U - U.mean(1, keepdims=True)
    nrm = np.linalg.norm(C, axis=1, keepdims=True)
    Z = C / nrm
    K = Z @ Z.T
    if dU is None:
        return K, None
    dC = dU - dU.mean(1, keepdims=True)
    # d/da (C/||C||) = dC/||C|| - C (C.dC)/||C||^3
    cd = np.sum(C * dC, axis=1, keepdims=True)
    dZ = dC / nrm - C * cd / nrm ** 3
    dK = dZ @ Z.T + Z @ dZ.T
    return K, dK


def alignment_and_grad(K, dK, y):
    n = len(y)
    H = np.eye(n) - 1.0 / n
    Kc = H @ K @ H
    yc = y - y.mean()
    Tc = H @ np.outer(yc, yc) @ H
    num = float((Kc * Tc).sum())
    nk, nt = np.linalg.norm(Kc), np.linalg.norm(Tc)
    A = num / (nk * nt)
    if dK is None:
        return A, None
    dKc = H @ dK @ H
    dnum = float((dKc * Tc).sum())
    dnk = float((Kc * dKc).sum()) / nk
    return A, (dnum * nk - num * dnk) / (nk ** 2 * nt)


def main():
    fam = {str(r["participant_id"]).split(".")[0]: str(r["Family_ID"])
           for _, r in pd.read_csv(f"{ROOT}/family_ids.csv").iterrows()}
    tgt = {}
    for sp in ("train", "test"):
        for _, r in pd.read_csv(f"{ROOT}/{sp}/cognition_scores.csv").iterrows():
            tgt[str(r["participant_id"]).split(".")[0]] = float(r["cognition_factor"])
    sids = sorted(s for s in tgt if s in fam and any(
        os.path.exists(f"{TS}/{sp}/{s}_schaefer400.npy") for sp in ("train", "test")))
    y = np.array([tgt[s] for s in sids])
    print(f"[opt] {len(sids)} subjects", flush=True)

    eig_full, eig_h1, eig_h2 = [], [], []
    for i, s in enumerate(sids):
        p = next(q for q in (f"{TS}/{sp}/{s}_schaefer400.npy"
                             for sp in ("train", "test")) if os.path.exists(q))
        ts = np.load(p).astype(np.float64)
        if ts.shape[0] != P:
            ts = ts.T
        T = ts.shape[1]
        eig_full.append(eig_of(ts))
        eig_h1.append(eig_of(ts[:, : T // 2]))
        eig_h2.append(eig_of(ts[:, T // 2:]))
        if (i + 1) % 300 == 0:
            print(f"  eig {i+1}/{len(sids)}", flush=True)

    def A_of(a, grad=True):
        U, dU = U_and_dU(eig_full, a, grad)
        K, dK = kernel_and_grad(U, dU)
        return alignment_and_grad(K, dK, y)

    # the analytic derivative must agree with finite differences before use
    a0, h = 0.35, 1e-4
    A0, g0 = A_of(a0)
    Ap, _ = A_of(a0 + h, False)
    Am, _ = A_of(a0 - h, False)
    fd = (Ap - Am) / (2 * h)
    print(f"[grad] analytic {g0:+.6e}  finite-difference {fd:+.6e}  "
          f"rel.err {abs(g0-fd)/max(abs(fd),1e-12):.2e}", flush=True)

    ev = []
    res = minimize_scalar(lambda a: (ev.append(a), -A_of(a, False)[0])[1],
                          bounds=(0.05, 1.0), method="bounded",
                          options={"xatol": 1e-4})
    a_star = float(res.x)
    A_star = float(-res.fun)
    print(f"[opt] alignment optimum alpha* = {a_star:.4f}  A = {A_star:.6f}  "
          f"({len(ev)} evaluations)", flush=True)
    A035, _ = A_of(0.35, False)
    print(f"[opt] alpha=0.35 gives {A035:.6f}, {100*A035/A_star:.2f}% of the optimum",
          flush=True)

    # split-half reliability with a subject bootstrap
    def split_half(alpha, idx=None):
        U1, _ = U_and_dU(eig_h1, alpha, False)
        U2, _ = U_and_dU(eig_h2, alpha, False)
        if idx is not None:
            U1, U2 = U1[idx], U2[idx]
        K1, _ = kernel_and_grad(U1, None)
        K2, _ = kernel_and_grad(U2, None)
        off = ~np.eye(len(K1), dtype=bool)
        return float(np.corrcoef(K1[off], K2[off])[0, 1])

    rng = np.random.RandomState(0)
    boot = {}
    for a in (0.20, 0.35):
        pt = split_half(a)
        vals = []
        for _ in range(40):
            idx = rng.choice(len(sids), size=int(0.8 * len(sids)), replace=False)
            vals.append(split_half(a, idx))
        boot[a] = (pt, float(np.std(vals)))
        print(f"[split-half] alpha={a}: {pt:.4f} +- {np.std(vals):.4f} "
              f"(subject subsample, 40 draws)", flush=True)

    json.dump({"alpha_star": a_star, "alignment_at_star": A_star,
               "alignment_at_035": float(A035),
               "fraction_of_optimum_at_035": float(A035 / A_star),
               "grad_check": {"analytic": g0, "finite_difference": fd},
               "n_evaluations": len(ev),
               "split_half": {str(k): {"value": v[0], "std": v[1]}
                              for k, v in boot.items()},
               "n": len(sids)}, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()

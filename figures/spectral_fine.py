"""
Fine-grained (mode-by-mode) analysis of the top eigenmodes (ranks 0..49).
Per single mode i (descending lambda):
  - mean_lambda
  - consist_group : (v_s,i . u_grp,i)^2 averaged over subjects        (sign-safe, squared)
  - reliab_window: max_{j in i+-2}(v_Ahalf,i . v_Bhalf,j)^2 avg        (robust to mode-swaps)
  - edge_sim     : mean pairwise corr of rank-1 edge patterns          (sign-safe)
  - cog_standalone: family-CV cognition from JUST that mode (lambda_i^0.35 v_i v_i^T)
Plus cumulative top-k cognition (k=1..50, then 60..100) -> per-mode MARGINAL gain.
-> spectral_fine.json
"""
import json, os
import numpy as np, pandas as pd, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent
HCP = f"{os.environ.get('FCPOWER_DATA', 'data')}/hcp_cognition"
OUT = str(HERE)
P, A, NMODES = 400, 0.35, 50
dev = "cuda" if torch.cuda.is_available() else "cpu"
I = torch.eye(P, device=dev)
TIU = torch.triu_indices(P, P, 0).to(dev)
SQ2 = torch.where(TIU[0] != TIU[1], torch.sqrt(torch.tensor(2.0, device=dev)), torch.tensor(1.0, device=dev))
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
def vsym(M): return (M[..., TIU[0], TIU[1]] * SQ2)
def pk(X):
    X = X - X.mean(1, keepdims=True); n = np.linalg.norm(X, axis=1, keepdims=True); X = X/(n+1e-8); return X @ X.T
def fold_r(K, y, tr, te):
    cut = int(len(tr)*0.8); it = tr[:cut]; yi = y[it]; ba, br = 1.0, -2
    for al in (0.01, 0.1, 1, 10, 100):
        c = np.linalg.solve(K[np.ix_(it, it)]+al*np.eye(len(it)), yi-yi.mean())
        pv = K[np.ix_(tr[cut:], it)] @ c + yi.mean()
        v = np.corrcoef(pv, y[tr[cut:]])[0, 1] if pv.std() > 1e-9 else -2
        if v > br: br, ba = v, al
    c = np.linalg.solve(K[np.ix_(tr, tr)]+ba*np.eye(len(tr)), y[tr]-y[tr].mean())
    pred = K[np.ix_(te, tr)] @ c + y[tr].mean()
    return np.corrcoef(pred, y[te])[0, 1] if pred.std() > 1e-9 else 0.0
def cv_r(Kmat, y, g, reps=3):
    rs = []
    for rep in range(reps):
        uniq = np.array(sorted(set(g))); r0 = np.random.default_rng(rep); r0.shuffle(uniq)
        g2f = {gg: i for i, gr in enumerate(np.array_split(uniq, 10)) for gg in gr}; fo = np.array([g2f[x] for x in g])
        for ff in range(10):
            tr, te = np.where(fo != ff)[0], np.where(fo == ff)[0]
            if len(te) < 3 or len(tr) < 20: continue
            rs.append(fold_r(Kmat, y, tr, te))
    return round(float(np.mean(rs)), 4), round(float(np.std(rs)), 4)
def mode_feat(w, V, i, a):           # rank-1: lambda_i^a v_i v_i^T  (N,edges)
    vi = V[:, :, i]; out = (vi.unsqueeze(2) * vi.unsqueeze(1))          # N,P,P
    return (w[:, i].pow(a).view(-1, 1) * vsym(out))
def band_feat(w, V, lo, hi, a):      # cumulative band
    Vb = V[:, :, lo:hi]; wb = w[:, lo:hi]
    return vsym(Vb @ torch.diag_embed(wb.pow(a)) @ Vb.transpose(-1, -2))

def main():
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
            Z.append(torch.from_numpy(a).to(dev)); y.append(float(r["cognition_factor"])); g.append(fam.get(sid, "_s"+sid))
    N = len(y); y = np.array(y); g = np.array(g); print(f"N={N}", flush=True)
    Wf = torch.empty(N, P, device=dev); Vf = torch.empty(N, P, P, device=dev)
    Va = torch.empty(N, P, P, device=dev); Vb = torch.empty(N, P, P, device=dev)
    Cbar = torch.zeros(P, P, device=dev)
    for s in range(N):
        S = lw_shrink(zscore(Z[s])); Cbar += S
        w, V = b_eigh_desc(S); Wf[s] = w; Vf[s] = V
        _, va = b_eigh_desc(lw_shrink(zscore(Z[s][:, :2400]))); Va[s] = va
        _, vb = b_eigh_desc(lw_shrink(zscore(Z[s][:, 2400:]))); Vb[s] = vb
    _, Ugrp = b_eigh_desc(Cbar / N)
    modes = []
    for i in range(NMODES):
        consist = float(((Vf[:, :, i] * Ugrp[:, i]).sum(1)) .pow(2).mean())
        lo, hi = max(0, i-2), min(P, i+3)
        rel = float(torch.einsum('np,npj->nj', Va[:, :, i], Vb[:, :, lo:hi]).pow(2).max(1).values.mean())
        Xi = mode_feat(Wf, Vf, i, A).cpu().numpy().astype(np.float64)
        Ki = pk(Xi); edge_sim = float((Ki.sum() - np.trace(Ki)) / (N*N - N))
        cr, cs = cv_r(Ki, y, g)
        row = {"rank": i, "mean_lambda": round(float(Wf[:, i].mean()), 3), "consist_group": round(consist, 4),
               "reliab_window": round(rel, 4), "edge_sim": round(edge_sim, 4), "cog_standalone": cr, "cog_sd": cs}
        modes.append(row); print(row, flush=True)
    cum = {}; prev = 0.0
    ks = list(range(1, NMODES+1)) + [60, 70, 80, 100]
    for k in ks:
        X = band_feat(Wf, Vf, 0, k, A).cpu().numpy().astype(np.float64)
        m, sd = cv_r(pk(X), y, g); cum[k] = {"cog": m, "sd": sd, "marginal": round(m - prev, 4)}; prev = m
        print(f"cumulative top-{k}: r={m}+/-{sd} marginal={cum[k]['marginal']}", flush=True)
    json.dump({"N": N, "modes": modes, "cumulative": cum}, open(f"{OUT}/spectral_fine.json", "w"), indent=2)
    print("SPECTRAL_FINE_DONE", flush=True)

if __name__ == "__main__":
    main()

"""One cell of the subjects-by-duration grid behind fig:curves.

    CELL=<i> python figures/heatmap_cell2.py    # i in 0..71, one cell per process

Task i selects (N, T) = (NGRID[i // 9], TGRID[i % 9]): N subjects drawn at
random from the HCP-YA Schaefer-400 subjects with all 4800 volumes, the first T
volumes of each. Five representations are scored with the correlation-kernel
KRR on family-aware folds, 3 draws of 10 folds; the cell holds the mean and std
over the 30 fold values. Writes cells/cell_N{N}_T{T}.json; a cell already
present is skipped. figures/aggregate_heatmap.py collects the grid.
"""
import json, os, glob
import numpy as np, pandas as pd, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent
HCP = f"{os.environ.get('FCPOWER_DATA', 'data')}/hcp_cognition"
OUT = str(HERE / "cells")
P, R, A, GRAMTP = 400, 300, 0.35, 512
dev = "cuda" if torch.cuda.is_available() else "cpu"
I = torch.eye(P, device=dev)
TIU = torch.triu_indices(P, P, 0).to(dev)
SQ2 = torch.where(TIU[0] != TIU[1], torch.sqrt(torch.tensor(2.0, device=dev)), torch.tensor(1.0, device=dev))
NGRID = [50, 100, 150, 250, 350, 500, 700, 939]
TGRID = [150, 300, 600, 900, 1200, 1800, 2400, 3600, 4800]
def b_eigh(M):
    w, V = torch.linalg.eigh((M + M.transpose(-1, -2)) / 2); return w.clamp_min(1e-7), V
def mpow1(M, p):
    w, V = b_eigh(M); return V @ torch.diag(w.pow(p)) @ V.T
def _logm(M):
    w, V = b_eigh(M); return V @ torch.diag_embed(w.log()) @ V.transpose(-1, -2)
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
def vlow(M):
    n = M.shape[-1]; idx = torch.tril_indices(n, n, -1, device=M.device); return M[..., idx[0], idx[1]]
def corr_b(S):
    d = torch.rsqrt(torch.diagonal(S, dim1=-2, dim2=-1).clamp_min(1e-8)); return d.unsqueeze(-1) * S * d.unsqueeze(-2)
def frechet(covs, it=4, ch=512):
    G = covs.mean(0)
    for _ in range(it):
        Gh = mpow1(G, -0.5); acc = torch.zeros(P, P, device=dev)
        for i in range(0, len(covs), ch):
            w, V = b_eigh(Gh @ covs[i:i+ch] @ Gh); acc += (V @ torch.diag_embed(w.log()) @ V.transpose(-1, -2)).sum(0)
        w2, V2 = b_eigh(acc/len(covs)); G = mpow1(G, 0.5) @ (V2 @ torch.diag(w2.exp()) @ V2.T) @ mpow1(G, 0.5)
    return G
def pk(X):
    X = X - X.mean(1, keepdim=True); X = X/(X.norm(dim=1, keepdim=True)+1e-8); return (X @ X.T).cpu().numpy()
def fold_r(K, y, tr, te):
    cut = int(len(tr)*0.8); it = tr[:cut]; yi = y[it]; ba, br = 1.0, -2
    for al in (0.01, 0.1, 1, 10, 100):
        c = np.linalg.solve(K[np.ix_(it, it)]+al*np.eye(len(it)), yi-yi.mean())
        pv = K[np.ix_(tr[cut:], it)] @ c + yi.mean()
        v = np.corrcoef(pv, y[tr[cut:]])[0, 1] if pv.std() > 0 else -2
        if v > br: br, ba = v, al
    c = np.linalg.solve(K[np.ix_(tr, tr)]+ba*np.eye(len(tr)), y[tr]-y[tr].mean())
    return np.corrcoef(K[np.ix_(te, tr)] @ c + y[tr].mean(), y[te])[0, 1]


def already_done():
    done = set()
    for f in glob.glob(f"{OUT}/cell_*.json"):
        try:
            d = json.load(open(f)); done.add((int(d["N"]), int(d["T"])))
        except Exception:
            pass
    return done


def main():
    tid = int(os.environ.get("CELL", "0"))
    ni, ti = tid // len(TGRID), tid % len(TGRID); Ntar = NGRID[ni]; Tpt = TGRID[ti]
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
            Z.append(zscore(torch.from_numpy(a))); y.append(float(r["cognition_factor"])); g.append(fam.get(sid, "_s"+sid))
    Nall = len(y); Ntar = Nall if Ntar >= Nall else Ntar
    y = np.array(y); g = np.array(g)
    if (Ntar, Tpt) in already_done():
        print(f"task {tid}: (N={Ntar},T={Tpt}) already done -> skip", flush=True); return
    print(f"task {tid}: N={Ntar}/{Nall} T={Tpt}", flush=True)
    methods = ("pearson", "tangent", "fc_tucker", "stack", "power035")
    pooled = {m: [] for m in methods}
    tp = torch.arange(Tpt)   # the first Tpt volumes
    for rep in range(3):
        rng = np.random.default_rng(900+rep); idx = rng.choice(Nall, Ntar, replace=False)
        covs, Ws, Vs, TK, FCl = [], [], [], [], []
        for s in idx:
            Zt = Z[s][:, tp].to(dev); S = lw_shrink(Zt); covs.append(S)
            w, V = b_eigh(S); Ws.append(w); Vs.append(V)
            Zg = Zt if Zt.shape[1] <= GRAMTP else Zt[:, torch.linspace(0, Zt.shape[1]-1, GRAMTP).long()]
            C = Zg.T @ Zg; TK.append((Zg @ (C*C) @ Zg.T)/(Zg.shape[1]**2)); FCl.append(vlow(corr_b(S)))
        covs = torch.stack(covs); Ws = torch.stack(Ws); Vs = torch.stack(Vs); TK = torch.stack(TK); FCl = torch.stack(FCl)
        ys, gs = y[idx], g[idx]
        Kpow = pk(vsym(Vs @ torch.diag_embed(Ws.pow(A)) @ Vs.transpose(-1, -2))); Kfc = pk(FCl)
        uniq = np.array(sorted(set(gs))); r0 = np.random.default_rng(rep); r0.shuffle(uniq)
        g2f = {gg: i for i, gr in enumerate(np.array_split(uniq, 10)) for gg in gr}; fo = np.array([g2f[x] for x in gs])
        for ff in range(10):
            tr, te = np.where(fo != ff)[0], np.where(fo == ff)[0]
            if len(te) < 3 or len(tr) < 20: continue
            G = frechet(covs[tr]); Gh = mpow1(G, -0.5); Ktan = pk(vsym(_logm(Gh @ covs @ Gh)))
            _, Vt = b_eigh(TK[tr].mean(0)); Uu = Vt[:, -R:]; Ktuck = pk(vlow(corr_b(Uu.T @ covs @ Uu)))
            for m, K in (("pearson", Kfc), ("tangent", Ktan), ("fc_tucker", Ktuck), ("stack", 0.5*Ktan+0.5*Ktuck), ("power035", Kpow)):
                pooled[m].append(fold_r(K, ys, tr, te))
    res = {"N": Ntar, "T": Tpt,
           "mean": {m: round(float(np.mean(pooled[m])), 4) for m in methods},
           "std": {m: round(float(np.std(pooled[m])), 4) for m in methods}}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/cell_N{Ntar}_T{Tpt}.json", "w"))
    print(f"task {tid} done: " + " ".join(f"{m}={res['mean'][m]:.3f}±{res['std'][m]:.3f}" for m in methods), flush=True)


if __name__ == "__main__":
    main()

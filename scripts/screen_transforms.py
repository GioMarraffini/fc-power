"""The transform screen: every transform of the FC matrix scored on HCP-YA
Schaefer-400 cognition with the correlation-kernel KRR, 10 repetitions of 10
family-aware folds, mean and std over the 100 folds.

    python scripts/screen_transforms.py      # writes results/fc_transforms.json

Each transform maps a subject's covariance or correlation to a feature vector.
Group quantities (reference means, subspaces, shrinkage targets) are fit once
on the whole cohort. The corpus-reference tangent row needs the Frechet mean of
an external corpus at $FCPOWER_DATA/bench/corpus_prior_mean.pt (a dict with
key "G"); the row is skipped when the file is absent.
"""
import glob, json, os, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore")

DATA = os.environ.get("FCPOWER_DATA", "data")
HCP = f"{DATA}/hcp_cognition"
OUT = Path(__file__).resolve().parents[1] / "results" / "fc_transforms.json"
P, R = 400, 300
dev = "cuda" if torch.cuda.is_available() else "cpu"
I = torch.eye(P, device=dev)
CORPUS_G = f"{DATA}/bench/corpus_prior_mean.pt"


# ---------------- batched SPD helpers ----------------
def b_eigh(M):
    w, V = torch.linalg.eigh((M + M.transpose(-1, -2)) / 2); return w.clamp_min(1e-7), V
def func1(M, f):                       # single matrix eigen-function
    w, V = b_eigh(M); return V @ torch.diag(f(w)) @ V.T
def mpow1(M, p): return func1(M, lambda w: w.pow(p))


def lw_shrink(Z):
    Pp, T = Z.shape; S = (Z @ Z.T) / T; mu = torch.trace(S) / Pp
    d2 = torch.sum((S - mu * I) ** 2) / Pp
    n2 = (Z * Z).sum(0); quad = (Z * (S @ Z)).sum()
    b2 = ((n2 ** 2).sum() - 2 * quad + T * torch.sum(S * S)) / (Pp * T * T)
    lam = (torch.clamp(b2, max=d2) / (d2 + 1e-12)).clamp(0, 1)
    return lam * mu * I + (1 - lam) * S, S


def oas_shrink(S, T):
    Pp = P; tr = torch.trace(S); tr2 = torch.trace(S @ S); mu = tr / Pp
    num = (1 - 2.0/Pp) * tr2 + tr**2
    den = (T + 1 - 2.0/Pp) * (tr2 - tr**2/Pp)
    rho = float(torch.clamp(num/den, 0, 1))
    return (1-rho)*S + rho*mu*I


def zscore(ts):
    ts = ts - ts.mean(1, keepdim=True); return ts / (ts.std(1, keepdim=True) + 1e-6)


TRIL = torch.tril_indices(P, P, -1).to(dev)
TIU = torch.triu_indices(P, P, 0).to(dev)
SQ2 = torch.where(TIU[0] != TIU[1], torch.sqrt(torch.tensor(2.0, device=dev)), torch.tensor(1.0, device=dev))
def vlow(M):
    n=M.shape[0]; idx=torch.tril_indices(n,n,-1,device=M.device); return M[idx[0],idx[1]]
def vsym(M): return M[TIU[0], TIU[1]] * SQ2
def corr_of(S):
    d = torch.rsqrt(torch.diag(S).clamp_min(1e-8)); return d[:, None] * S * d[None, :]


# ---------------- load HCP: per-subject LW cov, sample cov, eigh, corr; + Tucker gram ----------------
def load():
    fam = {str(r["participant_id"]).split(".")[0]: str(r["Family_ID"])
           for _, r in pd.read_csv(f"{HCP}/family_ids.csv").iterrows()}
    Slw, Ssample, y, g = [], [], [], []
    M = torch.zeros(P, P, device=dev)
    for split in ("train", "test"):
        for _, r in pd.read_csv(f"{HCP}/{split}/cognition_scores.csv").iterrows():
            sid = str(r["participant_id"]).split(".")[0]
            f = f"{HCP}/parcellated/schaefer400/{split}/{sid}_schaefer400.npy"
            if not os.path.exists(f): continue
            a = np.load(f).astype(np.float32)
            if a.shape[0] != P: a = a.T
            if a.shape[0] != P or not np.isfinite(a).all(): continue
            Z = zscore(torch.from_numpy(a)).to(dev); T = Z.shape[1]
            slw, ss = lw_shrink(Z); Slw.append(slw.cpu()); Ssample.append(ss.cpu())
            C = Z.T @ Z; M += (Z @ (C * C) @ Z.T) / (T * T)
            y.append(float(r["cognition_factor"])); g.append(fam.get(sid, "_s"+sid))
    return torch.stack(Slw), torch.stack(Ssample), M/len(Slw), np.array(y), np.array(g)


def pkernel(X):
    X = X - X.mean(1, keepdims=True); X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    return X @ X.T


def krr_folds(K, y, g, seed, folds=10, alphas=(0.01, 0.1, 1, 10, 100)):
    uniq = np.array(sorted(set(g))); rng = np.random.default_rng(seed); rng.shuffle(uniq)
    g2f = {gg: i for i, gr in enumerate(np.array_split(uniq, folds)) for gg in gr}
    fo = np.array([g2f[x] for x in g]); rs = []
    for ff in range(folds):
        tr, te = np.where(fo != ff)[0], np.where(fo == ff)[0]
        if len(te) < 3: continue
        cut = int(len(tr)*0.8); it = tr[:cut]; yi = y[it]; ba, br = alphas[0], -2
        for al in alphas:
            c = np.linalg.solve(K[np.ix_(it, it)]+al*np.eye(len(it)), yi-yi.mean())
            pv = K[np.ix_(tr[cut:], it)] @ c + yi.mean()
            v = np.corrcoef(pv, y[tr[cut:]])[0, 1] if pv.std() > 0 else -2
            if v > br: br, ba = v, al
        c = np.linalg.solve(K[np.ix_(tr, tr)]+ba*np.eye(len(tr)), y[tr]-y[tr].mean())
        pred = K[np.ix_(te, tr)] @ c + y[tr].mean()
        rs.append(np.corrcoef(pred, y[te])[0, 1])
    return rs


def evalK(K, y, g, reps=10):
    allr = []
    for s in range(reps): allr += krr_folds(K, y, g, s)
    return round(float(np.mean(allr)), 4), round(float(np.std(allr)), 4)


def feats_from_each(Slw, fn):           # apply fn(S)->vec for each subject -> (N,D) np
    return torch.stack([fn(S.to(dev)) for S in Slw]).cpu().double().numpy()


def tangent_ref(Slw, Rmat):
    Rh = mpow1(Rmat, -0.5)
    return torch.stack([vsym(func1(Rh @ S.to(dev) @ Rh, torch.log)) for S in Slw]).cpu().double().numpy()


def frechet(Slw, iters=4, chunk=512):
    G = Slw.mean(0).to(dev)
    for _ in range(iters):
        Gh = mpow1(G, -0.5); acc = torch.zeros(P, P, device=dev)
        for i in range(0, len(Slw), chunk):
            c = Slw[i:i+chunk].to(dev)
            w, V = b_eigh(Gh @ c @ Gh)
            acc += (V @ torch.diag_embed(w.log()) @ V.transpose(-1, -2)).sum(0)
        avg = acc/len(Slw); w2, V2 = b_eigh(avg)
        G = mpow1(G, 0.5) @ (V2 @ torch.diag(w2.exp()) @ V2.T) @ mpow1(G, 0.5)
    return G


def main():
    Slw, Ss, Mtuck, y, g = load(); N = len(y)
    print(f"HCP={N}", flush=True)
    corr = torch.stack([corr_of(S.to(dev)).cpu() for S in Slw])      # (N,P,P) correlations
    FCvec = torch.stack([vlow(c.to(dev)) for c in corr]).cpu().double().numpy()  # (N,79800)
    Emean = Slw.mean(0).to(dev)
    Hmean = mpow1(torch.stack([mpow1(S.to(dev), -1.0).cpu() for S in Slw]).mean(0).to(dev), -1.0)
    G = frechet(Slw)
    _, Vt = b_eigh(Mtuck); Utuck = Vt[:, -R:]
    Gcorp = None
    if os.path.exists(CORPUS_G):
        Gcorp = torch.load(CORPUS_G, map_location=dev)["G"].to(dev).float()

    res = {}
    def run(name, X):
        try:
            r = evalK(pkernel(np.asarray(X, float)), y, g); res[name] = r
            print(f"  {name:<26} {r[0]:.4f} +/- {r[1]:.4f}", flush=True)
        except Exception as e:
            res[name] = ["ERR", str(e)[:60]]; print(f"  {name:<26} ERR {str(e)[:60]}", flush=True)

    # ---- per-subject geometry (no group fit) ----
    run("pearson_FC", FCvec)
    run("fisher_z", np.arctanh(np.clip(FCvec, -0.9999, 0.9999)))
    run("covariance_lw", feats_from_each(Slw, vlow))
    run("covariance_sample", feats_from_each(Ss, vlow))
    run("log_euclidean", feats_from_each(Slw, lambda S: vsym(func1(S, torch.log))))
    run("cholesky", feats_from_each(Slw, lambda S: vlow(torch.linalg.cholesky(S))))
    run("logchol", feats_from_each(Slw, lambda S: torch.cat([
        torch.linalg.cholesky(S)[TRIL[0], TRIL[1]], torch.log(torch.diagonal(torch.linalg.cholesky(S)).clamp_min(1e-6))])))
    for p in (0.25, 0.5, 0.75):
        run(f"power_{p}", feats_from_each(Slw, lambda S, p=p: vsym(func1(S, lambda w: w.pow(p)))))
    run("inv_sqrt", feats_from_each(Slw, lambda S: vsym(func1(S, lambda w: w.pow(-0.5)))))
    run("sqrt_corr", feats_from_each(corr, lambda C: vsym(func1(C + 1e-4*I, lambda w: w.pow(0.5)))))
    run("precision", feats_from_each(Slw, lambda S: vlow(func1(S, lambda w: 1.0/w))))
    def partial(S):
        Pm = func1(S, lambda w: 1.0/w); d = torch.rsqrt(torch.diag(Pm).clamp_min(1e-8))
        return vlow(-(d[:, None]*Pm*d[None, :]))
    run("partial_corr", feats_from_each(Slw, partial))
    run("communicability", feats_from_each(corr, lambda C: vlow(func1(C, lambda w: torch.exp(w - w.max())))))
    def degnorm(C):
        deg = torch.rsqrt(C.abs().sum(1).clamp_min(1e-6)); return vlow(deg[:, None]*C*deg[None, :])
    run("degree_norm", feats_from_each(corr, degnorm))

    # ---- group-reference tangents ----
    run("tangent_AIRM_frechet", tangent_ref(Slw, G))
    run("tangent_euclid_ref", tangent_ref(Slw, Emean))
    run("tangent_harmonic_ref", tangent_ref(Slw, Hmean))
    if Gcorp is not None: run("tangent_corpus_ref", tangent_ref(Slw, Gcorp))
    run("tangent_OAS_cov", tangent_ref(torch.stack([oas_shrink(S.to(dev), 4800).cpu() for S in Ss]), G))
    # log-euclidean centered (subtract group mean of logms)
    LE = feats_from_each(Slw, lambda S: vsym(func1(S, torch.log)))
    run("logeuclid_centered", LE - LE.mean(0, keepdims=True))

    TANvec = tangent_ref(Slw, G)        # base tangent for subspace methods

    # ---- group shrink-to-mean of correlations ----
    gm = FCvec.mean(0, keepdims=True)
    for lam in (0.2, 0.5):
        run(f"shrink_to_groupmean_{lam}", (1-lam)*FCvec + lam*gm)

    # ---- fc_tucker (co-skewness subspace) ----
    run("fc_tucker", feats_from_each(Slw, lambda S: vlow(corr_of(Utuck.T @ S @ Utuck))))

    # ---- edge normalizations of FC ----
    run("edge_zscore", (FCvec - FCvec.mean(0)) / (FCvec.std(0) + 1e-8))
    try:
        from sklearn.preprocessing import QuantileTransformer
        run("edge_quantile_gauss", QuantileTransformer(output_distribution="normal", n_quantiles=300, subsample=10**9).fit_transform(FCvec))
    except Exception as e:
        print("  quantile skip", e, flush=True)
    # ZCA whitening of FC feature space (via PCA of feature covariance)
    try:
        Xc = FCvec - FCvec.mean(0); U, S_, Vt2 = np.linalg.svd(Xc, full_matrices=False)
        zca = Xc @ (Vt2.T * (1.0/np.maximum(S_, 1e-6))) @ Vt2   # whiten then rotate back (ZCA)
        run("zca_whiten_fc", zca)
    except Exception as e:
        print("  zca skip", e, flush=True)
    run("residualize_groupmean", FCvec - gm)

    # ---- linear subspace reductions (sklearn), on PCA-reduced FC/tangent ----
    try:
        from sklearn.decomposition import PCA, FastICA, FactorAnalysis, NMF, MiniBatchDictionaryLearning, MiniBatchSparsePCA
        from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
        run("pca_fc_300", PCA(300, random_state=0).fit_transform(FCvec))
        run("pca_tangent_300", PCA(300, random_state=0).fit_transform(TANvec))
        Fpca = PCA(500, random_state=0).fit_transform(FCvec)        # reduced base for slow methods
        run("ica_fc_100", FastICA(100, random_state=0, max_iter=400).fit_transform(Fpca))
        run("factor_analysis_100", FactorAnalysis(100, random_state=0).fit_transform(Fpca))
        run("sparsepca_100", MiniBatchSparsePCA(100, random_state=0, max_iter=40).fit_transform(Fpca))
        run("dictlearn_100", MiniBatchDictionaryLearning(100, random_state=0, max_iter=40).fit_transform(Fpca))
        run("random_proj_gauss_2000", GaussianRandomProjection(2000, random_state=0).fit_transform(FCvec))
        run("random_proj_sparse_2000", SparseRandomProjection(2000, random_state=0).fit_transform(FCvec))
        nm = FCvec - FCvec.min()                                     # shift to non-negative for NMF
        run("nmf_100", NMF(100, init="nndsvda", max_iter=200, random_state=0).fit_transform(nm))
        # remove top-5 group PCs (nuisance) from FC
        p5 = PCA(5, random_state=0).fit(FCvec); run("remove_top5pc_fc", FCvec - p5.inverse_transform(p5.transform(FCvec)))
    except Exception as e:
        print("  sklearn block error:", str(e)[:100], flush=True)

    # ---- group diffusion-gradient embedding (cosine affinity -> group eigenvectors -> per-subj embedding) ----
    try:
        Cg = corr.mean(0).to(dev); A = torch.clamp(Cg, min=0)
        A = A / (A.norm(dim=1, keepdim=True) + 1e-8); Aff = A @ A.T          # cosine affinity
        d = torch.rsqrt(Aff.sum(1).clamp_min(1e-8)); Ln = d[:, None]*Aff*d[None, :]
        _, Vg = b_eigh(Ln); grad = Vg[:, -20:]                              # top-20 group gradients
        run("diffusion_gradients_grp", torch.stack([vlow(corr_of(grad.T @ S.to(dev) @ grad)) for S in Slw]).cpu().double().numpy())
    except Exception as e:
        print("  gradients skip", str(e)[:80], flush=True)

    ranked = sorted([(k, v) for k, v in res.items() if isinstance(v[0], float)], key=lambda kv: -kv[1][0])
    print("\n=== RANKED ===", flush=True)
    for k, v in ranked: print(f"  {k:<26} {v[0]:.4f} +/- {v[1]:.4f}", flush=True)
    json.dump(res, open(OUT, "w"), indent=2)
    print(f"\nRESULT_SAVED n_methods={len(res)}", flush=True)


if __name__ == "__main__":
    main()

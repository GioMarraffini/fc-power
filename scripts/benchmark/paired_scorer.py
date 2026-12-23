"""Paired corrected resampled t-tests on the exact per-fold r of the Table 2 scorer."""
import json, os, sys
import numpy as np, pandas as pd
import score_hcp as R
from paths import VERIFY
from fcpower.readout import nadeau_bengio
OUT = f"{VERIFY}/paired_scorer_sch400.json"
OURS = ("CKA-small-144s", "CKA-big-144s", "CKA-small-full", "CKA-big-full")
PUB_WIN = ("BrainHarmony-17n", "BrainLM-111M", "Brain-JEPA", "BrainLM-650M")
NAMES = ("FC^0.35", "FC", "CKA-big-full", "CKA-small-full", "Brain-Semantoks", "BrainMass",
         "FC^0.35-144s", "FC-144s", "CKA-small-144s", "CKA-big-144s", "Brain-Semantoks-160s") + PUB_WIN

def krr_folds(K, y, groups, reps=R.NREPS_REG, folds=R.NFOLDS, ridges=R.RIDGES):
    yz = (y - y.mean()) / (y.std() + 1e-8)
    pool_rs, fold_rs = [], []
    for rep in range(reps):
        fa = R._folds(groups, folds, rep)
        pred = np.full(len(y), np.nan)
        for f in range(folds):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0:
                continue
            itr, iva = tr[: int(0.8 * len(tr))], tr[int(0.8 * len(tr)):]
            best = (1e9, ridges[0])
            for lam in ridges:
                al = np.linalg.solve(K[np.ix_(itr, itr)] + lam * np.eye(len(itr)), yz[itr])
                e = np.mean((K[np.ix_(iva, itr)] @ al - yz[iva]) ** 2)
                if e < best[0]:
                    best = (e, lam)
            al = np.linalg.solve(K[np.ix_(tr, tr)] + best[1] * np.eye(len(tr)), yz[tr])
            p = K[np.ix_(te, tr)] @ al
            pred[te] = p
            fold_rs.append(float(np.corrcoef(p, yz[te])[0, 1]) if (len(te) > 2 and np.std(p) > 1e-9) else 0.0)
        m = ~np.isnan(pred)
        pool_rs.append(float(np.corrcoef(pred[m], yz[m])[0, 1]))
    return np.array(fold_rs), float(np.mean(pool_rs))

fam = {str(r["participant_id"]).split(".")[0]: str(r["Family_ID"]) for _, r in pd.read_csv(f"{R.HCP}/family_ids.csv").iterrows()}
enc = {nm: (k, p, ky) for nm, k, p, ky in R.ENCODERS if nm in NAMES and os.path.exists(p)}
print("no feature file:", sorted(set(NAMES) - set(enc)), flush=True)
common = set(fam)
for nm, (k, p, ky) in enc.items(): common &= set(R._subjects(k, p, ky))
common = sorted(common)
g = np.array([fam[s] for s in common])
cog = {}
for sp in ("train", "test"):
    for _, r in pd.read_csv(f"{R.HCP}/{sp}/cognition_scores.csv").iterrows():
        v = r["cognition_factor"]; cog[str(r["participant_id"]).split(".")[0]] = float(v) if pd.notna(v) else np.nan
y = np.array([cog.get(s, np.nan) for s in common]); val = np.where(~np.isnan(y))[0]
print(f"{len(common)} subjects, {len(val)} with the composite", flush=True)
per, pooled = {}, {}
for nm, (k, p, ky) in enc.items():
    fm = R._featmap(k, p, ky); X = np.stack([fm[s] for s in common])
    K = R.linkern(X.astype(np.float64))
    per[nm], pooled[nm] = krr_folds(K[np.ix_(val, val)], y[val], g[val])
    print(f"  {nm:22s} pool={pooled[nm]:.4f} fold={per[nm].mean():.4f} +/- {per[nm].std():.4f}", flush=True)
PAIRS = (("FC^0.35", "FC"), ("FC^0.35", "CKA-big-full"), ("FC^0.35", "CKA-small-full"),
         ("CKA-big-full", "Brain-Semantoks"), ("CKA-big-full", "BrainMass"), ("CKA-small-full", "Brain-Semantoks"), ("CKA-small-full", "BrainMass"),
         ("CKA-big-full", "CKA-small-full"), ("FC", "CKA-big-full"), ("FC", "CKA-small-full"),
         ("FC^0.35-144s", "FC-144s"), ("CKA-small-144s", "FC-144s"), ("CKA-big-144s", "FC-144s"),
         ("FC^0.35-144s", "CKA-small-144s"), ("FC^0.35-144s", "CKA-big-144s"),
         ("CKA-small-144s", "Brain-Semantoks-160s"), ("CKA-big-144s", "Brain-Semantoks-160s"), ("CKA-small-144s", "CKA-big-144s"))
PAIRS += tuple((o, p) for o in OURS for p in PUB_WIN)
res = {}
for a, b in PAIRS:
    if a not in per or b not in per: continue
    t, pv, delta = nadeau_bengio(per[a], per[b]); wins = int((per[a] > per[b]).sum())
    res[f"{a} vs {b}"] = {"delta": delta, "t": t, "p_NB": pv, "wins": wins, "n": len(per[a])}
    print(f"{a} vs {b}: delta={delta:+.4f} t={t:.2f} p_NB={pv:.4g} wins {wins}/{len(per[a])}", flush=True)
json.dump({"n": len(common), "pooled": pooled, "fold_mean": {k: float(v.mean()) for k, v in per.items()}, "fold_std": {k: float(v.std()) for k, v in per.items()},
           "per_fold": {k: v.tolist() for k, v in per.items()}, "tests": res}, open(OUT, "w"), indent=1)

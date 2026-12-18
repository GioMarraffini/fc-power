#!/usr/bin/env python3
"""Paired tests for the native-input rows of BrainLM and Brain-JEPA, on the folds of Table 3.

Reviewer fpJF, Q2. Same cohort, kernel, folds and probe as the paper's scorer
(score_hcp.py). Per-fold values are kept so that two rows can be compared with
the corrected resampled t-test of Nadeau and Bengio, as in the paper. The
paper's own rows (FC, FC^0.35, the other published models, F-BERT) are scored
in the same run from their stored features, so the comparison is on identical
folds.

    python native_probe_paired.py --feats DIR/feats --out DIR/results/native_probe_paired.json
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
import score_hcp as R  # noqa: E402
from fcpower.readout import nadeau_bengio  # noqa: E402

_C = {}
# arms scored with per-fold values (model file, arm) -> short name
ARMS = {
    ("brainjepa", "paper_stored"): "Brain-JEPA, paper input",
    ("brainjepa", "robust-native-stride3"): "Brain-JEPA, official input",
    ("brainjepa", "robust_gz-native-stride3"): "Brain-JEPA, official input + global z",
    ("brainjepa", "zbp-native-stride3"): "Brain-JEPA, z-score, official rows and stride",
    ("brainjepa", "robust-paper-consec"): "Brain-JEPA, official scaling, our rows",
    ("brainjepa", "control_mean_level"): "no model: mean level of the 450 parcels",
    ("brainjepa_random", "robust-native-stride3"): "Brain-JEPA untrained, official input",
    ("brainlm_111M", "paper_stored"): "BrainLM-111M real weights, paper input",
    ("brainlm_111M", "robust_raw-ysort-div"): "BrainLM-111M, mean kept, Y-sorted, /5.64",
    ("brainlm_111M", "robust-ysort-div"): "BrainLM-111M, demeaned, Y-sorted, /5.64",
    ("brainlm_111M", "tutorial_column-ysort-div"): "BrainLM-111M, tutorial column",
    ("brainlm_111M", "control_mean_level"): "no model: mean level of the 424 parcels",
    ("brainlm_111M_asloaded", "robust_raw-ysort-div"): "BrainLM-111M untrained, mean kept, Y-sorted, /5.64",
    ("brainlm_650M", "paper_stored"): "BrainLM-650M real weights, paper input",
    ("brainlm_650M", "robust_raw-ysort-div"): "BrainLM-650M, mean kept, Y-sorted, /5.64",
    ("brainlm_650M", "robust-ysort-div"): "BrainLM-650M, demeaned, Y-sorted, /5.64",
    ("brainlm_650M", "tutorial_column-ysort-div"): "BrainLM-650M, tutorial column",
    ("brainlm_650M_asloaded", "robust_raw-ysort-div"): "BrainLM-650M untrained, mean kept, Y-sorted, /5.64",
    ("brainlm_111M_asloaded", "robust-ysort-div"): "BrainLM-111M untrained, demeaned, Y-sorted, /5.64",
    ("brainlm_650M_asloaded", "robust-ysort-div"): "BrainLM-650M untrained, demeaned, Y-sorted, /5.64",
    ("brainlm_111M_asloaded", "paper_stored"): "BrainLM-111M untrained, paper input",
    ("brainlm_650M_asloaded", "paper_stored"): "BrainLM-650M untrained, paper input",
    ("brainharmonix", "robust"): "BrainHarmonix, official input",
    ("brainharmonix", "demeaned"): "BrainHarmonix, paper input",
    ("brainharmonix", "zscore"): "BrainHarmonix, z-score",
    ("brainharmonix", "robust_untrained"): "BrainHarmonix untrained, official input",
    ("brainharmonix", "control_mean_level"): "no model: mean level of the 400 parcels",
}
PAPER = ("FC^0.35", "FC0.35", "FC", "BrainMass", "BrainLM-111M", "BrainLM-650M", "Brain-JEPA", "BrainHarmony-17n", "Brain-Semantoks",
         "CKA-small-144s", "CKA-small-full", "CKA-big-144s", "CKA-big-full", "FC-144s", "FC^0.35-144s", "FC0.35-144s")
PAIRS = [
    ("Brain-JEPA, official input", "paper: Brain-JEPA"),
    ("Brain-JEPA, official input", "Brain-JEPA untrained, official input"),
    ("Brain-JEPA, official input", "no model: mean level of the 450 parcels"),
    ("Brain-JEPA, official input", "Brain-JEPA, official scaling, our rows"),
    ("Brain-JEPA, official input", "paper: FC-144s"),
    ("Brain-JEPA, official input", "paper: FC"),
    ("Brain-JEPA, official input", "paper: BrainMass"),
    ("paper: CKA-big-full", "Brain-JEPA, official input"),
    ("paper: CKA-small-full", "Brain-JEPA, official input"),
    ("paper: CKA-big-144s", "Brain-JEPA, official input"),
    ("BrainLM-650M, mean kept, Y-sorted, /5.64", "paper: BrainLM-650M"),
    ("BrainLM-650M, mean kept, Y-sorted, /5.64", "BrainLM-650M untrained, mean kept, Y-sorted, /5.64"),
    ("BrainLM-650M, mean kept, Y-sorted, /5.64", "no model: mean level of the 424 parcels"),
    ("BrainLM-650M, mean kept, Y-sorted, /5.64", "paper: FC-144s"),
    ("paper: CKA-big-full", "BrainLM-650M, mean kept, Y-sorted, /5.64"),
    ("BrainLM-111M, mean kept, Y-sorted, /5.64", "paper: BrainLM-111M"),
    ("BrainLM-111M, mean kept, Y-sorted, /5.64", "BrainLM-111M untrained, mean kept, Y-sorted, /5.64"),
    ("BrainLM-111M, mean kept, Y-sorted, /5.64", "no model: mean level of the 424 parcels"),
    ("paper: CKA-big-full", "BrainLM-111M, mean kept, Y-sorted, /5.64"),
    ("BrainLM-650M, demeaned, Y-sorted, /5.64", "paper: BrainLM-650M"),
    ("BrainLM-650M, demeaned, Y-sorted, /5.64", "BrainLM-650M untrained, demeaned, Y-sorted, /5.64"),
    ("BrainLM-650M, demeaned, Y-sorted, /5.64", "paper: FC-144s"),
    ("BrainLM-650M, demeaned, Y-sorted, /5.64", "BrainLM-650M real weights, paper input"),
    ("BrainLM-111M, demeaned, Y-sorted, /5.64", "paper: BrainLM-111M"),
    ("BrainLM-111M, demeaned, Y-sorted, /5.64", "BrainLM-111M untrained, demeaned, Y-sorted, /5.64"),
    ("BrainLM-111M, demeaned, Y-sorted, /5.64", "paper: FC-144s"),
    ("BrainLM-650M real weights, paper input", "paper: BrainLM-650M"),
    ("BrainLM-111M real weights, paper input", "paper: BrainLM-111M"),
    ("paper: CKA-big-144s", "BrainLM-650M, mean kept, Y-sorted, /5.64"),
    ("paper: CKA-big-144s", "BrainLM-650M, demeaned, Y-sorted, /5.64"),
    ("paper: CKA-small-144s", "BrainLM-650M, mean kept, Y-sorted, /5.64"),
    ("paper: CKA-small-full", "BrainLM-650M, mean kept, Y-sorted, /5.64"),
    ("paper: BrainMass", "BrainLM-650M, mean kept, Y-sorted, /5.64"),
    ("paper: Brain-Semantoks", "BrainLM-650M, mean kept, Y-sorted, /5.64"),
    ("paper: Brain-Semantoks", "Brain-JEPA, official input"),
    ("paper: CKA-big-full", "paper: Brain-Semantoks"),
    ("paper: CKA-small-full", "paper: Brain-Semantoks"),
    ("paper: CKA-big-full", "paper: BrainMass"),
    ("paper: CKA-big-full", "no model: mean level of the 424 parcels"),
    ("paper: CKA-big-144s", "no model: mean level of the 424 parcels"),
    ("paper: FC-144s", "no model: mean level of the 424 parcels"),
    ("paper: FC^0.35-144s", "no model: mean level of the 424 parcels"),
    ("BrainLM-650M, tutorial column", "paper: BrainLM-650M"),
    ("BrainLM-111M, tutorial column", "paper: BrainLM-111M"),
    ("BrainLM-650M, tutorial column", "no model: mean level of the 424 parcels"),
    ("BrainLM-111M, tutorial column", "no model: mean level of the 424 parcels"),
    ("paper: CKA-big-full", "BrainLM-650M, tutorial column"),
    ("paper: CKA-big-full", "BrainLM-111M, tutorial column"),
    ("paper: CKA-small-full", "BrainLM-650M, tutorial column"),
    ("paper: CKA-small-full", "BrainLM-111M, tutorial column"),
    ("paper: CKA-big-144s", "BrainLM-650M, tutorial column"),
    ("paper: CKA-big-144s", "BrainLM-111M, tutorial column"),
    ("paper: Brain-Semantoks", "BrainLM-650M, tutorial column"),
    ("paper: BrainMass", "BrainLM-650M, tutorial column"),
    ("paper: FC-144s", "BrainLM-650M, tutorial column"),
    ("paper: FC", "BrainLM-650M, tutorial column"),
    ("paper: FC^0.35", "paper: CKA-big-full"),
    ("BrainHarmonix, official input", "BrainHarmonix, paper input"),
    ("BrainHarmonix, official input", "BrainHarmonix untrained, official input"),
    ("BrainHarmonix, official input", "no model: mean level of the 400 parcels"),
    ("paper: CKA-big-full", "BrainHarmonix, official input"),
    ("paper: CKA-small-full", "BrainHarmonix, official input"),
    ("paper: CKA-big-144s", "BrainHarmonix, official input"),
    ("paper: CKA-small-full", "BrainLM-111M, mean kept, Y-sorted, /5.64"),
    ("paper: CKA-big-144s", "BrainLM-111M, mean kept, Y-sorted, /5.64"),
    ("paper: CKA-small-144s", "BrainLM-111M, mean kept, Y-sorted, /5.64"),
    ("paper: CKA-small-144s", "Brain-JEPA, official input"),
    ("paper: CKA-small-144s", "BrainHarmonix, official input"),
]


def cohort():
    fam = {str(r["participant_id"]).split(".")[0]: str(r["Family_ID"])
           for _, r in pd.read_csv(f"{R.HCP}/family_ids.csv").iterrows()}
    common = set(fam)
    for nm, k, p, ky in R.ENCODERS:
        if os.path.exists(p):
            common &= set(R._subjects(k, p, ky))
    common = sorted(common); cog = {}
    for sp in ("train", "test"):
        for _, r in pd.read_csv(f"{R.HCP}/{sp}/cognition_scores.csv").iterrows():
            v = r["cognition_factor"]; cog[str(r["participant_id"]).split(".")[0]] = float(v) if pd.notna(v) else np.nan
    demo = pd.read_csv(R.DEMO); demo["Subject"] = demo["Subject"].astype(str); gender = dict(zip(demo["Subject"], demo["Gender"]))
    return dict(common=common, g=np.array([fam[s] for s in common]), y=np.array([cog.get(s, np.nan) for s in common]),
                sex=np.array([{"M": 0, "F": 1}.get(gender.get(s), -1) for s in common]))


def krr_folds(K, y, groups):
    """score_hcp.krr_robust, keeping one value per fold (NaN where the fold has no defined r)."""
    yz = (y - y.mean()) / (y.std() + 1e-8); pool, folds = [], []
    for rep in range(R.NREPS_REG):
        fa = R._folds(groups, R.NFOLDS, rep); pred = np.full(len(y), np.nan)
        for f in range(R.NFOLDS):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0:
                folds.append(np.nan); continue
            itr, iva = tr[: int(0.8 * len(tr))], tr[int(0.8 * len(tr)):]
            best = (1e9, R.RIDGES[0])
            for lam in R.RIDGES:
                al = np.linalg.solve(K[np.ix_(itr, itr)] + lam * np.eye(len(itr)), yz[itr])
                e = np.mean((K[np.ix_(iva, itr)] @ al - yz[iva]) ** 2)
                if e < best[0]:
                    best = (e, lam)
            al = np.linalg.solve(K[np.ix_(tr, tr)] + best[1] * np.eye(len(tr)), yz[tr])
            p = K[np.ix_(te, tr)] @ al; pred[te] = p
            folds.append(float(np.corrcoef(p, yz[te])[0, 1]) if len(te) > 2 and np.std(p) > 1e-9 else np.nan)
        m = ~np.isnan(pred); pool.append(float(np.corrcoef(pred[m], yz[m])[0, 1]))
    return np.array(folds), float(np.mean(pool))


def svm_folds(K, yc, groups):
    """score_hcp.svm_robust for a binary target, one AUC per fold."""
    folds, pool = [], []
    for rep in range(R.NREPS_CLF):
        fa = R._folds(groups, R.NFOLDS, 1000 + rep); score = np.full(len(yc), np.nan)
        for f in range(R.NFOLDS):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0 or len(set(yc[tr])) < 2:
                folds.append(np.nan); continue
            clf = SVC(kernel="precomputed").fit(K[np.ix_(tr, tr)], yc[tr])
            df = clf.decision_function(K[np.ix_(te, tr)]); score[te] = df
            folds.append(float(roc_auc_score(yc[te], df)) if len(set(yc[te])) == 2 else np.nan)
        m = ~np.isnan(score); pool.append(float(roc_auc_score(yc[m], score[m])))
    return np.array(folds), float(np.mean(pool))


def score(task):
    name, X = task
    g, y, sex = _C["g"], _C["y"], _C["sex"]
    K = R.linkern(np.asarray(X, np.float64)); val = np.where(~np.isnan(y))[0]; vs = np.where(sex >= 0)[0]
    fr, pr = krr_folds(K[np.ix_(val, val)], y[val], g[val])
    fs, ps = svm_folds(K[np.ix_(vs, vs)], sex[vs], g[vs])
    return name, int(X.shape[1]), fr, pr, fs, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    _C.update(cohort()); common = _C["common"]
    print(f"paper cohort: {len(common)} subjects", flush=True)
    tasks = []
    for nm, k, p, ky in R.ENCODERS:
        if nm in PAPER and os.path.exists(p):
            fm = R._featmap(k, p, ky); tasks.append((f"paper: {nm}", np.stack([fm[s] for s in common])))
    for f in sorted(glob.glob(f"{a.feats}/*.npz")):
        tag = os.path.basename(f)[:-4]; d = np.load(f, allow_pickle=True); row = {str(s): i for i, s in enumerate(d["subjects"])}
        if any(s not in row for s in common):
            print(f"skipping {tag}: {sum(s in row for s in common)}/{len(common)} cohort subjects", flush=True); continue
        idx = np.array([row[s] for s in common])
        for (t, arm), name in ARMS.items():
            if t == tag and f"X__{arm}" in d.files:
                tasks.append((name, np.asarray(d[f"X__{arm}"])[idx]))
    print(f"{len(tasks)} rows: {[t[0] for t in tasks]}", flush=True)
    t0 = time.time(); per = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name, dim, fr, pr, fs, ps in ex.map(score, tasks):
            per[name] = dict(dim=dim, cog_folds=fr, cog_pooled=pr, sex_folds=fs, sex_pooled=ps)
            print(f"{name:52s} dim {dim:6d} | cognition pooled r {pr:+.3f}, folds {np.nanmean(fr):+.3f} ± {np.nanstd(fr):.3f} | "
                  f"sex pooled AUC {ps:.3f}, folds {np.nanmean(fs):.3f} ± {np.nanstd(fs):.3f}", flush=True)
    pairs = []
    for x, y in PAIRS:
        if x in per and y in per:
            r = {"a": x, "b": y}
            for lab, key in (("cognition", "cog_folds"), ("sex", "sex_folds")):
                u, v = per[x][key], per[y][key]; ok = ~np.isnan(u) & ~np.isnan(v)
                t, pv, dlt = nadeau_bengio(u[ok], v[ok])
                r[lab] = dict(delta=float(dlt), t=float(t), p=float(pv), wins=int((u[ok] > v[ok]).sum()), n=int(ok.sum()))
            pairs.append(r)
            print(f"PAIR {x}  vs  {y}: cognition {r['cognition']['delta']:+.3f} (p={r['cognition']['p']:.2g}, wins {r['cognition']['wins']}/{r['cognition']['n']}) | "
                  f"sex {r['sex']['delta']:+.3f} (p={r['sex']['p']:.2g})", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"rows": {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in per.items()}, "pairs": pairs},
              open(a.out, "w"), indent=1)
    print(f"[done] {a.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

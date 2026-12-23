"""The regional mean BOLD level alone, with no model, under the probe of the benchmark table.

HCP-YA: the control arrays stored next to the native-input features (X__control_mean_level:
450 parcels for Brain-JEPA, 424 for BrainLM, 400 for BrainHarmonix), scored as score_hcp.py
scores an encoder (composite 20x10 folds, sex and age 10x10, family-aware).
CoRR: the 400 cortical parcels of the 450-parcel control (the 450 and 424 versions are in
meanlevel_cohorts.py).

    python scripts/benchmark/native/meanlevel_hcp.py . results/benchmark/meanlevel_hcp.json
        (FCPOWER_DATA and BENCH_SCH400=1 set; the first argument is the repository root)
"""
import json, sys
import numpy as np, pandas as pd

repo, out_p = sys.argv[1:3]
sys.path.insert(0, f"{repo}/scripts/benchmark")
import score_corr as RC  # noqa: E402
import score_hcp as R  # noqa: E402

fam = {str(r["participant_id"]).split(".")[0]: str(r["Family_ID"]) for _, r in pd.read_csv(f"{R.HCP}/family_ids.csv").iterrows()}
cog = {}
for sp in ("train", "test"):
    for _, r in pd.read_csv(f"{R.HCP}/{sp}/cognition_scores.csv").iterrows():
        cog[str(r["participant_id"]).split(".")[0]] = float(r["cognition_factor"])
demo = pd.read_csv(R.DEMO); demo["Subject"] = demo["Subject"].astype(str)
gender = dict(zip(demo["Subject"], demo["Gender"])); ageyr = dict(zip(demo["Subject"], pd.to_numeric(demo["Age_in_Yrs"], errors="coerce")))

res = {"hcp": {}, "corr": {}}
for stem, n in (("brainjepa", 450), ("brainlm_111M", 424), ("brainharmonix", 400)):
    d = np.load(f"{R.NATIVE}/hcp/{stem}.npz", allow_pickle=True)
    sub = [str(s) for s in d["subjects"]]; X = np.asarray(d["X__control_mean_level"], np.float32)
    keep = [i for i, s in enumerate(sub) if s in fam and s in cog]
    common = [sub[i] for i in keep]; K = R.linkern(X[keep]); g = np.array([fam[s] for s in common])
    y = np.array([cog[s] for s in common])
    c = R.krr_robust(K, y, g)
    sex = np.array([{"M": 0, "F": 1}.get(gender.get(s), -1) for s in common]); vs = np.where(sex >= 0)[0]
    sx = R.svm_robust(K[np.ix_(vs, vs)], sex[vs], g[vs])
    agev = np.array([ageyr.get(s, np.nan) for s in common]); va = np.where(~np.isnan(agev))[0]
    ag = R.svm_robust(K[np.ix_(va, va)], np.asarray(pd.qcut(agev[va], 4, labels=False, duplicates="drop")), g[va])
    res["hcp"][f"mean level, {n} parcels"] = {"n": len(common), "dim": int(X.shape[1]), "composite_r_pool": c["r_pool"], "composite_r_fold_std": c["r_fold_std"],
                                              "sex_auc_pool": sx["auc_pool"], "sex_auc_fold_std": sx["auc_fold_std"],
                                              "age_auc_pool": ag["auc_pool"], "age_auc_fold_std": ag["auc_fold_std"]}
    print(f"[HCP-YA] mean level, {n} parcels (n={len(common)}, dim {X.shape[1]}): composite {c['r_pool']:.4f} +/- {c['r_fold_std']:.4f}, "
          f"sex {sx['auc_pool']:.4f} +/- {sx['auc_fold_std']:.4f}, age {ag['auc_pool']:.4f} +/- {ag['auc_fold_std']:.4f}", flush=True)

d = np.load(f"{RC.NATIVE}/cohorts/corr/fm/corr_meanlevel_450.npz", allow_pickle=True)
sid = np.asarray(d["train_subjects"]).astype(str); X = np.asarray(d["train_pooled_embeddings"], np.float32)[:, 50:]
(_, _, idacc), (_, _, sd), nx, ns = RC.reliability(X, np.array([RC.subj_of(s) for s in sid]))
res["corr"]["mean level, 400 parcels"] = {"idacc": idacc, "idacc_std": sd, "n_scan": nx, "n_subj": ns, "dim": int(X.shape[1])}
print(f"[CoRR] mean level, 400 cortical parcels: identification {idacc:.4f} +/- {sd:.4f} on {nx} scans of {ns} subjects", flush=True)
json.dump(res, open(out_p, "w"), indent=1)

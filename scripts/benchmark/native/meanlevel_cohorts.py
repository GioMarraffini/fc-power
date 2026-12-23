"""What the regional mean BOLD level alone gives on CoRR identification and on ABIDE-I autism.

BrainLM, Brain-JEPA and BrainHarmonix read inputs that keep each region's mean signal
level. The native-input run of 2026-11 stored that level as a feature vector per scan
(native/cohorts/<cohort>/fm/<cohort>_meanlevel_{450,a424}.npz), with no model. It is
scored here exactly as the encoders are scored: identification on CoRR
(score_corr.reliability) and site-grouped autism AUC on the ABIDE-I cohort of the tables.

    python scripts/benchmark/native/meanlevel_cohorts.py . results/benchmark/meanlevel_cohorts.json
        (FCPOWER_DATA and BENCH_SCH400=1 set; the first argument is the repository root)
"""
import glob, json, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

repo, out_p = sys.argv[1:3]
sys.path.insert(0, f"{repo}/scripts/benchmark")
import score_abide as RA  # noqa: E402
import score_corr as RC  # noqa: E402


def load(p):
    d = np.load(p, allow_pickle=True)
    sid = np.concatenate([d["train_subjects"], d["test_subjects"]]).astype(str)
    tr, te = np.asarray(d["train_pooled_embeddings"], np.float32), np.asarray(d["test_pooled_embeddings"], np.float32)
    return sid, (np.concatenate([tr, te]) if te.size else tr)


def auc_folds(K, y, site):
    out = []
    for rep in range(RA.NREPS):
        fa = RA._folds(site, RA.NFOLDS, rep)
        for f in range(RA.NFOLDS):
            te, tr = np.where(fa == f)[0], np.where(fa != f)[0]
            if len(te) == 0 or len(set(y[tr])) < 2: continue
            m = SVC(kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr]); d = m.decision_function(K[np.ix_(te, tr)])
            if len(set(y[te])) > 1: out.append(roc_auc_score(y[te], d))
    return np.array(out)


res = {"corr": {}, "abide": {}}
for tag in ("450", "a424"):
    sid, X = load(f"{RC.NATIVE}/cohorts/corr/fm/corr_meanlevel_{tag}.npz")
    sb = np.array([RC.subj_of(s) for s in sid])
    (rho, idiff, idacc), (_, _, sd), nx, ns = RC.reliability(X, sb)
    res["corr"][f"mean level, {tag} regions"] = {"idacc": idacc, "idacc_std": sd, "n_scan": nx, "n_subj": ns, "dim": int(X.shape[1])}
    print(f"[CoRR] mean level, {tag} regions (dim {X.shape[1]}): identification {idacc:.4f} +/- {sd:.4f} on {nx} scans of {ns} subjects", flush=True)

lab = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RA.D}/abide/labels_chunk*.csv")], ignore_index=True).drop_duplicates("file_id").set_index("file_id")
fmaps = {n: RA.featmap(n) for n in RA.CONFIGS["n158_ours"]}
common = set(lab.index)
for n in fmaps: common &= set(fmaps[n])
extra = {}
for tag in ("450", "a424"):
    sid, X = load(f"{RA.NATIVE}/cohorts/abide/fm/abide_meanlevel_{tag}.npz")
    extra[f"mean level, {tag} regions"] = {s: X[i] for i, s in enumerate(sid)}
    print(f"[ABIDE] mean level, {tag} regions: {len(sid)} scans, {len(common & set(sid))} of the {len(common)} of the tables", flush=True)
cohort = sorted(common & set.intersection(*[set(v) for v in extra.values()]))
dx = np.array([int(lab.loc[s, "dx"]) for s in cohort]); site = np.array([str(lab.loc[s, "site"]) for s in cohort])
print(f"[ABIDE] n={len(cohort)} sites={len(set(site))}", flush=True)
for name, fm in list(extra.items()) + [("BrainLM-111M (check)", fmaps["BrainLM"]), ("F-BERT-8M, 2.4m (check)", fmaps["CKA-big-144s"])]:
    a = auc_folds(RA.linkern(np.stack([fm[s] for s in cohort]).astype(np.float32)), dx, site)
    res["abide"][name] = {"auc": float(a.mean()), "auc_std": float(a.std()), "n_folds": int(len(a)), "n": len(cohort)}
    print(f"[ABIDE] {name:28s} AUC {a.mean():.4f} +/- {a.std():.4f} ({len(a)} folds)", flush=True)
json.dump(res, open(out_p, "w"), indent=1)

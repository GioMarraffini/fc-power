"""Duration curve for the encoders: score one feature file with the probe of curves.py."""
import json, os, sys
import numpy as np
from curves import featmap, linkern, krr_one_rep, labels, OUT, NREPS
from paths import FMF
FB = [(100, "T100"), (200, "144s"), (400, "T400"), (800, "T800"), (1600, "T1600"), (3200, "T3200"), (4800, "full")]
TASKS = [("F-BERT-1M", T * 0.72 / 60, f"{FMF}/ckasmall_{t}.npz") for T, t in FB]
TASKS += [("F-BERT-8M", T * 0.72 / 60, f"{FMF}/ckabig_{t}.npz") for T, t in FB]
TASKS += [("Brain-Semantoks", L * 2.0 / 60, f"{FMF}/semantoks_features_{t}.npz")
          for L, t in [(40, "T40"), (80, "160s"), (140, "T140"), (280, "T280"), (580, "T580"), (1160, "T1160"), (1600, "T1600")]]


def main(task):
    os.makedirs(OUT, exist_ok=True); cog, fam = labels()
    name, minutes, path = TASKS[task]; F = featmap("bert", path, None)
    keep = sorted(s for s in F if s in fam and s in cog and not np.isnan(cog[s]))
    X = np.stack([F[s] for s in keep]); y = np.array([cog[s] for s in keep]); g = np.array([fam[s] for s in keep]); K = linkern(X)
    pools, per = [], []
    for rep in range(NREPS):
        pr, pf = krr_one_rep(K, y, g, rep); pools.append(pr); per += pf
    res = dict(encoder=name, axis="duration", minutes=minutes, features=os.path.basename(path), n=len(keep), r_pool=float(np.mean(pools)),
               r_fold_mean=float(np.mean(per)), r_fold_std=float(np.std(per)), n_folds=len(per))
    json.dump(res, open(f"{OUT}/dur_{name}_m{minutes:.2f}.json", "w")); print(res, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))

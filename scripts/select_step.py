"""Choose the checkpoint on one set of subjects, score it on another.

Every run rises, peaks part way through training and then declines, so quoting
each run's best cognition r is a maximum taken over checkpoints using the same
number that gets reported. The optimism grows with how many checkpoints a run
was probed at, which penalises nothing and rewards the runs that were watched
most closely.

Subjects are split in half by family so no family lands on both sides. The step
is chosen on the selection half only, and the number reported is that step's
score on the report half, which played no part in choosing it. The split is
redrawn many times and averaged, so nothing rests on one arbitrary halving.
Scoring uses the same family-aware repeated CV and linear kernel as every other
number in the paper.

    python scripts/select_step.py --root results/pretrain_probes --out select_step.json

`--root` holds the features/<run>_step<N>.npz cache that scripts/probe_checkpoint.py
writes; the cache is not part of the repository.
"""
from __future__ import annotations
import argparse, collections, glob, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_checkpoint import krr, linkern  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", type=int, default=25)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cache = f"{a.root}/features"
    runs = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{cache}/*.npz")):
        run, step = os.path.basename(f)[:-4].rsplit("_step", 1)
        runs[run].append((int(step), f))

    res = {}
    for run, items in sorted(runs.items()):
        items.sort()
        if len(items) < 2:
            print(f"{run:16s} only {len(items)} cached checkpoint, skipped", flush=True)
            continue
        steps = [s for s, _ in items]
        Xs = [np.load(f) for _, f in items]
        y = Xs[0]["y"].astype(np.float64)
        groups = Xs[0]["groups"].astype(str)
        feats = [d["X"].astype(np.float64) for d in Xs]
        # every checkpoint of a run must describe the same subjects in the same order
        for d in Xs[1:]:
            if not np.array_equal(d["subjects"], Xs[0]["subjects"]):
                sys.exit(f"{run}: cached checkpoints disagree on subject order")

        fams = np.unique(groups)
        rng = np.random.default_rng(0)
        sel, rep, picked = [], [], []
        for _ in range(a.splits):
            perm = rng.permutation(fams)
            half = set(perm[: len(perm) // 2])
            m = np.array([g in half for g in groups])
            scored = [(krr(linkern(X[m]), y[m], groups[m], reps=a.reps, k=5)[0], i)
                      for i, X in enumerate(feats)]
            r_sel, i = max(scored)
            X = feats[i]
            r_rep = krr(linkern(X[~m]), y[~m], groups[~m], reps=a.reps, k=5)[0]
            sel.append(r_sel); rep.append(r_rep); picked.append(steps[i])
        naive = max(krr(linkern(X), y, groups, reps=a.reps, k=5)[0] for X in feats)
        res[run] = {
            "n_ckpt": len(items),
            "naive_best_r": float(naive),
            "selection_r": float(np.mean(sel)),
            "reported_r": float(np.mean(rep)),
            "reported_sd": float(np.std(rep)),
            "optimism": float(np.mean(sel) - np.mean(rep)),
            "steps_picked": collections.Counter(picked).most_common(3),
        }
        print(f"{run:16s} k={len(items):2d} naive={naive:.4f} "
              f"sel={np.mean(sel):.4f} report={np.mean(rep):.4f} "
              f"optimism={np.mean(sel)-np.mean(rep):+.4f} "
              f"picked={res[run]['steps_picked'][:2]}", flush=True)

    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()

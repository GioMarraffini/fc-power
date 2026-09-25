#!/usr/bin/env python3
"""How stable is a reported number, and what moves it?

Two questions a reader will ask about Table 1:

  1. Is the point estimate reproducible, or an accident of the fold draw?
  2. Earlier work on this cohort reported a slightly different value. Which
     protocol choice accounts for the difference?

This re-scores one cell under deliberate variations of the protocol, holding
the data fixed, and reports what each one is worth.

    python scripts/replication_check.py --cell hcp:400
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fcpower.cohorts import data_root, load_cohort
from fcpower.readout import RIDGE_GRID, correlation_kernel, replicated_cv
from fcpower.spectrum import power_filter, vech_indices
from table1 import COHORTS, cohort_subjects  # noqa: E402

# The narrower penalty grid used by earlier scripts on this cohort.
LEGACY_RIDGE = (0.01, 0.1, 1.0, 10.0, 100.0)

VARIANTS = [
    ("reported protocol", dict()),
    ("10 repetitions instead of 20", dict(reps=10)),
    ("legacy 5-value ridge grid", dict(ridge_grid=LEGACY_RIDGE)),
    ("10 reps AND legacy ridge grid", dict(reps=10, ridge_grid=LEGACY_RIDGE)),
    ("3 inner folds instead of 5", dict(n_inner=3)),
    ("10 inner folds instead of 5", dict(n_inner=10)),
    ("no intercept (original solve)", dict(fit_intercept=False)),
    ("different fold seed", dict(seed_offset=500)),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", default="hcp:400", metavar="COHORT:PARCELS")
    ap.add_argument("--alphas", default="1.00,0.35")
    ap.add_argument("--data")
    ap.add_argument("--out", default="results/replication_check.json")
    args = ap.parse_args()

    key, P = args.cell.split(":")
    P = int(P)
    alphas = [float(a) for a in args.alphas.split(",")]

    root = data_root(args.data)
    spec = COHORTS[key]
    coh = load_cohort(root, spec["dir"], P, min_volumes=spec["min_volumes"],
                      keep=cohort_subjects(root, key))
    print(f"{key} Schaefer-{P}: n={len(coh)} volumes={coh.n_volumes}\n", flush=True)

    tiu, w = vech_indices(P)
    out = {}
    for alpha in alphas:
        K = correlation_kernel(power_filter(coh.eigenvalues, coh.eigenvectors,
                                              alpha, tiu, w))
        print(f"alpha = {alpha:.2f}")
        out[f"{alpha:.2f}"] = {}
        for label, kw in VARIANTS:
            r = np.array(replicated_cv(K, coh.target, coh.family_groups(), **kw))
            reps = kw.get("reps", 20)
            rep_means = r.reshape(reps, -1).mean(1)
            se = rep_means.std(ddof=1) / np.sqrt(reps)
            out[f"{alpha:.2f}"][label] = dict(
                mean=float(r.mean()), fold_sd=float(r.std()),
                rep_se=float(se), n_scores=int(r.size))
            print(f"  {label:36s} r = {r.mean():.4f}  "
                  f"(fold sd {r.std():.3f}, s.e. of the mean {se:.4f})",
                  flush=True)
        print()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"cell": args.cell, "n_subjects": len(coh), "variants": out}, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Table 1: FC^0.35 against the untransformed pipeline.

    python scripts/table1.py --render                 # from committed results
    python scripts/table1.py --compute --all          # from the timeseries
    python scripts/table1.py --compute --cell hcp:400 # one cell

`--compute` writes one JSON per cell into results/, holding the Pearson r of
every fold for every exponent. `--render` reads those and prints the table, so
the published numbers can be checked without the imaging data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fcpower.cohorts import (Cohort, common_subjects, data_root, load_cohort,
                          subject_digest)
from fcpower.readout import (RIDGE_GRID, correlation_kernel,
                         folds_respect_groups, replicated_cv)
from fcpower.readout import nadeau_bengio
from fcpower.spectrum import power_filter, vech_indices

ALPHAS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
          0.60, 0.75, 0.90, 1.00)
FIXED = "0.35"          # the exponent the paper proposes, applied everywhere
BASELINE = "1.00"       # the untransformed connectome
PARCELLATIONS = (100, 200, 300, 400)
REPS, FOLDS = 20, 10

COHORTS = {
    # name       directory            label            min volumes
    "hcp":    dict(dir="hcp_cognition",   label="HCP-YA",       min_volumes=0),
    # The same cohort restricted to the subjects whose four runs are all
    # complete. Sixteen recordings are shorter, and this drops them so that
    # every subject contributes the same amount of data.
    "hcp939": dict(dir="hcp_cognition",   label="HCP-YA (complete scans)",
                   min_volumes=4800),
    "aomic":  dict(dir="aomic_cognition", label="AOMIC-ID1000", min_volumes=0),
}
MAIN_COHORTS = ("hcp", "aomic")
ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS = ROOT_DIR / "results"
CONFIGS = ROOT_DIR / "configs"
CACHE = ROOT_DIR / "cache"


# --------------------------------------------------------------------- compute

def cohort_subjects(root, key) -> set[str] | None:
    """The subject set a cohort is pinned to, shared by all its parcellations.

    Only cohorts with a recorded digest are pinned. The digest is checked so a
    silently changed data preparation cannot alter the cohort unnoticed.
    """
    spec = COHORTS[key]
    digest_file = CONFIGS / f"{key}_subjects.sha256"
    if not digest_file.exists():
        return None
    keep = common_subjects(root, spec["dir"], PARCELLATIONS, spec["min_volumes"])
    expected = digest_file.read_text().split()[0]
    got = subject_digest(keep)
    if got != expected:
        raise SystemExit(
            f"{key}: the common subject set does not match {digest_file.name}\n"
            f"  expected {expected}\n  got      {got}  ({len(keep)} subjects)\n"
            f"Your data preparation differs from the one the paper used.")
    return keep


def _load_and_verify(root, key, n_parcels) -> Cohort:
    spec = COHORTS[key]
    keep = cohort_subjects(root, key)
    print(f"[{key} Schaefer-{n_parcels}] loading"
          f"{f' {len(keep)} pinned subjects' if keep else ''}", flush=True)
    coh = load_cohort(root, spec["dir"], n_parcels,
                      min_volumes=spec["min_volumes"], keep=keep)
    print(f"[{key} Schaefer-{n_parcels}] n={len(coh)} volumes={coh.n_volumes} "
          f"groups={len(np.unique(coh.groups))}", flush=True)

    groups = coh.family_groups()
    if groups is not None:
        if not folds_respect_groups(groups, REPS, FOLDS):
            raise RuntimeError(
                f"{key} Schaefer-{n_parcels}: a family is split across folds. "
                f"The family-aware claim would be false; refusing to score.")
        print(f"[{key} Schaefer-{n_parcels}] family-aware split verified over "
              f"{len(np.unique(groups))} families x {REPS} repetitions",
              flush=True)
    else:
        print(f"[{key} Schaefer-{n_parcels}] no family structure; "
              f"ordinary k-fold", flush=True)
    return coh


def compute_cell(root, key, n_parcels, out_dir=RESULTS) -> Path:
    """Single-process path: everything for one cell."""
    coh = _load_and_verify(root, key, n_parcels)
    groups = coh.family_groups()
    tiu, w = vech_indices(n_parcels)
    per_fold = {}
    for alpha in ALPHAS:
        K = correlation_kernel(power_filter(coh.eigenvalues, coh.eigenvectors,
                                              alpha, tiu, w))
        r = replicated_cv(K, coh.target, groups, reps=REPS, k=FOLDS)
        per_fold[f"{alpha:.2f}"] = r
        print(f"    alpha={alpha:.2f}  r={np.mean(r):.4f} +/- {np.std(r):.4f}",
              flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"table1_{key}_schaefer{n_parcels}.json"
    path.write_text(json.dumps({
        "cohort": key, "label": COHORTS[key]["label"], "n_parcels": n_parcels,
        "n_subjects": len(coh), "n_volumes": coh.n_volumes,
        "n_groups": int(len(np.unique(coh.groups))),
        "family_aware": groups is not None,
        "reps": REPS, "folds": FOLDS, "inner_folds": 5,
        "fit_intercept": True, "ridge_grid": list(RIDGE_GRID),
        "subject_digest": subject_digest(coh.subjects),
        "per_fold_r": per_fold,
    }, indent=1))
    print(f"[{key} Schaefer-{n_parcels}] wrote {path.name}", flush=True)
    return path


# --------------------------------------------------------------------- staged
#
# The cross-validation is embarrassingly parallel over repetitions, but loading
# and eigendecomposing a cohort is not, and it dominates. So split the work:
# stage one loads a cell once and caches its kernels, stage two runs a single
# repetition off that cache, stage three merges. Because repetition r is seeded
# with r either way, the merged result is identical to the single-process one.


def cache_path(key, n_parcels, cache_dir=CACHE) -> Path:
    return Path(cache_dir) / f"table1_{key}_schaefer{n_parcels}.npz"


def stage_kernels(root, key, n_parcels, cache_dir=CACHE) -> Path:
    """Load one cell, compute a kernel per exponent, cache them."""
    coh = _load_and_verify(root, key, n_parcels)
    tiu, w = vech_indices(n_parcels)
    groups = coh.family_groups()
    payload = {}
    for alpha in ALPHAS:
        payload[f"K_{alpha:.2f}"] = correlation_kernel(
            power_filter(coh.eigenvalues, coh.eigenvectors, alpha, tiu, w))
        print(f"    kernel alpha={alpha:.2f}", flush=True)
    path = cache_path(key, n_parcels, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, y=coh.target,
             groups=(coh.groups if groups is not None else np.array([])),
             family_aware=np.array(groups is not None),
             n_subjects=np.array(len(coh)), n_volumes=np.array(coh.n_volumes),
             n_groups=np.array(len(np.unique(coh.groups))),
             digest=np.array(subject_digest(coh.subjects)), **payload)
    print(f"[{key} Schaefer-{n_parcels}] cached {path.name}", flush=True)
    return path


def stage_cv(key, n_parcels, rep: int, cache_dir=CACHE, out_dir=RESULTS) -> Path:
    """Run one repetition of the outer CV for every exponent, off the cache."""
    d = np.load(cache_path(key, n_parcels, cache_dir), allow_pickle=False)
    y = d["y"]
    groups = d["groups"] if bool(d["family_aware"]) else None
    per_fold = {}
    for alpha in ALPHAS:
        key_a = f"{alpha:.2f}"
        per_fold[key_a] = replicated_cv(d[f"K_{key_a}"], y, groups, reps=1,
                                        k=FOLDS, seed_offset=rep)
    parts = Path(out_dir) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    path = parts / f"table1_{key}_schaefer{n_parcels}_rep{rep:02d}.json"
    path.write_text(json.dumps({"rep": rep, "per_fold_r": per_fold}))
    print(f"[{key} Schaefer-{n_parcels} rep {rep}] "
          f"r(0.35)={np.mean(per_fold['0.35']):.4f}", flush=True)
    return path


def stage_merge(key, n_parcels, cache_dir=CACHE, out_dir=RESULTS) -> Path:
    """Concatenate the per-repetition parts, in repetition order."""
    parts = sorted((Path(out_dir) / "parts").glob(
        f"table1_{key}_schaefer{n_parcels}_rep*.json"))
    if len(parts) != REPS:
        raise SystemExit(f"{key} Schaefer-{n_parcels}: found {len(parts)} of "
                         f"{REPS} repetitions; refusing to merge a partial run")
    d = np.load(cache_path(key, n_parcels, cache_dir), allow_pickle=False)
    per_fold = {f"{a:.2f}": [] for a in ALPHAS}
    for i, f in enumerate(parts):
        part = json.loads(f.read_text())
        if part["rep"] != i:
            raise SystemExit(f"expected repetition {i}, found {part['rep']}")
        for a in per_fold:
            per_fold[a].extend(part["per_fold_r"][a])
    out = Path(out_dir) / f"table1_{key}_schaefer{n_parcels}.json"
    out.write_text(json.dumps({
        "cohort": key, "label": COHORTS[key]["label"], "n_parcels": n_parcels,
        "n_subjects": int(d["n_subjects"]), "n_volumes": int(d["n_volumes"]),
        "n_groups": int(d["n_groups"]),
        "family_aware": bool(d["family_aware"]),
        "reps": REPS, "folds": FOLDS, "inner_folds": 5, "fit_intercept": True,
        "ridge_grid": list(RIDGE_GRID),
        "subject_digest": str(d["digest"]),
        "per_fold_r": per_fold}, indent=1))
    print(f"merged {out.name}: "
          f"r(0.35)={np.mean(per_fold['0.35']):.4f} over "
          f"{len(per_fold['0.35'])} folds", flush=True)
    return out


# ---------------------------------------------------------------------- render

def load_cells(out_dir=RESULTS):
    cells, missing = [], []
    for key in MAIN_COHORTS:
        for p in PARCELLATIONS:
            f = out_dir / f"table1_{key}_schaefer{p}.json"
            if f.exists():
                cells.append(json.loads(f.read_text()))
            else:
                missing.append(f.name)
    return cells, missing


def summarise(cells):
    rows = []
    for c in cells:
        pf = c["per_fold_r"]
        base, fixed = np.array(pf[BASELINE]), np.array(pf[FIXED])
        others = {a: np.array(v) for a, v in pf.items() if a != BASELINE}
        best = max(others, key=lambda a: others[a].mean())
        t, p, delta = nadeau_bengio(fixed, base)
        wins = int((fixed > base).sum())
        rows.append(dict(wins=wins,
            cohort=c["cohort"], label=c["label"], P=c["n_parcels"],
            n=c["n_subjects"], digest=c.get("subject_digest", ""),
            n_folds=len(c["per_fold_r"][BASELINE]),
            fc=base.mean(), fc_sd=base.std(),
            fixed=fixed.mean(), fixed_sd=fixed.std(),
            delta=delta, t=t, p=p,
            best_alpha=float(best), best=others[best].mean(),
            best_sd=others[best].std(),
            grid=sorted(float(a) for a in others)))
    return rows


def check(rows):
    """Refuse to present a table whose rows are not comparable."""
    problems = []
    full = sorted(a for a in ALPHAS if a != 1.00)
    for r in rows:
        if r["grid"] != full:
            problems.append(f"{r['cohort']} Schaefer-{r['P']}: exponent grid is "
                            f"{r['grid']}, so the per-cell best is not final")
    for cohort in {r["cohort"] for r in rows}:
        same = [r for r in rows if r["cohort"] == cohort]
        if len({r["n"] for r in same}) > 1:
            problems.append(f"{cohort}: parcellations disagree on n "
                            f"({sorted({r['n'] for r in same})})")
        digests = {r["digest"] for r in same if r["digest"]}
        if len(digests) > 1:
            problems.append(f"{cohort}: parcellations were run on different "
                            f"subject sets (differing digests)")
    return problems


def fmt_p(p):
    """Exact value in scientific notation; a threshold hides the evidence."""
    if p >= 0.001:
        return f"${p:.3f}$"
    mant, exp = f"{p:.0e}".split("e")
    return f"${mant}{{\\times}}10^{{{int(exp)}}}$"


def render(rows):
    print(f"\n{'cohort':14s} {'parc':>5s} {'n':>5s}  "
          f"{'FC':>15s}  {'FC^0.35':>15s}  {'delta':>7s} {'p_NB':>10s}  best")
    for r in rows:
        print(f"{r['label']:14s} {r['P']:5d} {r['n']:5d}  "
              f"{r['fc']:.3f} +/- {r['fc_sd']:.3f}  "
              f"{r['fixed']:.3f} +/- {r['fixed_sd']:.3f}  "
              f"{r['delta']:+.3f} t={r['t']:5.2f} {r['p']:9.1e} "
              f"wins {r['wins']}/{r['n_folds']}  "
              f"a={r['best_alpha']:.2f} r={r['best']:.3f}")

    cost = max(r["best"] - r["fixed"] for r in rows)
    print(f"\nfixing alpha=0.35 costs at most {cost:.3f} against per-cell tuning")

    print("\n% --- Table 1 body ---")
    modality = {"hcp": "resting state", "aomic": "movie watching"}
    prev = None
    for r in rows:
        if r["cohort"] != prev:
            if prev is not None:
                print(r"\midrule")
            print(f"\\multicolumn{{5}}{{l}}{{\\emph{{{r['label']}, "
                  f"{modality.get(r['cohort'], '')}, $N{{=}}{r['n']}$}}}} \\\\")
        prev = r["cohort"]
        b0, b1 = (r"\mathbf{", "}") if r["P"] == 400 else ("", "")
        print(f"Schaefer-{r['P']} & "
              f"${r['fc']:.3f} \\pm {r['fc_sd']:.3f}$ & "
              f"${b0}{r['fixed']:.3f} \\pm {r['fixed_sd']:.3f}{b1}$ & "
              f"${r['delta']:+.3f}$ & {fmt_p(r['p'])} \\\\")

    print("\n% per-cell optima, for the sentence in the text (not a column):")
    print("% " + ", ".join(f"{r['label'][:5]}-{r['P']}: a*={r['best_alpha']:.2f} "
                           f"r={r['best']:.3f}" for r in rows))


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compute", action="store_true",
                    help="recompute from the timeseries in one process")
    ap.add_argument("--render", action="store_true",
                    help="print the table from results/ (the default)")
    ap.add_argument("--all", action="store_true", help="every cell")
    ap.add_argument("--cell", metavar="COHORT:PARCELS", help="one cell, e.g. hcp:400")
    ap.add_argument("--stage", choices=("kernels", "cv", "merge"),
                    help="staged path: cache a cell's kernels, run one "
                         "repetition off that cache, or merge the repetitions")
    ap.add_argument("--rep", type=int, help="repetition index for --stage cv")
    ap.add_argument("--data", help="data root (else $FCPOWER_DATA)")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--cache", default=str(CACHE))
    args = ap.parse_args()

    out_dir, cache_dir = Path(args.results), Path(args.cache)
    cells = ([tuple(args.cell.split(":"))] if args.cell else
             [(k, p) for k in MAIN_COHORTS for p in PARCELLATIONS])
    cells = [(k, int(p)) for k, p in cells]

    if args.stage == "kernels":
        root = data_root(args.data)
        for k, p in cells:
            stage_kernels(root, k, p, cache_dir)
    elif args.stage == "cv":
        if args.rep is None:
            ap.error("--stage cv needs --rep")
        for k, p in cells:
            stage_cv(k, p, args.rep, cache_dir, out_dir)
    elif args.stage == "merge":
        for k, p in cells:
            stage_merge(k, p, cache_dir, out_dir)
    elif args.compute:
        root = data_root(args.data)
        if not (args.cell or args.all):
            ap.error("--compute needs --all or --cell")
        for k, p in cells:
            compute_cell(root, k, p, out_dir)

    if args.render or not (args.compute or args.stage):
        rendered, missing = load_cells(out_dir)
        if missing:
            print(f"missing {len(missing)} cell(s): {', '.join(missing)}")
        if not rendered:
            raise SystemExit("nothing to render")
        rows = summarise(rendered)
        problems = check(rows)
        if problems:
            print("\n".join("WARNING: " + p for p in problems))
            if missing:
                raise SystemExit("refusing to render an inconsistent table")
        render(rows)


if __name__ == "__main__":
    main()

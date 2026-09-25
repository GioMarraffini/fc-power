#!/usr/bin/env python3
"""The transform screen tables, rendered from committed results.

    python scripts/table_screen.py --render            # both tables
    python scripts/table_screen.py --render --short    # the five-row table only
    python scripts/table_screen.py --render --full     # the two-column table only

results/fc_transforms.json comes from scripts/screen_transforms.py and
results/screen_nb_folds.json from scripts/screen_nb_folds.py, which rescores
five of its rows fold by fold and tests each against FC^0.35.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from decimal import Decimal, ROUND_HALF_UP


def r3(x):
    """Round half up to 3 decimals (the stored summaries are 4-decimal)."""
    return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / "fc_transforms.json"
SHORT = ROOT / "results" / "screen_nb_folds.json"

SHORT_ROWS = [("power_0.35", r"$\mathrm{FC}^{\alpha^{*}}$"), ("log_euclidean", "log-Euclidean"),
              ("tangent_harmonic_ref", "tangent space, harmonic reference"),
              ("pearson_FC", "raw FC"), ("partial_corr", "partial correlation")]
# left column, right column; a tuple of keys shares one cell
FULL_ROWS = [
    (("power_0.25", r"$\mathrm{FC}^{0.25}$"), ("fisher_z", "Fisher $z$ of the edges")),
    (("power_0.5", r"$\mathrm{FC}^{0.5}$ (matrix square root)"), ("degree_norm", "degree normalisation")),
    (("power_0.75", r"$\mathrm{FC}^{0.75}$"), ("pearson_FC", r"raw FC ($\alpha{=}1$)")),
    (("log_euclidean", r"log-Euclidean ($\alpha\to0$)"), ("pca_fc_300", "PCA, $300$ components")),
    (("tangent_harmonic_ref", "tangent, harmonic reference"), (("factor_analysis_100", "ica_fc_100"), "factor analysis / ICA")),
    (("tangent_corpus_ref", "tangent, corpus reference"), (("cholesky", "logchol"), "Cholesky / log-Cholesky")),
    (("fc_tucker", "Tucker-denoised FC"), ("random_proj_gauss_2000", "random projection")),
    (("tangent_AIRM_frechet", "tangent, affine-invariant"), (("precision", "partial_corr"), "precision / partial correlation")),
]


def cell(d, key):
    keys = key if isinstance(key, tuple) else (key,)
    return " / ".join(f"${r3(d[k][0])} \\pm {r3(d[k][1])}$" for k in keys)


def render_full():
    d = json.loads(FULL.read_text())
    for (lk, ll), (rk, rl) in FULL_ROWS:
        print(f"{ll} & {cell(d, lk)} & {rl} & {cell(d, rk)} \\\\")


def render_short():
    d = json.loads(SHORT.read_text())
    for k, lab in SHORT_ROWS:
        v = d[k]
        s = f"${r3(v['mean'])} \\pm {r3(v['std'])}"
        if k == "power_0.35":
            s = f"$\\mathbf{{{r3(v['mean'])} \\pm {r3(v['std'])}}}$"
        else:
            s += "^{*}$" if v["p_nb"] < 0.05 else "$"
        print(f"{lab} & {s} \\\\")
    print()
    for k, lab in SHORT_ROWS[1:]:
        v = d[k]
        print(f"% FC^0.35 - {k}: delta {v['delta']:+.4f}, t {v['t_nb']:.2f}, p_NB {v['p_nb']:.2g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    if not (a.short or a.full):
        a.short = a.full = True
    if a.short:
        print("% tab:screen-short"); render_short(); print()
    if a.full:
        print("% tab:screen"); render_full()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Table 2 and its appendix tables, rendered from results/benchmark/.

    python scripts/table_bench.py --render                  # every table
    python scripts/table_bench.py --render --table bench    # one of
        bench | cohorts | adhd | paired | paired-aomic

The numbers come from the frozen-probe pipeline in scripts/benchmark/:
score_*.py write results/benchmark/{hcp_*,aomic,abide,adhd,corr}.json and
paired_*.py write results/benchmark/verify/paired_*.json. This script only
formats them; recomputing needs the encoder feature files (README, "Table 2").

Bold marks the best value per column within each group, an underline the second
best among the published and distilled encoders, and an asterisk a paired
difference with p < 0.05 against the reference the caption names.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "benchmark"
V = R / "verify"

# paper label, kind, per-file key (HCP scorer / paired files / CoRR)
FULL_FC = [(r"$\mathrm{FC}^{\alpha^{*}}$ (ours)", "FC^0.35", "FC^0.35"),
           ("FC", "FC", "FC")]
FULL_FM = [("F-BERT-8M (ours)", "CKA-big-full", "CKA-big"),
           ("F-BERT-1M (ours)", "CKA-small-full", "CKA-small"),
           ("Brain-Semantoks", "Brain-Semantoks", "Brain-Semantoks"),
           ("BrainMass", "BrainMass", "BrainMass")]
WIN_FC = [(r"$\mathrm{FC}^{\alpha^{*}}$ (ours)", "FC^0.35-144s", "FC^0.35-144s"),
          ("FC", "FC-144s", "FC-144s")]
WIN_FM = [("F-BERT-1M (ours)", "CKA-small-144s", "CKA-small-144s"),
          ("F-BERT-8M (ours)", "CKA-big-144s", "CKA-big-144s"),
          ("Brain-Semantoks", "Brain-Semantoks-160s", "Brain-Semantoks-160s"),
          ("BrainHarmonix", "BrainHarmony-17n", "BrainHarmonix"),
          ("BrainLM-111M", "BrainLM-111M", "BrainLM-111M"),
          ("Brain-JEPA", "Brain-JEPA", "Brain-JEPA"),
          ("BrainLM-650M", "BrainLM-650M", "BrainLM-650M")]
OURS = {"CKA-big", "CKA-small", "CKA-big-144s", "CKA-small-144s"}
PUBLISHED_FULL = ["Brain-Semantoks", "BrainMass"]
PUBLISHED_WIN = ["Brain-Semantoks-160s", "BrainHarmonix", "BrainLM-111M",
                 "Brain-JEPA", "BrainLM-650M"]
# These read inputs that keep each region's mean signal level. That level alone, with no
# model, identifies about 0.92 of the CoRR scans (results/benchmark/meanlevel_*.json), so
# their fingerprint entries carry a dagger and take no part in the bold and underline.
PUBLISHED_NATIVE = ["BrainHarmonix", "BrainLM-111M", "Brain-JEPA", "BrainLM-650M"]
DAGGER = "$^{\\dagger}$"
# params, parcels, scan on HCP-YA
INPUT_HCP = {
    "FC^0.35": ("79.8k", "Sch-400", "57.6m"), "FC": ("79.8k", "Sch-400", "57.6m"),
    "CKA-big": ("8.1M", "Sch-450", "57.6m"), "CKA-small": ("0.85M", "Sch-450", "57.6m"),
    "Brain-Semantoks": ("63M", "Sch-457", "57.6m$^{\\S}$"), "BrainMass": ("10.2M", "Sch-100", "57.6m"),
    "FC^0.35-144s": ("101k", "Sch-450", "2.4m"), "FC-144s": ("101k", "Sch-450", "2.4m"),
    "CKA-small-144s": ("0.85M", "Sch-450", "2.4m"), "CKA-big-144s": ("8.1M", "Sch-450", "2.4m"),
    "Brain-Semantoks-160s": ("63M", "Sch-457", "2.7m"), "BrainHarmonix": ("88M", "Sch-400", "5.9m"),
    "BrainLM-111M": ("113M", "A424", "2.4m"), "Brain-JEPA": ("86M", "Sch-450", "5.8m"),
    "BrainLM-650M": ("658M", "A424", "2.4m"),
}
SHORT = {"FC^0.35": r"$\mathrm{FC}^{\alpha^{*}}$", "FC": "FC", "CKA-big": "F-BERT-8M",
         "CKA-small": "F-BERT-1M", "Brain-Semantoks": "Brain-Semantoks", "BrainMass": "BrainMass",
         "FC^0.35-144s": r"$\mathrm{FC}^{\alpha^{*}}$, 2.4m", "FC-144s": "FC, 2.4m",
         "CKA-small-144s": "F-BERT-1M, 2.4m", "CKA-big-144s": "F-BERT-8M, 2.4m",
         "Brain-Semantoks-160s": "Brain-Semantoks, 2.7m", "BrainHarmonix": "BrainHarmonix",
         "BrainLM-111M": "BrainLM-111M", "Brain-JEPA": "Brain-JEPA", "BrainLM-650M": "BrainLM-650M"}


def J(p):
    return json.loads(Path(p).read_text())


def hcp_scores():
    out = {}
    for f in sorted(glob.glob(str(R / "hcp_*.json"))):
        d = J(f)
        out[d["encoder"]] = d
    return out


def fmt(v, sd, nd):
    s = f"{sd:.{nd}f}".lstrip("0")
    return f"{v:.{nd}f} \\pm {s}"


def fmt_p(p):
    if p < 1e-15:
        return "$<10^{-15}$"
    if p >= 0.01:
        return f"{p:.2f}"
    e = math.floor(math.log10(p))
    m = round(p / 10 ** e)
    if m == 10:
        m, e = 1, e + 1
    return f"${m}{{\\times}}10^{{{e}}}$"


def decorate(cells, groups, sig, apart=frozenset()):
    """cells[key][col] = (value, std, nd); returns the LaTeX per cell.

    groups: list of (keys, mark_second) blocks in which bold is assigned;
    sig[(key, col)] = True where the asterisk goes. Values equal at the printed
    precision share the bold; the second best is underlined only when one value
    holds that rank. Cells in `apart`, a set of (key, col), are printed with a
    dagger and are left out of the bold and the underline.
    """
    tex = {}
    for keys, second in groups:
        cols = {c for k in keys for c in cells[k]}
        for c in cols:
            shown = {k: f"{cells[k][c][0]:.{cells[k][c][2]}f}" for k in keys if c in cells[k] and (k, c) not in apart}
            levels = sorted(set(shown.values()), key=float, reverse=True)
            for k in keys:
                if c not in cells[k]:
                    continue
                v, sd, nd = cells[k][c]
                s = f"${fmt(v, sd, nd)}$"
                if (k, c) in apart:
                    s += DAGGER
                elif shown[k] == levels[0]:
                    s = f"$\\mathbf{{{fmt(v, sd, nd)}}}$"
                elif second and shown[k] == levels[1] and list(shown.values()).count(shown[k]) == 1:
                    s = f"$\\underline{{{fmt(v, sd, nd)}}}$"
                if sig.get((k, c)):
                    s += "$^{*}$"
                tex[(k, c)] = s
    return tex


def wins(tests, a, b, pkey="p_NB"):
    """True when `a` is significantly ahead of `b` in a paired-test dict."""
    for name, sign in ((f"{a} vs {b}", 1), (f"{b} vs {a}", -1)):
        if name in tests:
            t = tests[name]
            return sign * t["delta"] > 0 and t[pkey] < 0.05
    return False


def best_published(scores, published, col):
    return max(published, key=lambda k: scores[k][col])


def render_bench():
    H = hcp_scores()
    corr = J(V / "paired_corr.json")
    ps = J(V / "paired_scorer_sch400.json")["tests"]
    pc = J(V / "paired_hcp_clf.json")
    cols = ["composite", "sex", "age", "fingerprint"]

    def row_cells(hkey, ckey):
        d = H[hkey]
        return {"composite": (d["reg"]["cognition_factor"]["r_pool"], d["reg"]["cognition_factor"]["r_fold_std"], 3),
                "sex": (d["clf"]["sex"]["auc_pool"], d["clf"]["sex"]["auc_fold_std"], 2),
                "age": (d["clf"]["age4"]["auc_pool"], d["clf"]["age4"]["auc_fold_std"], 2),
                "fingerprint": (corr["idacc"][ckey], corr["idacc_std"][ckey], 3)}

    cells = {ck: row_cells(hk, ck) for _, hk, ck in FULL_FC + FULL_FM + WIN_FC + WIN_FM}
    vals = {k: {c: cells[k][c][0] for c in cols} for k in cells}
    tests = {"composite": ps, "sex": pc["sex"]["tests"], "age": pc["age"]["tests"],
             "fingerprint": corr["tests"]}
    # the composite tests name the full-scan encoders with a -full suffix
    alias = {"CKA-big": "CKA-big-full", "CKA-small": "CKA-small-full", "BrainHarmonix": "BrainHarmony-17n"}

    def sig(a, b, c):
        t = tests[c]
        pk = "p_mcnemar" if c == "fingerprint" else "p_NB"
        if c == "composite":
            a, b = alias.get(a, a), alias.get(b, b)
        return wins(t, a, b, pk)

    apart = {(k, "fingerprint") for k in PUBLISHED_NATIVE}
    S = {}
    for c in cols:
        S[("FC^0.35", c)] = sig("FC^0.35", "FC", c)
        S[("FC^0.35-144s", c)] = sig("FC^0.35-144s", "FC-144s", c)
        for k in ("CKA-big", "CKA-small"):
            S[(k, c)] = sig(k, best_published(vals, PUBLISHED_FULL, c), c)
        for k in ("CKA-big-144s", "CKA-small-144s"):
            comparable = [p for p in PUBLISHED_WIN if (p, c) not in apart]
            S[(k, c)] = sig(k, best_published(vals, comparable, c), c)
    groups = [([k for _, _, k in FULL_FC], False), ([k for _, _, k in FULL_FM], True),
              ([k for _, _, k in WIN_FC], False), ([k for _, _, k in WIN_FM], True)]
    T = decorate(cells, groups, S, apart)
    lines = [r"\multicolumn{8}{l}{\emph{reads the full scan}} \\"]
    for block, sep in ((FULL_FC, r"\cmidrule(lr){1-8}"), (FULL_FM, r"\midrule"),
                       (WIN_FC, r"\cmidrule(lr){1-8}"), (WIN_FM, None)):
        for lab, _, k in block:
            p, parc, scan = INPUT_HCP[k]
            lines.append(f"{lab} & {p} & {parc} & {scan} & " + " & ".join(T[(k, c)] for c in cols) + r" \\")
        if sep == r"\midrule":
            lines += [sep, r"\multicolumn{8}{l}{\emph{reads a window of the scan}} \\"]
        elif sep:
            lines.append(sep)
    return lines


def render_cohorts():
    A = J(R / "aomic.json")["models"]
    B = J(R / "abide.json")["n158_ours"]["models"]
    pa = J(V / "paired_aomic.json")["tests"]
    pcl = J(V / "paired_aomic_clf.json")
    pb = J(V / "paired_abide.json")["autism"]["tests"]
    cols = ["cognition", "sex", "age", "autism"]
    abide_key = {"BrainLM-111M": "BrainLM"}

    def row_cells(k):
        a, b = A[k], B[abide_key.get(k, k)]
        return {"cognition": (a["cognition_r"], a["cognition_std"], 3),
                "sex": (a["sex_auc"], a["sex_auc_std"], 2),
                "age": (a["age_auc"], a["age_auc_std"], 2),
                "autism": (b["ASD_auc"], b["ASD_auc_std"], 3)}

    keys = [k for _, _, k in FULL_FC + FULL_FM + WIN_FC + WIN_FM]
    cells = {k: row_cells(k) for k in keys}
    vals = {k: {c: cells[k][c][0] for c in cols} for k in keys}
    tests = {"cognition": pa, "sex": pcl["sex"]["tests"], "age": pcl["age"]["tests"], "autism": pb}
    S = {}
    for c in cols:
        S[("FC^0.35", c)] = wins(tests[c], "FC^0.35", "FC")
        S[("FC^0.35-144s", c)] = wins(tests[c], "FC^0.35-144s", "FC-144s")
        for k in ("CKA-big", "CKA-small"):
            S[(k, c)] = wins(tests[c], k, best_published(vals, PUBLISHED_FULL, c))
        for k in ("CKA-big-144s", "CKA-small-144s"):
            S[(k, c)] = wins(tests[c], k, best_published(vals, PUBLISHED_WIN, c))
    groups = [([k for _, _, k in FULL_FC], False), ([k for _, _, k in FULL_FM], True),
              ([k for _, _, k in WIN_FC], False), ([k for _, _, k in WIN_FM], True)]
    T = decorate(cells, groups, S)
    scan = {k: ("full$^{\\S}$" if k == "Brain-Semantoks" else "full" if INPUT_HCP[k][2] == "57.6m" else INPUT_HCP[k][2])
            for k in keys}
    lines = [r"\multicolumn{8}{l}{\emph{reads the full scan}} \\"]
    for block, sep in ((FULL_FC, r"\cmidrule(lr){1-8}"), (FULL_FM, r"\midrule"),
                       (WIN_FC, r"\cmidrule(lr){1-8}"), (WIN_FM, None)):
        for lab, _, k in block:
            p, parc, _ = INPUT_HCP[k]
            lines.append(f"{lab} & {p} & {parc} & {scan[k]} & " + " & ".join(T[(k, c)] for c in cols) + r" \\")
        if sep == r"\midrule":
            lines += [sep, r"\multicolumn{8}{l}{\emph{reads a window of the scan}} \\"]
        elif sep:
            lines.append(sep)
    return lines


def render_adhd():
    D = J(R / "adhd.json")
    pt = J(V / "paired_adhd.json")["adhd"]["tests"]
    full_fc = [k for _, _, k in FULL_FC]
    full_fm = [k for k in ("CKA-big", "CKA-small", "Brain-Semantoks") if k in D]
    win_fc = [k for _, _, k in WIN_FC]
    win_fm = [k for _, _, k in WIN_FM if k in D]
    keys = full_fc + full_fm + win_fc + win_fm
    cells = {k: {"adhd": (D[k]["ADHD_auc"], D[k]["ADHD_auc_std"], 3)} for k in keys}
    vals = {k: {"adhd": cells[k]["adhd"][0]} for k in keys}
    S = {("FC^0.35", "adhd"): wins(pt, "FC^0.35", "FC"),
         ("FC^0.35-144s", "adhd"): wins(pt, "FC^0.35-144s", "FC-144s")}
    for k in ("CKA-big", "CKA-small"):
        S[(k, "adhd")] = wins(pt, k, best_published(vals, [p for p in PUBLISHED_FULL if p in D], "adhd"))
    for k in ("CKA-small-144s", "CKA-big-144s"):
        S[(k, "adhd")] = wins(pt, k, best_published(vals, [p for p in PUBLISHED_WIN if p in D], "adhd"))
    T = decorate(cells, [(full_fc, False), (full_fm, True), (win_fc, False), (win_fm, True)], S)
    lab = {k: l for l, _, k in FULL_FC + FULL_FM + WIN_FC + WIN_FM}
    scan = {k: ("full$^{\\S}$" if k == "Brain-Semantoks" else "full" if INPUT_HCP[k][2] == "57.6m" else INPUT_HCP[k][2])
            for k in keys}
    lines = [r"\multicolumn{5}{l}{\emph{reads the full scan}} \\"]
    for block, sep in ((full_fc, r"\cmidrule(lr){1-5}"), (full_fm, r"\midrule"),
                       (win_fc, r"\cmidrule(lr){1-5}"), (win_fm, None)):
        for k in block:
            p, parc, _ = INPUT_HCP[k]
            lines.append(f"{lab[k]} & {p} & {parc} & {scan[k]} & {T[(k, 'adhd')]} \\\\")
        if sep == r"\midrule":
            lines += [sep, r"\multicolumn{5}{l}{\emph{reads a window of the scan}} \\"]
        elif sep:
            lines.append(sep)
    return lines


def pair_cell(tests, a, b, pkey="p_NB"):
    if f"{a} vs {b}" in tests:
        t = tests[f"{a} vs {b}"]; d = t["delta"]
    elif f"{b} vs {a}" in tests:
        t = tests[f"{b} vs {a}"]; d = -t["delta"]
    else:
        return "n/r"
    s = f"${d:+.3f}$ ({fmt_p(t[pkey])})"
    return f"\\textbf{{{s}}}" if d > 0 and t[pkey] < 0.05 else s


PAIRS_HCP = [("FC^0.35", "FC"), ("FC^0.35", "CKA-big"), ("FC^0.35", "CKA-small"),
             ("CKA-big", "Brain-Semantoks"), ("CKA-big", "BrainMass"),
             ("CKA-small", "Brain-Semantoks"), ("CKA-small", "BrainMass"),
             ("CKA-big", "CKA-small"), ("FC", "CKA-big"), ("FC", "CKA-small"),
             ("FC^0.35-144s", "FC-144s"), ("CKA-small-144s", "FC-144s"), ("CKA-big-144s", "FC-144s"),
             ("FC^0.35-144s", "CKA-small-144s"), ("FC^0.35-144s", "CKA-big-144s"),
             ("CKA-small-144s", "Brain-Semantoks-160s"), ("CKA-big-144s", "Brain-Semantoks-160s"),
             ("CKA-small-144s", "CKA-big-144s")]
PAIRS_HCP +=[(o, p) for o in ("CKA-big-144s", "CKA-small-144s") for p in PUBLISHED_NATIVE]
TOP_HCP = ["FC^0.35", "FC", "CKA-big", "CKA-small", "Brain-Semantoks", "BrainMass",
           "FC^0.35-144s", "FC-144s", "CKA-small-144s", "CKA-big-144s", "Brain-Semantoks-160s"]


def render_paired():
    ps = J(V / "paired_scorer_sch400.json")
    pc = J(V / "paired_hcp_clf.json")
    corr = J(V / "paired_corr.json")["tests"]
    alias = {"CKA-big": "CKA-big-full", "CKA-small": "CKA-small-full", "BrainHarmonix": "BrainHarmony-17n"}
    lines = []
    for k in TOP_HCP + PUBLISHED_NATIVE:
        a = alias.get(k, k)
        lines.append(f"{SHORT[k]} & ${ps['pooled'][a]:.3f}$ & ${ps['fold_mean'][a]:.3f} \\pm {ps['fold_std'][a]:.3f}$ \\\\")
    lines.append(r"\midrule")
    for a, b in PAIRS_HCP:
        cells = [pair_cell(ps["tests"], alias.get(a, a), alias.get(b, b)),
                 pair_cell(pc["sex"]["tests"], a, b), pair_cell(pc["age"]["tests"], a, b),
                 pair_cell(corr, a, b, "p_mcnemar") + (DAGGER if b in PUBLISHED_NATIVE else "")]
        lines.append(f"{SHORT[a]} & {SHORT[b]} & " + " & ".join(cells) + r" \\")
    return lines


PAIRS_AOMIC = [("FC^0.35", "FC"), ("FC^0.35-144s", "FC-144s"), ("FC^0.35", "CKA-big"), ("FC^0.35", "CKA-small"),
               ("FC", "CKA-big"), ("FC", "CKA-small"), ("CKA-big", "CKA-small"),
               ("CKA-small-144s", "CKA-big-144s"), ("FC^0.35-144s", "CKA-small-144s"), ("FC^0.35-144s", "CKA-big-144s"),
               ("CKA-small-144s", "FC-144s"), ("CKA-big-144s", "FC-144s"),
               ("CKA-big", "Brain-Semantoks"), ("CKA-big", "BrainMass"), ("CKA-small", "Brain-Semantoks"), ("CKA-small", "BrainMass"),
               ("CKA-big-144s", "BrainHarmonix"), ("CKA-big-144s", "BrainLM-111M"), ("CKA-big-144s", "Brain-JEPA"),
               ("CKA-big-144s", "BrainLM-650M"), ("CKA-big-144s", "Brain-Semantoks-160s"),
               ("CKA-small-144s", "BrainHarmonix"), ("CKA-small-144s", "BrainLM-111M"), ("CKA-small-144s", "Brain-JEPA"),
               ("CKA-small-144s", "BrainLM-650M"), ("CKA-small-144s", "Brain-Semantoks-160s")]
TOP_AOMIC = TOP_HCP + ["BrainLM-111M", "BrainHarmonix", "Brain-JEPA", "BrainLM-650M"]


def render_paired_aomic():
    pa = J(V / "paired_aomic.json")
    pcl = J(V / "paired_aomic_clf.json")
    pb = J(V / "paired_abide.json")["autism"]["tests"]
    pd_ = J(V / "paired_adhd.json")["adhd"]["tests"]
    lines = []
    for k in TOP_AOMIC:
        if k not in pa["pooled"]:
            continue
        lines.append(f"{SHORT[k]} & ${pa['pooled'][k]:.3f}$ & ${pa['fold_mean'][k]:.3f} \\pm {pa['fold_std'][k]:.3f}$ \\\\")
    lines.append(r"\midrule")
    for a, b in PAIRS_AOMIC:
        cells = [pair_cell(pa["tests"], a, b), pair_cell(pcl["sex"]["tests"], a, b),
                 pair_cell(pcl["age"]["tests"], a, b), pair_cell(pb, a, b), pair_cell(pd_, a, b)]
        lines.append(f"{SHORT[a]} & {SHORT[b]} & " + " & ".join(cells) + r" \\")
    return lines


TABLES = {"bench": render_bench, "cohorts": render_cohorts, "adhd": render_adhd,
          "paired": render_paired, "paired-aomic": render_paired_aomic}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--table", choices=list(TABLES), default=None)
    a = ap.parse_args()
    if not a.render:
        ap.error("pass --render; the numbers are computed by scripts/benchmark/")
    for name in ([a.table] if a.table else TABLES):
        print(f"% tab:{name}")
        print("\n".join(TABLES[name]()))
        print()


if __name__ == "__main__":
    main()

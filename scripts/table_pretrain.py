#!/usr/bin/env python3
"""Pretraining ablations: objective against batch size, and scale.

    python scripts/table_pretrain.py --render

Windowed cells: results/pretrain_probes/<run>_step<N>.json, one per probed
checkpoint (scripts/probe_checkpoint.py: 144 s windows averaged per subject,
linear-kernel ridge, 20x10 family-aware CV on HCP-YA). The cell is the best
checkpoint of the run, chosen on the same cross-validation that reports it;
results/pretrain_probes/select_step*.json measure that optimism with a
held-out selection (scripts/select_step.py).

One-sequence cells: the Table 2 scorer's whole-recording rows in
results/benchmark/ (hcp_*_{CKA,KL}-{small,big}-full.json).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PR = ROOT / "results" / "pretrain_probes"
BS = ROOT / "results" / "benchmark"

# cell -> the runs (file prefixes in results/pretrain_probes, <objective>_b<batch>_<size>)
# whose best checkpoint fills it
RUNS = {
    ("KL", 128, "1M"): ["kl_b128_1M"],
    ("KL", 256, "1M"): ["kl_b256_1M"],
    ("KL", 1024, "1M"): ["kl_b1024_1M", "kl_b1024_1M_lr"],
    ("CKA", 128, "1M"): ["cka_b128_1M"],
    ("CKA", 1024, "1M"): ["cka_b1024_1M"],
    ("KL", 128, "8M"): ["kl_b128_8M", "kl_b128_8M_lr"],
    ("CKA", 1024, "8M"): ["cka_b1024_8M"],
}
ONE_SEQ = {("CKA", "1M"): "CKA-small-full", ("CKA", "8M"): "CKA-big-full",
           ("KL", "1M"): "KL-small-full", ("KL", "8M"): "KL-big-full"}


def probes():
    out = {}
    for f in glob.glob(str(PR / "*_step*.json")):
        m = re.match(r"(.+)_step(\d+)\.json", Path(f).name)
        if not m:
            continue
        d = json.loads(Path(f).read_text())
        run_dir = Path(d["ckpt"]).parent.name     # the run's directory name at training time
        out.setdefault(m.group(1), []).append((int(m.group(2)), d["cognition_r"], d["std"], run_dir))
    return out


def best(P, runs):
    cands = [(r, sd, s, run_dir) for run in runs for s, r, sd, run_dir in P.get(run, [])]
    if not cands:
        return None
    return max(cands)


def one_sequence(name):
    for f in glob.glob(str(BS / "hcp_*.json")):
        d = json.loads(Path(f).read_text())
        if d["encoder"] == name:
            c = d["reg"]["cognition_factor"]
            return c["r_pool"], c["r_fold_std"]
    return None


def cell(v):
    return "not run" if v is None else f"${v[0]:.3f} \\pm {v[1]:.3f}$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.parse_args()
    P = probes()
    W = {k: best(P, runs) for k, runs in RUNS.items()}

    print("% tab:objbatch")
    for obj in ("KL", "CKA"):
        row = [cell(W.get((obj, b, "1M"))) for b in (128, 256, 1024)]
        print(f"{obj} & " + " & ".join(row) + r" \\")
    print()
    print("% tab:scale")
    for obj in ("CKA", "KL"):
        b = 1024 if obj == "CKA" else 128
        print(f"{obj} & windowed & {cell(W[(obj, b, '1M')])} & {cell(W[(obj, b, '8M')])} \\\\")
    for obj in ("CKA", "KL"):
        print(f"{obj} & one sequence & {cell(one_sequence(ONE_SEQ[(obj, '1M')]))} & "
              f"{cell(one_sequence(ONE_SEQ[(obj, '8M')]))} \\\\")
    print()
    print("% checkpoints behind the windowed cells")
    for k, v in W.items():
        if v:
            print(f"%   {k[0]:3s} B={k[1]:<5d} {k[2]}: {v[3]} step {v[2]} r={v[0]:.4f}")
    t = json.loads((PR / "paired_cka1024_vs_bs128.json").read_text())
    print(f"% paired, {t['a']} vs {t['b']}: delta {-t['delta_b_minus_a']:+.3f}, "
          f"p_NB {t['p_nb']:.3f}, ahead in {t['n_folds'] - t['b_wins']} of {t['n_folds']} folds")
    t = json.loads((PR / "paired_BEST_cka1024_56k_vs_bs128.json").read_text())
    print(f"% paired, {t['b']} vs {t['a']}: delta {t['delta_b_minus_a']:+.3f}, "
          f"p_NB {t['p_nb']:.3f}, ahead in {t['b_wins']} of {t['n_folds']} folds")
    aug = best(P, ["kl_b64_1M_aug"]); ex = best(P, ["kl_b64_1M"])
    print(f"% augmentation (KL, batch 64): with {aug[0]:.3f} +- {aug[1]:.3f} (step {aug[2]}), "
          f"without {ex[0]:.3f} +- {ex[1]:.3f} (step {ex[2]})")
    t = json.loads((PR / "paired_sch400_aug_vs_exact.json").read_text())
    print(f"% paired at a matched step, Schaefer-400 runs, {t['b']} vs {t['a']}: "
          f"delta {t['delta_b_minus_a']:+.3f}, p_NB {t['p_nb']:.2f}, ahead in {t['b_wins']} of {t['n_folds']} folds")
    s = json.loads((PR / "select_step_full.json").read_text())
    s.update(json.loads((PR / "select_step.json").read_text()))
    print("% held-out step selection (optimism = selection r - reported r)")
    for run in sorted(s):
        d = s[run]
        print(f"%   {run:22s} naive best {d['naive_best_r']:.3f}  reported {d['reported_r']:.3f}  "
              f"optimism {d['optimism']:+.3f}")


if __name__ == "__main__":
    main()

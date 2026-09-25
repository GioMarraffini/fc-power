"""Collect the (N, T) cells of figures/heatmap_cell2.py into heatmap_fine.json."""
import glob, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("pearson", "tangent", "fc_tucker", "stack", "power035")

cells = {}
for f in glob.glob(str(HERE / "cells" / "cell_*.json")):
    d = json.load(open(f)); cells[(int(d["N"]), int(d["T"]))] = d
Ns = sorted({k[0] for k in cells}); Ts = sorted({k[1] for k in cells})
missing = [(n, t) for n in Ns for t in Ts if (n, t) not in cells]
if missing:
    raise SystemExit(f"grid incomplete, missing cells: {missing}")
mean = {m: [[cells[(n, t)]["mean"][m] for t in Ts] for n in Ns] for m in METHODS}
std = {m: [[cells[(n, t)]["std"][m] for t in Ts] for n in Ns] for m in METHODS}
json.dump({"N": Ns, "T": Ts, "mean": mean, "std": std}, open(HERE / "heatmap_fine.json", "w"), indent=2)
for m in METHODS:
    print(m)
    for i, n in enumerate(Ns):
        print(f"  N={n:4d} " + "  ".join(f"{mean[m][i][j]:.3f}+-{std[m][i][j]:.3f}" for j in range(len(Ts))))

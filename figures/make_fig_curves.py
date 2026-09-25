"""Figure: learning curves over subjects and over scan length.

Source: heatmap_fine.json, the 8 x 9 subjects-by-timepoints grid on HCP-YA
Schaefer-400, 939 subjects with all four runs, 10 x 10 family-aware CV.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.0,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "pdf.fonttype": 42,
    }
)

d = json.load(open(HERE / "heatmap_fine.json"))
N = np.array(d["N"], dtype=float)
T = np.array(d["T"], dtype=float)
mean = {k: np.array(v) for k, v in d["mean"].items()}
std = {k: np.array(v) for k, v in d["std"].items()}

SERIES = [
    ("power035", r"FC$^{\alpha^*}$", "#2f6d8c", 1.7, 5),
    ("pearson", "FC", "#b23a48", 1.3, 4),
]

fig = plt.figure(figsize=(6.9, 2.35))
gs = fig.add_gridspec(1, 2, wspace=0.24, left=0.075, right=0.995, bottom=0.19, top=0.89)


def curve(ax, x, get, xlabel, title, logx):
    for key, lab, col, lw, z in SERIES:
        m = get(mean[key])
        e = get(std[key])   # spread across folds, comparable to Table 1
        ax.plot(x, m, "-o", color=col, lw=lw, ms=2.8, label=lab, zorder=z)
        ax.fill_between(x, m - e, m + e, color=col, alpha=0.07, lw=0, zorder=1)
    if logx:
        ax.set_xscale("log")
        ax.set_xticks([50, 100, 250, 500, 939])
        ax.set_xticklabels(["50", "100", "250", "500", "939"])
    else:
        ax.set_xscale("log")
        ax.set_xticks([150, 300, 600, 1200, 2400, 4800])
        ax.set_xticklabels(["1.8", "3.6", "7.2", "14.4", "28.8", "57.6"])
    ax.minorticks_off()
    ax.axhline(0.0, color="#c9ced2", lw=0.6, zorder=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("cognitive composite, Pearson $r$")
    ax.set_ylim(-0.22, 0.80)
    ax.set_title(title, fontsize=8.2, loc="left", pad=4)
    ax.spines[["top", "right"]].set_visible(False)


ax1 = fig.add_subplot(gs[0, 0])
curve(ax1, N, lambda a: a[:, -1], "subjects",
      "(a) over subjects, full scan", True)
ax1.legend(frameon=False, fontsize=7.2, loc="lower right", handlelength=1.4,
           borderpad=0.1, labelspacing=0.3)

ax2 = fig.add_subplot(gs[0, 1])
curve(ax2, T, lambda a: a[-1, :], "scan duration, first contiguous minutes",
      "(b) over scan length, all subjects", False)

fig.savefig(OUT / "fig_curves.pdf", dpi=400)
print("wrote fig_curves.pdf")

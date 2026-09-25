"""Figure: the standardised frozen-probe comparison, HCP-YA cognition and the
CoRR fingerprint, from the Table 2 results in results/benchmark/.
"""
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
        "ytick.labelsize": 7.4,
        "pdf.fonttype": 42,
    }
)

C_POW = "#2f6d8c"
C_FC = "#9fc0d2"
C_OURS = "#e0a458"
C_FM = "#c2c6cc"

# name, kind, HCP scorer key, CoRR key. Values come from results/benchmark/,
# the files behind Table 2; order and grouping follow the table.
import sys
sys.path.insert(0, str(HERE.parent / "scripts"))
from table_bench import hcp_scores, J, V  # noqa: E402

_H = hcp_scores(); _C = J(V / "paired_corr.json")
SPEC = [
    (r"FC$^{\alpha^*}$",      "pow",  "FC^0.35", "FC^0.35"),
    ("FC",                     "fc",   "FC", "FC"),
    ("F-BERT-8M (ours)",       "ours", "CKA-big-full", "CKA-big"),
    ("Brain-Semantoks",        "fm",   "Brain-Semantoks", "Brain-Semantoks"),
    ("BrainMass",              "fm",   "BrainMass", "BrainMass"),
    ("BrainHarmonix",          "fm",   "BrainHarmony-17n", "BrainHarmonix"),
    ("BrainLM-111M",           "fm",   "BrainLM-111M", "BrainLM-111M"),
    ("Brain-JEPA",             "fm",   "Brain-JEPA", "Brain-JEPA"),
    ("BrainLM-650M",           "fm",   "BrainLM-650M", "BrainLM-650M"),
]
ROWS = [(lab, kind,
         (_H[h]["reg"]["cognition_factor"]["r_pool"], _H[h]["reg"]["cognition_factor"]["r_fold_std"]),
         (_C["idacc"][c], _C["idacc_std"][c])) for lab, kind, h, c in SPEC]
COL = {"pow": C_POW, "fc": C_FC, "ours": C_OURS, "fm": C_FM}

fig = plt.figure(figsize=(6.9, 2.45))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.82], wspace=0.06,
                      left=0.175, right=0.99, bottom=0.19, top=0.87)

y = np.arange(len(ROWS))[::-1]


def panel(ax, key, xlim, ticks, chance, xlabel, title, show_names):
    for yi, row in zip(y, ROWS):
        val, sd = row[2] if key == "cog" else row[3]
        col = COL[row[1]]
        if val is None:
            ax.text(xlim[0] + 0.02 * (xlim[1] - xlim[0]), yi, "not measured",
                    fontsize=6.2, color="#a8b0b5", va="center", style="italic")
            continue
        ax.barh(yi, val - chance, left=chance, height=0.66, color=col,
                edgecolor="#6b7478", lw=0.5, zorder=2)
        if sd is not None:
            ax.errorbar(val, yi, xerr=sd, fmt="none", ecolor="#5b6367",
                        elinewidth=0.7, capsize=1.6, zorder=3)
    ax.axvline(chance, color="#8a9296", lw=0.7, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in ROWS] if show_names else [])
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_ylim(-0.7, len(ROWS) - 0.3)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=8.2, loc="left", pad=4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


ax1 = fig.add_subplot(gs[0, 0])
panel(ax1, "cog", (-0.10, 0.73), [0, 0.2, 0.4, 0.6], 0.0,
      "Pearson $r$", "(a) HCP-YA cognitive composite", True)
ax2 = fig.add_subplot(gs[0, 1])
panel(ax2, "fing", (0.0, 1.05), [0, 0.25, 0.5, 0.75, 1.0], 0.0,
      "identification accuracy", "(b) CoRR test-retest fingerprint", False)

fig.savefig(OUT / "fig_bench.pdf", dpi=400)
print("wrote fig_bench.pdf")

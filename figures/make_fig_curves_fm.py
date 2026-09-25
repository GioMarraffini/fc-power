"""Learning curves under the Table 2 probe: (a) over subjects, (b) over the scan duration read as one sequence."""
import json, glob, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
D = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "data_duration")   # holds curves/*.json
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8.0,
                     "axes.linewidth": 0.7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.0})
COL = {"FC^0.35": "#1f4e79", "FC": "#7fa7c9", "F-BERT-8M": "#e67e22", "F-BERT-1M": "#c0392b", "Brain-Semantoks": "#2c3e50", "BrainMass": "#7f8c8d"}
LAB = {"FC^0.35": r"FC$^{\alpha^*}$", "FC": "FC", "F-BERT-8M": "F-BERT-8M", "F-BERT-1M": "F-BERT-1M", "Brain-Semantoks": "Brain-Semantoks", "BrainMass": "BrainMass"}
TR = 0.72
L = lambda f: json.load(open(os.path.join(D, f)))
# (a) subjects
subj = {}
for f in glob.glob(os.path.join(D, "curves", "subj_*.json")):
    d = json.load(open(f)); subj.setdefault(d["encoder"], []).append((d["N"], d["r_pool"], d.get("r_pool_std", d["r_fold_std"])))
# (b) duration
dur = {}
for f in glob.glob(os.path.join(D, "curves", "dur_*.json")):
    d = json.load(open(f)); dur.setdefault(d["encoder"], []).append((d["minutes"], d["r_pool"], d["r_fold_std"]))
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5))
def draw(ax, data, order):
    for name in order:
        if name not in data: continue
        x, m, sd = map(np.array, zip(*sorted(data[name])))
        ax.plot(x, m, "-o", ms=2.4, lw=1.0, color=COL[name], label=LAB[name]); ax.fill_between(x, m - sd, m + sd, color=COL[name], alpha=0.10, lw=0)
order = [x for x in ["FC^0.35", "FC", "F-BERT-8M", "F-BERT-1M", "Brain-Semantoks", "BrainMass"] if x not in os.environ.get("SKIP", "").split(",")]
ax = axes[0]; draw(ax, subj, order); ax.set_xscale("log"); ax.set_xticks([20, 50, 100, 250, 500, 955]); ax.set_xticklabels(["20", "50", "100", "250", "500", "955"])
ax.set_xlabel("subjects in the subsample (10-fold CV within it)"); ax.set_ylabel("cognitive composite, Pearson r"); ax.set_title("(a) over subjects, full scan", fontsize=8, loc="left")
ax = axes[1]; draw(ax, dur, order); ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2.4, 5, 10, 20, 57.6]); ax.set_xticklabels(["0.5", "1", "2.4", "5", "10", "20", "57.6"])
ax.set_xlabel("scan duration read as one sequence, minutes"); ax.set_title("(b) over scan duration, all subjects", fontsize=8, loc="left")
for ax in axes:
    ax.set_ylim(0.0, 0.72); ax.grid(alpha=0.25, lw=0.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
h, l = axes[0].get_legend_handles_labels(); axes[1].legend(h, l, frameon=False, loc="lower right", ncol=2)
fig.tight_layout(pad=0.3); fig.savefig(os.environ.get("OUTNAME", OUT / "fig_duration.pdf"))
print({k: sorted(v)[-1] for k, v in subj.items()}); print({k: len(v) for k, v in dur.items()})

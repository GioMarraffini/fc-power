"""Figure 3: three criteria over the exponent. (a) CV r from the per-fold scores of
the reproduction repo, (b) centred kernel-target alignment and (c) split-half
kernel reliability from results/alpha_criteria.json."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 8.0, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                     "ytick.major.width": 0.7, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
                     "pdf.fonttype": 42})
C_POW, C_FIT, C_STAR = "#2f6d8c", "#b23a48", "#2f6d8c"
ALPHA = 0.35
REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results"
FIT_RANGE = (0.10, 0.75)

d = json.loads((REPO / "table1_hcp_schaefer400.json").read_text())
pf = d["per_fold_r"]
a1 = np.array(sorted(float(a) for a in pf))
m1 = np.array([np.mean(pf[f"{a:.2f}"]) for a in a1]); s1 = np.array([np.std(pf[f"{a:.2f}"]) for a in a1])
c = json.loads((REPO / "alpha_criteria.json").read_text())
a2 = np.array(c["alphas"]); m2 = np.array(c["alignment"]); s2 = np.array(c["alignment_std"])
m3 = np.array(c["split_half_kernel_r"])
opt = json.loads((REPO / "alpha_optimum.json").read_text())
sh_err = {float(k): v["std"] for k, v in opt["split_half"].items()}


def qfit(alpha, mean, sd):
    m = (alpha >= FIT_RANGE[0]) & (alpha <= FIT_RANGE[1])
    w = 1.0 / sd[m] if sd is not None else None
    coef = np.polyfit(alpha[m], mean[m], 2, w=w)
    fit = np.poly1d(coef); peak = -coef[1] / (2 * coef[0])
    resid = mean[m] - fit(alpha[m])
    ww = w if w is not None else np.ones(m.sum())
    r2 = 1 - np.sum((resid * ww) ** 2) / np.sum(((mean[m] - np.average(mean[m], weights=ww)) * ww) ** 2)
    return fit, peak, r2


fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.35))
fig.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.86, wspace=0.42)
panels = [("(a) cross-validated prediction", a1, m1, s1, "cognitive composite, Pearson $r$"),
          ("(b) centred kernel-target alignment", a2, m2, s2, "alignment (training folds)"),
          ]
out = []
for ax, (title, alpha, mean, sd, ylab) in zip(axes, panels):
    fit, peak, r2 = qfit(alpha, mean, sd)
    xx = np.linspace(*FIT_RANGE, 200)
    ax.plot(xx, fit(xx), color=C_FIT, lw=1.0, ls="--", zorder=2, label=f"quadratic fit, peak {peak:.2f}")
    if sd is not None:
        ax.errorbar(alpha, mean, yerr=sd, fmt="o", color=C_POW, ms=2.8, capsize=1.5, elinewidth=0.7, lw=0, zorder=3)
    else:
        ax.plot(alpha, mean, "o", color=C_POW, ms=2.8, zorder=3)
        for k, e in sh_err.items():
            ax.errorbar([k], [mean[np.argmin(np.abs(alpha - k))]], yerr=e, fmt="none", ecolor=C_POW, capsize=1.5, elinewidth=0.7, zorder=4)
    if "alignment" in title:
        ax.axvline(opt["alpha_star"], color=C_FIT, lw=0.7, ls="--", zorder=1)
        ax.text(opt["alpha_star"] + 0.02, ax.get_ylim()[1] - 0.16 * np.ptp(ax.get_ylim()), r"$\alpha_{\mathrm{A}}$", fontsize=7, color=C_FIT, va="top")
    ax.axvline(ALPHA, color="#9aa3a8", lw=0.7, ls=":", zorder=1)
    ax.text(ALPHA + 0.02, ax.get_ylim()[1] - 0.06 * np.ptp(ax.get_ylim()), r"$\alpha^*$", fontsize=7, color="#5b6367", va="top")
    ax.set_title(title, fontsize=8.0, loc="left", pad=3)
    ax.set_xlabel(r"exponent $\alpha$"); ax.set_ylabel(ylab, fontsize=7.3)
    ax.set_xlim(0.0, 1.05); ax.set_xticks([0.1, 0.35, 0.6, 1.0])
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=6.4, loc="lower left", handlelength=1.5, borderpad=0.1)
    out.append((title, alpha[np.argmax(mean)], peak, r2))
fig.savefig(OUT / "fig_alpha.pdf", dpi=400)
for t, best, peak, r2 in out: print(f"{t}: argmax={best:.2f} quadratic peak={peak:.3f} weighted R2={r2:.3f}")

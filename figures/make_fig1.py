"""Figure 1: (a) the mean spectrum before and after, (b) ridgeline of the pooled
eigenvalue distribution at every exponent. Reads spectra_dump.npz (per-subject
eigenvalues) when present, else falls back to the mean spectrum lam_hcp.npy."""
import os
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
                     "ytick.major.width": 0.7, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
                     "pdf.fonttype": 42})
C_RAW, C_POW, C_GREY = "#b23a48", "#2f6d8c", "#9aa3a8"
ALPHA = 0.35
lam = np.load(HERE / "lam_hcp_955.npy")
LAMS = np.load(HERE / "spectra_dump.npz")["eigenvalues"] if (HERE / "spectra_dump.npz").exists() else lam[None, :]
P = lam.size
rank = np.arange(1, P + 1)
pw = lam ** ALPHA

fig = plt.figure(figsize=(6.9, 3.0))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.28, left=0.075, right=0.985, bottom=0.16, top=0.91)

# (a) mean spectrum
ax = fig.add_subplot(gs[0, 0])
ax.semilogy(rank, lam, color=C_RAW, lw=1.4, label=r"FC ($\alpha=1$)")
ax.semilogy(rank, pw, color=C_POW, lw=1.4, label=r"FC$^{\alpha^*}$")
ax.axhline(1.0, color="#b0b6ba", lw=0.6, ls=":")
ax.text(120, 1.25, r"$\lambda=1$", fontsize=6.3, color="#7d868c")
ax.annotate("", xy=(5, lam[4]), xytext=(5, pw[4]), arrowprops=dict(arrowstyle="<->", lw=0.6, color="#4b5358"))
ax.text(11, lam[4] * 1.3, "top compressed", fontsize=6.4, color="#4b5358", va="bottom")
ax.annotate("", xy=(392, lam[391]), xytext=(392, pw[391]), arrowprops=dict(arrowstyle="<->", lw=0.6, color="#4b5358"))
ax.text(382, np.sqrt(lam[391] * pw[391]), "tail lifted", fontsize=6.4, color="#4b5358", va="center", ha="right")
ax.set_xlabel("eigenvalue rank"); ax.set_ylabel(r"eigenvalue $\lambda^{\alpha}$")
ax.set_xlim(0, P); ax.set_ylim(2e-3, 4e2); ax.set_xticks([1, 100, 200, 300, 400])
ax.legend(frameon=False, fontsize=7.0, loc="upper right", handlelength=1.2, borderpad=0.1, labelspacing=0.25)
ax.set_title("(a) mean spectrum by rank", fontsize=8.2, loc="left", pad=4)
ax.spines[["top", "right"]].set_visible(False)
axi = ax.inset_axes([0.56, 0.49, 0.30, 0.30])
x = np.logspace(-3, 2.3, 300)
axi.loglog(x, x, color="#c9ced2", lw=0.8); axi.loglog(x, x ** ALPHA, color=C_POW, lw=1.2)
axi.plot([1], [1], "o", ms=2.2, color="k", zorder=5)
axi.set_xlim(1e-3, 2e2); axi.set_ylim(1e-3, 2e2); axi.set_xticks([]); axi.set_yticks([]); axi.tick_params(length=0)
for sp in axi.spines.values(): sp.set_linewidth(0.5); sp.set_color("#b0b6ba")
axi.text(0.06, 0.86, r"$\lambda\mapsto\lambda^{\alpha^*}$", transform=axi.transAxes, fontsize=6.4, color=C_POW)

# (b) ridgeline of pooled eigenvalue distributions
ax = fig.add_subplot(gs[0, 1])
alphas = [1.0, 0.9, 0.75, 0.6, 0.5, 0.4, ALPHA, 0.3, 0.2, 0.1, 0.05]
bins = np.linspace(-2.6, 2.4, 160)
centres = 0.5 * (bins[1:] + bins[:-1])
log_lam = np.log10(LAMS).ravel()
step = 1.0
for k, a in enumerate(alphas):
    h, _ = np.histogram(a * log_lam, bins=bins, density=True)
    h = h / h.max() * 0.95 * step * 1.7
    base = -k * step
    col = C_RAW if a == 1.0 else (C_POW if a == ALPHA else C_GREY)
    ax.fill_between(centres, base, base + h, color=col, alpha=0.55 if col == C_GREY else 0.75, lw=0, zorder=10 - k)
    ax.plot(centres, base + h, color=col if col != C_GREY else "#6f787d", lw=0.7, zorder=10 - k)
    lab = r"$\alpha^*$" if a == ALPHA else (r"$\alpha=1$ (FC)" if a == 1.0 else f"{a:g}")
    ax.text(2.45, base + 0.08, lab, fontsize=6.6, color=col if col != C_GREY else "#4b5358", va="bottom", ha="right")
ax.axvline(0.0, color="#b0b6ba", lw=0.6, ls=":", zorder=0)
ax.text(0.05, -len(alphas) * step + 0.45, r"$\lambda=1$", fontsize=6.3, color="#7d868c", va="bottom")
ax.set_xlim(-2.6, 2.5); ax.set_ylim(-len(alphas) * step + 0.4, 1.9)
ax.set_yticks([]); ax.set_xticks([-2, -1, 0, 1, 2])
ax.set_xticklabels([r"$10^{-2}$", r"$10^{-1}$", r"$1$", r"$10$", r"$10^{2}$"])
ax.set_xlabel(r"eigenvalue $\lambda^{\alpha}$ (all subjects pooled)")
ax.set_title(r"(b) eigenvalue distribution at each exponent $\alpha$", fontsize=8.2, loc="left", pad=4)
ax.spines[["top", "right", "left"]].set_visible(False)
fig.savefig(OUT / "fig1_power_map.pdf", dpi=400)
print("wrote fig1_power_map.pdf", LAMS.shape)

"""Appendix figure: the geodesic and heat-kernel readings of the exponent, from the 955 HCP-YA spectra."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8.0,
                     "axes.linewidth": 0.7, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "pdf.fonttype": 42})
C_RAW, C_POW, C_GREY = "#b23a48", "#2f6d8c", "#6f787d"
ALPHA = 0.35
L = np.load(HERE / "spectra_dump.npz")["eigenvalues"]          # 955 x 400, descending
t = np.linspace(0.0, 1.0, 201)
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.2))
fig.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.88, wspace=0.42)

# (a) eigenvalue paths along the geodesic: straight lines in log lambda
ax = axes[0]
lam = L.mean(0)
for i, c in [(0, C_RAW), (4, C_GREY), (19, C_GREY), (99, C_GREY), (399, C_GREY)]:
    ax.semilogy(t, lam[i] ** t, color=c, lw=1.1)
    ax.text(1.01, lam[i], f"$\\lambda_{{{i+1}}}$", fontsize=6.5, va="center", color=c)
ax.axvline(ALPHA, color=C_POW, lw=0.8, ls=":"); ax.axhline(1, color="#b0b6ba", lw=0.6, ls=":")
ax.set_xlabel(r"$\alpha$ (fraction of the geodesic $\mathbf{I}\to\mathbf{\Sigma}$)"); ax.set_ylabel(r"$\lambda_i^{\alpha}$")
ax.set_xlim(0, 1.08); ax.set_title("(a) eigenvalue paths along the geodesic", fontsize=8, loc="left")
ax.spines[["top", "right"]].set_visible(False)

# (b) log-Euclidean distance from I and from Sigma, normalised by ||log Sigma||
ax = axes[1]
ax.plot(t, t, color=C_POW, lw=1.2, label=r"$d(\mathbf{I},\mathbf{\Sigma}^{\alpha})\,/\,d(\mathbf{I},\mathbf{\Sigma})$")
ax.plot(t, 1 - t, color=C_RAW, lw=1.2, label=r"$d(\mathbf{\Sigma}^{\alpha},\mathbf{\Sigma})\,/\,d(\mathbf{I},\mathbf{\Sigma})$")
ax.axvline(ALPHA, color=C_POW, lw=0.8, ls=":")
ax.set_xlabel(r"$\alpha$"); ax.set_ylabel("log-Euclidean distance, normalised")
ax.set_title("(b) position on the geodesic", fontsize=8, loc="left")
ax.legend(frameon=False, fontsize=6.3, loc="center right"); ax.spines[["top", "right"]].set_visible(False)

# (c) heat trace quantities vs diffusion time, mean over subjects
ax = axes[2]
Lt = L[:, None, :] ** t[None, :, None]                   # 955 x 201 x 400
Z1 = Lt.sum(2); Z2 = (Lt ** 2).sum(2)
pr = (Z1 ** 2 / Z2).mean(0)
ratio = ((L[:, :1] / L[:, 19:20]) ** t[None, :]).mean(0)
ax.plot(t, pr, color=C_POW, lw=1.2, label=r"participation ratio $Z(t)^2/Z(2t)$")
ax2 = ax.twinx(); ax2.plot(t, ratio, color=C_RAW, lw=1.2, label=r"$(\lambda_1/\lambda_{20})^{t}$")
ax2.set_yscale("log"); ax2.tick_params(labelsize=7.2)
ax.axvline(ALPHA, color=C_POW, lw=0.8, ls=":")
ax.set_xlabel(r"diffusion time $t=\alpha$"); ax.set_ylabel("participation ratio", color=C_POW); ax2.set_ylabel(r"$(\lambda_1/\lambda_{20})^{t}$", color=C_RAW)
ax.set_title("(c) heat-trace quantities", fontsize=8, loc="left")
ax.spines[["top"]].set_visible(False); ax2.spines[["top"]].set_visible(False)
fig.savefig(OUT / "fig_geo.pdf", dpi=400)
i35 = np.argmin(np.abs(t - ALPHA)); print(f"PR at alpha*: {pr[i35]:.1f}, ratio at alpha*: {ratio[i35]:.2f}, PR at 1: {pr[-1]:.1f}")

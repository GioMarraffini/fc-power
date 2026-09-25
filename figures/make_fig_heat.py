"""Intuition figure: heat kernel, whitening matrix and spectrum at five diffusion times for one subject."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 8.0, "axes.linewidth": 0.6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "pdf.fonttype": 42})
ALPHA = 0.35
TIMES = [0.0, 0.1, ALPHA, 0.6, 1.0]
C_RAW, C_POW = "#b23a48", "#2f6d8c"
d = np.load(HERE / "spectra_dump.npz", allow_pickle=True)
S = d["one_fc"]; sid = str(d["one_id"])
w, V = np.linalg.eigh(S); w = np.clip(w, 1e-8, None)
order = np.argsort(w)[::-1]; w, V = w[order], V[:, order]
P = len(w)


def mpow(t):
    return (V * w ** t) @ V.T


H = [mpow(t) / w[0] ** t for t in TIMES]           # (Sigma/lambda_1)^t
W = [mpow((t - 1) / 2) for t in TIMES]              # whitening matrices
off = ~np.eye(P, dtype=bool)
vH = np.percentile(np.abs(np.concatenate([h[off] for h in H])), 99.5)
vW = np.percentile(np.abs(np.concatenate([m[off] for m in W[1:]])), 99.5)

fig, axes = plt.subplots(1, 5, figsize=(6.9, 1.75))
fig.subplots_adjust(left=0.05, right=0.99, bottom=0.03, top=0.86, wspace=0.12)
for j, t in enumerate(TIMES):
    lab = r"$\alpha=\alpha^*$" if t == ALPHA else (rf"$\alpha={t:g}$" + (" (raw FC)" if t == 1 else (" (identity)" if t == 0 else "")))
    ax = axes[j]; ax.imshow(H[j], cmap="RdBu_r", vmin=-vH, vmax=vH, interpolation="nearest")
    ax.set_title(lab, fontsize=7.5, pad=3); ax.set_xticks([]); ax.set_yticks([])
axes[0].set_ylabel(r"$\mathbf{\Sigma}^{\alpha}/\lambda_1^{\alpha}$", fontsize=7.5)
fig.savefig(OUT / "fig_heat.pdf", dpi=300)
print("wrote fig_heat.pdf, subject", sid)

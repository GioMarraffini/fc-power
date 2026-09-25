"""Figure: the kernel-alignment pretraining objective on an F-BERT encoder.

Two lanes leave the timeseries. The student reads one window; the teacher reads
the whole recording. They meet in the loss panel on the right.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 7.6,
        "pdf.fonttype": 42,
    }
)

C_TS = "#4a7fa5"
C_TOK = "#cfd8de"
C_CLS = "#e0a458"
C_POW = "#2f6d8c"
C_GREY = "#6b7478"

Y_STU, Y_TEA = 24.0, 8.0
MX, MW, LX = 66.5, 11.0, 88.6

fig = plt.figure(figsize=(6.9, 2.52))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 36)
ax.set_axis_off()


def box(x, y, w, h, fc, ec="#7d868c", lw=0.7, r=0.6, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(x0, y0, x1, y1, col="#4b5358", lw=0.9, style="-|>", z=3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                 mutation_scale=7, color=col, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=z))


# --------------------------------------------------------- ROI timeseries
rng = np.random.default_rng(0)
x0, y0, w, h = 1.2, 8.0, 15.8, 16.0
n_roi, T = 10, 240
t = np.linspace(0, 1, T)
for k in range(n_roi):
    s = np.convolve(rng.normal(size=T), np.ones(14) / 14, mode="same")
    yy = y0 + h * (k + 0.5) / n_roi + 0.72 * s / (np.abs(s).max() + 1e-9)
    ax.plot(x0 + w * t, yy, color=C_TS, lw=0.45, zorder=2)
ax.text(x0, y0 + h + 4.2, r"recording $i$ of a batch of $B$", ha="left", fontsize=6.6)
ax.text(x0, y0 + h + 2.3, r"$\mathbf{X}_i\in\mathbb{R}^{450\times T}$", ha="left", fontsize=6.6)

# the window the student sees
wx, ww = x0 + w * 0.66, 4.3
ax.add_patch(Rectangle((wx, y0 - 0.3), ww, h + 0.6, fc=C_CLS, alpha=0.18,
                       ec=C_CLS, lw=0.9, zorder=4))
ax.text(wx + ww / 2 - 2.0, y0 - 1.9, "one window", ha="center", fontsize=6.6,
        color="#8a6a2f")

# --------------------------------------------------- student lane: F-BERT
arrow(wx + ww + 0.35, 21.4, 22.3, Y_STU + 0.4)
ax.text(20.3, 26.1, "linear", ha="center", fontsize=6.4)

ex, ey, ew, eh = 22.5, 17.2, 22.6, 14.0
ax.add_patch(FancyBboxPatch((ex, ey), ew, eh, boxstyle="round,pad=0,rounding_size=0.8",
                            fc="none", ec=C_GREY, lw=0.9, ls="--", zorder=1))
ax.text(ex + ew / 2, ey + eh + 1.0, "F-BERT", ha="center", fontsize=7.2)

tx, ty, tw, th = 23.6, 20.6, 2.8, 8.2
box(tx, ty, tw, th, C_CLS)
ax.text(tx + tw / 2, ty + th / 2, "[CLS]", ha="center", va="center",
        rotation=90, fontsize=6.2)
for k in range(5):
    box(tx + (k + 1) * (tw + 0.6), ty, tw, th, C_TOK)
ax.text(ex + ew / 2, ey + 1.3, "one token per timepoint", ha="center", fontsize=6.6)

arrow(ex + ew + 0.3, Y_STU, 47.6, Y_STU)
for k in (2, 1):
    box(47.9 + 0.8 * k, Y_STU - 2.5 + 0.8 * k, 13.8, 5.0, "white", ec="#b0b6ba", lw=0.6, z=1)
box(47.9, Y_STU - 2.5, 13.8, 5.0, C_CLS)
ax.text(54.8, Y_STU, r"CLS embedding $\mathbf{e}_i$", ha="center", va="center",
        fontsize=7.0, zorder=4)

# ------------------------------------------------------- teacher lane: FC^0.35
arrow(x0 + w + 0.4, 11.0, 24.8, Y_TEA + 1.1)
ax.text(19.3, 3.0, "whole recording", ha="center", fontsize=6.3, color=C_GREY)

gx, gy, gw, gh = 25.2, 2.5, 11.0, 11.0
n_blk, blk = 7, 6
load = rng.normal(size=(n_blk * blk, n_blk)) * 0.35
for b in range(n_blk):
    load[b * blk:(b + 1) * blk, b] += 1.0
img = load @ load.T + 0.25 * np.eye(n_blk * blk)
d = np.sqrt(np.diag(img))
img = img / np.outer(d, d)
for k in (2, 1):
    ax.add_patch(Rectangle((gx + 0.8 * k, gy + 0.8 * k), gw, gh, fc="white", ec="#b0b6ba", lw=0.6, zorder=1))
ax.imshow(img, extent=(gx, gx + gw, gy, gy + gh), cmap="RdBu_r", vmin=-1, vmax=1,
          aspect="auto", zorder=2)
ax.add_patch(Rectangle((gx, gy), gw, gh, fc="none", ec="#7d868c", lw=0.7, zorder=3))
ax.text(gx + gw / 2, gy - 1.7, r"teacher $\mathrm{FC}^{\alpha^*}_i$",
        ha="center", fontsize=7.2, color=C_POW)

arrow(gx + gw + 0.4, Y_TEA, MX - 0.3, Y_TEA, col=C_POW)
ax.text(50.0, Y_TEA + 2.4, r"$\mathbf{z}_i=\mathrm{vec}(\mathrm{FC}^{\alpha^*}_i)$",
        ha="center", fontsize=7.0)
ax.text(50.0, Y_TEA - 3.0, "centred, unit norm", ha="center", fontsize=6.4,
        color=C_GREY)

# ------------------------------------------- soft-kernel contrastive loss panel
px, py, pw, ph = 63.5, 1.0, 35.8, 33.2
box(px, py, pw, ph, "#f4f7f9", ec=C_POW, lw=0.8, r=0.9, z=0)
ax.text(px + pw / 2, py + ph - 1.8, "kernel alignment", ha="center",
        va="center", fontsize=7.4, color=C_POW)

B = 6
brng = np.random.default_rng(3)
zz = brng.normal(size=(2, 40))[[0, 0, 0, 1, 1, 1]] + 1.15 * brng.normal(size=(B, 40))
zz -= zz.mean(1, keepdims=True)
zz /= np.linalg.norm(zz, axis=1, keepdims=True)
tea = zz @ zz.T
ee = zz + 0.5 * brng.normal(size=zz.shape)
ee -= ee.mean(1, keepdims=True)
ee /= np.linalg.norm(ee, axis=1, keepdims=True)
stu = ee @ ee.T



def matrix(M, yc, label, formula, colour):
    ax.imshow(M, extent=(MX, MX + MW, yc - MW / 2, yc + MW / 2), cmap="Blues",
              vmin=M.min(), vmax=M.max(), aspect="auto", zorder=2)
    ax.add_patch(Rectangle((MX, yc - MW / 2), MW, MW, fc="none", ec="#7d868c",
                           lw=0.7, zorder=3))
    ax.text(LX, yc + 2.2, label, ha="center", fontsize=7.0, color=colour)
    ax.text(LX, yc - 0.6, formula, ha="center", fontsize=7.2)


matrix(stu, Y_STU, r"student kernel $\mathbf{K}_s$", r"$[\mathbf{K}_s]_{ij}=\mathbf{e}_i^{\top}\mathbf{e}_j$", "#8a6a2f")
matrix(tea, Y_TEA, r"teacher kernel $\mathbf{K}_t$", r"$[\mathbf{K}_t]_{ij}=\mathbf{z}_i^{\top}\mathbf{z}_j$", C_POW)
ax.text(LX, Y_TEA - 3.2, r"$B\times B$, one row per recording", ha="center",
        fontsize=6.5, color=C_GREY)
# a stack of B recordings behind the timeseries panel
for k in (2, 1):
    ax.add_patch(Rectangle((x0 + 0.8 * k, y0 + 0.8 * k), w, h, fc="white", ec="#b0b6ba", lw=0.6, zorder=0))
ax.add_patch(Rectangle((x0, y0), w, h, fc="white", ec="#b0b6ba", lw=0.6, zorder=1))
# the batch of embeddings and teacher vectors, drawn as stacked rows entering the kernels


arrow(62.0, Y_STU, MX - 0.3, Y_STU)

kx = MX + MW / 2
arrow(kx, Y_TEA + MW / 2 + 0.5, kx, Y_STU - MW / 2 - 0.5, col=C_POW, lw=1.0,
      style="<|-|>")
ax.text(kx + 1.2, (Y_STU + Y_TEA) / 2, r"$\mathcal{L}=1-\mathrm{CKA}(\mathbf{K}_s,\mathbf{K}_t)$",
        ha="left", va="center", fontsize=7.0, color=C_POW)

fig.savefig(OUT / "fig_distill.pdf", dpi=400)
print("wrote fig_distill.pdf")

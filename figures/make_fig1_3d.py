"""Figure 1: what raising the eigenvalues to 0.35 does to an FC matrix.

(a) the measured spectrum before and after, (b, c) the scaled eigenvectors.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.0,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "pdf.fonttype": 42,
    }
)

C_RAW = "#b23a48"
C_POW = "#2f6d8c"
ALPHA = 0.35

lam = np.load(HERE / "lam_hcp.npy")
pw = lam**ALPHA
P = lam.size
rank = np.arange(1, P + 1)

fig = plt.figure(figsize=(4.6, 3.15))
gs = fig.add_gridspec(1, 2, wspace=0.0, left=0.005, right=0.995, bottom=0.155, top=0.915)

# ------------------------------------------------- (b, c) scaled eigenvectors
rng = np.random.default_rng(24)
Q = rng.normal(size=(P, 3))
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
idx = np.unique(np.concatenate([np.arange(28),
                                np.round(np.geomspace(29, P, 42)).astype(int) - 1]))


def sphere(ax, r, colour):
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 30)
    x = r * np.outer(np.cos(u), np.sin(v))
    y = r * np.outer(np.sin(u), np.sin(v))
    z = r * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color=colour, alpha=0.09, linewidth=0, shade=False,
                    zorder=1, antialiased=True)
    ax.plot_wireframe(x, y, z, rstride=10, cstride=12, color=colour, lw=0.25,
                      alpha=0.38, zorder=1)


def porcupine(ax, scale, title, colour, lim):
    """Draw the scaled eigenvectors. `lim` is the half-width of the visible cube,
    passed in so both panels can be shown at the same sphere size; arms longer
    than the cube are drawn past its edge and clipped by the panel frame."""
    reach = 2.2 * lim  # far enough outside the cube that long arms clearly exit
    sphere(ax, scale[19], colour)
    for i in idx:
        s_i = scale[i]
        v = Q[i] * min(s_i, reach)
        w = 0.16 + 0.44 * (s_i / scale.max()) ** 0.5
        ax.plot([0, v[0]], [0, v[1]], [0, v[2]], color=colour, lw=w, alpha=0.78,
                zorder=4, solid_capstyle="round")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.view_init(elev=17, azim=42)
    ax.set_title(title, fontsize=8.2, loc="left", pad=-1, x=0.02)
    ax.text2D(0.04, 0.985,
              f"$\\lambda_1^{{\\alpha}} \\approx {scale[0] / scale[19]:.0f}"
              f"\\times \\lambda_{{20}}^{{\\alpha}}$",
              transform=ax.transAxes, fontsize=7.2, va="top", zorder=10,
              bbox=dict(facecolor="white", edgecolor="none", pad=1.4))
    # Lift the 3D box so the shaded band below it stays free for the legend line.
    pos = ax.get_position()
    ax.set_position([pos.x0 - 0.018, pos.y0 + 0.085,
                     pos.width + 0.036, pos.height - 0.035])


def frame(ax, colour="#c9ced2"):
    """A light panel border, so an arm running off the panel reads as clipped."""
    p = ax.get_position()
    fig.add_artist(Rectangle((p.x0, p.y0), p.width, p.height, fill=False,
                             ec=colour, lw=0.6, zorder=0))


# Both panels are framed by the sphere rather than by their longest arm, so the
# sphere is the same size in each and the view can be zoomed in without the two
# drifting apart. SPHERE_FRAC is the sphere radius as a fraction of the half
# width of the visible cube: larger means a closer view and more arms cut.
SPHERE_FRAC = 0.62
LIM_B = lam[19] / SPHERE_FRAC
LIM_C = pw[19] / SPHERE_FRAC

axb = fig.add_subplot(gs[0, 0], projection="3d")
porcupine(axb, lam.copy(), r"FC: $\lambda_i\,\mathbf{v}_i$", C_RAW, LIM_B)
axc = fig.add_subplot(gs[0, 1], projection="3d")
porcupine(axc, pw.copy(), r"FC$^{\alpha^*}$: $\lambda_i^{\alpha^*}\,\mathbf{v}_i$",
          C_POW, LIM_C)
frame(axb)
frame(axc)

# One legend line centred under both 3D panels, in the band reserved above.
_pb, _pc = axb.get_position(), axc.get_position()
fig.text((_pb.x0 + _pc.x0 + _pc.width) / 2, 0.015,
         "the shaded sphere has radius $\\lambda_{20}^{\\alpha}$ and is drawn "
         "the same size in both panels",
         ha="center", va="bottom", fontsize=6.8, color="#5b6367")

fig.savefig(OUT / "fig1_power_map_3d.pdf", dpi=400)
print("wrote fig1_power_map_3d.pdf")

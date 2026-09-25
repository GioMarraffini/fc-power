"""Duration x subjects grid: paired gain of each encoder over FC per cell, and the three surfaces.

Reads results/grid_full/*.json (200 per-fold r per cell, shared folds across encoders).
Writes results/grid_gain.json, the LaTeX body of the gain tables, and figures/out/fig_grid3d.pdf."""
import glob, json, sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TS = [100, 200, 400, 800, 1600, 3200, 4800]
NS = [50, 100, 150, 250, 350, 500, 700, 0]
ENC = ["FC", "FC^0.35", "F-BERT-1M", "F-BERT-8M"]
COL = {"FC": "#9fc0d2", "FC^0.35": "#2f6d8c", "F-BERT-1M": "#f2c98a", "F-BERT-8M": "#e0a458"}


def load():
    G = {e: {} for e in ENC}
    for f in glob.glob(str(ROOT / "results/grid_full/*.json")):
        d = json.load(open(f))
        n = 0 if d["N"] == d["n_common"] else d["N"]
        G[d["encoder"]][(d["T"], n)] = d
    return G


def nb_one_sided(d, ratio=1.0 / 9.0):
    d = np.asarray(d); J = len(d)
    t = d.mean() / np.sqrt((1.0 / J + ratio) * d.var(ddof=1))
    return float(t), float(stats.t.sf(t, J - 1))


def gains(G):
    out = {}
    for enc in ("F-BERT-1M", "F-BERT-8M"):
        for key, d in G[enc].items():
            f = G["FC"][key]
            assert d["n_folds"] == f["n_folds"] == 200 and d["N"] == f["N"]
            diff = np.array(d["r_folds"]) - np.array(f["r_folds"])
            t, p = nb_one_sided(diff)
            out[f"{enc}|T{key[0]}|N{key[1]}"] = dict(encoder=enc, T=key[0], minutes=d["minutes"], N=d["N"], n_common=d["n_common"],
                                                   gain=float(diff.mean()), gain_std=float(diff.std()), t_nb=t, p_nb=p,
                                                   r_enc=d["r_fold_mean"], r_fc=f["r_fold_mean"])
    return out


def cell(v, sd, star):
    shade = min(int(abs(v) / 0.20 * 45), 45)
    colour = f"\\cellcolor{{{'green' if v >= 0 else 'red'}!{shade}}}" if shade >= 5 else ""
    return f"{colour}${v:+.2f}\\pm{sd:.2f}${star}"


def table(gain, enc, ns=NS[1:]):
    rows = []
    for T in TS:
        cells = [cell(g["gain"], g["gain_std"], "$^{*}$" if g["p_nb"] < 0.05 else "")
                 for g in (gain[f"{enc}|T{T}|N{n}"] for n in ns)]
        rows.append(f"{T*0.72/60:g} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


FP_SECS = [40, 80, 120, 160, 240, 360, 0]
FP_NS = [100, 150, 200, 250, 300, 0]


def fp_gains():
    """CoRR identification accuracy: encoder minus FC on the same 20 subject subsets, one-sided paired t-test."""
    G = {}
    for f in glob.glob(str(ROOT / "results/grid_fp/*.json")):
        d = json.load(open(f)); n = 0 if d["N"] == d["n_subjects"] else d["N"]
        G[(d["encoder"], d["seconds"], n)] = d
    out = {}
    for enc in ("F-BERT-1M", "F-BERT-8M"):
        for sec in FP_SECS:
            for n in FP_NS:
                if (enc, sec, n) not in G: continue
                d, f = G[(enc, sec, n)], G[("FC", sec, n)]
                diff = np.array(d["accs"]) - np.array(f["accs"])
                t, p = stats.ttest_1samp(diff, 0.0, alternative="greater")
                out[f"{enc}|s{sec}|N{n}"] = dict(encoder=enc, seconds=sec, N=d["N"], n_subjects=d["n_subjects"], gain=float(diff.mean()),
                                                gain_std=float(diff.std()), t=float(t), p=float(p), acc_enc=d["acc_mean"], acc_fc=f["acc_mean"])
    return out


def fp_table(gain, enc):
    rows = []
    for sec in FP_SECS:
        cells = []
        for n in FP_NS:
            g = gain.get(f"{enc}|s{sec}|N{n}")
            cells.append("--" if g is None else cell(g["gain"], g["gain_std"], "$^{*}$" if g["p"] < 0.05 else ""))
        label = "full" if sec == 0 else f"{sec/60:.1f}".rstrip("0").rstrip(".")
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


def surface_plot(G, path):
    """One surface per panel: the higher of FC and the encoder at each cell, coloured by which one it is."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8, "pdf.fonttype": 42})
    x = np.log2(np.array(TS, float)); y = np.array([n if n else 939 for n in NS], float)
    X, Y = np.meshgrid(x, y)
    fig = plt.figure(figsize=(6.6, 3.0))
    for k, enc in enumerate(("F-BERT-1M", "F-BERT-8M")):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        Zf = np.array([[G["FC"][(T, n)]["r_pool"] for T in TS] for n in NS])
        Ze = np.array([[G[enc][(T, n)]["r_pool"] for T in TS] for n in NS])
        Z = np.maximum(Zf, Ze)
        win = (Ze[:-1, :-1] + Ze[1:, 1:] + Ze[:-1, 1:] + Ze[1:, :-1]) > (Zf[:-1, :-1] + Zf[1:, 1:] + Zf[:-1, 1:] + Zf[1:, :-1])
        fc = np.where(win[..., None], matplotlib.colors.to_rgba(COL[enc]), matplotlib.colors.to_rgba(COL["FC"]))
        ax.plot_surface(X, Y, Z, facecolors=fc, edgecolor="#555555", linewidth=0.4, shade=False, antialiased=True)
        ax.set_xticks(x); ax.set_xticklabels([f"{T*0.72/60:g}" for T in TS], fontsize=6)
        ax.set_yticks([100, 300, 500, 700, 939]); ax.tick_params(axis="y", labelsize=6); ax.tick_params(axis="z", labelsize=6)
        ax.set_xlabel("scan length (min)", labelpad=2, fontsize=7); ax.set_ylabel("subjects", labelpad=2, fontsize=7)
        ax.set_zlabel("Pearson $r$", labelpad=1, fontsize=7); ax.set_zlim(-0.1, 0.65)
        ax.view_init(elev=24, azim=-135)
        ax.legend([Patch(color=COL["FC"]), Patch(color=COL[enc])], ["FC ahead", f"{enc} ahead"], loc="upper left", frameon=False, fontsize=7,
                  bbox_to_anchor=(0.0, 0.98))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.05, top=1.0, wspace=0.02)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    print("wrote", path)


def main():
    G = load(); gain = gains(G)
    json.dump(gain, open(ROOT / "results/grid_gain.json", "w"), indent=1)
    head = "\min & " + " & ".join(f"${n}$" if n else "all" for n in NS[1:]) + " \\\\"
    for enc in ("F-BERT-1M", "F-BERT-8M"):
        print(f"% ---- {enc} minus FC\n{head}\n\\midrule\n{table(gain, enc)}\n")
    wins = {e: sum(g["p_nb"] < 0.05 for g in gain.values() if g["encoder"] == e) for e in ("F-BERT-1M", "F-BERT-8M")}
    print("% significant cells:", wins, "of 56 each")
    fp = fp_gains(); json.dump(fp, open(ROOT / "results/grid_fp_gain.json", "w"), indent=1)
    fhead = "\min & " + " & ".join(f"${n}$" if n else "all" for n in FP_NS) + " \\\\"
    for enc in ("F-BERT-1M", "F-BERT-8M"):
        print(f"% ---- FP {enc} minus FC\n{fhead}\n\\midrule\n{fp_table(fp, enc)}\n")
    print("% FP significant:", {e: sum(g["p"] < 0.05 for g in fp.values() if g["encoder"] == e) for e in ("F-BERT-1M", "F-BERT-8M")})
    (ROOT / "figures/out").mkdir(exist_ok=True)
    surface_plot(G, ROOT / "figures/out/fig_grid3d.pdf")


if __name__ == "__main__":
    main()

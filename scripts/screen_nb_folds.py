"""Fold-level scores of five rows of the FC transform screen, on the folds of
screen_transforms.py, with the corrected resampled t-test against FC^0.35.

    python scripts/screen_nb_folds.py      # writes results/screen_nb_folds.json
"""
import json
from pathlib import Path
import numpy as np, torch
from scipy import stats
import screen_transforms as B

OUT = Path(__file__).resolve().parents[1] / "results" / "screen_nb_folds.json"


def folds(X, y, g, reps=10):
    K = B.pkernel(np.asarray(X, float)); out = []
    for s in range(reps):
        r = B.krr_folds(K, y, g, s); assert len(r) == 10; out += r
    return np.array(out)


def main():
    Slw, Ss, _, y, g = B.load(); dev = B.dev
    corr = torch.stack([B.corr_of(S.to(dev)).cpu() for S in Slw])
    Hmean = B.mpow1(torch.stack([B.mpow1(S.to(dev), -1.0).cpu() for S in Slw]).mean(0).to(dev), -1.0)

    def partial(S):
        Pm = B.func1(S, lambda w: 1.0 / w); d = torch.rsqrt(torch.diag(Pm).clamp_min(1e-8))
        return B.vlow(-(d[:, None] * Pm * d[None, :]))

    feats = {
        "power_0.35": lambda: B.feats_from_each(Slw, lambda S: B.vsym(B.func1(S, lambda w: w.pow(0.35)))),
        "pearson_FC": lambda: torch.stack([B.vlow(c.to(dev)) for c in corr]).cpu().double().numpy(),
        "log_euclidean": lambda: B.feats_from_each(Slw, lambda S: B.vsym(B.func1(S, torch.log))),
        "tangent_harmonic_ref": lambda: B.tangent_ref(Slw, Hmean),
        "partial_corr": lambda: B.feats_from_each(Slw, partial),
    }
    R = {}
    for k, f in feats.items():
        R[k] = folds(f(), y, g)
        print(f"{k:<24} {R[k].mean():.4f} +/- {R[k].std():.4f}", flush=True)
    J, ratio = 100, 1.0 / 9.0
    res = {k: {"mean": float(v.mean()), "std": float(v.std()), "folds": v.tolist()} for k, v in R.items()}
    for k, v in R.items():
        if k == "power_0.35": continue
        d = R["power_0.35"] - v
        t = d.mean() / np.sqrt((1.0 / J + ratio) * d.var(ddof=1))
        p = 2 * stats.t.sf(abs(t), J - 1)
        res[k].update(delta=float(d.mean()), t_nb=float(t), p_nb=float(p))
        print(f"power_0.35 - {k:<22} delta={d.mean():+.4f} t={t:.3f} p_NB={p:.4g}", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("RESULT_SAVED", flush=True)


if __name__ == "__main__":
    main()

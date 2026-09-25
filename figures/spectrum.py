"""HCP-YA Schaefer-400 eigenspectrum used in Figure 1.

Ranks 0-49 are the measured across-subject mean eigenvalues (939 subjects,
`spectral_fine.json`). Ranks 50-399 are not stored per rank, so the tail is a
one-parameter monotone continuation pinned to the three measured constraints:
it joins the measured value at rank 49, ends at the measured mean smallest
eigenvalue 0.0043, and makes the whole spectrum sum to P = 400.
"""
import json

import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

P = 400
LAM_MIN = 0.0043  # eig_hist.json, mean over 939 subjects


def spectrum():
    modes = json.load(open(HERE / "spectral_fine.json"))["modes"]
    head = np.array([m["mean_lambda"] for m in sorted(modes, key=lambda m: m["rank"])])
    k = head.size
    tail_sum = P - head.sum()
    r = np.linspace(0.0, 1.0, P - k + 1)[1:]

    def tail(beta):
        t = head[-1] * (LAM_MIN / head[-1]) ** (r**beta)
        return t

    lo, hi = 1e-3, 50.0  # tail sum is increasing in beta
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if tail(mid).sum() > tail_sum:
            hi = mid
        else:
            lo = mid
    return np.concatenate([head, tail(0.5 * (lo + hi))])


def stats(lam):
    return dict(
        lam1=lam[0],
        ratio_1_20=lam[0] / lam[19],
        eff_rank=lam.sum() ** 2 / (lam**2).sum(),
        lam_min=lam[-1],
        total=lam.sum(),
    )


if __name__ == "__main__":
    lam = spectrum()
    np.save(HERE / "lam_hcp.npy", lam)
    for k, v in stats(lam).items():
        print(f"{k:12s} {v:.4f}")

#!/usr/bin/env python3
"""Reorder Schaefer-400 timeseries between the 7- and 17-network parcel orders.

    python scripts/reorder_atlas.py --in DIR --out DIR \
        --atlas-7n Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz \
        --atlas-17n Schaefer2018_400Parcels_17Networks_order_FSLMNI152_2mm.nii.gz

Our features are built in 7-network order. A model whose position embeddings
are indexed in 17-network order needs the same timeseries with its rows
permuted; giving it the 7-network order instead does not raise, it scrambles
every region, and the resulting scores look merely poor rather than wrong.

The permutation is derived from the two atlas images, not hard-coded, and
`fcpower.parcels.permutation` refuses any map that is not an exact bijection over
the 400 parcels, so a genuine difference between two atlases is an error rather
than a silent reordering.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fcpower.parcels import N_PARCELS, invert, permutation, reorder  # noqa: E402


def load_timeseries(path: Path) -> np.ndarray:
    """Read (400, T) from .npy, or the Schaefer block of a 450-ROI .pt."""
    if path.suffix == ".pt":
        import torch
        d = torch.load(path, weights_only=False)
        ts = np.asarray(d["timeseries"], dtype=np.float32)
        start, stop = d.get("schaefer_slice", (0, N_PARCELS))
    else:
        ts = np.load(path).astype(np.float32)
        start, stop = 0, N_PARCELS
    if ts.shape[0] < ts.shape[1]:
        pass
    else:
        ts = ts.T
    return ts[start:stop]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--atlas-7n", required=True)
    ap.add_argument("--atlas-17n", required=True)
    ap.add_argument("--pattern", default="*.npy")
    ap.add_argument("--reverse", action="store_true",
                    help="go from 17-network back to 7-network order")
    args = ap.parse_args()

    perm = permutation(args.atlas_7n, args.atlas_17n)
    if args.reverse:
        perm = invert(perm)
    suffix = "_schaefer400_7n" if args.reverse else "_schaefer400_17n"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.src).glob(args.pattern))
    if not files:
        raise SystemExit(f"no files matching {args.pattern} in {args.src}")

    written = failed = 0
    for f in files:
        try:
            np.save(out / f"{f.stem}{suffix}.npy", reorder(load_timeseries(f), perm))
            written += 1
        except Exception as exc:
            failed += 1
            print(f"  [skipped {f.name}] {type(exc).__name__}: {exc}")
    print(f"wrote {written} file(s) to {out}" +
          (f", {failed} skipped" if failed else ""))


if __name__ == "__main__":
    main()

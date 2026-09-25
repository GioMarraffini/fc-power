"""Schaefer-400 parcel ordering: 7-network against 17-network numbering.

CBIG publishes the 400-parcel Schaefer atlas in a 7-network and a 17-network
release. At 400 parcels the two cover identical voxels and differ only in how
the parcels are numbered: each 7-network parcel maps onto exactly one
17-network parcel, and the map is a bijection.

That matters because a model can be indexed by either. Our features are built
in 7-network order, while a model whose position embeddings are indexed in
17-network order needs the same timeseries with its rows permuted. Passing the
wrong order does not fail, it silently scrambles every region, so
`permutation` derives the map from the atlas images and refuses to return one
that is not an exact bijection.
"""

from __future__ import annotations

import numpy as np

N_PARCELS = 400


def permutation(atlas_7n, atlas_17n, min_overlap: float = 0.999) -> np.ndarray:
    """Row index in 7-network order -> row index in 17-network order.

    Both arguments are label images (paths or arrays of integer labels on the
    same grid). Raises if the two do not describe the same parcels.
    """
    a = _labels(atlas_7n)
    b = _labels(atlas_17n)
    if a.shape != b.shape:
        raise ValueError(f"atlas grids differ: {a.shape} vs {b.shape}")
    if not ((a > 0) == (b > 0)).all():
        raise ValueError("the two atlases do not cover the same voxels")

    perm = np.empty(N_PARCELS, dtype=int)
    for label in range(1, N_PARCELS + 1):
        targets, counts = np.unique(b[a == label], return_counts=True)
        if counts.size == 0:
            raise ValueError(f"7-network parcel {label} is empty")
        share = counts.max() / counts.sum()
        if share < min_overlap:
            raise ValueError(
                f"7-network parcel {label} splits across 17-network parcels "
                f"(largest share {share:.4f}); these are not the same parcels")
        perm[label - 1] = int(targets[counts.argmax()]) - 1
    if sorted(perm.tolist()) != list(range(N_PARCELS)):
        raise ValueError("the parcel map is not a bijection")
    return perm


def _labels(atlas):
    if isinstance(atlas, np.ndarray):
        return atlas.astype(int)
    import nibabel as nib
    return nib.load(str(atlas)).get_fdata().astype(int)


def reorder(timeseries: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Reorder a (400, T) timeseries from 7-network into 17-network order."""
    ts = np.asarray(timeseries)
    if ts.shape[0] != N_PARCELS:
        raise ValueError(f"expected {N_PARCELS} rows, got {ts.shape}")
    out = np.empty_like(ts)
    out[perm] = ts
    return out


def invert(perm: np.ndarray) -> np.ndarray:
    """The reverse map, 17-network order back to 7-network order."""
    back = np.empty_like(perm)
    back[perm] = np.arange(len(perm))
    return back

"""The FC^alpha transform: eigendecompose the connectome, raise the spectrum to
a power, vectorise.

    FC^alpha = V diag(lambda^alpha) V^T

`connectome` turns a parcellated timeseries into (lambda, V); `power_filter`
applies the exponent and returns the vectorised upper triangle, which is what
the readout consumes.
"""

from __future__ import annotations

import numpy as np
import torch


def zscore(ts: torch.Tensor) -> torch.Tensor:
    """Zero-mean, unit-variance timeseries per region."""
    centred = ts - ts.mean(1, keepdim=True)
    return centred / (ts.std(1, keepdim=True) + 1e-6)


def ledoit_wolf(Z: torch.Tensor) -> torch.Tensor:
    """Shrink the sample covariance of Z toward a scaled identity (Ledoit-Wolf).

    Used when there are not many more volumes than regions (AOMIC: 290 volumes,
    up to 400 regions). The raw sample matrix is then singular and has zero
    eigenvalues, on which lambda^alpha is undefined.
    """
    P, T = Z.shape
    eye = torch.eye(P, dtype=Z.dtype, device=Z.device)
    S = (Z @ Z.T) / T
    mu = torch.trace(S) / P
    delta2 = torch.sum((S - mu * eye) ** 2) / P
    row_norms2 = (Z * Z).sum(0)
    cross = (Z * (S @ Z)).sum()
    beta2 = ((row_norms2 ** 2).sum() - 2 * cross + T * torch.sum(S * S)) / (P * T * T)
    weight = (torch.clamp(beta2, max=delta2) / (delta2 + 1e-12)).clamp(0, 1)
    return weight * mu * eye + (1 - weight) * S


def eigendecompose(S: torch.Tensor, floor: float = 1e-7):
    """Eigenvalues (ascending, floored) and eigenvectors of a symmetric matrix."""
    lam, V = torch.linalg.eigh((S + S.T) / 2)
    return lam.clamp_min(floor), V


def connectome(ts: np.ndarray, shrink: bool = True):
    """(regions, volumes) timeseries -> (eigenvalues, eigenvectors) of its
    connectome, with Ledoit-Wolf shrinkage unless `shrink` is False."""
    Z = zscore(torch.from_numpy(np.ascontiguousarray(ts, dtype=np.float32)))
    S = ledoit_wolf(Z) if shrink else (Z @ Z.T) / Z.shape[1]
    return eigendecompose(S)


def vech_indices(P: int):
    """Indices of the upper triangle (diagonal included) and the weights,
    sqrt(2) off the diagonal, under which the vectorisation keeps the
    Frobenius inner product."""
    tiu = torch.triu_indices(P, P, 0)
    w = torch.where(tiu[0] != tiu[1], torch.sqrt(torch.tensor(2.0)),
                    torch.tensor(1.0))
    return tiu, w


def power_filter(W: torch.Tensor, V: torch.Tensor, alpha: float,
                 tiu: torch.Tensor, w: torch.Tensor) -> np.ndarray:
    """Apply lambda -> lambda^alpha subject by subject and vectorise.

    W is (n, P) eigenvalues, V is (n, P, P) eigenvectors. alpha = 1 gives back
    the untransformed connectome.
    """
    n = W.shape[0]
    out = np.empty((n, tiu.shape[1]), dtype=np.float32)
    for i in range(n):
        M = (V[i] * W[i].pow(alpha)) @ V[i].T
        out[i] = (M[tiu[0], tiu[1]] * w).numpy()
    return out

"""Pretraining objectives: match the window encoder's kernel to the FC^alpha
teacher's kernel.

A batch holds one window from each of B recordings. The student embeds the
windows, e_1..e_B; the teacher of recording i is z_i = vec(FC^alpha_i) of the
complete recording, centred and unit-norm (`teacher_vector`). Both sides are
compared only through their B x B Gram matrices, so the teacher is never
reduced to a basis.

`kernel_alignment_loss` (used for the released encoders) is 1 minus the
centred kernel alignment of the two Gram matrices. `relational_kl_loss` is the
ablation: each row of the two similarity matrices is softmaxed at a
temperature and matched by a KL divergence. `phase_surrogate` is an
augmentation that leaves the teacher unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def _centre_gram(G: Tensor) -> Tensor:
    """H G H without building H."""
    row = G.mean(1, keepdim=True)
    col = G.mean(0, keepdim=True)
    return G - row - col + G.mean()


def kernel_alignment_loss(embeddings: Tensor, teacher: Tensor, *, beta: float = 1.0) -> Tensor:
    """1 - CKA(K_s, K_t) with K_s = E E^T and K_t = Z Z^T.

        CKA = <H K_s H, H K_t H>_F / (||H K_s H||_F ||H K_t H||_F)

    No temperature; invariant to isotropic scaling and to orthogonal
    transforms of either side. This is also the criterion the exponent alpha
    is selected by, so pretraining optimises the quantity that chose alpha.
    """
    if embeddings.shape[0] < 2:
        raise ValueError("kernel alignment needs at least one pair")
    Ks = _centre_gram(embeddings.float() @ embeddings.float().T)
    Kt = _centre_gram(teacher.float() @ teacher.float().T)
    alignment = (Ks * Kt).sum() / (Ks.norm() * Kt.norm() + 1e-12)
    return beta * (1.0 - alignment)


def relational_kl_loss(embeddings: Tensor, teacher: Tensor, *,
                       student_temperature: float = 0.07,
                       teacher_temperature: float = 0.2,
                       beta: float = 1.0,
                       teacher_kind: str = "distance") -> Tensor:
    """Row-wise KL between softmaxed teacher and student similarities.

    Student logits: s_ij = <e_i, e_j> / T_s on L2-normalised embeddings.
    Teacher logits, `teacher_kind="distance"`: t_ij = -(d2_ij - mu) / sigma / T_t
    with d2 the squared Euclidean distance between teacher vectors and mu,
    sigma its off-diagonal mean and std; `"cosine"`: t_ij = cos(z_i, z_j) / T_t.
    Self-pairs are excluded from the rows. For centred unit-norm teachers the
    two kinds agree up to a temperature, since d2 = 2 - 2 cos.
    """
    B = embeddings.shape[0]
    if B != teacher.shape[0]:
        raise ValueError(f"{B} embeddings but {teacher.shape[0]} teacher vectors")
    if B < 2:
        raise ValueError("the kernel needs at least one pair")
    not_self = ~torch.eye(B, dtype=torch.bool, device=embeddings.device)

    z = teacher.float()
    if teacher_kind == "distance":
        d2 = torch.cdist(z, z).pow(2)
        # standardise over i != j: the zero self-distances would bias the
        # statistics, and unstandardised distances in ~1e5 dimensions
        # concentrate so tightly that the softmax is flat
        mu = d2[not_self].mean().detach()
        sigma = d2[not_self].std().detach()
        t_logits = -((d2 - mu) / (sigma + 1e-12)) / teacher_temperature
    elif teacher_kind == "cosine":
        zn = F.normalize(z, dim=-1)
        t_logits = (zn @ zn.T) / teacher_temperature
    else:
        raise ValueError(f"teacher must be 'distance' or 'cosine', got {teacher_kind!r}")

    en = F.normalize(embeddings.float(), dim=-1)
    s_logits = (en @ en.T) / student_temperature

    s_rows = s_logits[not_self].view(B, B - 1)
    t_rows = t_logits[not_self].view(B, B - 1)
    kl = F.kl_div(F.log_softmax(s_rows, dim=-1), F.log_softmax(t_rows, dim=-1),
                  log_target=True, reduction="batchmean")
    return beta * kl


def phase_surrogate(x: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """Fourier surrogate with one random phase per frequency shared by all
    regions of a sample.

    A shared phase shift cancels in every cross-region phase difference, so the
    cross-spectrum and hence the correlation matrix are unchanged: the teacher
    of the augmented window is the teacher of the original. DC and, for even T,
    the Nyquist bin keep phase zero so the inverse transform is real.

    x: (B, regions, T).
    """
    if x.dim() != 3:
        raise ValueError(f"expected (B, P, T), got {tuple(x.shape)}")
    B, _, T = x.shape
    spectrum = torch.fft.rfft(x.float(), dim=-1)
    n_freq = spectrum.shape[-1]
    theta = torch.rand(B, 1, n_freq, device=x.device, generator=generator) * (2 * math.pi)
    theta[..., 0] = 0.0
    if T % 2 == 0:
        theta[..., -1] = 0.0
    rotated = spectrum * torch.polar(torch.ones_like(theta), theta)
    return torch.fft.irfft(rotated, n=T, dim=-1).to(x.dtype)


def teacher_vector(timeseries, alpha: float = 0.35) -> np.ndarray:
    """vec(FC^alpha) of one complete recording, off-diagonal only, weighted by
    sqrt(2), centred and unit-norm (float32)."""
    ts = np.asarray(timeseries, dtype=np.float64)
    z = (ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-8)
    C = np.nan_to_num(np.corrcoef(z))
    lam, V = np.linalg.eigh(C)
    C_alpha = (V * np.clip(lam, 1e-8, None) ** alpha) @ V.T
    upper = np.triu_indices(ts.shape[0], 1)
    v = (C_alpha[upper] * math.sqrt(2.0)).astype(np.float32)
    v -= v.mean()
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v

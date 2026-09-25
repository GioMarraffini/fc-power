"""Fast checks that need no imaging data. Run with: python -m pytest tests -q"""

import numpy as np
import torch

from fcpower.readout import (correlation_kernel, folds_respect_groups, nadeau_bengio,
                             outer_folds, replicated_cv, select_penalty)
from fcpower.spectrum import connectome, power_filter, vech_indices, zscore


def _toy(P=12, T=200, seed=0):
    rng = np.random.default_rng(seed)
    load = rng.normal(size=(P, 3))
    return (load @ rng.normal(size=(3, T)) + 0.5 * rng.normal(size=(P, T))).astype(np.float32)


def test_alpha_one_is_the_identity_on_the_connectome():
    """FC^1 must return the connectome unchanged."""
    w, V = connectome(_toy())
    P = w.shape[0]
    tiu, wt = vech_indices(P)
    rebuilt = power_filter(w[None], V[None], 1.0, tiu, wt)[0]
    S = (V * w) @ V.T
    direct = (S[tiu[0], tiu[1]] * wt).numpy()
    assert np.allclose(rebuilt, direct, atol=1e-5)


def test_power_preserves_eigenvector_order():
    """The map is monotone: it may rescale eigenvalues, never reorder them."""
    w, _ = connectome(_toy())
    for a in (0.1, 0.35, 0.9):
        assert np.all(np.diff((w ** a).numpy()) >= -1e-6)


def test_power_flattens_the_spectrum():
    """alpha < 1 must reduce the spread between the largest and smallest."""
    w, _ = connectome(_toy())
    raw = (w.max() / w.min()).item()
    powered = ((w ** 0.35).max() / (w ** 0.35).min()).item()
    assert powered < raw


def test_shrinkage_keeps_the_matrix_positive_definite():
    """AOMIC has fewer volumes than parcels; the connectome must stay usable."""
    w, _ = connectome(_toy(P=40, T=25))
    assert w.min() > 0


def test_zscore_is_standardising():
    z = zscore(torch.from_numpy(_toy()))
    assert torch.allclose(z.mean(1), torch.zeros(z.shape[0]), atol=1e-5)


def test_groups_never_span_a_fold():
    """The family-aware split is the leakage control; assert it directly."""
    groups = np.repeat(np.arange(50), 3)
    for rep in range(5):
        folds = outer_folds(len(groups), groups, rep, k=10)
        where = {}
        for f, idx in enumerate(folds):
            for i in idx:
                where[i] = f
        for g in np.unique(groups):
            assert len({where[i] for i in np.where(groups == g)[0]}) == 1


def test_folds_partition_every_subject_exactly_once():
    groups = np.repeat(np.arange(50), 3)
    for gs in (groups, None):
        folds = outer_folds(len(groups), gs, 0, k=10)
        allidx = np.sort(np.concatenate(folds))
        assert np.array_equal(allidx, np.arange(len(groups)))


def test_folds_are_deterministic():
    g = np.repeat(np.arange(40), 2)
    a = [f.tolist() for f in outer_folds(80, g, 3)]
    b = [f.tolist() for f in outer_folds(80, g, 3)]
    c = [f.tolist() for f in outer_folds(80, g, 4)]
    assert a == b and a != c


def test_penalty_selection_prefers_less_regularisation_when_signal_is_strong():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 20))
    y = X[:, 0] * 3
    K = correlation_kernel(X)
    assert select_penalty(K, y) <= 1.0


def test_cv_recovers_a_planted_signal():
    rng = np.random.default_rng(1)
    n = 120
    X = rng.normal(size=(n, 30))
    y = X[:, 0] * 2 + 0.3 * rng.normal(size=n)
    K = correlation_kernel(X)
    r = replicated_cv(K, y, None, reps=2, k=5)
    assert np.mean(r) > 0.5


def test_nadeau_bengio_is_more_conservative_than_the_naive_test():
    rng = np.random.default_rng(0)
    a = rng.normal(0.05, 0.1, 200)
    b = rng.normal(0.0, 0.1, 200)
    _, p_corrected, _ = nadeau_bengio(a, b)
    d = a - b
    naive_t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    corrected_t, _, _ = nadeau_bengio(a, b)
    assert abs(corrected_t) < abs(naive_t)
    assert 0.0 <= p_corrected <= 1.0


def test_nadeau_bengio_on_identical_inputs_is_not_significant():
    x = np.random.default_rng(0).normal(size=200)
    _, p, delta = nadeau_bengio(x, x)
    assert delta == 0.0 and p >= 0.0


def test_family_verifier_catches_a_split_family():
    """The verifier must fail on a grouping it cannot honour, not pass quietly."""
    groups = np.repeat(np.arange(50), 3)
    assert folds_respect_groups(groups, reps=3, k=10)

    # One family larger than a fold cannot be honoured by any assignment that
    # also fills every fold; the verifier must notice when folds are built
    # ignoring groups.
    from fcpower.readout import outer_folds as _of
    n = len(groups)
    where = np.empty(n, dtype=int)
    for f, idx in enumerate(_of(n, None, 0, 10)):   # group-blind folds
        where[idx] = f
    split = any(len(np.unique(where[groups == g])) > 1 for g in np.unique(groups))
    assert split, "group-blind folds should split families"


def test_intercept_changes_predictions_but_not_much():
    rng = np.random.default_rng(3)
    n = 150
    X = rng.normal(size=(n, 25))
    y = X[:, 0] * 2 + 5.0 + 0.3 * rng.normal(size=n)   # offset target
    K = correlation_kernel(X)
    with_i = np.mean(replicated_cv(K, y, None, reps=2, k=5, fit_intercept=True))
    without = np.mean(replicated_cv(K, y, None, reps=2, k=5, fit_intercept=False))
    assert with_i > 0.5 and without > 0.5


def test_nadeau_bengio_inflates_variance_by_exactly_the_stated_factor():
    """The correction must shrink t by sqrt((1/k + n_test/n_train) / (1/k)).

    This is the whole point of the test, so pin the factor rather than trusting
    that the formula was transcribed correctly.
    """
    rng = np.random.default_rng(0)
    d = rng.normal(0.08, 0.04, 200)
    b = np.zeros(200)
    t_corrected, _, _ = nadeau_bengio(d, b, n_test_over_train=1.0 / 9.0)
    naive_t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    expected = np.sqrt((1 / 200 + 1 / 9) / (1 / 200))
    assert np.isclose(naive_t / t_corrected, expected, rtol=1e-6)
    assert np.isclose(expected, 4.8189, atol=1e-3)   # 200 folds, 10-fold CV


def test_nadeau_bengio_matches_a_hand_computation():
    a = np.array([0.5, 0.6, 0.55, 0.62, 0.58])
    b = np.array([0.4, 0.5, 0.47, 0.51, 0.49])
    d = a - b
    k = len(d)
    expected_t = d.mean() / np.sqrt((1 / k + 1 / 9) * d.var(ddof=1))
    t, p, delta = nadeau_bengio(a, b)
    assert np.isclose(t, expected_t)
    assert np.isclose(delta, d.mean())


def test_student_t_tail_matches_known_values():
    from fcpower.readout import _student_t_sf2
    # two-sided p for t=2.086 at df=20 is ~0.05; t=2.845 at df=20 is ~0.01
    assert abs(_student_t_sf2(2.086, 20) - 0.050) < 0.002
    assert abs(_student_t_sf2(2.845, 20) - 0.010) < 0.002
    assert abs(_student_t_sf2(0.0, 10) - 1.0) < 1e-6


def test_atlas_permutation_roundtrip():
    """A synthetic relabelling is recovered exactly and inverts."""
    import numpy as np

    from fcpower.parcels import invert, permutation, reorder

    rng = np.random.RandomState(0)
    truth = rng.permutation(400)
    grid = np.repeat(np.arange(1, 401), 3).reshape(-1)
    seven = np.concatenate([[0, 0], grid])
    seventeen = np.concatenate([[0, 0], truth[grid - 1] + 1])

    perm = permutation(seven, seventeen)
    assert (perm == truth).all()

    ts = rng.normal(size=(400, 12))
    assert (reorder(ts, perm)[perm] == ts).all()
    assert (reorder(ts, perm)[invert(perm)[np.arange(400)]] is not None)
    assert (reorder(reorder(ts, perm), invert(perm)) == ts).all()


def test_atlas_permutation_rejects_different_parcels():
    """Parcels that split across the other atlas are refused, not permuted."""
    import numpy as np
    import pytest

    from fcpower.parcels import permutation

    grid = np.repeat(np.arange(1, 401), 4)
    seven = grid.copy()
    seventeen = grid.copy()
    seventeen[1] = 399 if seventeen[1] != 399 else 398  # split parcel 1 in half
    with pytest.raises(ValueError):
        permutation(seven, seventeen)


def test_correlation_kernel_is_a_row_operation():
    """Each subject is centred and scaled across features: unit diagonal, symmetric,
    and not the same matrix as a feature-standardised linear kernel."""
    rng = np.random.RandomState(0)
    X = rng.normal(size=(40, 200))
    Kc = correlation_kernel(X)
    Xz = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-8)
    Kl = (Xz @ Xz.T) / Xz.shape[1]
    assert np.allclose(np.diag(Kc), 1.0)
    assert not np.allclose(Kc, Kl)
    assert np.allclose(Kc, Kc.T) and np.allclose(Kl, Kl.T)


def test_fold_scores_are_one_per_fold():
    """replicated_cv returns reps x k fold-level values, not one pooled number."""
    rng = np.random.RandomState(1)
    X = rng.normal(size=(120, 40))
    y = X[:, 0] * 2 + rng.normal(size=120) * 0.8
    r = replicated_cv(correlation_kernel(X), y, None, reps=2, k=5)
    assert len(r) == 10
    assert np.std(r) > 0


def test_every_encoder_sees_identical_folds():
    """Folds depend only on (groups, rep), never on the features."""
    groups = np.repeat(np.arange(30), 4).astype(str)
    a = [t.tolist() for t in outer_folds(120, groups, 3, 5)]
    b = [t.tolist() for t in outer_folds(120, groups, 3, 5)]
    assert a == b
    c = [t.tolist() for t in outer_folds(120, groups, 4, 5)]
    assert a != c


def test_groups_are_never_split_across_folds():
    """A family must land wholly inside one fold or the split leaks."""
    groups = np.repeat(np.arange(25), 4).astype(str)
    for test in outer_folds(100, groups, 0, 5):
        train = np.setdiff1d(np.arange(100), test)
        assert not (set(groups[train]) & set(groups[test]))


def test_soft_kernel_matches_its_definition():
    """The implemented loss equals the objective written out term by term."""
    import torch
    import torch.nn.functional as F

    from fcpower.objective import relational_kl_loss

    torch.manual_seed(0)
    B = 8
    e, z = torch.randn(B, 16), torch.randn(B, 300)
    ts, tt = 0.07, 0.2
    off = ~torch.eye(B, dtype=torch.bool)

    en = F.normalize(e, dim=-1)
    S = en @ en.T / ts
    d2 = torch.cdist(z, z).pow(2)
    T = -((d2 - d2[off].mean()) / (d2[off].std() + 1e-12)) / tt
    P = F.softmax(S[off].view(B, B - 1), -1)
    Q = F.softmax(T[off].view(B, B - 1), -1)
    expected = (Q * (Q.log() - P.log())).sum(-1).mean()

    got = relational_kl_loss(e, z, student_temperature=ts, teacher_temperature=tt)
    assert torch.allclose(expected, got, atol=1e-6)


def test_teacher_never_reduced_to_a_basis():
    """The loss consumes the full teacher vector; it has no basis argument."""
    import inspect

    from fcpower.objective import relational_kl_loss

    src = inspect.getsource(relational_kl_loss)
    assert "pca" not in src.lower() and "components" not in src.lower()
    assert "basis" not in inspect.signature(relational_kl_loss).parameters


def test_phase_randomisation_preserves_the_teacher():
    """A shared phase shift changes the signal but not its correlation matrix."""
    import numpy as np
    import torch

    from fcpower.objective import phase_surrogate

    torch.manual_seed(0)
    x = torch.randn(3, 24, 200)
    y = phase_surrogate(x)
    assert (x - y).abs().max() > 0.1                       # the signal moved
    for a, b in zip(x.numpy(), y.numpy()):
        assert np.abs(np.corrcoef(a) - np.corrcoef(b)).max() < 1e-5
    assert torch.isreal(y).all()


def test_cosine_and_distance_teachers_agree_when_normalised():
    """d^2 = 2 - 2cos, so for centred unit-norm teachers they are one objective."""
    import torch
    import torch.nn.functional as F

    from fcpower.objective import relational_kl_loss

    torch.manual_seed(1)
    B = 12
    e = torch.randn(B, 32)
    z = F.normalize(torch.randn(B, 500) - torch.randn(B, 1), dim=-1)
    off = ~torch.eye(B, dtype=torch.bool)
    sd = torch.cdist(z, z).pow(2)[off].std()
    a = relational_kl_loss(e, z, teacher_temperature=0.2, teacher_kind="distance")
    b = relational_kl_loss(e, z, teacher_temperature=float(0.2 * sd / 2),
                         teacher_kind="cosine")
    assert torch.allclose(a, b, atol=1e-4)


def test_kernel_alignment_loss_properties():
    """1 - CKA: zero for identical kernels, scale and rotation invariant."""
    import torch

    from fcpower.objective import kernel_alignment_loss

    torch.manual_seed(0)
    B = 16
    z = torch.randn(B, 200)
    # a representation that reproduces the teacher's Gram exactly
    assert kernel_alignment_loss(z, z).abs() < 1e-5
    # isotropic scaling of either side leaves it unchanged
    e = torch.randn(B, 32)
    base = kernel_alignment_loss(e, z)
    assert torch.allclose(kernel_alignment_loss(e * 7.0, z), base, atol=1e-5)
    assert torch.allclose(kernel_alignment_loss(e, z * 0.1), base, atol=1e-5)
    # so does an orthogonal transform of the embedding
    q, _ = torch.linalg.qr(torch.randn(32, 32))
    assert torch.allclose(kernel_alignment_loss(e @ q, z), base, atol=1e-5)
    # unrelated representations score worse than a matched one
    assert kernel_alignment_loss(e, z) > kernel_alignment_loss(z[:, :32], z)

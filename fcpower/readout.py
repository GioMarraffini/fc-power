"""The readout every table shares: correlation-kernel ridge under replicated,
family-aware, nested cross-validation, and the paired test on its fold scores.

Protocol (Ooi et al., 2022):

  * Pearson correlation kernel between subjects' vectorised connectomes;
  * `reps` repetitions of k outer folds; where families exist, whole families
    are dealt into folds so none is split;
  * the ridge penalty picked by an inner 5-fold on the training fold, scored
    by the correlation of the pooled inner predictions, over RIDGE_GRID;
  * an intercept equal to the training-fold mean of the target
    (`fit_intercept=False` drops it; scripts/replication_check.py measures
    the difference).

Repetition r seeds both the outer folds and the inner split with r, so every
representation is scored on the same folds and `nadeau_bengio` compares them
fold by fold.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.model_selection import KFold

RIDGE_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
N_INNER_FOLDS = 5


# ---------------------------------------------------------------- kernel

def correlation_kernel(X: np.ndarray) -> np.ndarray:
    """K_ij = Pearson correlation between the feature vectors of subjects i and j."""
    Xc = X - X.mean(axis=1, keepdims=True)
    Xc = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8)
    return (Xc @ Xc.T).astype(np.float64)


# ---------------------------------------------------------------- folds

def outer_folds(n: int, groups: np.ndarray | None, rep: int,
                k: int = 10) -> list[np.ndarray]:
    """Test indices of the k folds of repetition `rep`.

    With `groups`, the distinct groups are shuffled and dealt round-robin into
    the folds, so a family never straddles two folds and the folds stay
    balanced. Without groups this is a shuffled k-fold.
    """
    if groups is None:
        kf = KFold(n_splits=k, shuffle=True, random_state=rep)
        return [test for _, test in kf.split(np.arange(n))]

    rng = np.random.RandomState(rep)
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    members: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(str(g), []).append(i)
    buckets: list[list[int]] = [[] for _ in range(k)]
    for i, g in enumerate(uniq):
        buckets[i % k].extend(members[str(g)])
    return [np.asarray(b, dtype=int) for b in buckets]


def folds_respect_groups(groups, reps: int, k: int = 10) -> bool:
    """True when no group is split across a fold in any repetition."""
    n = len(groups)
    for rep in range(reps):
        where = np.empty(n, dtype=int)
        for f, idx in enumerate(outer_folds(n, groups, rep, k)):
            where[idx] = f
        for g in np.unique(groups):
            if len(np.unique(where[groups == g])) != 1:
                return False
    return True


# ---------------------------------------------------------------- ridge

def _fit(K: np.ndarray, y: np.ndarray, penalty: float, fit_intercept: bool):
    """Dual coefficients and intercept of kernel ridge on (K, y)."""
    mu = y.mean() if fit_intercept else 0.0
    return np.linalg.solve(K + penalty * np.eye(len(y)), y - mu), mu


def select_penalty(K_train, y_train, grid=RIDGE_GRID, rep: int = 0,
                   n_inner: int = N_INNER_FOLDS,
                   fit_intercept: bool = True) -> float:
    """Inner k-fold on the training fold; the penalty whose pooled inner
    predictions correlate best with the target."""
    if len(y_train) < n_inner:
        return grid[len(grid) // 2]
    kf = KFold(n_splits=n_inner, shuffle=True, random_state=rep)
    splits = list(kf.split(y_train))
    best, best_r = grid[len(grid) // 2], -np.inf
    for penalty in grid:
        preds, trues = [], []
        for inner_train, inner_val in splits:
            w, mu = _fit(K_train[np.ix_(inner_train, inner_train)],
                         y_train[inner_train], penalty, fit_intercept)
            preds.append(K_train[np.ix_(inner_val, inner_train)] @ w + mu)
            trues.append(y_train[inner_val])
        preds, trues = np.concatenate(preds), np.concatenate(trues)
        r = np.corrcoef(trues, preds)[0, 1] if preds.std() > 1e-12 else -np.inf
        if r > best_r:
            best_r, best = r, penalty
    return best


def replicated_cv(K, y, groups=None, reps: int = 20, k: int = 10,
                  ridge_grid=RIDGE_GRID, seed_offset: int = 0,
                  n_inner: int = N_INNER_FOLDS,
                  fit_intercept: bool = True) -> list[float]:
    """Pearson r on every test fold: `reps * k` values, in fold order."""
    n = len(y)
    scores = []
    for rep in range(reps):
        rep_seed = rep + seed_offset
        for test in outer_folds(n, groups, rep_seed, k):
            train = np.setdiff1d(np.arange(n), test)
            K_tr = K[np.ix_(train, train)]
            penalty = select_penalty(K_tr, y[train], ridge_grid, rep_seed,
                                     n_inner, fit_intercept)
            w, mu = _fit(K_tr, y[train], penalty, fit_intercept)
            pred = K[np.ix_(test, train)] @ w + mu
            scores.append(float(np.corrcoef(y[test], pred)[0, 1])
                          if pred.std() > 1e-12 else 0.0)
    return scores


# ---------------------------------------------------------------- paired test

def _student_t_sf2(t: float, df: int) -> float:
    """Two-sided Student-t tail probability, by quadrature (no scipy needed)."""
    t = abs(t)
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def pdf(x):
        return c * (1 + x * x / df) ** (-(df + 1) / 2)

    a, b, n = t, t + 200.0, 40000
    h = (b - a) / n
    s = 0.5 * (pdf(a) + pdf(b)) + sum(pdf(a + i * h) for i in range(1, n))
    return float(min(1.0, 2 * s * h))


def nadeau_bengio(a, b, n_test_over_train: float = 1.0 / 9.0):
    """Corrected resampled t-test (Nadeau and Bengio, 2003) on paired fold scores.

    Folds of a replicated k-fold share training subjects, so the plain paired
    t-test is too liberal; the variance is inflated by (1/k + n_test/n_train).
    The default ratio is 10-fold's. Returns (t, p, mean of a - b).
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    k = d.size
    if k < 2:
        raise ValueError("need at least two paired scores")
    var = d.var(ddof=1)
    if var == 0:
        return float("inf") if d.mean() else 0.0, 0.0, float(d.mean())
    t = d.mean() / math.sqrt((1.0 / k + n_test_over_train) * var)
    return float(t), _student_t_sf2(t, k - 1), float(d.mean())

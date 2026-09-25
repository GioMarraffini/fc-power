"""Golden tests: every rendered table and every library computation must reproduce the
stored reference exactly. Regenerate the references with FCPOWER_REGEN=1 only when a
change of numbers is intended.

    FCPOWER_REGEN=1 python -m pytest tests/test_golden.py -q   # capture
    python -m pytest tests/test_golden.py -q                   # verify
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
GOLD = REPO / "tests" / "golden"
REGEN = os.environ.get("FCPOWER_REGEN") == "1"
GOLD.mkdir(exist_ok=True)

RENDER = {
    "table1": ["scripts/table1.py", "--render"],
    "table1_939": ["scripts/table1.py", "--render", "--results", "results939"],
    "table_matched": ["scripts/table_matched.py", "--render"],
    "table_screen": ["scripts/table_screen.py", "--render"],
    "table2_bench": ["scripts/table_bench.py", "--render", "--table", "bench"],
    "table2_cohorts": ["scripts/table_bench.py", "--render", "--table", "cohorts"],
    "table2_adhd": ["scripts/table_bench.py", "--render", "--table", "adhd"],
    "table2_paired": ["scripts/table_bench.py", "--render", "--table", "paired"],
    "table2_paired_aomic": ["scripts/table_bench.py", "--render", "--table", "paired-aomic"],
    "table_pretrain": ["scripts/table_pretrain.py", "--render"],
    "table_grid": ["scripts/table_grid.py"],
}
FIGURES = sorted(p.name for p in (REPO / "figures").glob("make_fig*.py"))


def _check(name, value):
    """Compare `value` (json-serialisable, or ndarray) with the stored golden."""
    if isinstance(value, np.ndarray):
        f = GOLD / f"{name}.npy"
        if REGEN:
            np.save(f, value)
        ref = np.load(f)
        np.testing.assert_allclose(value, ref, rtol=1e-5, atol=1e-5, err_msg=name)
    elif isinstance(value, str):
        f = GOLD / f"{name}.txt"
        if REGEN:
            f.write_text(value)
        assert value == f.read_text(), name
    else:
        f = GOLD / f"{name}.json"
        if REGEN:
            f.write_text(json.dumps(value, indent=1, sort_keys=True))
        ref = json.loads(f.read_text())
        if isinstance(value, dict):
            assert sorted(value) == sorted(ref), name
            value, ref = [value[k] for k in sorted(value)], [ref[k] for k in sorted(ref)]
        np.testing.assert_allclose(np.asarray(value, float), np.asarray(ref, float), rtol=1e-6, atol=1e-9, err_msg=name)


def _run(args):
    out = subprocess.run([sys.executable] + args, cwd=REPO, capture_output=True, text=True)
    assert out.returncode == 0, f"{args}: {out.stderr[-2000:]}"
    return "\n".join(l.rstrip() for l in out.stdout.splitlines() if not l.startswith("wrote"))


# ---------------------------------------------------------------- rendered tables

@pytest.mark.parametrize("name", sorted(RENDER))
def test_render(name):
    _check(f"render_{name}", _run(RENDER[name]))


@pytest.mark.parametrize("script", FIGURES)
def test_figure_runs(script):
    if script in ("make_fig_heat.py", "make_fig_geo.py") and not (REPO / "figures" / "spectra_dump.npz").exists():
        pytest.skip("needs the HCP spectra dump")
    _run([f"figures/{script}"])


# ---------------------------------------------------------------- library numerics

def _timeseries(P=20, T=120, seed=0):
    g = np.random.default_rng(seed)
    base = g.standard_normal((4, T))
    return (g.standard_normal((P, 4)) @ base + 0.7 * g.standard_normal((P, T))).astype(np.float32)


def test_transform_power_filter():
    from fcpower.spectrum import connectome, power_filter, vech_indices
    ts = _timeseries()
    W, V = connectome(ts, shrink=False)
    tiu, w = vech_indices(ts.shape[0])
    x = power_filter(W[None], V[None], 0.35, tiu, w)
    _check("transform_power_features", np.asarray(x, dtype=np.float64))
    _check("transform_eigenvalues", W.numpy().astype(np.float64))


def test_transform_shrunk_connectome():
    from fcpower.spectrum import connectome
    W, V = connectome(_timeseries(), shrink=True)
    _check("transform_shrunk_eigenvalues", W.numpy().astype(np.float64))


def test_teacher_vector():
    from fcpower.objective import teacher_vector
    _check("teacher_vector", np.asarray(teacher_vector(_timeseries(P=30), 0.35), dtype=np.float64))


def test_losses():
    from fcpower.objective import kernel_alignment_loss, relational_kl_loss
    g = torch.Generator().manual_seed(0)
    e = torch.randn(16, 8, generator=g)
    z = torch.randn(16, 40, generator=g)
    z = z - z.mean(1, keepdim=True)
    z = z / z.norm(dim=1, keepdim=True)
    def scalar(r):
        return float(r[0] if isinstance(r, tuple) else r)
    out = {"cka": scalar(kernel_alignment_loss(e, z))}
    for kind in ("distance", "cosine"):
        out[f"kl_{kind}"] = scalar(relational_kl_loss(e, z, teacher_kind=kind, student_temperature=0.07, teacher_temperature=0.2))
    _check("losses", out)


def test_phase_surrogate():
    from fcpower.objective import phase_surrogate
    g = torch.Generator().manual_seed(1)
    x = torch.from_numpy(np.stack([_timeseries(P=6, T=32, seed=s) for s in (0, 1)]))
    y = phase_surrogate(x, generator=g)
    _check("phase_randomise", y.numpy().astype(np.float64))


def test_krr_readout():
    from fcpower.readout import correlation_kernel, outer_folds, replicated_cv, select_penalty
    g = np.random.default_rng(3)
    X = g.standard_normal((60, 15))
    y = X[:, 0] + 0.5 * X[:, 1] + g.standard_normal(60)
    groups = np.repeat(np.arange(20), 3)
    K = correlation_kernel(X)
    _check("krr_kernel", K)
    folds = outer_folds(60, groups, rep=1, k=5)
    _check("krr_outer_folds", [sorted(int(i) for i in f) for f in folds])
    tr = np.setdiff1d(np.arange(60), folds[0])
    pen = select_penalty(K[np.ix_(tr, tr)], y[tr], rep=1)
    _check("krr_penalty", [float(pen)] if np.isscalar(pen) else [float(pen[0])])
    _check("krr_replicated_cv", np.asarray(replicated_cv(K, y, groups=groups, reps=2, k=5), dtype=np.float64))


def test_nadeau_bengio():
    from fcpower.readout import nadeau_bengio
    g = np.random.default_rng(5)
    a = g.standard_normal(200) * 0.05 + 0.6
    b = a - 0.03 + g.standard_normal(200) * 0.04
    t, p, d = nadeau_bengio(a, b)
    _check("nadeau_bengio", [float(t), float(p), float(d)])


# ---------------------------------------------------------------- released encoders

@pytest.mark.parametrize("ckpt", ["r450_cka1024_step56000.pth", "r450_cka1024_big_step12000.pth"])
def test_encoder_embeddings(ckpt):
    path = REPO / "release" / "checkpoints" / ckpt
    if not path.exists():
        pytest.skip("checkpoint not downloaded")
    from fcpower.encoder import load_checkpoint, n_parameters
    model = load_checkpoint(path).eval()
    x = torch.from_numpy(np.stack([_timeseries(P=450, T=80, seed=s) for s in (0, 1)]))
    with torch.no_grad():
        e = model(x).numpy().astype(np.float64)
    _check(f"encoder_{ckpt}_params", [n_parameters(model)])
    _check(f"encoder_{ckpt}_embeddings", e)

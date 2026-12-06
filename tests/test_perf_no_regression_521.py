"""Cost locks: operator-call counts and wall-clock budgets of the main entry points.

Call counts are exact and machine independent; they pin the matrix-free
contract (``Cloud.certify`` reads only the stored k×k projections) and the
Krylov budgets.  Wall-clock budgets are the minimum of 5 runs with
single-threaded BLAS and are set at roughly three times the time measured on
a laptop core, so they catch order-of-magnitude regressions (a dense
materialisation, an N×N inverse per node, a hidden second solve loop) without
flaking on a loaded machine.
"""
import importlib
import os
import time
import warnings

import numpy as np
import pytest

import resona
from resona import _krylov, free, solve, subordination

cloud_mod = importlib.import_module("resona.cloud")

# the timed non-commuting joint_diag stack and rayleigh seeds warn by design
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def _goe(n, seed):
    G = np.random.default_rng(seed).standard_normal((n, n))
    return (G + G.T) / np.sqrt(2 * n)


class _Counted:
    """Matrix-free operator that counts applications (a block counts per column)."""

    def __init__(self, M):
        self.M = M
        self.calls = 0

    def __call__(self, x):
        self.calls += 1 if np.ndim(x) == 1 else np.shape(x)[1]
        return self.M @ x


class _CountedLinOp:
    """LinearOperator-like object: .matvec / .shape / .dtype, no __call__."""

    def __init__(self, M):
        self.M = M
        self.shape = M.shape
        self.dtype = M.dtype
        self.calls = 0

    def matvec(self, x):
        self.calls += 1
        return self.M @ x


def _best_ms(f, runs=5):
    f()
    best = np.inf
    for _ in range(runs):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best * 1e3


@pytest.fixture(scope="module")
def mats():
    A = _goe(1000, 1)
    B = np.random.default_rng(3).standard_normal((200, 200)) / np.sqrt(200)
    _, Q = np.linalg.eigh(_goe(200, 2))
    d = np.linspace(-3.0, 30.0, 200)
    d[100] = 15.001
    return dict(A=A, B=B, As=(Q * d) @ Q.T,
                v=np.random.default_rng(0).standard_normal(1000))


# ── exact operator-call counts ──────────────────────────────────────────────

@pytest.mark.parametrize("N", [50, 200])
def test_certify_makes_zero_operator_calls_on_a_callable(N):
    B = np.random.default_rng(N).standard_normal((N, N)) / np.sqrt(N)
    op = _Counted(B)
    k = min(48, N - 1)
    c = cloud_mod.cloud(op, N=N, k=k, probes=4)
    built = op.calls
    assert built <= 4 * k + 1           # probes·k Arnoldi steps + one device probe
    c.certify()
    c.certify(tol=1e-3)
    assert op.calls == built


@pytest.mark.parametrize("N", [50, 200])
def test_certify_makes_zero_operator_calls_on_a_linear_operator(N):
    B = np.random.default_rng(N + 1).standard_normal((N, N)) / np.sqrt(N)
    op = _CountedLinOp(B)
    k = min(48, N - 1)
    c = cloud_mod.cloud(op.matvec, N=N, k=k, probes=4)
    built = op.calls
    c.certify()
    assert op.calls == built


def test_krylov_call_counts_stay_at_the_5_2_0_budget(mats):
    A, v = mats["A"], mats["v"]
    counts = {}
    for name, f in [
        ("of", lambda mv: resona.of(mv, N=1000)),
        ("of_deflate4", lambda mv: resona.of(mv, N=1000, deflate=4)),
        ("apply", lambda mv: resona.apply(mv, lambda x: x, v)),
        ("eigsh_k1", lambda mv: _krylov.eigsh(mv, 1000, k=1)),
        ("eigsh_k4", lambda mv: _krylov.eigsh(mv, 1000, k=4)),
    ]:
        op = _Counted(A)
        f(op)
        counts[name] = op.calls
    # 5.2.0 on the same operators: of 388, of(deflate=4) 586, apply 49,
    # eigsh k=1 131, k=4 206.  The multiplicity check costs a short window.
    assert counts["of"] <= 388
    assert counts["apply"] <= 49
    assert counts["eigsh_k1"] <= 131
    assert counts["of_deflate4"] <= 586 * 1.05
    assert counts["eigsh_k4"] <= 206 * 1.12


@pytest.mark.parametrize("iters", [1, 3, 6])
def test_rayleigh_polish_linear_solves_capped_by_iters(mats, monkeypatch, iters):
    import resona._krylov as kr
    n = [0]
    real = kr.minres

    def counted(*a, **kw):
        n[0] += 1
        return real(*a, **kw)

    monkeypatch.setattr(kr, "minres", counted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solve.rayleigh_polish(lambda x: mats["As"] @ x, 15.0, N=200, iters=iters)
    assert 1 <= n[0] <= iters


# ── wall-clock budgets (min of 5, ~3× a laptop core) ─────────────────────────

BUDGETS_MS = {
    "cloud_certify_200": 20.0,
    "of_1000": 190.0,
    "of_deflate4": 480.0,
    "apply_1000": 60.0,
    "eigsh_k1": 160.0,
    "eigsh_k4": 280.0,
    "rie_clean": 6.0,
    "rie_clean_additive": 6.0,
    "pastur_grid": 270.0,
    "rayleigh_mv_200_it3": 110.0,
    "rayleigh_dense_200": 5.0,
    "joint_diag": 1100.0,
    "polar": 20.0,
    "catastrophe_q6": 5.0,
    "catastrophe_simple": 9.0,
}


def _cases(m):
    A, B, As, v = m["A"], m["B"], m["As"], m["v"]
    X = np.random.default_rng(4).standard_normal((1000, 500))
    lam = np.linalg.eigvalsh(X.T @ X / 1000)
    ops = np.stack([_goe(30, 10 + i) for i in range(4)])
    Y = np.random.default_rng(5).standard_normal((400, 200))
    atoms = (np.linspace(-2, 2, 400), np.full(400, 1 / 400))
    z = np.linspace(-3, 3, 800) + 0.05j
    return {
        "cloud_certify_200": lambda: cloud_mod.cloud(B, k=48, probes=4).certify(),
        "of_1000": lambda: resona.of(A),
        "of_deflate4": lambda: resona.of(A, deflate=4),
        "apply_1000": lambda: resona.apply(A, lambda x: x, v),
        "eigsh_k1": lambda: _krylov.eigsh(lambda x: A @ x, 1000, k=1),
        "eigsh_k4": lambda: _krylov.eigsh(lambda x: A @ x, 1000, k=4),
        "rie_clean": lambda: free.rie_clean(lam, 0.5, loo=False),
        "rie_clean_additive": lambda: free.rie_clean_additive(lam, 0.3),
        "pastur_grid": lambda: subordination.pastur_grid(atoms, z, 0.5),
        "rayleigh_mv_200_it3": lambda: solve.rayleigh_polish(lambda x: As @ x, 15.0, N=200, iters=3),
        "rayleigh_dense_200": lambda: solve.rayleigh_polish(As, 15.0),
        "joint_diag": lambda: solve.joint_diag(ops),
        "polar": lambda: solve.polar(Y),
        "catastrophe_q6": lambda: solve.catastrophe_solve([1, -6, 15, -20, 15, -6, 1]),
        "catastrophe_simple": lambda: solve.catastrophe_solve([1, -10, 35, -50, 24]),
    }


@pytest.fixture(scope="module")
def budget_scale(mats):
    """Budgets are set for a core that does a 200×200 singular-value solve in
    about 1.5 ms; a slower machine (container, emulation, shared runner) gets
    proportionally more time, and CI runners get a further safety factor."""
    As = mats["As"]
    scale = max(1.0, _best_ms(lambda: np.linalg.svd(As, compute_uv=False)) / 1.5)
    if os.environ.get("CI") == "true":
        scale = max(4.0, 2.0 * scale)
    return scale


@pytest.mark.parametrize("name", sorted(BUDGETS_MS))
def test_wall_clock_budget(mats, budget_scale, name):
    if name == "catastrophe_simple":
        pytest.importorskip("mpmath")
    budget = BUDGETS_MS[name] * budget_scale
    ms = _best_ms(_cases(mats)[name])
    assert ms <= budget, f"{name}: {ms:.2f} ms > {budget:.1f} ms (scale {budget_scale:.2f})"

"""Block Krylov paths: apply on a block of right-hand sides, grad_trace, batched Gauss rules in of(), block local_density.
Each check is against dense / analytic ground truth."""
import numpy as np
import pytest

import resona
from resona import brown, cost, defect, flow, free, lift, wkernel
from resona.cloud import _arnoldi_ritz
from resona.spectral import grad_trace


def _spd(N, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N, N))
    return A @ A.T / N + np.eye(N)


def test_apply_block_matches_columns():
    A = _spd(300)
    V = np.random.default_rng(1).standard_normal((300, 16))
    f = lambda x: 1 / x
    Y = resona.apply(A, f, V, k=64)
    Yc = np.column_stack([resona.apply(A, f, V[:, j], k=64) for j in range(16)])
    assert Y.shape == (300, 16)
    assert np.abs(Y - Yc).max() / np.abs(Yc).max() < 1e-12
    assert np.abs(Y - np.linalg.solve(A, V)).max() < 1e-10


def test_apply_block_callable_without_block_support():
    A = _spd(120)
    mv = lambda v: A @ v if v.ndim == 1 else (_ for _ in ()).throw(ValueError())
    V = np.random.default_rng(2).standard_normal((120, 3))
    Y = resona.apply(mv, np.exp, V, k=48)
    Yc = np.column_stack([resona.apply(A, np.exp, V[:, j], k=48) for j in range(3)])
    assert np.allclose(Y, Yc, rtol=1e-12, atol=1e-12)


def test_grad_trace_block_equals_loop_and_truth():
    A = _spd(400, seed=3)
    rng = np.random.default_rng(4)
    Bs = [np.diag(rng.standard_normal(400)) for _ in range(2)]
    g = grad_trace(A, Bs, lambda x: 1 / x, k=48, probes=16, seed=0)
    # legacy per-probe loop, same draws
    r = np.random.default_rng(0)
    Z = r.standard_normal((16, 400)).T
    ests = np.array([[resona.apply(A, lambda x: 1 / x, Z[:, p], k=48) @ (B @ Z[:, p])
                      for B in Bs] for p in range(16)])
    assert np.allclose(g, ests.mean(0), rtol=1e-10)
    Ainv = np.linalg.inv(A)
    exact = np.array([np.trace(Ainv @ B) for B in Bs])
    se = ests.std(0, ddof=1) / 4
    assert np.all(np.abs(g - exact) < 5 * se)


def test_of_batched_gauss_rules_unchanged():
    A = _spd(1200, seed=5)
    s = resona.of(A, k=40, probes=8)
    lam = np.linalg.eigvalsh(A)
    assert abs(s.trace(np.log) - np.sum(np.log(lam))) / np.sum(np.log(lam)) < 2e-2


def test_local_density_block_mean_and_typical():
    import _ref as sp
    L = 8
    T = sp.diags([1.0, 1.0], [-1, 1], shape=(L, L)) + sp.csr_matrix((np.ones(2), ([0, L - 1], [L - 1, 0])), shape=(L, L))
    I = sp.eye(L)
    lap = -(sp.kron(sp.kron(T, I), I) + sp.kron(sp.kron(I, T), I) + sp.kron(sp.kron(I, I), T))
    N = L ** 3
    V = np.eye(N)[:, np.random.default_rng(1).choice(N, 32, replace=False)]
    xs = np.linspace(-1, 1, 21)
    ratio = []
    for W in (0.5, 30.0):
        H = (lap + sp.diags(W * np.random.default_rng(0).uniform(-0.5, 0.5, N))).tocsr()
        mean = resona.local_density(H, V, xs, k=150, eta=0.01)
        typ = resona.local_density(H, V, xs, k=150, eta=0.01, typical=True)
        ratio.append(typ.sum() / mean.sum())
        if W == 0.5:
            loop = np.mean([resona.local_density(H, V[:, s], xs, k=150, eta=0.01)
                            for s in range(32)], axis=0)
            assert np.allclose(mean, loop, rtol=1e-10, atol=1e-12)
    assert ratio[0] > 0.85 and ratio[1] < 0.1             # extended vs localized
    with pytest.raises(ValueError):
        resona.local_density(lap, V[:, 0], xs, typical=True)

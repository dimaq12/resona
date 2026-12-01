"""The numpy-only solvers in resona._krylov against their scipy references."""
import numpy as np
import pytest

sp = pytest.importorskip("scipy.sparse")
sl = pytest.importorskip("scipy.sparse.linalg")
so = pytest.importorskip("scipy.optimize")
from resona import _krylov as K


def test_brentq_matches_scipy():
    f = lambda x: np.cos(x) - x ** 3
    assert abs(K.brentq(f, 0, 1, xtol=1e-15) - so.brentq(f, 0, 1, xtol=1e-15)) < 1e-14


def test_linear_sum_assignment_optimal_cost():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 10)); m = n + int(rng.integers(0, 3))
        C = rng.standard_normal((n, m))
        r1, c1 = K.linear_sum_assignment(C); r2, c2 = so.linear_sum_assignment(C)
        assert abs(C[r1, c1].sum() - C[r2, c2].sum()) < 1e-12


def test_minres_gmres_block_cg_solve():
    rng = np.random.default_rng(1); N = 200
    A = rng.standard_normal((N, N)); A = (A + A.T) / 2
    b = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    x, info = K.minres(lambda v: A @ v, b, rtol=1e-12)
    assert info == 0 and np.linalg.norm(A @ x - b) < 1e-10 * np.linalg.norm(b)
    G = rng.standard_normal((N, N)) / np.sqrt(N) + 3 * np.eye(N)
    x, info = K.gmres(lambda v: G @ v, b, rtol=1e-12)
    assert info == 0 and np.linalg.norm(G @ x - b) < 1e-10 * np.linalg.norm(b)
    P = A @ A.T / N + np.eye(N); B = rng.standard_normal((N, 5))
    X, unconv = K.block_cg(lambda V: P @ V, B, rtol=1e-11)
    assert unconv == 0 and np.linalg.norm(P @ X - B) < 1e-9 * np.linalg.norm(B)


@pytest.mark.parametrize("which", ["SA", "LA"])
def test_eigsh_matches_arpack(which):
    rng = np.random.default_rng(2); N = 2000
    S = sp.diags([np.linspace(0, 4, N) + 0.2 * rng.standard_normal(N), -np.ones(N - 1), -np.ones(N - 1)],
                 [0, 1, -1], format="csr")
    w, V = K.eigsh(lambda v: S @ v, N, k=4, which=which)
    ref = sl.eigsh(S, k=4, which=which, return_eigenvectors=False)
    assert np.abs(np.sort(w) - np.sort(ref)).max() < 1e-10
    assert np.linalg.norm(S @ V - V * w, axis=0).max() < 1e-8


def test_hessenberg_preserves_singular_values_and_det():
    rng = np.random.default_rng(3); n = 90
    M = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    H = K.hessenberg(M)
    assert np.abs(np.tril(H, -2)).max() == 0
    assert np.allclose(np.linalg.svd(H, compute_uv=False), np.linalg.svd(M, compute_uv=False), atol=1e-11)


def test_beta_ppf_matches_scipy():
    from scipy.stats import beta as SB
    from resona.beta import _beta_ppf
    q = (np.arange(400) + 0.5) / 400
    for a, b in ((1e-3, 2.5), (0.5, 0.5), (2.5, 3.5), (100, 300), (1e4, 1.0)):
        assert np.abs(_beta_ppf(q, a, b) - SB.ppf(q, a, b)).max() < 1e-12


def test_eigsh_small_n_and_oversized_ncv():
    w, _ = K.eigsh(lambda v: np.arange(10.0) * v, 10, k=3, ncv=25)
    assert np.allclose(w, [0, 1, 2], atol=1e-12)
    A = np.diag([3.0, 1.0, 2.0])
    assert np.allclose(K.eigsh(lambda v: A @ v, 3, k=2)[0], [1, 2])


def test_beta_ppf_accepts_scalars_and_any_shape():
    from scipy.stats import beta as SB
    from resona.beta import _beta_ppf
    assert isinstance(_beta_ppf(0.3, 2.5, 3.5), float)
    P = np.array([[0.1, 0.5], [0.9, 0.99]])
    assert np.allclose(_beta_ppf(P, 2.5, 3.5), SB.ppf(P, 2.5, 3.5), atol=1e-12)

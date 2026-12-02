"""The numpy-only solvers in resona._krylov against independent references:
closed forms, dense numpy linear algebra, exhaustive search and optimality certificates."""
import numpy as np
import pytest

import _ref
from resona import _krylov as K


def test_brentq_roots():
    f = lambda x: np.cos(x) - x ** 3
    r = K.brentq(f, 0, 1, xtol=1e-15)
    lo, hi = 0.0, 1.0                                                  # reference: plain bisection
    for _ in range(200):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    assert abs(r - lo) < 1e-15 and f(r - 1e-13) * f(r + 1e-13) < 0
    assert abs(K.brentq(lambda x: x ** 3 - 2, 0, 2, xtol=1e-15) - 2 ** (1 / 3)) < 1e-15
    assert abs(K.brentq(np.sin, 3, 4, xtol=1e-15) - np.pi) < 1e-15


def test_linear_sum_assignment_optimal_cost():
    rng = np.random.default_rng(0)
    for _ in range(200):                               # small: exhaustive search (rectangular too)
        n = int(rng.integers(2, 7)); m = n + int(rng.integers(0, 3))
        C = rng.standard_normal((n, m))
        r, c = K.linear_sum_assignment(C)
        assert len(set(c)) == n and np.array_equal(r, np.arange(n))
        assert abs(C[r, c].sum() - _ref.assignment_cost_bruteforce(C)) < 1e-12
        rt, ct = K.linear_sum_assignment(C.T)          # the transposed problem: same optimum
        assert abs(C.T[rt, ct].sum() - C[r, c].sum()) < 1e-12
    for n in (20, 60):                                 # large: no improving exchange cycle
        C = rng.standard_normal((n, n))
        r, c = K.linear_sum_assignment(C)
        assert _ref.assignment_is_optimal(C, c)
        c_bad = c.copy(); c_bad[[0, 1]] = c_bad[[1, 0]]
        assert C[r, c_bad].sum() >= C[r, c].sum() - 1e-12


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
def test_eigsh_matches_dense(which):
    rng = np.random.default_rng(2); N = 2000
    S = _ref.diags([np.linspace(0, 4, N) + 0.2 * rng.standard_normal(N), -np.ones(N - 1), -np.ones(N - 1)],
                   [0, 1, -1])
    w, V = K.eigsh(lambda v: S @ v, N, k=4, which=which)
    ev = np.linalg.eigvalsh(S.toarray())
    ref = ev[:4] if which == "SA" else ev[-4:]
    assert np.abs(np.sort(w) - ref).max() < 1e-10
    assert np.linalg.norm(S @ V - V * w, axis=0).max() < 1e-8


def test_hessenberg_preserves_singular_values_and_det():
    rng = np.random.default_rng(3); n = 90
    M = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    H = K.hessenberg(M)
    assert np.abs(np.tril(H, -2)).max() == 0
    assert np.allclose(np.linalg.svd(H, compute_uv=False), np.linalg.svd(M, compute_uv=False), atol=1e-11)
    assert abs(np.linalg.slogdet(H)[1] - np.linalg.slogdet(M)[1]) < 1e-10


def test_eigs_shift_invert_interior_pairs():
    rng = np.random.default_rng(5); N = 300
    A = rng.standard_normal((N, N)) / np.sqrt(N)
    w = np.linalg.eigvals(A); sigma = 0.3 + 0.2j
    near = w[np.argsort(np.abs(w - sigma))[:3]]
    inv = np.linalg.inv(A - sigma * np.eye(N))
    lam, X = K.eigs_shift_invert(lambda x: inv @ x, lambda x: A @ x, N, sigma, 3)
    assert np.abs(np.sort_complex(lam) - np.sort_complex(near)).max() < 1e-10
    assert np.linalg.norm(A @ X - X * lam, axis=0).max() < 1e-9


def test_beta_ppf_closed_forms_and_round_trip():
    from resona.beta import _beta_ppf, _betainc
    q = (np.arange(400) + 0.5) / 400
    assert np.abs(_beta_ppf(q, 0.5, 0.5) - np.sin(np.pi * q / 2) ** 2).max() < 1e-13   # arcsine
    assert np.abs(_beta_ppf(q, 1.0, 1.0) - q).max() < 1e-13                             # uniform
    for a in (1e-2, 0.3, 4.0, 1e4):
        assert np.abs(_beta_ppf(q, a, 1.0) - q ** (1 / a)).max() < 1e-12                 # Beta(a, 1)
        assert np.abs(_beta_ppf(q, 1.0, a) - (1 - (1 - q) ** (1 / a))).max() < 1e-12     # Beta(1, b)
    for a, b in ((1e-3, 2.5), (2.5, 3.5), (100, 300), (0.7, 40.0)):
        x = _beta_ppf(q, a, b)                                                          # I_x(a, b) = p
        ok = x > 1e-290                       # Beta(1e-3, ·) quantiles below 1e-300 underflow
        assert ok.sum() > 150 and np.all(np.diff(x[ok]) > 0)
        assert np.abs(_betainc(x[ok], a, b) - q[ok]).max() < 1e-12


def test_eigsh_small_n_and_oversized_ncv():
    w, _ = K.eigsh(lambda v: np.arange(10.0) * v, 10, k=3, ncv=25)
    assert np.allclose(w, [0, 1, 2], atol=1e-12)
    A = np.diag([3.0, 1.0, 2.0])
    assert np.allclose(K.eigsh(lambda v: A @ v, 3, k=2)[0], [1, 2])


def test_beta_ppf_accepts_scalars_and_any_shape():
    from resona.beta import _beta_ppf
    assert isinstance(_beta_ppf(0.3, 2.5, 3.5), float)
    P = np.array([[0.1, 0.5], [0.9, 0.99]])
    assert _beta_ppf(P, 2.5, 3.5).shape == (2, 2)
    assert np.allclose(_beta_ppf(P, 0.5, 0.5), np.sin(np.pi * P / 2) ** 2, atol=1e-13)


def test_gmres_reports_breakdown_on_singular_operators():
    x, info = K.gmres(lambda v: np.zeros_like(v), np.ones(5))
    assert info < 0 and np.all(np.isfinite(x))
    D = np.array([2.0, 3.0, 0.0]); b = np.ones(3)                     # inconsistent: no solution
    x, info = K.gmres(lambda v: D * v, b)
    assert info < 0 and np.all(np.isfinite(x))
    assert np.linalg.norm(D * x - b) <= np.linalg.norm(b) + 1e-12      # never worse than x = 0
    x, info = K.gmres(lambda v: D * v, np.array([2.0, 3.0, 0.0]))     # consistent, singular
    assert np.allclose(D * x, [2.0, 3.0, 0.0], atol=1e-10) and np.all(np.isfinite(x))

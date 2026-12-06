"""resona.solve 5.2.1 fixes.

  • catastrophe_solve: exact square-free (Yun) split before root finding —
    multiple roots of any order, Wilkinson W30/W34, complex multiple roots,
    Gaussian-rational coefficients; no NoConvergence, exact multiplicities.
  • rayleigh_polish: anchored at sigma (lands on the eigenvalue nearest sigma),
    two-sided quotient and a pseudo-eigenvalue warning for symmetric=False.
  • joint_diag: stagnation stop and a warning on max_iter exhaustion.
"""
import warnings
from fractions import Fraction as F

import numpy as np
import pytest

from resona.solve import (_yun_square_free, catastrophe_solve, exact_poly,
                          joint_diag, rayleigh_polish)


# ── exact square-free factorization ───────────────────────────────────────────

def _mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def test_yun_pure_python_multiplicities():
    p = exact_poly([F(1, 3)] * 5 + [F(2)] * 2 + [F(-1)])
    f = _yun_square_free(p)
    assert [(m, len(q) - 1) for m, q in f] == [(1, 1), (2, 1), (5, 1)]
    for _, q in f:
        assert all(isinstance(c, F) and c.denominator == 1 for c in q)
    # x^3 (x - 1)^2: a zero root of multiplicity 3
    f = _yun_square_free(exact_poly([0, 0, 0, 1, 1]))
    assert [(m, len(q) - 1) for m, q in f] == [(2, 1), (3, 1)]


def test_yun_gaussian_rational_coefficients():
    p = [1]
    for r in [complex(1, 2)] * 3 + [complex(0, 0.25)] * 2 + [-3]:
        p = _mul(p, [1, -r])
    assert [(m, len(q) - 1) for m, q in _yun_square_free(p)] == [(1, 1), (2, 1), (3, 1)]
    roots, q, dps, naive = catastrophe_solve(p)
    vals, cnt = np.unique(roots, return_counts=True)
    got = {complex(v): int(c) for v, c in zip(vals, cnt)}
    assert got == {-3 + 0j: 1, 0.25j: 2, 1 + 2j: 3}
    assert q == 3


def test_yun_square_free_input_is_one_factor():
    f = _yun_square_free(exact_poly(range(1, 11)))
    assert len(f) == 1 and f[0][0] == 1 and len(f[0][1]) == 11


def test_integer_valued_floats_are_exact():
    roots, q, dps, naive = catastrophe_solve([1.0, -2.0, 1.0])
    assert q == 2 and np.array_equal(roots, [1.0 + 0j, 1.0 + 0j])


def test_zero_polynomial_raises():
    with pytest.raises(ValueError):
        catastrophe_solve([0, 0])
    with pytest.raises(ValueError):
        catastrophe_solve([5])


# ── the 44-polynomial suite (multiple roots, Wilkinson, close pairs) ──────────

def _suite():
    cs = []
    for q in range(2, 13):
        cs.append((f"pow_1/3_q{q}", [F(1, 3)] * q))
    for q in range(2, 13):
        cs.append((f"pow_1000_q{q}", [F(1000)] * q))
    for q in [2, 4, 8, 12]:
        cs.append((f"pow_1e-3_q{q}_x2", [F(1, 1000)] * q + [F(2)]))
    for n in [10, 15, 20, 25, 30, 34]:
        cs.append((f"wilkinson_W{n}", [F(i) for i in range(1, n + 1)]))
    cs.append(("cluster10", [F(k, 1000) for k in range(10)]))
    cs.append(("mixed_close", [F(1)] * 3 + [F(1) + F(1, 10 ** 6)] * 2))
    cs.append(("mixed_513", [F(1, 3)] * 5 + [F(2)] * 2 + [F(-1)]))
    cs.append(("complex_(x^2+1)^3(x-1/2)^2", [1j] * 3 + [-1j] * 3 + [F(1, 2)] * 2))
    for e in [4, 8, 12, 16, 20, 30]:
        cs.append((f"pair_1e-{e}", [F(1, 2), F(1, 2) + F(1, 10 ** e)]))
    cs.append(("pair_plus_2_3", [F(1, 2), F(1, 2) + F(1, 10 ** 8), F(2), F(3)]))
    cs.append(("pair_times_triple", [F(1, 2), F(1, 2) + F(1, 10 ** 8)] + [F(2)] * 3))
    return cs


def _coeffs(roots):
    if any(isinstance(r, complex) for r in roots):
        c = [F(1)]
        for _ in range(sum(1 for r in roots if r == 1j)):
            c = _mul(c, [F(1), F(0), F(1)])
        for r in roots:
            if not isinstance(r, complex):
                c = _mul(c, [F(1), -r])
        return c
    return exact_poly(roots)


def _match_err(found, truth):
    found = list(np.asarray(found, complex))
    err = 0.0
    for t in sorted((complex(x) for x in truth), key=lambda z: (z.real, z.imag)):
        k = int(np.argmin([abs(f - t) for f in found]))
        err = max(err, abs(found.pop(k) - t))
    return err


SUITE = _suite()


def test_suite_has_44_polynomials():
    assert len(SUITE) == 44


@pytest.mark.parametrize("cid,roots", SUITE, ids=[c for c, _ in SUITE])
def test_suite_solved_with_exact_multiplicities(cid, roots):
    pytest.importorskip("mpmath")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r, q, dps, naive = catastrophe_solve(_coeffs(roots))
    assert len(r) == len(roots)
    scale = max(1.0, max(abs(complex(x)) for x in roots))
    assert _match_err(r, roots) <= 1e-10 * scale
    truth = {}                                        # keyed on the EXACT roots
    for x in roots:
        truth[x] = truth.get(x, 0) + 1
    # the factors' multiplicities are exact
    f = _yun_square_free(_coeffs(roots))
    assert sorted(m for m, g in f for _ in range(len(g) - 1)) == sorted(truth.values())
    # a multiple root comes back as identical entries (when complex128 can
    # tell the distinct roots apart)
    distinct = [complex(t) for t in truth]
    if len(set(distinct)) == len(distinct):
        for t, m in truth.items():
            if m > 1:
                assert np.sum(r == r[np.argmin(np.abs(r - complex(t)))]) == m
    assert q >= max(truth.values())


def test_complex_sixfold_pair():
    pytest.importorskip("mpmath")
    c = [1]
    for _ in range(6):
        c = _mul(c, [1, 0, 1])
    r, q, dps, naive = catastrophe_solve(c)
    assert q == 6
    vals, cnt = np.unique(r, return_counts=True)
    assert sorted(cnt) == [6, 6]
    assert np.allclose(sorted(vals, key=lambda z: z.imag), [-1j, 1j], atol=1e-15)


# ── rayleigh_polish ───────────────────────────────────────────────────────────

def test_rayleigh_polish_lands_on_eigenvalue_nearest_sigma():
    rng = np.random.default_rng(21)
    fails = silent = 0
    for _ in range(30):
        G = rng.standard_normal((40, 40))
        A = (G + G.T) / np.sqrt(80)
        ev = np.linalg.eigvalsh(A)
        j = int(rng.integers(1, 39))
        sig = ev[j] + 0.05 * (ev[j + 1] - ev[j - 1])
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            lam = rayleigh_polish(A, float(sig))
        miss = int(np.argmin(np.abs(ev - lam)) != j or abs(lam - ev[j]) > 1e-10)
        fails += miss
        silent += miss and not wl
    # 5.2.0: 5 silent misses.  Within the strict budget of `iters` solves one
    # miss remains, and it is reported (the span certificate proves it)
    assert silent == 0 and fails <= 1


def test_rayleigh_polish_nearest_on_wider_offsets_matrix_free():
    rng = np.random.default_rng(5)
    wrong_silent = 0
    for _ in range(60):
        G = rng.standard_normal((40, 40))
        A = (G + G.T) / np.sqrt(80)
        ev = np.linalg.eigvalsh(A)
        j = int(rng.integers(1, 39))
        sig = ev[j] + 0.05 * (ev[j + 1] - ev[j - 1]) * rng.choice([-1, 1])
        near = ev[np.argmin(np.abs(ev - sig))]
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            lam = rayleigh_polish(lambda x: A @ x, float(sig), N=40)
        wrong_silent += int(abs(lam - near) > 1e-9 and not wl)
    # within the strict budget a jump the span bound cannot prove stays
    # possible (5.2.0: 8 of these 60)
    assert wrong_silent <= 2


def _hatano_nelson(n, g):
    return (np.diag(np.full(n - 1, np.exp(g)), 1) + np.diag(np.full(n - 1, np.exp(-g)), -1),
            2 * np.cos(np.pi * np.arange(1, n + 1) / (n + 1)))


@pytest.mark.parametrize("sigma", [0.3, 1.1, -0.7])
def test_rayleigh_polish_pseudo_eigenvalue_is_not_silent(sigma):
    A, ev = _hatano_nelson(40, 1.0)
    with pytest.warns(RuntimeWarning, match="pseudo-eigenvalue"):
        lam = rayleigh_polish(A, sigma, symmetric=False, iters=20)
    assert np.min(np.abs(ev - lam)) > 1e-3          # the mirage itself, flagged


def test_rayleigh_polish_jordan_block_warns():
    A = 0.5 * np.eye(16) + np.diag(np.ones(15), 1)
    for s in (0.6, 0.45):
        with pytest.warns(RuntimeWarning, match="pseudo-eigenvalue"):
            rayleigh_polish(A, s, symmetric=False, iters=20)


def test_rayleigh_polish_exact_eigenvalue_shift_no_false_nonconvergence():
    n = 70
    A = np.triu(-np.ones((n, n)), 1) + np.diag(np.arange(1, n + 1) / n)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        lam = rayleigh_polish(A, 0.5, symmetric=False, iters=20)
    assert lam == 0.5
    assert not any("did not converge" in str(w.message) for w in wl)


def test_rayleigh_polish_nonsymmetric_well_conditioned_two_sided():
    rng = np.random.default_rng(0)
    n = 30
    V = np.eye(n) + 0.1 * rng.standard_normal((n, n))
    A = V @ np.diag(np.arange(1, n + 1, dtype=float)) @ np.linalg.inv(V)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert abs(rayleigh_polish(A, 4.2, symmetric=False, iters=20) - 4.0) < 1e-12
        assert abs(rayleigh_polish(A, 17.4, symmetric=False, iters=20) - 17.0) < 1e-12


class _Op:
    """A matvec callable carrying its adjoint."""
    def __init__(self, A):
        self.A = A

    def __call__(self, x):
        return self.A @ x

    def rmatvec(self, x):
        return self.A.conj().T @ x


def test_rayleigh_polish_matrix_free_adjoint_flags_mirage():
    A, ev = _hatano_nelson(40, 1.0)
    with pytest.warns(RuntimeWarning, match="pseudo-eigenvalue|real eigenpair"):
        lam = rayleigh_polish(_Op(A), 0.3, N=40, symmetric=False, iters=20)
    assert np.min(np.abs(ev - lam)) > 1e-3          # the mirage — flagged, not silent


def test_rayleigh_polish_symmetric_close_pair_quiet():
    rng = np.random.default_rng(3)
    Q, _ = np.linalg.qr(rng.standard_normal((30, 30)))
    d = np.r_[1.0, 1.0 + 1e-12, np.linspace(2, 5, 28)]
    A = Q @ np.diag(d) @ Q.T
    A = 0.5 * (A + A.T)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for s in (1.0 + 3e-13, 3.0):
            lam = rayleigh_polish(A, s, iters=20)
            assert np.min(np.abs(d - lam)) < 1e-14


# ── joint_diag ────────────────────────────────────────────────────────────────

def test_joint_diag_stagnation_stops_early_same_result():
    rng = np.random.default_rng(7)
    n = 8
    rng.standard_normal((n, n))                      # (same stream as the audit family)
    A = np.stack([(lambda M: M + M.T)(rng.standard_normal((n, n))) for _ in range(2)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        U, D = joint_diag(A)
        U2, D2 = joint_diag(A, max_iter=1000)
    assert np.allclose(U, U2) and np.allclose(D, D2)
    assert np.linalg.norm(U.T @ U - np.eye(n)) < 1e-12


def test_joint_diag_warns_when_max_iter_exhausted_while_moving():
    rng = np.random.default_rng(2)
    n = 6
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = [Q @ np.diag(rng.standard_normal(n)) @ Q.T
         + 0.05 * (lambda B: B + B.T)(rng.standard_normal((n, n))) for _ in range(5)]
    with pytest.warns(RuntimeWarning, match="max_iter"):
        U, D = joint_diag(A, max_iter=1)
    assert U.shape == (n, n) and D.shape == (5, n)


def test_joint_diag_converged_family_is_quiet():
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    A = np.stack([Q @ np.diag(rng.standard_normal(5)) @ Q.T for _ in range(3)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        joint_diag(A)
        joint_diag(A, unitary=True)


# ── iters is a strict cap on the shifted solves ───────────────────────────────

@pytest.mark.parametrize("iters", [1, 3, 6])
@pytest.mark.parametrize("kind", ["dense", "callable", "nonsym_dense", "nonsym_callable",
                                  "nonsym_adjoint"])
def test_rayleigh_polish_solve_count_capped_by_iters(monkeypatch, iters, kind):
    import resona._krylov as kr
    count = [0]
    depth = [0]

    def counted(f):                 # outermost calls only (solvers nest)
        def g(*a, **k):
            count[0] += depth[0] == 0
            depth[0] += 1
            try:
                return f(*a, **k)
            finally:
                depth[0] -= 1
        return g

    monkeypatch.setattr(np.linalg, "solve", counted(np.linalg.solve))
    monkeypatch.setattr(kr, "minres", counted(kr.minres))
    monkeypatch.setattr(kr, "gmres", counted(kr.gmres))
    rng = np.random.default_rng(4)
    n = 40
    G = rng.standard_normal((n, n))
    S = (G + G.T) / np.sqrt(2 * n)
    N_ = S + 0.3 * np.triu(rng.standard_normal((n, n)), 1)     # non-symmetric
    ev = np.linalg.eigvalsh(S)
    sig = float(ev[20] + 0.1 * (ev[21] - ev[20]))
    op = {"dense": S, "callable": (lambda x: S @ x), "nonsym_dense": N_,
          "nonsym_callable": (lambda x: N_ @ x), "nonsym_adjoint": _Op(N_)}[kind]
    sym = not kind.startswith("nonsym")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rayleigh_polish(op, sig, N=n, iters=iters, symmetric=sym)
    assert 1 <= count[0] <= iters

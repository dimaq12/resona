"""resona 6.0 solve: certified polynomial roots, rayleigh_polish record, Krylov solvers, spectral_complexity."""
import types
import warnings
from fractions import Fraction as Fr

import numpy as np
import pytest

from resona import solve
from resona._core import errors as E
from resona.solve import _solve_v5


def _poly(roots, scale=Fr(1)):
    """Highest-first exact coefficients of ∏(x − scale·r)."""
    p = [Fr(1)]
    for r in roots:
        r = Fr(r) * scale
        q = [Fr(0)] * (len(p) + 1)
        for i, c in enumerate(p):
            q[i] += c
            q[i + 1] -= r * c
        p = q
    return p


@pytest.fixture(scope="module")
def w34x17():
    c = [int(x) for x in _poly(list(range(1, 35)) + [17, 17])]
    return c, solve.polynomial_roots_exact(c)


# ----------------------------------------------------------------------------- W34 (BigInt from step 0)
def test_w34_all_34_roots_certified():
    c = [int(x) for x in _poly(range(1, 35))]
    assert max(abs(x).bit_length() for x in c) > 127              # beyond any i128 pipeline
    r = solve.polynomial_roots_exact(c)
    assert np.array_equal(r.roots, np.arange(1.0, 35.0))
    assert list(r.multiplicity) == [1] * 34 and r.q == 1 and r.dps == 30
    assert len(r.isolating_intervals) == 34
    for k, (lo, hi) in enumerate(r.isolating_intervals, start=1):
        assert lo <= k <= hi
    assert r.certifies(np.arange(1.0, 35.0))


def test_w34_times_x17_squared_multiplicity_and_planted_claims(w34x17):
    c, r = w34x17
    assert max(abs(x).bit_length() for x in c) == 140
    assert len(r.roots) == 34 and int(r.multiplicity[16]) == 3 and r.roots[16] == 17.0
    assert sum(r.multiplicity) == 36 and r.q == 3 and r.dps == 3 * 15 + 15
    bits = int(r.engine.split("coefficient ")[1].split(" bits")[0])
    assert bits > 900                                           # the Sturm sequence needs ~913 bits
    good = [float(i) for i in range(1, 35)]
    mult = [3 if i == 17 else 1 for i in range(1, 35)]
    assert r.certifies(good, mult)
    assert r.certifies(good + [17.0, 17.0])                      # multiset form
    moved = list(good)
    moved[9] += 1e-9
    assert not r.certifies(moved, mult)
    wrong = list(mult)
    wrong[16] = 2
    assert not r.certifies(good, wrong)
    assert not r.certifies(good[:-1], mult[:-1])
    ulp = [np.nextafter(x, np.inf) if i == 4 else x for i, x in enumerate(good)]
    assert r.certifies(ulp, mult)


def test_catastrophe_solve_legacy_path_unchanged_and_agrees(w34x17):
    pytest.importorskip("mpmath")
    c, r = w34x17
    roots, q, dps, naive = _solve_v5.catastrophe_solve(c)
    assert isinstance(roots, np.ndarray) and q == 3 and dps == 60
    assert np.allclose(np.unique(np.round(roots.real, 9)), r.roots, rtol=0, atol=1e-12)


# ----------------------------------------------------------------------------- Mirkin 'auto' cluster order
@pytest.mark.parametrize("roots,q_true", [
    ([1] * 5 + [3, 7], 5),
    ([Fr(1, 3)] * 4 + [2, 2, 5], 4),
    ([1] * 3 + [1 + Fr(1, 10 ** 9)] * 2 + [4], 5),
    (list(range(1, 11)), 1),
    ([1, 1 + Fr(1, 1000), 5], 1),
])
def test_mirkin_auto_cluster_order_is_scale_covariant(roots, q_true):
    qs = [solve.polynomial_roots_exact(_poly(roots, sc)).q for sc in (Fr(1), Fr(1, 10 ** 6), Fr(10 ** 6))]
    assert qs == [q_true] * 3


def test_near_cluster_is_resolved_and_certified():
    r = solve.polynomial_roots_exact(_poly([1] * 3 + [1 + Fr(1, 10 ** 9)] * 2 + [4]))
    assert list(r.multiplicity) == [3, 2, 1]
    assert r.roots[1] - r.roots[0] == pytest.approx(1e-9, rel=1e-6)
    assert r.cluster_tol > 0                                      # the split threshold actually used


def test_numeric_cluster_tol_uses_absolute_rule():
    c = _poly([1, 1.05, 5])
    assert solve.polynomial_roots_exact(c, cluster_tol=0.1).q == 2
    assert solve.polynomial_roots_exact(c, cluster_tol=0.01).q == 1
    assert solve.polynomial_roots_exact(c, cluster_tol=0.1).cluster_tol == 0.1


# ----------------------------------------------------------------------------- non-real roots, laws, edges
def test_non_real_roots_certified_by_discs():
    pytest.importorskip("mpmath")
    r = solve.polynomial_roots_exact([1, -3, 4, -4, 3, -1])        # (x − 1)³(x² + 1)
    assert r.roots.dtype == complex and list(r.multiplicity) == [3, 1, 1]
    assert np.allclose(r.roots, [1, -1j, 1j])
    c, rad = r.isolating_intervals[2]
    assert isinstance(c, complex) and abs(c - 1j) <= rad + 1e-15
    r3 = solve.polynomial_roots_exact([1, 0, 0, -2])              # x³ − 2
    assert np.allclose(np.sort_complex(r3.roots ** 3), [2, 2, 2])
    assert r3.certifies(r3.roots, [1, 1, 1])
    assert not r3.certifies(r3.roots + 1e-6, [1, 1, 1])


def test_gaussian_coefficients():
    pytest.importorskip("mpmath")
    r = solve.polynomial_roots_exact([1, -2j, -1])                # (x − i)²
    assert np.allclose(r.roots, [1j]) and list(r.multiplicity) == [2]


@pytest.mark.parametrize("alpha", [Fr(2 ** 10), Fr(1000), Fr(1, 7)])
def test_scale_law(alpha):
    base = [Fr(1, 3), 2, 2, 5, -7]
    a = solve.polynomial_roots_exact(_poly(base))
    b = solve.polynomial_roots_exact(_poly(base, alpha))
    assert np.allclose(b.roots, a.roots * float(alpha), rtol=1e-15, atol=0)
    assert list(a.multiplicity) == list(b.multiplicity) and a.q == b.q


def test_shift_law():
    base = [Fr(1, 3), 2, 2, 5]
    a = solve.polynomial_roots_exact(_poly(base))
    b = solve.polynomial_roots_exact(_poly([x + Fr(3, 2) for x in map(Fr, base)]))
    assert np.allclose(b.roots, a.roots + 1.5, rtol=1e-15)


@pytest.mark.parametrize("s", [1e-30, 1e30])
def test_extreme_scales_and_exact_rational_roots(s):
    r = solve.polynomial_roots_exact(_poly([1, 3, 3], Fr(s)))
    assert np.allclose(r.roots, [s, 3 * s], rtol=1e-15) and list(r.multiplicity) == [1, 2]
    lin = solve.polynomial_roots_exact([3, -1])
    assert lin.roots[0] == 1 / 3 and lin.isolating_intervals[0][0] <= 1 / 3 <= lin.isolating_intervals[0][1]
    zero = solve.polynomial_roots_exact([1, 0, -1, 0])
    assert np.array_equal(zero.roots, [-1.0, 0.0, 1.0])


@pytest.mark.parametrize("coeffs,err", [([0, 0], E.DomainError), ([5], E.DomainError),
                                        ([1, float("nan")], E.NonFiniteInput), ([1, object()], E.UnsupportedType),
                                        ([[1, 2], [3, 4]], E.ShapeError)])
def test_roots_errors(coeffs, err):
    with pytest.raises(err):
        solve.polynomial_roots_exact(coeffs)


@pytest.mark.parametrize("kw", [dict(target_digits=0), dict(target_digits=1.5), dict(cluster_tol=-1.0),
                                dict(cluster_tol="median")])
def test_roots_invalid_arguments(kw):
    with pytest.raises(E.InvalidArgument):
        solve.polynomial_roots_exact([1, -1], **kw)


def test_legacy_error_sites_carry_mece_codes():
    with pytest.raises(E.DomainError):
        _solve_v5.catastrophe_solve([0, 0])
    with pytest.raises(ValueError):
        _solve_v5.catastrophe_solve([5])
    with pytest.raises(TypeError):
        _solve_v5.catastrophe_solve([1, object()])


# ----------------------------------------------------------------------------- rayleigh_polish
def _sym(n=40, seed=0):
    X = np.random.default_rng(seed).standard_normal((n, n))
    A = X + X.T
    return A, np.linalg.eigvalsh(A)


def test_rayleigh_result_fields():
    A, ev = _sym()
    r = solve.rayleigh_polish(A, ev[7] + 0.02)
    assert isinstance(r, float) and r.eigenvalue == pytest.approx(ev[7], abs=1e-12)
    assert r.converged and r.stop_reason == "converged" and r.residual < 1e-13
    assert 1 <= r.iterations <= 6
    with pytest.warns(RuntimeWarning, match="did not converge"):
        short = solve.rayleigh_polish(A, ev[7] + 0.3, max_iter=1)
    assert short.iterations == 1 and not short.converged and short.stop_reason == "budget"


def test_rayleigh_legacy_float_path_is_bit_identical():
    A, ev = _sym(seed=3)
    old = _solve_v5.rayleigh_polish(A, ev[5] + 0.01, iters=6)
    assert type(old) is float
    assert float(solve.rayleigh_polish(A, ev[5] + 0.01)) == pytest.approx(old, rel=1e-14, abs=1e-14)


@pytest.mark.parametrize("law", ["shift", "scale", "negate", "rotate"])
def test_rayleigh_laws(law):
    A, ev = _sym(seed=1)
    s = ev[12] + 0.01
    lam = float(solve.rayleigh_polish(A, s))
    if law == "shift":
        assert float(solve.rayleigh_polish(A + 2.5 * np.eye(40), s + 2.5)) == pytest.approx(lam + 2.5, abs=1e-12)
    elif law == "scale":
        assert float(solve.rayleigh_polish(1e8 * A, 1e8 * s)) == pytest.approx(1e8 * lam, rel=1e-13)
    elif law == "negate":
        assert float(solve.rayleigh_polish(-A, -s)) == pytest.approx(-lam, abs=1e-12)
    else:
        Q, _ = np.linalg.qr(np.random.default_rng(2).standard_normal((40, 40)))
        assert float(solve.rayleigh_polish(Q @ A @ Q.T, s)) == pytest.approx(lam, abs=1e-12)


def test_rayleigh_operator_inputs():
    sp = pytest.importorskip("scipy.sparse")
    spla = pytest.importorskip("scipy.sparse.linalg")
    A, ev = _sym(seed=4)
    for op in (sp.csr_matrix(A), spla.aslinearoperator(A)):
        r = solve.rayleigh_polish(op, ev[3] + 0.01)
        assert float(r) == pytest.approx(ev[3], abs=1e-11) and r.converged
    r = solve.rayleigh_polish(lambda x: A @ x, ev[3] + 0.01, N=40)
    assert float(r) == pytest.approx(ev[3], abs=1e-11)
    zero = np.diag([0.0, 1.0, 2.0, 3.0])                          # rank deficient: λ = 0
    assert abs(float(solve.rayleigh_polish(zero, 0.1))) < 1e-15


def test_rayleigh_iters_alias_still_works():
    A, ev = _sym(seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        r = solve.rayleigh_polish(A, ev[2] + 0.01, iters=4)
    assert r.iterations <= 4 and float(r) == pytest.approx(ev[2], abs=1e-11)


def test_rayleigh_errors():
    A, ev = _sym()
    with pytest.raises(E.ShapeError):
        solve.rayleigh_polish(np.stack([A, A]), ev[0])            # batched input is guarded
    with pytest.raises(E.ShapeError):
        solve.rayleigh_polish(A[:, :5], ev[0])
    with pytest.raises(E.OperatorAccessError):
        solve.rayleigh_polish(lambda x: A @ x, ev[0])
    with pytest.raises(E.DomainError):
        solve.rayleigh_polish(np.triu(A) + 5 * np.eye(40), 1.0)  # declared symmetric, is not
    with pytest.raises(E.InvalidArgument):
        solve.rayleigh_polish(A, ev[0], max_iter=-1)

    class FakeDevice:
        shape = (40, 40)

        def __array_namespace__(self):
            return types.SimpleNamespace(__name__="fake_xp")
    with pytest.raises(E.UnsupportedType):
        solve.rayleigh_polish(FakeDevice(), 0.0)


# ----------------------------------------------------------------------------- Krylov solvers
def test_krylov_solvers():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 60))
    S = X @ X.T + 60 * np.eye(60)                                  # SPD
    H = X + X.T                                                    # indefinite
    G = X + 10 * np.eye(60)                                        # general
    b = rng.standard_normal(60)
    x, info = solve.minres(lambda v: H @ v, b, rtol=1e-12)
    assert info == 0 and np.linalg.norm(H @ x - b) <= 1e-9 * np.linalg.norm(b)
    x, info = solve.gmres(lambda v: G @ v, b, rtol=1e-12)
    assert info == 0 and np.linalg.norm(G @ x - b) <= 1e-9 * np.linalg.norm(b)
    B = rng.standard_normal((60, 3))
    Xb, nun = solve.block_cg(lambda V: S @ V, B, rtol=1e-10)
    assert nun == 0 and np.allclose(S @ Xb, B, atol=1e-7)
    out = solve.eigsh(lambda v: H @ v, 60, k=2, which="SA")
    vals = np.sort(np.atleast_1d(out[0] if isinstance(out, tuple) else out).real)
    assert np.allclose(vals, np.linalg.eigvalsh(H)[:2], atol=1e-8)
    sig = 0.3
    Ginv = np.linalg.inv(G - sig * np.eye(60))
    res = solve.shift_invert_eigs(lambda v: Ginv @ v, lambda v: G @ v, 60, sig, 2)
    lam = np.atleast_1d(res[0] if isinstance(res, tuple) else res)
    true = np.linalg.eigvals(G)
    near = true[np.argsort(np.abs(true - sig))[:3]]          # a conjugate pair ties
    assert all(np.min(np.abs(near - z)) < 1e-8 for z in lam[:2])


# ----------------------------------------------------------------------------- spectral_complexity
def test_spectral_complexity_definite_and_scale_invariant():
    lam = np.linspace(1.0, 100.0, 400)
    a = solve.spectral_complexity(lam, eps=1e-8)
    b = solve.spectral_complexity(1e12 * lam, eps=1e-8)
    assert a.keys() == b.keys() and all(a[k] == pytest.approx(b[k], rel=1e-14) for k in a)
    assert a["definite"] and a["condition"] == pytest.approx(100.0)
    assert a["krylov_steps"] == int(np.ceil(np.log(0.5e-8) / np.log(9 / 11)))     # CG bound, √κ = 10
    assert 1 <= a["effective_rank"] <= 400


def test_spectral_complexity_distinct_levels_cap_and_indefinite():
    lam = np.repeat([1.0, 2.0, 5.0], 50)
    assert solve.spectral_complexity(lam)["krylov_steps"] == 3                 # terminates in 3 steps
    ind = solve.spectral_complexity(np.linspace(-10, 10, 101))
    assert not ind["definite"] and ind["condition"] == np.inf
    S = types.SimpleNamespace(nodes=np.array([1.0, 4.0]), weights=np.array([0.5, 0.5]))
    assert solve.spectral_complexity(S)["distinct_levels"] == 2


@pytest.mark.parametrize("arg,kw,err", [(np.array([]), {}, E.ShapeError), (np.array([1.0, np.nan]), {}, E.NonFiniteInput),
                                        (np.array([1j]), {}, E.UnsupportedType),
                                        (np.array([1.0]), dict(eps=2.0), E.InvalidArgument)])
def test_spectral_complexity_errors(arg, kw, err):
    with pytest.raises(err):
        solve.spectral_complexity(arg, **kw)

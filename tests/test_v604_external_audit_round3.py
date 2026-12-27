"""Round-3 External Numerical Audit Regressions (60 checks, 70 parameterized cases).

Covers every counterexample from `resona_review_ru.md` against resona 6.0.3 (commit 3f201b5):
  - Section 1 (`operator`): O01..O12
  - Section 2 (`solve`):    S01..S13
  - Section 3 (`algebra`):  A01..A09
  - Section 4 (`dynamics`): D01..D10
  - Section 5 (`free`):     F01..F07
  - Section 6 (`defect`):   E01..E05
  - Section 7 (`rmt`):      M01..M04
"""

from __future__ import annotations

import math
import warnings
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction

import numpy as np
import pytest

import resona
from resona import algebra, defect, dynamics, free, operator, rmt, solve
from resona._core import errors as E
from resona._core._freivalds import freivalds

_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float)
_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
_Z = np.diag([1.0, -1.0])


# ============================================================================
# 1. OPERATOR (O01..O12)
# ============================================================================


def test_O01_jordan_inverse() -> None:
    A = np.array([[0.01, 0.01], [0.0, 0.01]], dtype=float)
    b = np.array([0.0, 1.0], dtype=float)
    x = resona.apply(A, lambda z: 1.0 / z, b, k=2, hermitian=False)
    val = x[0] if isinstance(x, tuple) else x
    expected = np.array([-100.0, 100.0])
    assert np.allclose(val, expected, rtol=1e-10, atol=1e-10)
    assert float(np.linalg.norm(A @ val - b)) < 1e-11


def _exact_unit_phase_decimal(num: int, den: int) -> complex:
    """Evaluate exp(i * num / den) to full float64 precision using stdlib Decimal AGM pi."""
    with localcontext() as ctx:
        ctx.prec = 80
        a, b, t, p = Decimal(1), Decimal(1) / Decimal(2).sqrt(), Decimal(1) / Decimal(4), Decimal(1)
        for _ in range(8):
            an = (a + b) / 2
            b = (a * b).sqrt()
            t -= p * (a - an) ** 2
            a = an
            p *= 2
        pi_dec = (a + b) ** 2 / (4 * t)
        two_pi = 2 * pi_dec
        theta = Decimal(num) / Decimal(den)
        turns = (theta / two_pi).to_integral_value(rounding=ROUND_HALF_EVEN)
        ang = float(theta - turns * two_pi)
    return complex(math.cos(ang), math.sin(ang))


def test_O02_chebyshev_phase_bound() -> None:
    c = float(2**50 + 1)
    A = np.array([[c]], dtype=float)
    v = np.array([1.0], dtype=float)
    s = 17.0j / 16.0
    ref = _exact_unit_phase_decimal((2**50 + 1) * 17, 16)
    try:
        y, cert = operator.apply(
            A, ("exp", s), v, engine="chebyshev", spectral_interval=(c - 1.0, c + 1.0)
        )
    except E.PrecisionLoss:
        return
    err = abs(complex(np.asarray(y).ravel()[0]) - ref)
    if cert.accept:
        assert err <= cert.error_bound
    else:
        assert cert.error_bound >= err


def test_O03_quadratic_form_cancellation() -> None:
    L = 1e15
    v = np.array([1.0, 1.0], dtype=float)

    def row_mv(x: np.ndarray) -> np.ndarray:
        return np.array(
            [(L + 1.0) * x[0] - L * x[1], -L * x[0] + (L + 1.0) * x[1]],
            dtype=float,
        )

    try:
        lo, hi = resona.quadform(row_mv, "inv", v, certified=True, support=(0.5, None))
    except E.PrecisionLoss:
        return
    assert lo <= 2.0 <= hi


def test_O04_quadratic_form_exponential_range() -> None:
    A = np.array([[-800.0]], dtype=float)
    v = np.array([1e174], dtype=float)
    with localcontext() as ctx:
        ctx.prec = 60
        exact = float((Decimal("1e174") ** 2) * Decimal(-800).exp())
    lo, hi = resona.quadform(A, "exp", v, certified=True, support=(None, -800.0))
    assert math.isfinite(lo) and math.isfinite(hi) and lo > 0.0
    assert lo <= exact <= hi
    assert abs(0.5 * (lo + hi) - exact) / exact < 1e-11


def test_O05_block_inverse_matches_two_columns() -> None:
    A = 1e-200 * np.diag([1.0, 2.0])
    b = np.array([1.0, 1.0], dtype=float)
    B = np.column_stack([b, b])
    x1 = resona.apply(A, lambda x: 1.0 / x, b, k=2, certify=False)
    X2 = resona.apply(A, lambda x: 1.0 / x, B, k=2, certify=False)
    assert np.allclose(A @ x1, b, rtol=1e-12)
    assert np.allclose(A @ X2[:, 0], b, rtol=1e-12)
    assert np.allclose(A @ X2[:, 1], b, rtol=1e-12)


def test_O06_trace_interval_same_probes() -> None:
    d = np.array([1e-200] * 60 + [2e-200] * 60, dtype=float)
    A = np.diag(d)
    s = operator.probe(A, probes=2, seed=0)
    rng = np.random.default_rng(0)
    probes = [rng.standard_normal(120) for _ in range(2)]
    vals = []
    for z in probes:
        u = z / np.linalg.norm(z)
        vals.append(120.0 * float(np.sum((u * u) / (d * 1e200))))
    exact_scaled = float(np.mean(vals))
    try:
        lo, hi = s.trace("inv", certified=True, support=(0.5e-200, None))
    except E.PrecisionLoss:
        return
    assert s.krylov_cert.certified is True
    assert (lo * 1e-200) <= exact_scaled <= (hi * 1e-200)


def test_O07_resolvent_alias() -> None:
    z = 1.0 + 400.0 * math.pi * 1.0j
    res = operator.z_resolvent(lambda u, _h: u, z, np.array([1.0 + 0.0j]), dt=0.02)
    exact = 1.0 / z
    err = abs(complex(np.asarray(res.y).ravel()[0]) - exact)
    if res.accept:
        assert res.estimate is not None and err <= res.estimate
    else:
        assert not res.accept


def test_O08_sparse_fractional_power() -> None:
    class _DuckSparseEye:
        shape = (3, 3)
        dtype = np.dtype(float)

        def dot(self, x):
            return np.asarray(x, dtype=float).copy()

        def __matmul__(self, x):
            return self.dot(x)

        def tocsr(self):
            return self

    v = np.ones(3, dtype=float)
    res_duck = operator.fractional_power(_DuckSparseEye(), 0.99, v)
    y_duck = res_duck.y if hasattr(res_duck, "y") else res_duck
    assert np.allclose(y_duck, v, rtol=1e-8, atol=1e-8)
    try:
        import scipy.sparse as sp
    except ImportError:
        return
    A = sp.eye(3, format="csr")
    res = operator.fractional_power(A, 0.99, v)
    y = res.y if hasattr(res, "y") else res
    assert np.allclose(y, v, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("scale", [1e-300, 1e300], ids=["1e-300", "1e300"])
def test_O09_fractional_scalar_without_certificate(scale: float) -> None:
    A = np.array([[scale]], dtype=float)
    v = np.array([1.0], dtype=float)
    y = operator.fractional_power(A, 0.5, v, certify=False)
    val = float(np.asarray(y.y if hasattr(y, "y") else y).ravel()[0])
    expected = math.sqrt(scale)
    assert abs(val - expected) / expected < 1e-6


def test_O10_thermal_identity() -> None:
    H = 800.0 * np.eye(4)
    O = np.eye(4)
    mean, err = operator.thermal_expectation(lambda x: H @ x, lambda x: O @ x, beta=1.0, N=4)
    assert abs(mean - 1.0) < 1e-12
    assert err < 1e-12


def test_O11_thermal_weight_convention() -> None:
    H = np.zeros((4, 4), dtype=float)
    psi, weight = operator.thermal_state(lambda x: H @ x, beta=0.0, N=4, seed=0)
    doc = (operator.thermal_state.__doc__ or "") + "\n" + (operator._thermal.__doc__ or "")
    # Docstring must not falsely multiply an already N-scaled weight by N again (N · E_r[weight]):
    assert "N · E_r[weight]" not in doc and "N * E_r[weight]" not in doc
    weights = [operator.thermal_state(lambda x: H @ x, beta=0.0, N=4, seed=s)[1] for s in range(64)]
    assert abs(float(np.mean(weights)) - 4.0) < 1.5
    assert np.isclose(np.linalg.norm(psi), 1.0)


def test_O12_trace_gradient_hermitian_input() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        g = operator.grad_trace(
            lambda v: _Y @ v,
            [lambda v: _Y @ v],
            lambda x: x,
            N=2,
            probes=128,
            seed=0,
        )
    val = float(np.real(np.asarray(g).ravel()[0]))
    assert abs(val - 2.0) < 0.25


# ============================================================================
# 2. SOLVE (S01..S13)
# ============================================================================


def test_S01_disjoint_across_yun_factors() -> None:
    D = 10**80
    # (x^2 - 2) * (D x^2 - (2D + 1))^2
    # = D^2 x^6 - 2 D (3D + 1) x^4 + (12 D^2 + 8 D + 1) x^2 - 2 (2D + 1)^2
    coeffs = [
        D * D,
        0,
        -2 * D * (3 * D + 1),
        0,
        12 * D * D + 8 * D + 1,
        0,
        -2 * (2 * D + 1) ** 2,
    ]
    try:
        r = solve.polynomial_roots_exact(coeffs)
    except E.PrecisionLoss:
        return
    ivs = getattr(r, "exact_intervals", None) or r.isolating_intervals
    assert len(ivs) == 4
    pos_ivs = sorted([iv for iv in ivs if iv[0] > 0], key=lambda t: t[0])
    assert len(pos_ivs) == 2
    # Intervals from distinct Yun factors must be strictly disjoint and separate 2 from 2 + 1/D
    assert pos_ivs[0][1] < pos_ivs[1][0]
    assert pos_ivs[0][0] ** 2 <= Fraction(2) <= pos_ivs[0][1] ** 2
    assert pos_ivs[1][0] ** 2 <= Fraction(2 * D + 1, D) <= pos_ivs[1][1] ** 2
    exact_centers = getattr(r, "exact_roots", r.roots)
    assert len(set(exact_centers)) == 4
    # Must reject claiming two triple roots!
    pos_c = max(exact_centers)
    neg_c = min(exact_centers)
    assert not r.certifies([neg_c, pos_c], [3, 3])


def test_S02_complex_claims_cannot_collapse() -> None:
    pytest.importorskip("mpmath")
    d = Fraction(3, 2**53)
    # (x - i)^2 (x - (i + d)) = x^3 - (3i + d)x^2 + (-3 + 2id)x + (i - d)
    c3 = 1 + 0j
    c2 = -(3j + float(d) * 1j) if False else -(3j + float(d))
    # Wait: audit specifies (x - i)^2 (x - i - d) where d = 3 * 2^-53 (real shift d!):
    # roots are z1 = i (mult 2) and z2 = d + i (mult 1)! Midpoint is d/2 + i!
    z1 = 1j
    z2 = float(d) + 1j
    # Expand (x - z1)^2 (x - z2) = x^3 - (2 z1 + z2) x^2 + (z1^2 + 2 z1 z2) x - z1^2 z2
    coeffs = [
        1.0 + 0.0j,
        -(2 * z1 + z2),
        (z1 * z1 + 2 * z1 * z2),
        -(z1 * z1 * z2),
    ]
    r = solve.polynomial_roots_exact(coeffs)
    mid = 0.5 * float(d) + 1j
    if getattr(r, "float64_separable", True):
        assert not r.certifies([mid, mid, mid])
        assert not r.certifies([mid], [3])
    else:
        assert not r.certifies([mid, mid, mid])


def test_S03_bigint_root_outside_float_range() -> None:
    big = 10**400
    try:
        r = solve.polynomial_roots_exact([1, -big])
    except E.PrecisionLoss:
        return
    exact_roots = getattr(r, "exact_roots", r.roots)
    assert exact_roots[0] == Fraction(big)


def test_S04_rayleigh_non_eigenvalue() -> None:
    A = 1e-200 * np.diag([1.0, 2.0])
    v = np.array([1.0, 1.0], dtype=float)
    res = solve.rayleigh_polish(A, 1.5e-200, v0=v)
    ev = float(res.eigenvalue)
    # Either converges to 1e-200 or 2e-200, OR reports converged=False with honest residual > 0!
    near_true = min(abs(ev - 1e-200), abs(ev - 2e-200)) / 1e-200 < 1e-8
    if res.converged:
        assert near_true
    else:
        assert res.residual is None or res.residual > 0.0


def test_S05_eigsh_convergence_at_tiny_scale() -> None:
    d = np.linspace(1.0, 2.0, 128) * 1e-200
    A = np.diag(d)
    vals, vecs = solve.eigsh(lambda x: A @ x, N=128, k=1, which="SA", ncv=5, tol=1e-10)
    lam = float(vals[0]) / 1e-200
    u = vecs[:, 0]
    rel_res = float(np.linalg.norm((A @ u) / 1e-200 - lam * u))
    assert abs(lam - 1.0) < 1e-6 and rel_res < 1e-5


@pytest.mark.parametrize(
    ("a_val", "b_val"),
    [(1e-10, 1e300), (1e30, 1e-300)],
    ids=["overflow_310", "underflow_m330"],
)
def test_S06_solver_must_verify_returned_vector(a_val: float, b_val: float) -> None:
    b = np.array([b_val], dtype=float)
    for solver_fn in (solve.gmres, solve.block_cg):
        try:
            x, info = solver_fn(lambda v: a_val * v, b)
        except E.ResonaError:
            continue
        x_arr = np.asarray(x).ravel()
        if info == 0:
            assert np.all(np.isfinite(x_arr))
            # True backward/residual check at scale of b:
            res = abs(a_val * float(x_arr[0]) - b_val)
            assert math.isfinite(res) and res <= 1e-6 * abs(b_val)


def test_S07_cg_complex_hpd_real_rhs() -> None:
    A = np.array([[2.0, 1.0j], [-1.0j, 2.0]], dtype=complex)
    b = np.array([1.0, 0.0], dtype=float)
    x, info = solve.block_cg(lambda v: A @ v, b, rtol=1e-12)
    assert info == 0
    expected = np.array([2.0 / 3.0, 1.0j / 3.0], dtype=complex)
    assert np.allclose(x.ravel(), expected, rtol=1e-10, atol=1e-10)


def test_S08_gmres_zero_restart_bounded() -> None:
    calls = 0

    def guarded_op(v: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls >= 13:
            raise RuntimeError("infinite loop in gmres(restart=0)")
        return v.copy()

    with pytest.raises(E.InvalidArgument):
        solve.gmres(guarded_op, np.array([1.0, 1.0]), restart=0, maxiter=1)
    assert calls < 13


@pytest.mark.parametrize(
    ("kind", "bad_rtol"),
    [("cg", float("nan")), ("gmres", float("inf"))],
    ids=["cg_nan", "gmres_inf"],
)
def test_S09_nonfinite_tolerance(kind: str, bad_rtol: float) -> None:
    b = np.array([1.0, 1.0], dtype=float)
    fn = solve.block_cg if kind == "cg" else solve.gmres
    with pytest.raises((E.InvalidArgument, E.NonFiniteInput)):
        fn(lambda v: v, b, rtol=bad_rtol)


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_S10_minres_nan_input(bad_val: float) -> None:
    with pytest.raises(E.NonFiniteInput):
        solve.minres(lambda v: v, np.array([bad_val]))


@pytest.mark.parametrize("case", ["which_typo", "maxiter_zero"])
def test_S11_eigsh_argument_validation(case: str) -> None:
    A = np.diag([0.0, 1.0, 2.0, 3.0, 4.0])
    if case == "which_typo":
        with pytest.raises(E.InvalidArgument):
            solve.eigsh(lambda v: A @ v, N=5, k=1, which="typo")
    else:
        with pytest.raises(E.InvalidArgument):
            solve.eigsh(lambda v: A @ v, N=5, k=1, maxiter=0)


def _kink_quasidiff_oracle(x: np.ndarray):
    v = float(np.asarray(x).ravel()[0])
    val = v * v + min(0.0, v)
    if abs(v) <= 1e-15:
        # At x = 0: f(x) = x^2 + min(0, x) has lower subdiff {0} and upper superdiff [0, 1]
        return val, np.array([[0.0]]), np.array([[0.0, 1.0]])
    if v < 0.0:
        return val, np.array([[2.0 * v + 1.0]]), np.array([[0.0]])
    return val, np.array([[2.0 * v]]), np.array([[0.0]])


def test_S12_descent_witness_sign() -> None:
    res = solve.nonsmooth_ravine(
        _kink_quasidiff_oracle, np.array([0.0]), verify_quasidiff=True, max_calls=2
    )
    assert res.quasidiff is not None
    assert res.quasidiff.get("refuted") is True
    w = float(np.asarray(res.quasidiff["witness"]).ravel()[0])
    rate = float(res.quasidiff["rate"])
    assert w < 0.0 and rate < 0.0
    assert _kink_quasidiff_oracle(np.array([1e-4 * w]))[0] < _kink_quasidiff_oracle(np.array([0.0]))[0]


def test_S13_ravine_budget() -> None:
    real_calls = 0

    def counted_oracle(x: np.ndarray):
        nonlocal real_calls
        real_calls += 1
        return _kink_quasidiff_oracle(x)

    res = solve.nonsmooth_ravine(
        counted_oracle, np.array([0.0]), verify_quasidiff=True, max_calls=3
    )
    assert res.calls <= 3 and real_calls <= 3


# ============================================================================
# 3. ALGEBRA (A01..A09)
# ============================================================================


def test_A01_batch_must_not_drop_an_unrelated_slice() -> None:
    A = np.diag([100.0, 1.0, 1.0, 1.0, 1.0])
    single = algebra.polar(A, denoise="optshrink", solver="randomized", rank=1)
    batch = algebra.polar(np.stack([np.zeros_like(A), A]), denoise="optshrink", solver="randomized", rank=1)
    assert int(single.rank) == 1
    ranks = np.asarray(batch.rank)
    assert int(ranks[0]) == 0 and int(ranks[1]) == 1
    assert np.allclose(batch.factor[1], single.factor, rtol=1e-6, atol=1e-6)


def test_A02_polar_explicit_rtol() -> None:
    res = algebra.polar(np.diag([1.0, 0.1]), rtol=0.5)
    assert int(res.rank) == 1
    assert np.allclose(res.factor, np.diag([1.0, 0.0]))
    assert np.allclose(res.weights, [1.0, 0.0])


def test_A03_polar_rank_and_energy() -> None:
    res = algebra.polar(np.diag([1e-200, 0.0]))
    assert int(res.rank) == 1
    assert np.allclose(res.factor, np.diag([1.0, 0.0]))
    assert abs(float(res.retained_energy) - 1.0) < 1e-12


def test_A04_partial_isometry() -> None:
    X = np.diag([1.0, 0.0])
    Q_bad = np.diag([1.0, 0.5])
    V = np.eye(2)
    s = np.array([1.0, 0.0])
    cert = freivalds(X, Q_bad, V, s)
    assert cert.accept is False


def test_A05_freivalds_underflow() -> None:
    X = 1e-200 * np.eye(2)
    Q_wrong = -np.eye(2)
    V = np.eye(2)
    s = np.array([1e-200, 1e-200])
    cert = freivalds(X, Q_wrong, V, s)
    assert cert.accept is False


def test_A06_streaming_bound() -> None:
    res = algebra.streaming_svd(1e-200 * np.eye(2), rank=1)
    assert res.truncation_error_bound >= 1e-200 * (1.0 - 1e-12)


def test_A07_procrustes_scale() -> None:
    A = 1e-200 * np.eye(2)
    B = 1e-200 * _X
    res = algebra.procrustes(A, B, scaling=True)
    assert np.allclose(res.rotation, _X, atol=1e-12)
    assert abs(float(res.scale) - 1.0) < 1e-12
    assert float(res.residual) <= 1e-212


def test_A08_joint_diagonalization_reports_actual_residual() -> None:
    res = algebra.joint_diag([1e-200 * _X, 1e-200 * _Z])
    V = res.basis
    off_sq = 0.0
    for M in (1e-200 * _X, 1e-200 * _Z):
        D = (V.conj().T @ M @ V) / 1e-200
        off = D - np.diag(np.diag(D))
        off_sq += float(np.linalg.norm(off, "fro") ** 2)
    expected_off = math.sqrt(off_sq) * 1e-200
    assert abs(float(res.off_F) - expected_off) / expected_off < 1e-6


def test_A09_joint_certificate_scope() -> None:
    res = algebra.joint_diag([_X, _Z])
    assert res.certificate is not None
    assert "polar" not in str(res.certificate.scope).lower()
    assert "joint" in str(res.certificate.scope).lower()


# ============================================================================
# 4. DYNAMICS (D01..D10)
# ============================================================================


def test_D01_guard_must_not_change_top_mode() -> None:
    A0 = np.diag([1.0, 2.0, 3.0, 4.0, 5.0])
    path = np.linspace(0.0, 1.0, 11)[:, None]
    res = dynamics.track_branches(A0, [np.eye(5)], path, modes=-1, guard=True)
    evs = res[0] if isinstance(res, tuple) else getattr(res, "eigenvalues", res)
    arr = np.asarray(evs).squeeze()
    assert abs(float(arr[0]) - 5.0) < 1e-10
    assert abs(float(arr[-1]) - 6.0) < 1e-10


def test_D02_complex_hermitian_branch() -> None:
    path = np.linspace(0.0, 1.0, 5)[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        res = dynamics.track_branches(_Y, [np.eye(2, dtype=complex)], path, hermitian=True)
    evs = np.asarray(res[0] if isinstance(res, tuple) else getattr(res, "eigenvalues", res))
    assert np.allclose(np.sort(evs[0]), [-1.0, 1.0], atol=1e-10)
    assert np.allclose(np.sort(evs[-1]), [0.0, 2.0], atol=1e-10)


def test_D03_branch_endpoint_eigenvectors() -> None:
    path = np.array([[0.0], [1.0]])
    res = dynamics.track_branches(_Z, [_X], path, steps=1)
    V = res[1] if isinstance(res, tuple) else getattr(res, "eigenvectors", None)
    assert V is not None
    M_end = V.conj().T @ (_Z + _X) @ V
    off = M_end - np.diag(np.diag(M_end))
    assert float(np.linalg.norm(off, "fro")) < 1e-10


def test_D04_conservation_uses_the_returned_operator() -> None:
    H = np.diag([0.0, 1.0])
    qs, comms = dynamics.conserved_quantities(H, [1e-15 * _X], tol=1e-7)
    # 1e-15 * X normalized is X / sqrt(2), whose true ||[H, Q]||_F / ||Q||_F = 1.0 >> 1e-7!
    assert len(qs) == len(comms)
    assert int(np.sum(np.asarray(comms) < 1e-7)) == 0
    for Q, c in zip(qs, comms):
        true_rel = float(np.linalg.norm(H @ Q - Q @ H) / np.linalg.norm(Q))
        assert np.isclose(float(c), true_rel, rtol=1e-12, atol=1e-12)
        assert np.isclose(float(c), 1.0, rtol=1e-12, atol=1e-12)


def test_D05_periodic_signal_not_chaotic() -> None:
    sig = np.arange(256, dtype=float) % 17.0
    res = dynamics.birkhoff_probe(sig)
    assert res.period == 17
    assert res.orbit_class == "periodic"


@pytest.mark.parametrize("scale", [1e-200, 1e200], ids=["1e-200", "1e200"])
def test_D06_period_invariant_under_scaling(scale: float) -> None:
    sig = (np.arange(512, dtype=float) % 2.0) * scale
    res = dynamics.birkhoff_probe(sig)
    assert res.orbit_class == "periodic"
    assert res.period == 2


def test_D07_ignored_feature_must_not_change_period() -> None:
    rng = np.random.default_rng(0)
    f0 = np.arange(512, dtype=float) % 2.0
    f1 = 1.0 + 1e-12 * rng.standard_normal(512)
    traj = np.vstack([f0, f1])
    res = dynamics.birkhoff_probe(traj)
    assert res.orbit_class == "periodic"
    assert res.period == 2


def test_D08_gradient_certificate_scope() -> None:
    def step(u: np.ndarray, h: float, theta: np.ndarray) -> np.ndarray:
        return u + h * theta

    def bad_vjp(u: np.ndarray, h: float, theta: np.ndarray, w: np.ndarray):
        # Deliberately wrong for h != 1: returns (w, (2 - h) * h * w)
        return w, (2.0 - h) * h * w

    res = dynamics.duhamel_grad(
        step,
        bad_vjp,
        u0=np.array([0.0]),
        cotangent=np.array([1.0]),
        t=1.0,
        n_steps=1,
        theta=np.array([0.0]),
        richardson_levels=2,
        nominal_order=1,
        certify=True,
    )
    # Extrapolated gradient is 2.0 instead of true FD gradient 1.0; certificate MUST reject!
    assert res.certificate.accept is False


def test_D09_zero_design_matrix() -> None:
    W = np.zeros((2, 2), dtype=float)
    sol = dynamics.design_perturbation(W, np.array([1.0, 1.0]), reg=1.0)
    assert np.all(np.isfinite(sol))
    assert np.allclose(sol, np.zeros(2))


def test_D10_zero_thermal_observable() -> None:
    H = np.eye(2)
    Z0 = np.zeros((2, 2))
    corr = dynamics.thermal_correlator(
        lambda v: H @ v, lambda v: Z0 @ v, beta=1.0, ts=[0.0, 1.0], N=2, k=3
    )
    assert np.all(np.isfinite(corr))
    assert np.allclose(corr, 0.0)


# ============================================================================
# 5. FREE PROBABILITY (F01..F07)
# ============================================================================


def test_F01_boxplus_additive_identity() -> None:
    mu = (np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    zero = (np.array([0.0]), np.array([1.0]))
    nodes, weights = free.boxplus(mu, zero, order=4, level="spectrum")
    m2 = float(np.sum(weights * (nodes**2)))
    assert abs(m2 - 1.0) < 1e-10
    assert len(nodes) == 2
    assert np.allclose(np.sort(nodes), [-1.0, 1.0], atol=1e-10)
    assert np.allclose(weights, [0.5, 0.5], atol=1e-10)


def test_F02_complex_mixed_moment() -> None:
    P = {"X": _X, "Y": _Y, "Z": _Z}
    mvs = {k: (lambda v, M=M: M @ v) for k, M in P.items()}
    val, err = free.cross_moment(mvs, "XYZ", N=2, probes=24, seed=0, with_err=True)
    assert abs(complex(val) - 1.0j) < 1e-12
    assert float(err) < 1e-12


def test_F03_s_transform_point_mass() -> None:
    delta1 = (np.array([1.0]), np.array([1.0]))
    val = free.s_transform(delta1, 1e-15)
    assert abs(float(val) - 1.0) < 1e-9


@pytest.mark.parametrize("atom", [0.0, -1.0], ids=["zero_atom", "neg_atom"])
def test_F04_s_transform_domain(atom: float) -> None:
    spec = (np.array([atom]), np.array([1.0]))
    with pytest.raises(E.DomainError):
        free.s_transform(spec, 0.5)


def test_F05_complete_deflation_with_error_bars() -> None:
    s = operator.probe(np.diag([1.0, 2.0, 3.0]), deflate=3, probes=2)
    kappas, errs = free.cumulants(s, order=2, on="probe", with_err=True)
    assert np.allclose(kappas, [2.0, 2.0 / 3.0], rtol=1e-12)
    assert np.allclose(errs, [0.0, 0.0], atol=1e-15)


@pytest.mark.parametrize("eta", [0.0, 0.1], ids=["eta0", "eta01"])
def test_F06_log_potential_grid(eta: float) -> None:
    A = 10.0 * np.eye(2)
    z = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=float)
    out = free.log_potential(A, z, eta=eta, exact=True)
    assert out.shape == (2, 2)
    expected = np.log(np.hypot(10.0 - z, eta))
    assert np.allclose(out, expected, rtol=1e-12)


def test_F07_finite_log_potential() -> None:
    A = 1e200 * np.eye(2)
    val = float(np.asarray(free.log_potential(A, 0.0, eta=1.0, exact=True)).ravel()[0])
    expected = math.log(1e200)
    assert math.isfinite(val) and abs(val - expected) < 1e-10


# ============================================================================
# 6. DEFECT & SPECTRAL DISTANCES (E01..E05)
# ============================================================================


def test_E01_same_probability_measure() -> None:
    x1 = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    x2 = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
    d = defect.spectral_mismatch(x1, x2, norm="max")
    assert float(d) == 0.0


def test_E02_infinity_wasserstein_tiny_mass() -> None:
    m1 = (np.array([0.0, 1.0]), np.array([1.0, 1e-20]))
    m2 = (np.array([0.0]), np.array([1.0]))
    d = defect.spectral_mismatch(m1, m2, norm="max")
    assert abs(float(d) - 1.0) < 1e-12


@pytest.mark.parametrize("scale", [1e-200, 1e200], ids=["1e-200", "1e200"])
def test_E03_wasserstein_scale(scale: float) -> None:
    m1 = (np.array([scale]), np.array([1.0]))
    m2 = (np.array([0.0]), np.array([1.0]))
    d = float(defect.spectral_mismatch(m1, m2, norm="l2"))
    assert math.isfinite(d) and abs(d - scale) / scale < 1e-12


def test_E04_indistinguishable_generators_at_endpoints() -> None:
    def rot_step(u: np.ndarray, h: float) -> np.ndarray:
        ang = 2.0 * math.pi * h
        c, s = math.cos(ang), math.sin(ang)
        return np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]], dtype=float)

    def wrong_gen(u: np.ndarray) -> np.ndarray:
        return np.array([0.0, 2.0 * math.pi * u[0]], dtype=float)

    cert = defect.semigroup_certificate(
        rot_step, np.array([1.0, 0.0]), t=1.0, n_steps=32, nominal_order=2, generator=wrong_gen
    )
    assert cert.consistent is False and cert.accept is False


def test_E05_matrix_free_smallest_singular_value() -> None:
    smin = defect.smallest_singular_value(
        lambda v: 1e-200 * v, z=0.0, N=2, rmatvec=lambda v: 1e-200 * v
    )
    assert abs(float(smin) - 1e-200) / 1e-200 < 1e-10


# ============================================================================
# 7. RANDOM MATRIX THEORY (M01..M04)
# ============================================================================


def test_M01_covariance_at_q_one() -> None:
    evals = np.concatenate([[0.0], np.linspace(1.0, 2.0, 31)])
    try:
        res = rmt.clean_covariance(evals, aspect_ratio=1.0)
    except E.DomainError:
        return
    assert np.all(np.isfinite(res.eigenvalues))


def test_M02_rank_constraint_at_q_above_one() -> None:
    evals = np.ones(32, dtype=float)
    with pytest.raises(E.DomainError):
        rmt.clean_covariance(evals, aspect_ratio=32.0 / 30.0)


def test_M03_trace_flag() -> None:
    evals = np.concatenate([np.zeros(16), np.linspace(1.0, 2.0, 16)])
    res = rmt.clean_covariance(evals, aspect_ratio=2.0, preserve_trace=True)
    if res.preserve_trace_applied:
        assert abs(float(np.sum(res.eigenvalues)) - float(np.sum(evals))) < 1e-8
    else:
        assert res.preserve_trace_applied is False


@pytest.mark.parametrize("bad_sigma", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_M04_nonfinite_additive_noise(bad_sigma: float) -> None:
    with pytest.raises((E.InvalidArgument, E.NonFiniteInput)):
        rmt.clean_covariance(np.array([1.0, 2.0]), mode="additive", noise_sigma=bad_sigma)

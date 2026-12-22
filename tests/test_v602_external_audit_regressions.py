"""6.0.2: structural laws closing the external technical audit of 6.0.1 (e0d166f).

Every reproducer from the audit is locked together with the universal algebraic or
numerical invariant it exposed:

L1  DTYPE PROMOTION BEFORE REDUCTIONS.  Narrow integer, unsigned, boolean and half-
    precision vectors promote to float64 / complex128 before any inner product, norm
    or Krylov recurrence can overflow.

L2  ROUNDOFF-ENCLOSED GAUSS-RADAU BRACKETS.  quadform(..., certified=True) and
    trace(..., certified=True) shift the Jacobi projection by the backward-error
    bound ||delta A||_2 <= delta (Lowner monotonicity for inv/log/sqrt, Duhamel for
    exp), accept exact support endpoints (a == lambda_min, b == lambda_max), handle
    early invariant-subspace breakdown at any m >= 1, and raise PrecisionLoss when
    working float64 precision cannot separate the support bound from a singularity.

L3  DEFECTIVE / JORDAN ARNOLDI ACTIONS.  apply(..., hermitian=False) evaluates
    f(H_m) e_1 through [13/13] Pade scaling-and-squaring for exponentials and
    unitary complex Schur + clustered Taylor-FFT + block Parlett recurrence when
    eigenvectors of H_m are ill-conditioned, preserving derivative jets on Jordan
    blocks of arbitrary order.

L4  MATVEC ALIASING IMMUNITY.  A user matvec returning a view of its input (such as
    lambda x: x) never corrupts the Krylov basis during orthogonalisation.

L5  STRICT INTEGER MULTIPLICITY VERIFICATION.  RootsResult.certifies rejects floats,
    booleans and non-positive multiplicities instead of truncating them via int cast.

L6  COMPLEX FUNCTIONALS & SCALE-INVARIANT EFFECTIVE RANK.  quadform and trace
    preserve complex scalar outputs without ComplexWarning; effective_rank is
    invariant under A -> c A across [1e-250, 1e+250] and reads 0.0 on A = 0.

L7  BOUNDARY FRACTIONAL POWERS.  fractional_power evaluates exponents near 0 and 1
    (e.g. 0.001 .. 0.999) without exp(y) overflow via exact sinc-lattice geometric
    tail summation.

L8  BATCH SLICE INDEPENDENCE & BOUNDED STREAMING MEMORY.  rmt.clean_covariance checks
    Hermiticity against each slice's own norm; algebra.streaming_svd chunks wide
    matrices and blocks to O(m*(rank + oversample)) working columns.

L9  LINEARITY AT ZERO AND SUB-1E-15 SCALES, UNIFIED ERRORS & CERTIFICATE TAXONOMY.
    f(A)*0 = 0 (including zero columns in blocks), f(A)(alpha v) = alpha f(A)v down
    to 1e-200, condition(polish=True) refines edges through _core._krylov, probe
    accepts k / certified aliases with ResonaError conflict guards, and every
    certificate exposes uniform epistemic attributes.
"""
from __future__ import annotations

import warnings
import numpy as np
import pytest

import resona
from resona import algebra, operator, rmt, solve
from resona._core import errors as E


# ----------------------------------------------------------------------------- L1: dtype policy
@pytest.mark.parametrize("dt", [np.int8, np.int16, np.int32, np.uint8, np.float16])
def test_l1_narrow_dtypes_do_not_overflow_before_promotion(dt):
    A = np.diag([1.0, 2.0, 4.0])
    v = np.full(3, 10, dtype=dt)
    lo, hi = resona.quadform(A, "inv", v, certified=True, support=(0.5, None))
    assert lo <= 175.0 <= hi
    assert resona.quadform(A, "inv", v) == pytest.approx(175.0, rel=1e-12)
    y = resona.apply(A, lambda x: 1.0 / x, v)
    assert np.allclose(y, [10.0, 5.0, 2.5], rtol=1e-12)


# ----------------------------------------------------------------------------- L2: Gauss-Radau roundoff & endpoints
@pytest.mark.parametrize("k_exp", range(1, 17))
def test_l2_stiff_diagonal_quadform_never_emits_false_certificate(k_exp):
    eps_val = 10.0 ** (-k_exp)
    A = np.diag([eps_val, 1.0, 2.0])
    v = np.ones(3)
    exact = (1.0 / eps_val) + 1.5
    try:
        lo, hi = resona.quadform(A, "inv", v, certified=True, support=(0.5 * eps_val, None))
    except E.PrecisionLoss:
        assert k_exp >= 13
        return
    assert lo <= exact <= hi, f"k={k_exp}: exact={exact!r} not in ({lo!r}, {hi!r})"


@pytest.mark.parametrize("fam,sup,exact_fn", [
    ("inv", (1.0, None), lambda d: float(np.sum(1.0 / d))),
    ("log", (1.0, None), lambda d: float(np.sum(np.log(d)))),
    ("sqrt", (1.0, None), lambda d: float(np.sum(np.sqrt(d)))),
    ("exp", (None, 4.0), lambda d: float(np.sum(np.exp(d)))),
])
def test_l2_exact_support_endpoint_and_identity_breakdown(fam, sup, exact_fn):
    d = np.array([1.0, 2.0, 4.0])
    A = np.diag(d)
    v = np.ones(3)
    lo, hi = resona.quadform(A, fam, v, certified=True, support=sup)
    assert lo <= exact_fn(d) <= hi

    # Identity matrix terminates Lanczos at m = 1 (early invariant-subspace breakdown)
    sup_id = (1.0, None) if fam != "exp" else (None, 1.0)
    exact_id = 4.0 * exact_fn(np.array([1.0]))
    q_lo, q_hi = resona.quadform(np.eye(4), fam, np.ones(4), certified=True, support=sup_id)
    assert q_lo <= exact_id <= q_hi and (q_hi - q_lo) <= 1e-11 * max(1.0, abs(exact_id))
    t_lo, t_hi = resona.probe(np.eye(4)).trace(fam, certified=True, support=sup_id)
    assert t_lo <= exact_id <= t_hi and (t_hi - t_lo) <= 1e-9 * max(1.0, abs(exact_id))


# ----------------------------------------------------------------------------- L3: Arnoldi on Jordan blocks
def test_l3_arnoldi_jordan_2x2_and_4x4_derivative_jets():
    J2 = np.array([[1.0, 1.0], [0.0, 1.0]])
    v2 = np.array([0.0, 1.0])
    assert np.allclose(resona.apply(J2, lambda x: x, v2, hermitian=False), [1.0, 1.0], atol=1e-12)
    assert np.allclose(resona.apply(J2, lambda x: x ** 2, v2, hermitian=False), [2.0, 1.0], atol=1e-12)
    assert np.allclose(resona.apply(J2, np.exp, v2, hermitian=False), [np.e, np.e], atol=1e-12)
    assert np.allclose(resona.apply(J2, ("exp", 1.0), v2, hermitian=False), [np.e, np.e], atol=1e-12)

    # Multi-cluster defective matrix: J_3(2.0) (+) J_2(-1.0)
    J3 = np.array([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 2.0]])
    J2m = np.array([[-1.0, 1.0], [0.0, -1.0]])
    M = np.block([[J3, np.zeros((3, 2))], [np.zeros((2, 3)), J2m]])
    rng = np.random.default_rng(17)
    P = np.eye(5) + 0.2 * rng.standard_normal((5, 5))
    A = P @ M @ np.linalg.inv(P)
    v = rng.standard_normal(5)
    # Compare against exact polynomial p(x) = x^4 - 3x^2 + 2x and matrix exponential
    want_poly = (A @ A @ A @ A - 3.0 * (A @ A) + 2.0 * A) @ v
    got_poly = resona.apply(A, lambda x: x ** 4 - 3.0 * x ** 2 + 2.0 * x, v, k=5, hermitian=False)
    assert np.allclose(got_poly, want_poly, atol=1e-10)

    # Exact exp(M) on Jordan blocks
    e2, em1 = np.exp(2.0), np.exp(-1.0)
    expM = np.block([
        [np.array([[e2, e2, 0.5 * e2], [0.0, e2, e2], [0.0, 0.0, e2]]), np.zeros((3, 2))],
        [np.zeros((2, 3)), np.array([[em1, em1], [0.0, em1]])],
    ])
    want_exp = P @ expM @ np.linalg.solve(P, v)
    got_exp = resona.apply(A, np.exp, v, k=5, hermitian=False)
    assert np.allclose(got_exp, want_exp, atol=1e-11)


# ----------------------------------------------------------------------------- L4: Matvec aliasing immunity
@pytest.mark.parametrize("herm", [False, True])
def test_l4_aliasing_matvec_matches_copying_matvec(herm):
    v = np.array([1.0, 2.0, 3.0])
    y_view = resona.apply(lambda x: x, np.exp, v, hermitian=herm)
    y_copy = resona.apply(lambda x: x.copy(), np.exp, v, hermitian=herm)
    assert np.allclose(y_view, np.e * v, atol=1e-13)
    assert np.allclose(y_view, y_copy, atol=1e-14)


# ----------------------------------------------------------------------------- L5: Strict integer multiplicities
def test_l5_roots_certifies_rejects_non_integer_and_boolean_multiplicities():
    r = solve.polynomial_roots_exact([1, -7, 16, -12])   # (x - 2)^2 (x - 3)
    assert r.certifies([2, 3], [2, 1]) is True
    assert r.certifies([2, 3], np.array([2, 1], dtype=np.int64)) is True
    for bad_mult in ([2.9, 1.1], [2.0, 1.0], [True, True], [2, 0], [2, -1], ["2", "1"]):
        assert r.certifies([2, 3], bad_mult) is False


# ----------------------------------------------------------------------------- L6: Complex reads & scale invariance
def test_l6_complex_quadform_and_trace_preserve_imaginary_part():
    A = np.diag([1.0, 2.0, 4.0])
    v = np.ones(3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        qf = resona.quadform(A, lambda x: (2.0 + 1j) * x, v)
        spec = operator.HermitianSpectrum([1.0, 2.0, 4.0], [1 / 3, 1 / 3, 1 / 3], N=3)
        tr = spec.trace(lambda x: 1j * x)
        s = resona.probe(A)
        tr_slq, se = s.trace(lambda x: 1j * x, with_err=True)
    assert qf == pytest.approx(14.0 + 7.0j, rel=1e-13)
    assert tr == pytest.approx(7.0j, rel=1e-13)
    assert np.iscomplexobj(tr_slq) and abs(tr_slq - 7.0j) <= 4.5 * se + 1e-10


@pytest.mark.parametrize("scale", [1e-250, 1e-170, 1e-30, 1.0, 1e30, 1e170, 1e250])
def test_l6_effective_rank_scale_invariance_and_zero_operator(scale):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = resona.probe(scale * np.diag([1.0, 2.0, 3.0, 4.0]), seed=0)
        s0 = resona.probe(np.diag([1.0, 2.0, 3.0, 4.0]), seed=0)
        er, se = s.effective_rank(with_err=True)
        er0, _ = s0.effective_rank(with_err=True)
    assert er == pytest.approx(er0, rel=1e-12)
    assert np.isfinite(se)
    assert resona.probe(np.zeros((4, 4))).effective_rank() == 0.0


# ----------------------------------------------------------------------------- L7: Fractional power boundary exponents
@pytest.mark.parametrize("beta", [0.002, 0.01, 0.02, 0.98, 0.99, 0.999])
def test_l7_fractional_power_near_zero_and_one(beta):
    A = np.diag([1.0, 3.0, 9.0])
    v = np.array([1.0, -2.0, 0.5])
    r = operator.fractional_power(A, beta, v, rtol=1e-8)
    assert r.accept is True
    assert np.allclose(r.y, (np.array([1.0, 3.0, 9.0]) ** beta) * v, rtol=1e-7)
    r_id = operator.fractional_power(np.eye(2), beta, np.ones(2))
    assert r_id.accept is True and np.allclose(r_id.y, np.ones(2), atol=1e-9)


# ----------------------------------------------------------------------------- L8: Batch independence & streaming_svd
def test_l8_clean_covariance_per_slice_hermiticity():
    B_asym = np.array([[2.0, 1.0], [0.0, 2.0]])
    with pytest.raises(E.ShapeError):
        rmt.clean_covariance(B_asym, 0.5)
    with pytest.raises(E.ShapeError):
        rmt.clean_covariance(np.stack([B_asym, 1e12 * np.eye(2)]), 0.5)
    with pytest.raises(E.ShapeError):
        rmt.clean_covariance(np.stack([1e12 * np.eye(2), 1e-9 * B_asym]), 0.5)


def test_l8_streaming_svd_chunks_wide_arrays_automatically():
    rng = np.random.default_rng(101)
    U0, _ = np.linalg.qr(rng.standard_normal((32, 4)))
    V0, _ = np.linalg.qr(rng.standard_normal((500, 4)))
    sv = np.array([8.0, 5.0, 3.0, 1.5])
    X = (U0 * sv) @ V0.T
    r = algebra.streaming_svd(X, rank=4, oversample=4)
    assert r._max_chunk_cols <= 64
    assert np.allclose(r.singular_values, sv, rtol=1e-12)
    assert np.allclose(r.value @ (r.value.T @ X), X, atol=1e-11)


# ----------------------------------------------------------------------------- L9: Zero/tiny vectors, polish, aliases, taxonomy
def test_l9_zero_and_tiny_vectors_preserve_linearity():
    A = np.diag([1.0, 2.0, 3.0])
    V = np.column_stack([np.ones(3), np.zeros(3), -2.0 * np.ones(3)])
    Y = resona.apply(A, np.exp, V)
    exp_d = np.exp([1.0, 2.0, 3.0])
    assert np.allclose(Y[:, 0], exp_d)
    assert np.array_equal(Y[:, 1], np.zeros(3))
    assert np.allclose(Y[:, 2], -2.0 * exp_d)

    for alpha in (0.0, 1e-200, 1e-16, 1e-8, 1e8, 1e120):
        v = alpha * np.array([1.0, -0.5, 2.0])
        y = resona.apply(A, np.exp, v)
        assert np.allclose(y, exp_d * v, rtol=1e-12, atol=0.0)


def test_l9_condition_polish_and_probe_aliases_and_certificate_taxonomy():
    A = np.diag([0.25, 1.0, 4.0])
    s = resona.probe(A, k=16, certified=True)
    assert s.condition(polish=True) == pytest.approx(16.0, rel=1e-11)
    with pytest.raises(E.InvalidArgument):
        resona.probe(A, k=8, krylov_dim=16)
    with pytest.raises(E.InvalidArgument):
        resona.probe(A, certify=True, certified=False)
    with pytest.raises(E.InvalidArgument):
        resona.probe(A, nonexistent_kwarg=1)

    p = algebra.polar(np.eye(4))
    _, cc = resona.apply(A, ("exp", -0.2j), np.ones(3), engine="chebyshev")
    fp = operator.fractional_power(A, 0.5, np.ones(3))
    zr = operator.z_resolvent(lambda u, dt: np.exp(-dt) * u, 1.0, np.ones(3), 0.05, rtol=1e-8)
    for cert in (s.krylov_cert, p.certificate, cc, fp.certificate, zr.certificate):
        assert cert.accept is True and cert.certified is True
        assert isinstance(cert.kind, str) and len(cert.kind) > 0
        assert isinstance(cert.assumptions, tuple)
        assert isinstance(cert.roundoff_accounted, bool)
        assert isinstance(cert.scope, str)


# ----------------------------------------------------------------------------- Property-based random invariant sweep
def test_property_apply_identity_and_homogeneity_random_sweep():
    rng = np.random.default_rng(20260602)
    for trial in range(12):
        n = int(rng.integers(2, 14))
        if trial % 3 == 0:
            # Defective random similarity transform of Jordan blocks
            J = np.diag(rng.uniform(-2.0, 2.0, n)) + np.diag(rng.integers(0, 2, n - 1).astype(float), 1)
            P = np.eye(n) + 0.15 * rng.standard_normal((n, n))
            A = P @ J @ np.linalg.inv(P)
            herm = False
        elif trial % 3 == 1:
            A = rng.standard_normal((n, n)) / np.sqrt(n)
            herm = False
        else:
            G = rng.standard_normal((n, n))
            A = 0.5 * (G + G.T)
            herm = True
        v = rng.standard_normal(n)
        scale = 10.0 ** float(rng.uniform(-180, 120))
        # Property 1: f(x) = x reproduces A @ v
        y_id = resona.apply(A, lambda x: x, v, k=n, hermitian=herm)
        assert np.allclose(y_id, A @ v, rtol=1e-9, atol=1e-10 * np.linalg.norm(A @ v))
        # Property 2: Linearity f(A)(scale * v) == scale * f(A)v
        y1 = resona.apply(A, np.exp, v, k=n, hermitian=herm)
        y2 = resona.apply(A, np.exp, scale * v, k=n, hermitian=herm)
        assert np.allclose(y2, scale * y1, rtol=1e-10, atol=0.0)

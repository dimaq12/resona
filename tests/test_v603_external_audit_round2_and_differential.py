"""6.0.3: structural laws closing the Round-2 mathematical audit of 6.0.2 (a52a16b),
plus differential verification against SciPy and high-precision arithmetic.

R1  DEFLATION RANK & MEASURE MASS INVARIANCE.  operator.probe(..., deflate=K) harvests
    all K orthonormal eigenvectors even on maximally degenerate / scalar operators
    (e.g. np.eye(5), deflate=2), normalises complement mass by the actual deflated rank,
    and certifies Tr(I_5^{-1}) = 5 inside (lo, hi).
R2  FAIL-CLOSED FREIVALDS & PARTIAL-ISOMETRY WITNESS.  freivalds rejects NaN/Inf,
    incomplete subspace witnesses (rank-1 V on rank-2 I_2), and non-isometric factors
    (2*I_2 with 0.5*I_2), while accepting genuine and denoised polar decompositions.
R3  VERIFIED TRUE RESIDUAL IN GMRES & BLOCK_CG.  solve.gmres and solve.block_cg never
    report convergence (info == 0 / n_unconverged == 0) unless the true residual
    ||b - A x|| meets the requested tolerance; stagnation at the backward-error floor
    reports info == 2.
R4  EXTREME-SCALE LINEAR SOLVERS (10^{-250} .. 10^{+250}) & NAN FAIL-CLOSED.  Exact
    power-of-two scaling keeps solve.gmres and solve.block_cg accurate across the IEEE
    754 range and raises NonFiniteInput on NaN operator outputs.
R5  STERBENZ SHIFT-CANCELLATION IN CHEBYSHEV PROPAGATION.  Explicit matrices pre-shift
    B = A - c*I (exact by Sterbenz's lemma when |c| >= 3*r), achieving ~10^{-16} accuracy
    on 1e12*I_2 + sigma_x; black-box callables account for (|c| + r)/r shift cancellation
    in rounding_bound and refuse false acceptance when cancellation exceeds tolerance.
R6  NON-DYADIC SEMIGROUP ANTI-ALIASING.  defect.semigroup_certificate probes an
    irrational golden-ratio step split S((1-phi)h_4) S(phi h_4) u vs S(h_4) u, rejecting
    schemes whose errors vanish only on the dyadic grid {h, h/2, h/4}.
R7  HIDDEN-SPIKE ENVELOPE & BREAKDOWN HONESTY.  Early Lanczos breakdown at m < N never
    claims zero miss probability on the full space; Bhatia-Davis trace/Frobenius envelope
    deterministically catches spikes orthogonal to every fixed probe on explicit matrices.
R8  EXACT RATIONAL POLYNOMIAL ROOTS BEYOND 2^53.  When distinct roots lie closer than
    1 float64 ULP (such as 2^53 and 2^53 + 1), solve.polynomial_roots_exact preserves
    exact Fraction roots and disjoint Fraction isolating intervals so r.certifies(r.roots)
    holds while collapsed duplicate floats are rejected.
R9  PSEUDOSPECTRAL COMPONENT RADIUS INVARIANCE.  defect.pseudospectral_radius measures
    the connected component around z0 (via Byers' 2N x 2N pencil for matrices and Weyl's
    1-Lipschitz march for callables), invariant to arbitrary search-box limits r_max.
R10 DIFFERENTIAL VERIFICATION & FOUR-TIER EPISTEMICS.  Differential tests against
    scipy.linalg and 50-digit mpmath / exact Fraction references, plus explicit tier
    separation ('proven_enclosure' vs 'a_posteriori_estimate').
"""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import pytest

import resona
from resona import algebra, defect, dynamics, operator, solve
from resona._core import errors as E
from resona._core._freivalds import freivalds, freivalds_identity


# --------------------------------------------------------------------------- R1: Deflation
@pytest.mark.parametrize("n,k_def", [(5, 1), (5, 2), (5, 4), (5, 5), (8, 3), (12, 6)])
def test_r1_identity_and_degenerate_deflation_exact_trace_and_bracket(n, k_def):
    s = operator.probe(np.eye(n), deflate=k_def, krylov_dim=min(n, 5), probes=2)
    assert abs(float(np.sum(s.weights)) - 1.0) <= 1e-12
    assert s.trace("inv") == pytest.approx(float(n), rel=1e-12, abs=1e-12)
    assert s.krylov_cert.certified
    lo, hi = s.trace("inv", certified=True, support=(1.0, None))
    assert lo <= float(n) <= hi
    assert hi - lo <= 1e-8 * n


def test_r1_clustered_degenerate_blocks_deflation():
    # Spectrum with high multiplicity at top AND interior: {1 (x4), 5 (x3), 10 (x3)}
    rng = np.random.default_rng(17)
    Q, _ = np.linalg.qr(rng.standard_normal((10, 10)))
    lam = np.array([1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 10.0, 10.0, 10.0])
    A = (Q * lam) @ Q.T
    A = 0.5 * (A + A.T)
    tr_true = float(np.sum(1.0 / lam))
    for k_def in (2, 3, 5, 6, 10):
        s = operator.probe(A, deflate=k_def, krylov_dim=10, probes=32)
        assert abs(float(np.sum(s.weights)) - 1.0) <= 1e-11
        lo, hi = s.trace("inv", certified=True, support=(0.5, None))
        est, se = s.trace("inv", with_err=True)
        # trace_certified brackets the K-truncation error of the converged SLQ probes
        assert lo <= est <= hi
        if k_def in (6, 10):
            # Complement is isotropic {1 (x4)} or empty: zero Monte-Carlo scatter, so true trace is enclosed
            assert lo <= tr_true <= hi
            assert hi - lo <= 1e-8
        else:
            assert abs(est - tr_true) <= max(4.0 * se, 1e-8)

    with pytest.raises(E.InvalidArgument):
        operator.probe(np.eye(4), deflate=5)


# --------------------------------------------------------------------------- R2: Freivalds
def test_r2_freivalds_fail_closed_nan_inf_partial_and_nonisometric():
    assert not freivalds(np.eye(2), np.full((2, 2), np.nan), np.eye(2), np.ones(2)).accept
    assert not freivalds(np.eye(2), np.full((2, 2), np.inf), np.eye(2), np.ones(2)).accept
    assert not freivalds(np.eye(2), np.eye(2), np.eye(2), np.array([1.0, np.nan])).accept
    assert not freivalds(np.eye(2), np.eye(2), np.full((2, 2), np.nan), np.ones(2)).accept
    assert math.isinf(
        freivalds_identity(lambda r: np.full_like(r, np.nan), lambda r: r, 3, inner=3)
    )
    # Incomplete rank-1 witness on rank-2 identity must fail full-space identity
    c_part = freivalds(np.eye(2), np.diag([1.0, 0.0]), np.array([[1.0], [0.0]]), np.array([1.0]))
    assert not c_part.accept and c_part.ratios["identity"] > 1.0
    # Scaled non-isometric factor 2*I with P = 0.5*I satisfies Q*P = I, but Q is not a partial isometry
    c_noniso = freivalds(np.eye(2), 2.0 * np.eye(2), np.eye(2), np.ones(2) / 2.0)
    assert not c_noniso.accept and c_noniso.ratios["orthogonality"] > 1.0
    c_half = freivalds(np.eye(2), 0.5 * np.eye(2), np.eye(2), 2.0 * np.ones(2))
    assert not c_half.accept and c_half.ratios["orthogonality"] > 1.0
    # Valid polar witness still passes with the locked three ratio keys
    c_ok = freivalds(np.eye(2), np.eye(2), np.eye(2), np.ones(2))
    assert c_ok.accept and set(c_ok.ratios) == {"psd", "orthogonality", "identity"}


# --------------------------------------------------------------------------- R3 & R4: GMRES & Block CG
def test_r3_gmres_verifies_true_residual_before_claiming_zero():
    A = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-10]])
    b = np.array([1.0, 0.0])
    x, info = solve.gmres(lambda v: A @ v, b, rtol=1e-12)
    true_rel = float(np.linalg.norm(A @ x - b) / np.linalg.norm(b))
    if info == 0:
        assert true_rel <= 1e-12
    else:
        assert info == 2 and true_rel < 1e-4
    # At attainable tolerance rtol=1e-5, gmres converges and verifies true residual
    x_ok, info_ok = solve.gmres(lambda v: A @ v, b, rtol=1e-5)
    assert info_ok == 0 and np.linalg.norm(A @ x_ok - b) <= 1e-5 * np.linalg.norm(b)


@pytest.mark.parametrize("scale", [1e-250, 1e-200, 1e-100, 1.0, 1e100, 1e200, 1e250])
def test_r4_cg_and_gmres_scale_invariance(scale):
    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    b0 = np.array([1.0, 2.0])
    b = b0 * scale
    x_ref = np.linalg.solve(A, b0)

    x_cg, u_cg = solve.block_cg(lambda v: A @ v, b, rtol=1e-11)
    assert u_cg == 0
    assert np.allclose(x_cg / scale, x_ref, rtol=1e-10, atol=1e-12)

    x_gm, i_gm = solve.gmres(lambda v: A @ v, b, rtol=1e-11)
    assert i_gm == 0
    assert np.allclose(x_gm / scale, x_ref, rtol=1e-10, atol=1e-12)


def test_r4_cg_and_gmres_nan_and_indefinite_fail_closed():
    b = np.array([1.0, 2.0])
    with pytest.raises(E.NonFiniteInput):
        solve.block_cg(lambda v: np.full_like(v, np.nan, dtype=float), b)
    with pytest.raises(E.NonFiniteInput):
        solve.gmres(lambda v: np.full_like(v, np.nan, dtype=float), b)
    # Negative-definite operator in block_cg must NEVER report 0 unconverged
    _, n_unconv = solve.block_cg(lambda v: -v, b)
    assert n_unconv == 1


# --------------------------------------------------------------------------- R5: Chebyshev shift cancellation
def test_r5_chebyshev_sterbenz_preshift_and_callable_cancellation_bound():
    A = 1e12 * np.eye(2) + np.array([[0.0, 1.0], [1.0, 0.0]])
    v = np.array([1.0, 0.1])
    ref = np.exp(1e12j) * (np.cos(1.0) * v + 1j * np.sin(1.0) * v[::-1])

    # Explicit dense matrix: Sterbenz diagonal pre-shift gives machine precision
    y_d, c_d = operator.apply(
        A, ("exp", 1j), v, engine="chebyshev", spectral_interval=(1e12 - 2.0, 1e12 + 2.0)
    )
    err_d = float(np.linalg.norm(y_d - ref) / np.linalg.norm(v))
    assert c_d.accept
    assert err_d < 1e-13
    assert c_d.error_bound >= err_d

    # Rotated non-diagonal Hermitian matrix with the exact same shifted spectrum 1e12 +- 1
    th = 0.7
    Q = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    B_rot = Q @ np.array([[0.0, 1.0], [1.0, 0.0]]) @ Q.T
    B_rot = 0.5 * (B_rot + B_rot.T)
    A_rot = 1e12 * np.eye(2) + B_rot
    A_rot = 0.5 * (A_rot + A_rot.T)
    v_rot = Q @ v
    lam_b, U_b = np.linalg.eigh(A_rot - 1e12 * np.eye(2))
    ref_rot = np.exp(1e12j) * (U_b @ (np.exp(1j * lam_b) * (U_b.T @ v_rot)))
    y_r, c_r = operator.apply(
        A_rot, ("exp", 1j), v_rot, engine="chebyshev", spectral_interval=(1e12 - 2.0, 1e12 + 2.0)
    )
    err_r = float(np.linalg.norm(y_r - ref_rot) / np.linalg.norm(v_rot))
    assert c_r.accept and err_r < 1e-13 and c_r.error_bound >= err_r

    # Black-box callable matvec: cannot pre-shift inside mv(x); default rtol=16*eps must
    # NOT claim accept=True when shift cancellation destroys 11 digits, and error_bound >= err!
    y_m, c_m = operator.apply(
        lambda x: A @ x, ("exp", 1j), v, engine="chebyshev", spectral_interval=(1e12 - 2.0, 1e12 + 2.0)
    )
    err_m = float(np.linalg.norm(y_m - ref) / np.linalg.norm(v))
    assert not c_m.accept
    assert c_m.error_bound >= err_m


# --------------------------------------------------------------------------- R6: Semigroup anti-aliasing
def test_r6_semigroup_certificate_rejects_dyadic_and_rational_grid_aliasing():
    def dyadic_trap(u, h):
        r = 1.0 - (1.0 - h) * (1.0 - 2.0 * h) * (1.0 - 4.0 * h)
        return np.exp(h * r) * u

    c1 = defect.semigroup_certificate(
        dyadic_trap, np.ones(1), 1.0, 1, nominal_order=1, generator=lambda u: 0.0 * u
    )
    assert not c1.accept and c1.verdict == "pre_asymptotic" and math.isinf(c1.E_est)

    c2 = defect.semigroup_certificate(dyadic_trap, np.ones(1), 1.0, 1, nominal_order=1)
    assert not c2.accept and c2.verdict == "pre_asymptotic" and math.isinf(c2.E_est)

    # Even if a trap also vanishes at h/3 = 1/12, the irrational golden split catches it
    def dyadic_and_ternary_trap(u, h):
        r = 1.0 - (1.0 - h) * (1.0 - 2.0 * h) * (1.0 - 4.0 * h) * (1.0 - 12.0 * h)
        return np.exp(h * r) * u

    c3 = defect.semigroup_certificate(
        dyadic_and_ternary_trap, np.ones(1), 1.0, 1, nominal_order=1, generator=lambda u: 0.0 * u
    )
    assert not c3.accept and math.isinf(c3.E_est)


# --------------------------------------------------------------------------- R7: Hidden orthogonal spike
@pytest.mark.parametrize("delta", [100.0, -50.0, 0.25])
def test_r7_krylov_certificate_catches_adversarial_orthogonal_spike(delta):
    N = 20
    rng0 = np.random.default_rng(0)
    vecs = [rng0.standard_normal(N) for _ in range(12)]
    vecs.append(np.random.default_rng(7919).standard_normal(N))
    Q, _ = np.linalg.qr(np.column_stack(vecs))
    full_Q, _ = np.linalg.qr(np.hstack([Q, np.eye(N)]))
    q = full_Q[:, Q.shape[1]]
    q /= np.linalg.norm(q)
    A = np.eye(N) + delta * np.outer(q, q)

    s = operator.probe(A, krylov_dim=5, probes=4)
    kc = s.krylov_cert
    assert kc.hidden_spike_alert
    assert not kc.certified
    assert kc.failure_probability is None


# --------------------------------------------------------------------------- R8: Exact polynomial roots > 2^53
def test_r8_polynomial_roots_exact_preserves_sub_ulp_rational_distinguishability():
    a = 2 ** 53
    b = a + 1
    r = solve.polynomial_roots_exact([1, -(a + b), a * b])
    assert r.converged
    assert not r.float64_separable
    assert len(r.roots) == 2 and r.roots[0] != r.roots[1]
    assert r.roots[0] == Fraction(a) and r.roots[1] == Fraction(b)
    assert r.isolating_intervals[0][1] < r.isolating_intervals[1][0]
    assert r.certifies(r.roots)
    assert r.certifies([a, b])
    assert r.certifies([Fraction(a), Fraction(b)], [1, 1])
    # Collapsed duplicate float64 values [float(a), float(b)] == [2.0**53, 2.0**53] MUST be rejected!
    assert not r.certifies([float(a), float(b)])
    assert not r.certifies([a, a])


# --------------------------------------------------------------------------- R9: Pseudospectral radius
def test_r9_pseudospectral_radius_independent_of_rmax():
    A = np.diag([0.0, 10.0])
    radii_dense = [defect.pseudospectral_radius(A, 0.1, r_max=r) for r in (0.5, 5.0, 15.0, 20.0, 30.0, 40.0, 100.0)]
    for val in radii_dense:
        assert val == pytest.approx(0.1, rel=1e-9, abs=1e-12)

    # Same invariance on the matrix-free callable path
    radii_mv = [
        defect.pseudospectral_radius(lambda x: A @ x, 0.1, N=2, rmatvec=lambda x: A @ x, r_max=r)
        for r in (0.5, 15.0, 20.0, 30.0, 40.0)
    ]
    for val in radii_mv:
        assert val == pytest.approx(0.1, rel=1e-4, abs=1e-5)


# --------------------------------------------------------------------------- R10: Differential & Tiers
def test_r10_four_tier_epistemic_metadata_honesty():
    # Fixed-seed randomized checks must NOT claim universal 2**(-30) failure_probability
    fc = freivalds(np.eye(3), np.eye(3), np.eye(3), np.ones(3))
    assert fc.tier == "a_posteriori_estimate" and fc.failure_probability is None

    s = operator.probe(np.diag([1.0, 2.0, 3.0, 4.0]), krylov_dim=2, probes=2)
    assert s.krylov_cert.tier == "a_posteriori_estimate" and s.krylov_cert.failure_probability is None

    _, cc = operator.apply(np.diag([1.0, 2.0]), ("exp", -0.5), np.ones(2), engine="chebyshev")
    assert cc.tier == "proven_enclosure" and cc.failure_probability == 0.0

    sc = defect.semigroup_certificate(lambda u, dt: np.exp(-dt) * u, np.ones(2), 1.0, 16, nominal_order=1)
    assert sc.tier == "a_posteriori_estimate" and sc.failure_probability is None

    rr = solve.polynomial_roots_exact([1, -3, 2])
    assert rr.tier == "proven_enclosure"

    rng = np.random.default_rng(9)
    X_dyn = rng.standard_normal((6, 40))
    kc = dynamics.koopman(X_dyn).certificate
    assert kc.tier == "a_posteriori_estimate" and kc.failure_probability is None


def test_r10_differential_against_scipy():
    scipy_la = pytest.importorskip("scipy.linalg")
    rng = np.random.default_rng(20261222)

    # 1. Non-Hermitian & Jordan matrix exponential action vs scipy.linalg.expm
    for n in (6, 25):
        M = rng.standard_normal((n, n)) / math.sqrt(n)
        if n == 6:
            # Embed a 3x3 Jordan block
            M[:3, :] = 0.0
            M[:, :3] = 0.0
            M[:3, :3] = np.array([[1.5, 1.0, 0.0], [0.0, 1.5, 1.0], [0.0, 0.0, 1.5]])
        v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        y_res = resona.apply(M, np.exp, v, k=n, hermitian=False)
        y_sci = scipy_la.expm(M) @ v
        assert np.allclose(y_res, y_sci, rtol=1e-11, atol=1e-12)

    # 2. Polar decomposition vs scipy.linalg.polar
    for m, n in ((30, 20), (20, 20)):
        X = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
        pr = algebra.polar(X)
        U_sci, P_sci = scipy_la.polar(X)
        assert pr.certificate.accept
        assert np.allclose(pr.factor, U_sci, rtol=1e-11, atol=1e-12)
        assert np.allclose(pr.P, P_sci, rtol=1e-11, atol=1e-12)

    # 3. Fractional matrix power vs scipy.linalg.fractional_matrix_power
    G = rng.standard_normal((16, 16))
    A_spd = G @ G.T + 0.5 * np.eye(16)
    v16 = rng.standard_normal(16)
    for beta in (0.01, 0.25, 0.73, 0.99):
        fr = operator.fractional_power(A_spd, beta, v16)
        ref = scipy_la.fractional_matrix_power(A_spd, beta) @ v16
        assert fr.accept
        assert np.allclose(fr.y, ref, rtol=1e-8, atol=1e-10)


def test_r10_differential_against_mpmath_high_precision():
    mp = pytest.importorskip("mpmath")
    old_dps = mp.mp.dps
    try:
        mp.mp.dps = 60
        # High-precision certified quadform enclosure against 60-digit exact rational/mpmath sum
        for k_exp in (2, 6, 10):
            d_vals = [Fraction(1, 10 ** k_exp), Fraction(1, 1), Fraction(7, 3)]
            v_vals = [Fraction(3, 2), Fraction(-5, 4), Fraction(2, 1)]
            exact_inv = sum((v * v) / d for d, v in zip(d_vals, v_vals))
            exact_log = sum(mp.mpf(v.numerator) / v.denominator * (mp.mpf(v.numerator) / v.denominator)
                            * mp.log(mp.mpf(d.numerator) / d.denominator) for d, v in zip(d_vals, v_vals))
            A = np.diag([float(d) for d in d_vals])
            v = np.array([float(x) for x in v_vals])
            lo_i, hi_i = resona.quadform(A, "inv", v, certified=True, support=(0.5 * 10.0 ** (-k_exp), None))
            assert lo_i <= float(exact_inv) <= hi_i
            lo_l, hi_l = resona.quadform(A, "log", v, certified=True, support=(0.5 * 10.0 ** (-k_exp), None))
            assert lo_l <= float(exact_log) <= hi_l
    finally:
        mp.mp.dps = old_dps

"""Round-5 external mathematical & numerical audit regression suite (resona 6.0.6).

Covers all 50 reproducible counterexamples R01..R50 from the Round-5 audit
against revision c283af5, requiring zero external dependencies beyond NumPy +
pytest (so it also runs inside bare cibuildwheel wheel verification).
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction as F

import numpy as np
import pytest

from resona import _core as core
from resona import algebra, defect, dynamics, free, operator, rmt, solve
from resona._core.errors import (
    DomainError,
    InvalidArgument,
    NotHermitian,
    PrecisionLoss,
    ShapeError,
)


def _observe(fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        return exc


def test_r01_defect_doubling_identity():
    x = [1.0]
    for _ in range(4):
        x.append(0.5 * x[-1])
    y = defect.convergence_order_jumps(np.array([x[1] - x[2]]), np.array([[0.5]]), 1)
    assert y[0] == x[2] - x[4] == 0.1875
    # Periodic J = -1 with nonzero shift b: x0=1, x_{k+1} = -x_k + 2 => x1=1, or b=0 => 1,-1,1,-1,1
    y_neg = defect.convergence_order_jumps(np.array([2.0]), np.array([[-1.0]]), 1)
    assert y_neg[0] == 0.0


def test_r02_exact_polynomial_narrow_int_roots():
    p = solve.exact_polynomial(np.array([16, 16], dtype=np.int8))
    plain = [F(int(z.numerator), int(z.denominator)) for z in p]
    assert plain == [1, -32, 256]
    q = solve.exact_polynomial(np.array([2**30] * 3, dtype=np.int64))
    const = F(int(q[-1].numerator), int(q[-1].denominator))
    assert const == -(2**90)


def test_r03_polynomial_roots_exact_numpy_fraction_numerator():
    p = [1, F(np.int8(-32)), 0]
    r = solve.polynomial_roots_exact(p)
    assert r.certifies([0, 32]) is True
    assert r.certifies([16, 16]) is False


def test_r04_chebyshev_float16_proven_enclosure():
    y, c = operator.apply(
        np.zeros((1, 1)),
        ("exp", 0.2),
        np.ones(1, np.float16),
        engine="chebyshev",
        spectral_interval=(-1.0, 1.0),
        rtol=1e-4,
    )
    err = abs(float(y[0]) - 1.0) / math.exp(0.2)
    assert not c.accept or (err <= c.error_bound <= 1e-4)


def test_r05_certified_quadform_mixed_precision_callable():
    A = np.diag([1.0, 2.0]).astype(np.float32)
    v = np.array([0.6, 0.8])
    lo, hi = operator.quadform(
        lambda x: A @ x.astype(np.float32),
        "inv",
        v,
        k=2,
        support=(1.0, None),
        certified=True,
    )
    ref = F(float(v[0])) ** 2 + F(float(v[1])) ** 2 / 2
    assert F(float(lo)) <= ref <= F(float(hi))


def test_r06_certified_trace_subnormal_positive_enclosure():
    S = operator.probe(-746.0 * np.eye(16))
    lo, hi = S.trace("exp", certified=True, support=(None, -746.0))
    with localcontext() as ctx:
        ctx.prec = 70
        ref = Decimal(16) * Decimal(-746).exp()
    assert Decimal(float(lo)) <= ref <= Decimal(float(hi))


def test_r07_block_subordination_narrow_int_blocks():
    A = np.diag(np.array([100, 100], dtype=np.int8))
    r = free.block_subordination([A], 100 + 1j, variance_profile=[[0.0]])
    val = r.G[0, 0]
    assert not bool(r.cert) or abs(val + 1j) < 1e-9


def test_r08_arnoldi_jordan_block_inclusion_disks():
    A = np.array([[100.0, 0.0], [1.0, 100.0]])
    c = operator.probe(A, hermitian=False, k=1, probes=4, seed=0).certify()
    dist = np.abs(c.nodes - 100.0)
    bad = np.flatnonzero(dist > c.krawczyk_radius + 1e-12)
    assert bad.size == 0


def test_r09_duhamel_grad_rejects_overflowing_wrong_vjp():
    def step(u, h, theta):
        return u + h * theta

    def wrong_vjp(u, h, theta, w):
        return w, (1e200 * h) * w

    r = dynamics.duhamel_grad(
        step, wrong_vjp, np.zeros(1), np.ones(1), 1.0, 1, theta=np.ones(1), certify=True
    )
    assert not r.certificate.accept


def test_r10_nonsmooth_ravine_extreme_small_scale_descent():
    L = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    U = np.array([[0.0, -0.95], [0.0, -0.2]])
    scale = 1e-200

    def oracle(x):
        lo, up = x @ L, x @ U
        return (
            scale * (lo.max() + up.min() + x @ x),
            scale * (L[:, lo == lo.max()] + 2 * x[:, None]),
            scale * U[:, up == up.min()],
        )

    r = solve.nonsmooth_ravine(oracle, [0.0, 0.0], verify_quasidiff=True, max_calls=100)
    check = oracle(np.array([0.03, 0.03]))[0]
    assert not (r.converged and np.all(r.x == 0.0) and check < r.f)


def test_r11_exceptional_points_exact_longdouble_precision():
    u = np.longdouble(1) + np.longdouble(2) ** -60
    if u == 1:
        pytest.skip("longdouble has <=53-bit mantissa on this platform")
    r = dynamics.exceptional_points_exact([[u, 0], [0, 1]], [[0, 0], [0, 1]])
    assert not r.certificate.accept or F(r.points[0].mu_exact) == F(1, 2**60)


def test_r12_polar_overflow_witness_fails_closed():
    r = algebra.polar(np.full((2, 2), 1e308))
    ok = bool(np.isfinite(r.s).all() and np.isfinite(r.P).all())
    assert not r.certificate.accept or ok


def test_r13_beta_levels_maxent_boundary_spike_moments():
    x = rmt.beta_levels(0.0, 1.0, 0.1, 0.099, 64, family="maxent")
    high = (np.arange(64) + 0.5) / 64 > 0.91
    assert np.all(x[high] > 0.9)


def test_r14_thermal_correlator_energy_shift_invariance():
    for h in (0.0, 800.0, -800.0):
        vals = dynamics.thermal_correlator(
            lambda x, hv=h: hv * x, lambda x: x, 1.0, [0.0, 1.0], 2
        )
        assert np.allclose(vals, 1.0, rtol=1e-10, atol=0.0)


def test_r15_exceptional_points_exact_complex_2x2_pencil():
    r = dynamics.exceptional_points_exact([[0, 1], [1j, 0]], [[0, 0], [1, 0]])
    assert any(abs(p.mu + 1j) < 1e-12 and p.kind == "EP_2" for p in r.points)


def test_r16_beta_levels_preserves_mean_near_bernoulli_limit():
    x, (a, b) = rmt.beta_levels(0.0, 1.0, 0.1, 0.099999, 64, return_params=True)
    mean = a / (a + b)
    second = mean * ((a + 1.0) / (a + b + 1.0))
    assert abs(mean - 0.1) < 1e-9
    assert abs(second - 0.099999) < 1e-9
    assert np.isfinite(x).all()


def test_r17_marchenko_pastur_int8_gram_spike():
    x = np.diag([16, 1, 1, 1]).astype(np.int8)
    r = rmt.marchenko_pastur(x)
    k = int(np.sum(r.singular_values > r.bulk_edge_singular))
    assert r.spike_count == k == 1


def test_r18_conditional_covariance_spikes_singleton_slices():
    x = np.arange(5.0)[:, None]
    r = rmt.conditional_covariance_spikes(x, np.arange(5))
    assert np.allclose(r.eigenvalues, [1.0])


def test_r19_eigsh_int8_operator_and_v0():
    A = np.diag([100, 100]).astype(np.int8)
    w, V = solve.eigsh(A.dot, 2, v0=np.array([2, 0], dtype=np.int8))
    residual = np.linalg.norm(A.astype(float) @ V - V * w)
    assert len(w) > 0 and residual < 1e-8


def test_r20_spectral_mismatch_int64_adjacent_integers():
    a, b = 2**53, 2**53 + 1
    u = defect.spectral_mismatch(np.array([a], np.int64), np.array([b], np.int64))
    v = defect.spectral_mismatch([a], [b])
    assert u == v == 1.0


def test_r21_spectral_mismatch_winf_1ulp_weight_difference():
    w = float(np.nextafter(7.0, np.inf))
    d = defect.spectral_mismatch(([0, 1], [1.0, 7.0]), ([0, 1], [1.0, w]), norm="max")
    assert d == 1.0


def test_r22_spectral_mismatch_rare_atom_extreme_weights():
    spec = ([0.0, 2.0**1000], [2.0**600, 2.0**-600])
    p = F(1, 2**1200 + 1)
    ref1 = float((2**1000) * p)
    ref2 = math.sqrt(float((2**2000) * p))
    u = defect.spectral_mismatch(spec, [0], norm="l1")
    v = defect.spectral_mismatch(spec, [0], norm="l2")
    assert math.isclose(u, ref1)
    assert math.isclose(v, ref2)


def test_r23_r_transform_symmetric_measure_cancellation():
    a, w = 1e14, 1e-28
    y = free.r_transform(([-a, a], [1.0, 1.0]), w)
    ref = 2.0 * a * (a * w) / (1.0 + math.sqrt(1.0 + 4.0 * (a * w) ** 2))
    assert abs(y - ref) < 1e-7


def test_r24_r_transform_tiny_right_atom_near_pole():
    weight = 1e-12
    p = weight / (1.0 + weight)
    y = free.r_transform(([0.0, 1.0], [1.0, weight]), 2.0)
    ref = (1.0 + math.sqrt(1.0 + 8.0 * p)) / 4.0
    assert abs(y - ref) < 1e-7


def test_r25_r_inverse_and_s_inverse_small_w():
    s = ([1.0, 2.0], [0.5, 0.5])
    w = 1e-4
    u = free.r_inverse(s, free.r_transform(s, w))
    v = free.s_inverse(s, free.s_transform(s, w))
    assert abs(u - w) < 1e-9
    assert abs(v - w) < 1e-9


def test_r26_clean_covariance_additive_scale_covariance():
    ref = [10 / 9, 26 / 9]
    for c in (1.0, 1e-200, 1e200):
        vals = (
            rmt.clean_covariance(
                c * np.array([1.0, 3.0]), mode="additive", noise_sigma=0.5 * c
            ).eigenvalues
            / c
        )
        assert np.allclose(vals, ref)


def test_r27_optshrink_scale_covariance():
    A = np.diag([10.0, 1.0, 1.0, 1.0])
    for c in (1.0, 1e-100, 1e90, 1e-200):
        y = rmt.shrink_singular(A * c, method="optshrink").diagonal() / c
        assert np.allclose(y, [990 / 101, 0.0, 0.0, 0.0])


def test_r28_brentq_and_legacy_flow_shock_time_extreme_scales():
    val = core.brentq(lambda x: 1e-200 * (x**4 - 0.5), 0.0, 1.0)
    assert abs(val - 0.5**0.25) < 3e-12
    from resona import flow

    c = 1e75
    t = flow.shock_time(([0.0, c], [1.0 / 9, 8.0 / 9]), t_max=5 * c * c, caustic=True)
    assert t is not None and math.isclose(t, c * c / 3.0)


def test_r29_minres_and_gmres_sub_epsilon_rtol_honesty():
    b = np.array([1.0, 2.0, 3.0])
    for method in (solve.minres, solve.gmres):
        x, info = method(lambda v: b * v, b, rtol=1e-24)
        residual = float(np.linalg.norm(b - b * x) / np.linalg.norm(b))
        assert info != 0 or residual <= 1e-24


def test_r30_discretization_defect_unsigned_subtraction():
    y = defect.discretization_defect(np.array([0], np.uint8), np.array([1], np.uint8))
    assert int(y[0]) == -1


def test_r31_generator_symbol_converged_order_estimate():
    def run(n):
        p = lambda k: (1.0 + 1.0 / k) ** (-k)
        return defect.generator_symbol(p(n), p(2 * n), 1.0, n, converged=True, P_4n=p(4 * n))

    _, a = run(64)
    _, b = run(128)
    assert any(abs(a - k) < 0.1 and abs(b - k) < 0.1 for k in (1.0, 2.0))


def test_r32_lift_rank_amplitude_invariance():
    x = np.array([1.0, -1.0, 1.0])
    r1 = solve.lift_rank(x, k=2)
    r2 = solve.lift_rank(x * 1e-30, k=2)
    assert math.isclose(r1, r2)


def test_r33_richardson_extrapolate_preserves_large_constant():
    assert defect.richardson_extrapolate(1e308, 1e308) == 1e308


def test_r34_core_stieltjes_large_weights():
    val = core.stieltjes([1.0, 2.0], [1e308, 1e308], 3.0)
    assert abs(val - 0.75) < 1e-14


def test_r35_free_cauchy_large_difference_subnormal():
    y = free.cauchy(([-1e308], [1.0]), 1e308)
    ref = 0.5 / 1e308
    assert abs(y - ref) <= math.ulp(ref)


def test_r36_fractional_power_rejects_non_accretive_jordan_block():
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    r = _observe(lambda: operator.fractional_power(A, 0.5, [0, 1]))
    if isinstance(r, Exception):
        assert isinstance(r, (DomainError, PrecisionLoss))
    else:
        assert not r.accept


def test_r37_block_subordination_scale_invariant_hermiticity():
    A = np.array([[1.0, 2.0], [0.0, 0.0]])
    for c in (1.0, 1e-200):
        with pytest.raises(NotHermitian):
            free.block_subordination([c * A], 1j, variance_profile=[[0.0]])


def test_r38_nonhermitian_probe_radius_recovers_normal_radius():
    A = np.diag([-1.0, 1.0])
    val = operator.probe(A, hermitian=False, k=1, probes=4, seed=0).radius()
    assert math.isclose(val, 1.0)


def test_r39_polar_batch_randomized_slice_reproducibility():
    A = np.random.default_rng(13).normal(size=(32, 32))
    A[0, :] *= 5
    opts = dict(denoise="optshrink", solver="randomized", rank=3)
    u = algebra.polar(A, **opts).factor
    b = algebra.polar(np.stack([A, A]), **opts)
    errors = [float(np.linalg.norm(x - u)) for x in b.factor]
    assert max(errors) < 1e-10


def test_r40_polynomial_roots_exact_real_root_of_complex_poly():
    r = solve.polynomial_roots_exact([1, -1 - 1j, 1j])
    iv = r.isolating_intervals[0]
    assert not np.iscomplexobj(iv[0]) and iv[0] <= 1 <= iv[1]
    assert abs(r.roots[0] - 1.0) < 1e-12


def test_r41_roots_result_immutable_against_external_mutation():
    for mode in ("iv", "mult"):
        r = solve.polynomial_roots_exact([1, -2])
        mutated = True
        try:
            if mode == "iv":
                r.isolating_intervals[0] = (99.0, 99.0)  # type: ignore[index]
            else:
                r.multiplicity[0] = 2
        except (TypeError, ValueError, AttributeError):
            mutated = False
        if mutated:
            assert not r.certifies([99.0] if mode == "iv" else [2.0, 2.0])


def test_r42_richardson_limit_invalid_grids_rejected():
    for ns in ([1.0], [1.0, 1.0]):
        with pytest.raises((InvalidArgument, ShapeError, DomainError)):
            defect.richardson_limit([1.0, 2.0], ns)


def test_r43_clean_covariance_zero_noise_preserves_near_max_float():
    C = np.diag([1e308, 1.0])
    r = rmt.clean_covariance(C, mode="additive", noise_sigma=0.0)
    assert np.allclose(r.matrix, C)


def test_r44_clean_covariance_repeated_eigenvalue_tiny_eta():
    r = _observe(lambda: rmt.clean_covariance([1.0, 1.0, 2.0], 0.5, eta=1e-200))
    if isinstance(r, Exception):
        assert isinstance(r, PrecisionLoss)
    else:
        assert np.isfinite(r.eigenvalues).all()


def test_r45_procrustes_scaling_underflow_residual_consistency():
    A, B = 1e200 * np.eye(2), 1e-200 * np.eye(2)
    r = algebra.procrustes(A, B, scaling=True)
    actual = math.hypot(*(r.scale * (A @ r.rotation) - B).ravel())
    assert math.isclose(actual, r.residual)


def test_r46_exact_polynomial_float32_dyadic_root():
    p = solve.exact_polynomial(np.array([0.5], np.float32))
    assert p == [1, F(-1, 2)]


def test_r47_spectral_mismatch_large_opposite_sign_gap():
    a = 1e308
    y = [defect.spectral_mismatch([-a, a], [a, a], norm=n) for n in ("l1", "l2")]
    assert np.allclose(np.array(y) / a, [1.0, math.sqrt(2.0)])


def test_r48_spectral_mismatch_duplicate_node_large_weights():
    y = defect.spectral_mismatch(([0.0, 0.0, 1.0], [1e308] * 3), [0.0], norm="l1")
    assert math.isclose(y, 1 / 3)


def test_r49_normality_defect_large_scalar_matrix():
    y, se = defect.normality_defect(1e200 * np.eye(2))
    assert y == 0.0
    assert se == 0.0


def test_r50_procrustes_full_rank_equivariance_and_rank_deficient_contract():
    # Full-rank A^T B: unique orthogonal minimizer satisfies R(A Q, B) == Q^T R(A, B).
    A_full = np.array([[3.0, 1.0], [0.5, 2.0]])
    B_full = np.array([[1.0, -0.5], [0.2, 1.5]])
    Q = np.diag([1.0, -1.0])
    R1 = algebra.procrustes(A_full, B_full).rotation
    R2 = algebra.procrustes(A_full @ Q, B_full).rotation
    assert np.linalg.norm(R2 - Q.T @ R1) < 1e-12

    # Rank-deficient A = diag(1, 0), B = I: single-valued equivariance is impossible
    # because A @ Q == A, while both solutions are orthogonal global minimizers.
    A_def, B_def = np.diag([1.0, 0.0]), np.eye(2)
    res1 = algebra.procrustes(A_def, B_def)
    res2 = algebra.procrustes(A_def @ Q, B_def)
    assert np.allclose(res1.rotation.T @ res1.rotation, np.eye(2))
    assert np.allclose(res2.rotation.T @ res2.rotation, np.eye(2))
    assert math.isclose(res1.residual, 1.0)
    assert math.isclose(res2.residual, 1.0)
    doc = (algebra.procrustes.__doc__ or "").lower()
    assert "full rank" in doc or "full-rank" in doc or "rank" in doc

"""Adversarial regression tests for resona 6.0.4, commit 2f924d2.

Run on the pinned checkout: python -m pytest -q --tb=short test_resona_audit.py
Needs NumPy, pytest and mpmath. The portability tests use array-api-strict.
These are red tests. Each assertion describes a desired property, not the bug.
Some tests request defensive checks or tighter accuracy than promised. See report.
"""
import math
from fractions import Fraction

import numpy as np
import pytest

import resona as r
from resona import (algebra, apply, defect, dynamics, free, operator, probe,
                    quadform, rmt, solve)
from resona._core.errors import PrecisionLoss


def test_01_identity_power():
    beta = np.nextafter(1., 0.)
    result = operator.fractional_power(np.eye(1), beta, [1.])
    assert not result.accept or abs(result.y[0] - 1.) <= result.rtol, result


def test_02_chebyshev_enclosure():
    try:
        y, c = apply(np.array([[-800.]]), ("exp", 1), [1e100],
                     engine="chebyshev", spectral_interval=(-801, -799))
    except PrecisionLoss:
        return
    ref = math.exp(-800 + 100 * math.log(10))
    # The contract normalizes by max(exp(lambda))*norm(v) on the supplied interval.
    denom = math.exp(-799 + 100 * math.log(10))
    err = abs(y[0] - ref) / denom
    assert not c.accept or err <= c.error_bound + 1e-13, (y, ref, c, err)


def test_03_z_resolvent_alias():
    omega = 2 * np.pi * 4 * 34 / .02 + 1
    out = operator.z_resolvent(lambda u, h: np.exp(1j * omega * h) * u,
                                1, [1.], .02, growth_bound=0)
    rel = abs(out.y[0] * (1 - 1j * omega) - 1)
    assert not out.accept or rel <= out.rtol, (rel, out)


def test_04_z_resolvent_convergent():
    out = operator.z_resolvent(lambda u, h: np.exp(100 * h) * u,
                                101, [1.], .1, growth_bound=100)
    assert abs(out.y[0] - 1) < 1e-5 or not out.accept


def test_05_generator_mismatch():
    omega = 8 * np.pi

    def step(u, h):
        a = omega * h
        return np.exp(-h) * np.array([[np.cos(a), -np.sin(a)],
                                      [np.sin(a), np.cos(a)]]) @ u

    def generator(u):
        return np.array([-u[0], omega * u[0] - u[1]])

    c = defect.semigroup_certificate(step, np.array([1., 0.]), 1, 16,
                                      generator=generator)
    err = np.linalg.norm(c.solution - np.exp(-1) * np.array([1., omega]))
    assert not c.accept or err <= c.E_est, (err, c)


def test_06_negative_direction():
    def ridge(v):
        x, y = v
        low = (np.array([[1e10 * np.sign(x)], [0.]]) if x != 0 else
               np.array([[0., -1e10, 1e10], [0., 0., 0.]]))
        up = (np.array([[0.], [-np.sign(y)]]) if y != 0 else
              np.array([[0., 0., 0.], [0., -1., 1.]]))
        return x*x + y*y + 1e10*abs(x) - abs(y), low + 2*v[:, None], up

    out = solve.nonsmooth_ravine(ridge, [0., 0.], verify_quasidiff=True)
    assert not out.converged or out.f < 0., out


def test_07_nonzero_gradient():
    def oracle(x):
        return 1e-200*(x[0] - 2)**2, np.array([2e-200*(x[0] - 2)])
    out = solve.nonsmooth_ravine(oracle, [1.])
    assert out.stop_reason != "zero_subgradient" or out.x[0] == 2., out


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52, reason="No wider long double")
def test_08_longdouble_polynomial():
    c = np.longdouble(1) + np.longdouble(2)**-60
    assert Fraction(*c.as_integer_ratio()) == 1 + Fraction(1, 2**60)
    try:
        roots = solve.polynomial_roots_exact([1, -2, c])
    except r.ResonaError:
        return  # Explicit refusal is safer than certifying a different polynomial.
    assert not roots.certifies([1, 1]), roots


def test_09_false_root_at_zero():
    root = 1e-320j
    assert root.imag / np.spacing(0.) > 2000
    roots = solve.polynomial_roots_exact([1, -root])
    assert not roots.certifies([0]), roots


def test_10_x_squared_plus_i():
    roots = solve.polynomial_roots_exact([1, 0, 1j])
    assert np.all(np.abs(roots.roots**2 + 1j) < 1e-12)


def test_11_append_zero():
    assert solve.polynomial_roots_exact([1, 0, 1]).certifies([-1j, 1j])
    roots = solve.polynomial_roots_exact([1, 0, 1, 0])
    assert roots.certifies([-1j, 0, 1j])


def test_12_quadform_underflow():
    try:
        lo, hi = quadform(np.eye(1), "inv", [1e-200], certified=True, support=(1, None))
    except PrecisionLoss:
        return
    assert lo <= Fraction.from_float(1e-200)**2 <= hi, (lo, hi)


def test_13_reject_nonhermitian_bracket():
    # Guardrail test. The Gauss-Radau theorem requires self-adjointness.
    with pytest.raises(r.ResonaError):
        quadform(np.array([[2., 1.], [0., 2.]]), "inv", [0., 1.],
                 certified=True, support=(1, None))


def test_14_early_breakdown():
    y = apply(np.diag([1., 50.]), np.exp, [1., 1e-14])
    np.testing.assert_allclose(y, [math.e, 1e-14 * math.exp(50)], rtol=1e-8, atol=0.)


def test_15_triangular_exp():
    y = apply(np.array([[0., 0.], [1., -1600.]]), np.exp, [1., 0.], hermitian=False)
    np.testing.assert_allclose(y, [1., 1/1600], rtol=1e-8, atol=0.)


def test_16_exp_scale():
    y = apply(np.array([[720.]]), ("exp", 1), [1e-20])
    np.testing.assert_allclose(y, [math.exp(720 - 20*math.log(10))], rtol=1e-10, atol=0.)


def test_17_scalar_free_sum():
    s = free.brown_boxplus(np.eye(2), np.eye(2), grid=([0, 1, 2], [-1, 0, 1]),
                           exact=True)["S"]
    # The two potentials are separated by 0.8047, even allowing substantial bias.
    assert abs((s[2, 0] - s[2, 2]) - .5 * math.log(5)) < .1, s


def test_18_brown_singular_grid():
    try:
        out = free.brown_measure(np.zeros((1, 1)), grid=(-2, 2, -2, 2, 5), exact=True)
    except r.ResonaError:
        return
    assert np.isfinite(out["mass"]), out["mass"]


def test_19_brown_orientation():
    try:
        out = free.brown_measure(np.zeros((1, 1)), grid=([1, 0, -1], [-1, 0, 1]),
                                 eta=.1, exact=True)
    except r.ResonaError:
        return
    assert out["mass"] >= 0, out["mass"]


def test_20_accel_pivot():
    z = free.log_potential(np.diag([1e-200, 1.]), 0., exact=True)
    assert math.isclose(z, .5 * math.log(1e-200), rel_tol=1e-12), z


def test_21_accel_batch():
    z = free.log_potential(np.eye(2), [0, 1e200], exact=True)
    assert abs(z[0]) < 1e-12, z


@pytest.mark.parametrize("norm,expected", [("max", 1.), ("l1", 1/3), ("l2", math.sqrt(1/3))])
def test_22_weight_scaling(norm, expected):
    a = ([0., 1.], [1e200, 2e200])
    b = ([0., 1.], [2e200, 1e200])
    got = defect.spectral_mismatch(a, b, norm=norm)
    assert math.isclose(got, expected, rel_tol=1e-13), got


def test_23_close_cdfs():
    a = ([0., 1.], [1., 1.])
    b = ([0., 1.], [1., np.nextafter(1., 0.)])
    assert defect.spectral_mismatch(a, b, norm="max") == 1.


def test_24_mean_gap():
    got = defect.spectral_mismatch([0., 1.], [1e308, 1.1e308], norm="l1")
    assert math.isclose(got, 1.05e308, rel_tol=1e-12), got


def test_25_sigma_min_callable():
    a = np.diag([1e-10, 1.])
    got = [defect.smallest_singular_value(lambda x: a @ x, 0, N=2, seed=i)
           for i in range(6)]
    np.testing.assert_allclose(got, 1e-10, rtol=1e-2, atol=0.)


def test_26_infinite_disks():
    c = probe(1e200 * np.diag([1., 2., 3.]), hermitian=False, krylov_dim=1, probes=1)
    kept = c.certify()
    assert not len(kept.nodes) or np.all(np.isfinite(kept.krawczyk_radius)), (
        c.residuals, c.krawczyk_radius, kept.nodes)


def test_27_two_step_bound():
    assert solve.spectral_complexity([-1., 1.])["krylov_steps"] == 2


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_28_effective_rank_invariant(scale):
    result = solve.spectral_complexity([scale, 2*scale])
    assert math.isclose(result["effective_rank"], 1.8, rel_tol=1e-12), result


def test_29_probed_dimension():
    s = probe(np.diag([1., 2.]))
    result = solve.spectral_complexity(s)
    assert result["n"] == s.N and 1 <= result["effective_rank"] <= s.N, result


def test_30_shift_invert():
    vals, _ = solve.shift_invert_eigs(lambda x: x / 1e200, lambda x: x * 1e200, 2, 0, 1)
    np.testing.assert_allclose(vals, [1e200], rtol=1e-8, atol=0.)


@pytest.mark.parametrize("nev,kw", [(3, {}), (1, {"maxiter": 0}), (1, {"v0": np.zeros(2)})])
def test_31_shift_invert_inputs(nev, kw):
    with pytest.raises(r.ResonaError):
        solve.shift_invert_eigs(lambda x: x, lambda x: x, 2, 0, nev, **kw)


@pytest.mark.parametrize("d,weights,divisor", [(1e120, [1, 8], 3), (1e-140, [1, 1], 4)])
def test_32_caustic_scale(d, weights, divisor):
    got = free.caustic_time(([0., d], weights)).t_c
    ref = float(Fraction.from_float(d)**2 / divisor)
    assert math.isclose(got, ref, rel_tol=2e-14, abs_tol=0.), (got, ref)


def test_33_caustic_shift():
    out = free.caustic_time(([1e12, 1e12 + 1], [1, 1]))
    assert out.t_c == .25, out


def test_34_caustic_empty():
    with pytest.raises(r.ResonaError):
        free.caustic_time(([], []))


@pytest.mark.parametrize("fn", [free.cauchy, free.r_transform])
def test_35_null_atom(fn):
    assert math.isclose(fn(([1., 2.], [1., 0.]), 2.), 1., rel_tol=1e-12)


def test_36_nan_query():
    try:
        value = free.r_transform(([1., 2.], [.5, .5]), np.nan)
    except r.ResonaError:
        return
    assert not np.isfinite(value), value


def test_37_array_query():
    w = np.array([[.1, .2]])
    assert free.r_transform(([1., 2.], [.5, .5]), w).shape == w.shape


def test_38_small_w():
    try:
        value = free.r_transform(([2.], [1.]), 1e-75)
    except PrecisionLoss:
        return
    assert math.isclose(value, 2., rel_tol=1e-6), value


def test_39_cauchy_shapes():
    with pytest.raises(r.ResonaError):
        free.cauchy(([1., 2.], [1.]), 3.)


def test_40_cauchy_normalize():
    assert free.cauchy(([1., 2.], [1e308, 1e308]), 3.) == .75


def test_41_freeness_empty_word():
    with pytest.raises(r.ResonaError):
        free.freeness_defect(lambda v: v, lambda v: v, 2, word="")


def test_42_beta_boundary():
    try:
        levels, ab = rmt.beta_levels(0, 1, .1, .1, 10, return_params=True)
    except r.ResonaError:
        return
    assert abs(np.mean(levels) - .1) <= .05, (levels, ab)


def test_43_reversed_support():
    with pytest.raises(r.ResonaError):
        rmt.beta_levels(1, 0, .5, .3, 5)


def test_44_clean_zeta():
    try:
        out = rmt.clean_covariance(np.arange(1., 33.), .5, eta=1e-200,
                                   inverse=True, precision="zeta")
    except r.ResonaError:
        return
    assert np.all(np.isfinite(out.eigenvalues)), out.eigenvalues


def test_45_bool_scalar():
    def clean(flag):
        return rmt.clean_covariance(np.array([1., 2., 3.]), .5, inverse=True,
                                    preserve_trace=flag)
    a, b = clean(False), clean(np.bool_(False))
    assert a.preserve_trace_applied == b.preserve_trace_applied, (a, b)
    np.testing.assert_array_equal(a.eigenvalues, b.eigenvalues)


@pytest.mark.parametrize("factor", [1e-30, 1e20])
def test_46_procrustes_float32(factor):
    a = np.eye(2, dtype=np.float32) * factor
    out = algebra.procrustes(a, -a, scaling=True)
    assert abs(out.scale - 1.) < 1e-5, out
    np.testing.assert_allclose(out.rotation, -np.eye(2), atol=1e-5)


@pytest.mark.parametrize("case", ["svd", "polar", "sigma", "orbit"])
def test_47_top_binade(case):
    # A finite value can have frexp exponent 1024. Reject precision loss explicitly
    # or scale down with ldexp(x, -exponent) instead of constructing 2**1024.
    try:
        if case == "svd":
            algebra.streaming_svd(np.array([[1e308]]), 1)
        elif case == "polar":
            algebra.polar(np.eye(2) * 1e308)
        elif case == "sigma":
            defect.smallest_singular_value(np.array([[1e308]]), 0)
        else:
            dynamics.birkhoff_probe(np.arange(256) % 2 * 1e308)
    except PrecisionLoss:
        return


def test_48_empty_block():
    with pytest.raises(r.ResonaError):
        algebra.streaming_svd([np.empty((3, 0))], 1)


@pytest.mark.parametrize("memory", ["full", "checkpoint"])
def test_49_mutable_step_gradient(memory):
    def step(u, h, theta):
        u *= (1 + h * theta)
        return u

    def vjp(u, h, theta, w):
        return (1 + h * theta) * w, h * u * w

    try:
        out = dynamics.duhamel_grad(step, vjp, np.ones(1), np.ones(1), 1, 2,
                                    theta=np.array([1.]), memory=memory)
    except r.ResonaError:
        return
    np.testing.assert_allclose([out.u_final[0], out.grad[0]], [2.25, 1.5], rtol=1e-12)


def test_50_mutable_semigroup():
    def step(u, h):
        u *= np.exp(-h)
        return u

    initial = np.ones(1)
    try:
        out = defect.semigroup_certificate(step, initial, 1, 8)
    except r.ResonaError:
        return
    assert not out.accept or abs(out.solution[0] - math.exp(-1)) < 1e-12, (out, initial)


def test_51_regularized_column():
    try:
        out = dynamics.design_perturbation(np.diag([1., 2.]), np.array([[1.], [2.]]), reg=1)
    except r.ResonaError:
        return
    np.testing.assert_allclose(out, [[.2], [.5]], atol=1e-12)


def test_52_resolution():
    out = dynamics.birkhoff_probe(np.arange(256) % 2, rtol=.01)
    assert out.orbit_class == "undetermined", out


def test_53_nonconstant():
    x = 1e14 + np.arange(256) % 2
    assert np.std(x) == .5
    out = dynamics.birkhoff_probe(x)
    assert out.orbit_class != "constant", out


def test_54_no_missing_mass():
    diag, _ = operator.from_measure([1.], [1.], ref_measure=([1., 1e10], [.1, .9]))
    assert abs(diag[0] - 1.) < 1e-12, diag


@pytest.mark.parametrize("weights", [[-1., 2.], [0., 0.]])
def test_55_measure_validation(weights):
    with pytest.raises(r.ResonaError):
        operator.from_measure([1., 2.], weights)


def test_56_eigenvector_phases():
    try:
        d, _ = operator.from_eigenbasis([1., 2.], np.eye(2)*1j)
    except r.ResonaError:
        return
    np.testing.assert_allclose(d, [1., 2.])


def test_57_int_moment():
    s = r._core.Spectrum(np.array([100], dtype=np.int8), [1.])
    assert s.moment(2) == 10000


def test_58_imaginary_moment():
    try:
        m = r._core.Spectrum([1j], [1.]).moment(1)
    except r.ResonaError:
        return
    assert m == 1j, m


@pytest.mark.parametrize("v", [np.zeros(3), np.ones(3)])
def test_59_shape_consistency(v):
    with pytest.raises(r.ResonaError):
        apply(np.eye(2), np.exp, v)


def test_60_scalar_shape():
    with pytest.raises(r.ResonaError):
        quadform(np.eye(1), "inv", 2.)


@pytest.mark.parametrize("case", ["bool", "half"])
def test_61_dtype_error(case):
    try:
        if case == "bool":
            probe(np.eye(2, dtype=bool))
        else:
            dynamics.koopman(np.array([[1., 2., 4.]], dtype=np.float16))
    except r.ResonaError:
        return


@pytest.mark.parametrize("fn", ["fractional", "gmres", "minres", "blockcg", "polar", "clean"])
def test_62_array_api(fn):
    xp = pytest.importorskip("array_api_strict")
    a = xp.asarray([[2., 0.], [0., 3.]])
    b = xp.ones(2)
    if fn == "fractional":
        operator.fractional_power(a, .5, b)
    elif fn == "gmres":
        solve.gmres(lambda x: a @ x, b)
    elif fn == "minres":
        solve.minres(lambda x: a @ x, b)
    elif fn == "blockcg":
        solve.block_cg(lambda x: a @ x, b)
    elif fn == "polar":
        algebra.polar(a)
    else:
        rmt.clean_covariance(a, .5)


def test_63_exact_integer_claim():
    # Proposed stricter contract. The current one-ulp float margin also applies to ints.
    x = 2**100
    roots = solve.polynomial_roots_exact([1, -x])
    assert not roots.certifies([x + 10**14]), roots.exact_intervals


def test_64_lossy_integer_nodes():
    try:
        value = defect.spectral_mismatch([2**53], [2**53 + 1], norm="max")
    except PrecisionLoss:
        return
    assert value == 1.


def test_65_zero_weight_complexity():
    with pytest.raises(r.ResonaError):
        solve.spectral_complexity(r._core.Spectrum([1., 2.], [0., 0.]))


def test_66_weight_domain():
    with pytest.raises(r.ResonaError):
        r._core.Spectrum([1., 3.], [1j, 1.])


def test_67_beta_monotone():
    levels, ab = rmt.beta_levels(0., 1., .5, .25 + 1e-10, 5, return_params=True)
    assert ab[0] == ab[1]
    assert np.all(np.diff(levels) >= 0) and abs(levels[2] - .5) < 1e-8, (levels, ab)


def test_68_cg_euclidean_residual():
    # This tests the documentation's "residual" interpreted as Euclidean.
    a, b = np.diag([1., 4.]), np.array([2., 1.])
    steps = solve.spectral_complexity([1., 4.], eps=.7)["krylov_steps"]
    first_x = b * ((b @ b) / (b @ a @ b))
    actual = np.linalg.norm(b - a @ first_x) / np.linalg.norm(b)
    assert steps >= 2 or actual <= .7, (steps, actual)


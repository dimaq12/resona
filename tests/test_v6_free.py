"""resona 6.0 free subsystem: exact caustic time, grid shock time, transforms, convolutions."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import resona
from resona import free
from resona._core import errors as E
from resona._core.records import Spectrum

mp = pytest.importorskip("mpmath")


# ----------------------------------------------------------------------------- reference
def _ref_gap(L, Wt, i, eps):
    a, b = L[i], L[i + 1]
    lo, hi, u = a, b, (a + b) / 2
    for _ in range(400):
        d = [u - li for li in L]
        psi = sum(wi / di ** 3 for wi, di in zip(Wt, d))
        if psi > 0:
            lo = u
        elif psi < 0:
            hi = u
        else:
            break
        dpsi = -3 * sum(wi / di ** 4 for wi, di in zip(Wt, d))
        un = u - psi / dpsi
        if not (lo < un < hi):
            un = (lo + hi) / 2
        if abs(un - u) <= eps * abs(b - a):
            u = un
            break
        u = un
    return 1 / sum(wi / (u - li) ** 2 for wi, li in zip(Wt, L))


def _candidate_gaps(lam, w):
    """Gaps whose sampled min of Φ is within 1e-3 of the earliest closure (independent float scan)."""
    o = np.argsort(lam)
    lam, w = lam[o], w[o] / w.sum()
    t = []
    for i in range(lam.size - 1):
        u = np.linspace(lam[i], lam[i + 1], 803)[1:-1]
        phi = (w / (u[:, None] - lam[None, :]) ** 2).sum(axis=1)
        t.append(1.0 / phi.min())
    t = np.array(t)
    return [int(i) for i in np.nonzero(t <= t.min() * 1.001)[0]]


def reference(lam, w, dps=50):
    """Caustic time at ``dps`` digits (Newton/bisection on ψ in mpmath), weights normalised."""
    lam = np.asarray(lam, float)
    w = np.asarray(w, float)
    gaps = _candidate_gaps(lam, w)
    with mp.workdps(dps):
        pairs = sorted(zip([mp.mpf(float(x)) for x in lam], [mp.mpf(float(x)) for x in w]))
        W = sum(p[1] for p in pairs)
        L = [p[0] for p in pairs]
        Wt = [p[1] / W for p in pairs]
        eps = mp.mpf(10) ** (-dps + 5)
        return min(_ref_gap(L, Wt, i, eps) for i in gaps)


def ulps(t, ref):
    return float(abs(mp.mpf(t) - ref) / np.spacing(float(ref)))


def dyadic_weights(rng, n, bits=30):
    p = rng.dirichlet(np.ones(n))
    q = np.maximum(1, np.floor(p * 2 ** bits)).astype(np.int64)
    q[np.argmax(q)] += 2 ** bits - int(q.sum())
    return q / float(2 ** bits)


def random_measures():
    """The 36 random atomic measures of the caustic audit (seed 0): bulk + outliers."""
    rng = np.random.default_rng(0)
    out = []
    for n in (2, 3, 8, 32, 64, 128):
        for _ in range(6):
            if n == 2:
                lam = np.sort(rng.uniform(-3, 3, 2))
                w = dyadic_weights(rng, 2)
            else:
                k = int(rng.integers(1, n))
                lam = np.r_[np.sort(rng.uniform(0, 1, k)), np.sort(rng.uniform(1.5, 3.0, n - k))]
                w = dyadic_weights(rng, n)
            out.append((lam, w))
    return out


def _legacy_flow():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from resona import flow
    return flow


# ----------------------------------------------------------------------------- caustic_time
def test_caustic_two_equal_atoms_is_exactly_one():
    r = free.caustic_time((np.array([-1.0, 1.0]), np.array([0.5, 0.5])))
    assert r.t_c == 1.0 and r.gapless is False


def test_caustic_asymmetric_two_atoms_closed_form():
    lam, w = np.array([0.35, 3.458]), np.array([0.82, 0.18])
    t = free.caustic_time((lam, w)).t_c
    closed = (lam[1] - lam[0]) ** 2 / (w[0] ** (1 / 3) + w[1] ** (1 / 3)) ** 3
    assert t == pytest.approx(closed, rel=1e-14)
    assert ulps(t, reference(lam, w)) <= 1.0


def test_caustic_normalises_weights():
    lam = np.array([-1.0, 0.2, 1.5])
    a = free.caustic_time((lam, np.array([1.0, 2.0, 3.0]))).t_c
    b = free.caustic_time((lam, np.array([1.0, 2.0, 3.0]) / 6.0)).t_c
    assert abs(a - b) <= np.spacing(a)
    assert free.caustic_time((np.array([-1.0, 1.0]), np.array([1.0, 1.0]))).t_c == 1.0


@pytest.mark.parametrize("gap", [1e-3, 1e-4, 1e-5, 1e-8])
def test_caustic_close_atoms_within_one_ulp(gap):
    lam = np.array([0.0, 1.0, 1.0 + gap, 3.0])
    w = np.full(4, 0.25)
    t = free.caustic_time((lam, w)).t_c
    assert math.isfinite(t) and t > 0
    assert ulps(t, reference(lam, w)) <= 1.0


@pytest.mark.filterwarnings("ignore:.*is deprecated since resona 6.0.0:DeprecationWarning")
@pytest.mark.parametrize("gap", [1e-4, 1e-5, 1e-8])
def test_legacy_caustic_keeps_the_5_2_1_close_atom_failure(gap):
    """The deprecated flow.shock_time(caustic=True) is kept bit for bit, including its
    bracket failure on close atoms; the 6.0 verb answers."""
    lam = np.array([0.0, 1.0, 1.0 + gap, 3.0])
    w = np.full(4, 0.25)
    with np.errstate(all="ignore"), pytest.raises(ValueError):
        _legacy_flow().shock_time((lam, w), caustic=True)
    assert free.caustic_time((lam, w)).t_c == pytest.approx(gap ** 2 / 2, rel=1e-3)


def test_caustic_random_measures_regression_5_of_36():
    """5 of the 36 audit measures crash the 5.2.1 brentq read; the 6.0 verb is within
    one ulp of the 50-digit reference on every measure."""
    flow = _legacy_flow()
    crashed = 0
    worst = 0.0
    for lam, w in random_measures():
        try:
            with np.errstate(all="ignore"):
                flow.shock_time((lam, w), caustic=True, t_max=1e9)
        except ValueError:
            crashed += 1
        t = free.caustic_time((lam, w)).t_c
        worst = max(worst, ulps(t, reference(lam, w)))
    assert crashed == 5
    assert worst <= 1.0


def test_caustic_multi_atom_unequal_weights():
    lam = np.array([0.0, 1.0, 1.0 + 1e-5, 2.0])
    w = np.array([0.5, 0.3, 0.1, 0.02])
    t = free.caustic_time((lam, w)).t_c
    assert ulps(t, reference(lam, w)) <= 1.0
    lam2 = np.array([-2.0, -1.9, 0.5, 3.0])
    assert ulps(free.caustic_time((lam2, w)).t_c, reference(lam2, w)) <= 1.0


@pytest.mark.parametrize("alpha", [3.0, 1e-3, -2.5])
def test_caustic_scale_law(alpha):
    lam = np.array([-1.3, -0.2, 0.4, 2.0, 2.2])
    w = np.array([0.3, 0.2, 0.1, 0.25, 0.15])
    t = free.caustic_time((lam, w)).t_c
    ta = free.caustic_time((alpha * lam, w)).t_c
    assert ta == pytest.approx(alpha ** 2 * t, rel=4e-16 * 4)


def test_caustic_shift_law():
    lam = np.array([-1.3, -0.2, 0.4, 2.0, 2.2])
    w = np.array([0.3, 0.2, 0.1, 0.25, 0.15])
    t = free.caustic_time((lam, w)).t_c
    for c in (0.5, -7.0, 100.0):
        assert free.caustic_time((lam + c, w)).t_c == pytest.approx(t, rel=1e-12)


def test_caustic_gapless_cases():
    r = free.caustic_time((np.array([0.7]), np.array([1.0])))
    assert r.t_c == math.inf and r.gapless is True
    r = free.caustic_time((np.array([0.7, 0.7, 0.7]), np.array([0.2, 0.3, 0.5])))
    assert r.t_c == math.inf and r.gapless is True
    r = free.caustic_time((np.array([0.0, 1.0, 2.0]), np.array([1.0, 0.0, 0.0])))
    assert r.gapless is True


def test_caustic_probed_continuous_band_is_gapless():
    rng = np.random.default_rng(1)
    n = 400
    G = rng.standard_normal((n, n))
    H = (G + G.T) / np.sqrt(2 * n)
    sp = resona.operator.probe(H, krylov_dim=40, probes=4, seed=3)
    r = free.caustic_time(sp)
    assert r.gapless is True and r.t_c == math.inf


def test_caustic_horizon():
    meas = (np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    assert free.caustic_time(meas, t_max=2.0).t_c == 1.0
    r = free.caustic_time(meas, t_max=0.5)
    assert r.t_c == math.inf and r.gapless is False
    with pytest.raises(E.InvalidArgument):
        free.caustic_time(meas, t_max=0.0)


@pytest.mark.parametrize("bad, code", [
    ((np.array([0.0, 1.0]), np.array([0.5, -0.1])), E.InvalidArgument),
    ((np.array([0.0, 1.0]), np.array([0.0, 0.0])), E.InvalidArgument),
    ((np.array([0.0, np.nan]), np.array([0.5, 0.5])), E.NonFiniteInput),
    ((np.array([0.0, 1.0, 2.0]), np.array([0.5, 0.5])), E.ShapeError),
    (3.0, E.InvalidArgument),
])
def test_caustic_errors(bad, code):
    with pytest.raises(code):
        free.caustic_time(bad)


def test_caustic_accepts_spectrum_record_and_merges_duplicates():
    s = Spectrum(np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    assert free.caustic_time(s).t_c == 1.0
    a = free.caustic_time((np.array([0.0, 0.0, 1.0, 2.5]), np.array([0.1, 0.2, 0.3, 0.4]))).t_c
    b = free.caustic_time((np.array([0.0, 1.0, 2.5]), np.array([0.3, 0.3, 0.4]))).t_c
    assert a == pytest.approx(b, rel=1e-15)


def test_caustic_lens_law_with_legacy_on_normalised_measures():
    """old flow.shock_time(μ, caustic=True) ≡ free.caustic_time(Δ_F μ).t_c where 5.2.1 succeeds."""
    from resona._legacy._functor import call_translated
    flow = _legacy_flow()
    n_none = 0
    for lam, w in random_measures()[:24]:
        # 5.2.1 defaults (t_max=4.0): Δ_F injects the old horizon
        old = flow.shock_time((lam, w), caustic=True)
        new = call_translated("flow.shock_time", (lam, w), caustic=True)
        if old is None:                       # value map: 5.2.1 None ↔ 6.0 (inf, not gapless)
            n_none += 1
            assert new.t_c == math.inf and not new.gapless
        else:
            assert new.t_c == pytest.approx(old, rel=1e-13)
            assert free.caustic_time((lam, w)).t_c == pytest.approx(old, rel=1e-13)
        # an explicit horizon is forwarded unchanged
        old9 = flow.shock_time((lam, w), 1e9, caustic=True)
        assert call_translated("flow.shock_time", (lam, w), 1e9, caustic=True).t_c == pytest.approx(old9, rel=1e-13)
    # beyond the horizon: 5.2.1 None ↔ 6.0 inf (not gapless)
    meas = (np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    assert flow.shock_time(meas, 0.5, caustic=True) is None
    r = call_translated("flow.shock_time", meas, 0.5, caustic=True)
    assert r.t_c == math.inf and not r.gapless


def test_caustic_large_measure_is_fast_and_correct():
    rng = np.random.default_rng(5)
    lam = np.r_[rng.uniform(0, 1, 1500), rng.uniform(1.4, 2.0, 500)]
    w = rng.uniform(0.5, 1.5, lam.size)
    r = free.caustic_time((lam, w))
    assert 0 < r.t_c < math.inf
    # the earliest closure is in some tiny gap; the bulk/outlier gap closes later
    o = np.argsort(lam)
    assert r.t_c <= (np.diff(lam[o]).max()) ** 2


# ----------------------------------------------------------------------------- shock_time
def test_shock_time_grid_read_is_earlier_than_caustic():
    meas = (np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    t = free.shock_time(meas)
    assert 0.8 < t < 1.0
    assert t == _legacy_flow().shock_time(meas)


def test_shock_time_has_no_caustic_switch():
    meas = (np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    with pytest.raises(TypeError):
        free.shock_time(meas, caustic=True)
    assert free.shock_time((np.array([0.3]), np.array([1.0]))) is None


def test_shock_time_scale_law():
    meas = (np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    c = 3.0
    t1 = free.shock_time(meas, t_max=4.0, eta=2e-3)
    t2 = free.shock_time((c * meas[0], meas[1]), t_max=4.0 * c * c, eta=2e-3 * c)
    assert t2 == pytest.approx(c * c * t1, rel=1e-9)


# ----------------------------------------------------------------------------- transforms
def test_cauchy_matches_core_stieltjes():
    from resona._core import stieltjes
    lam = np.array([-1.0, 0.3, 2.0])
    w = np.array([0.2, 0.5, 0.3])
    z = np.array([3.0 + 0.1j, -2.0 + 1j])
    assert np.allclose(free.cauchy((lam, w), z), stieltjes(lam, w, z), rtol=1e-14)
    with pytest.raises(E.InvalidArgument):
        free.cauchy((lam, w), z, with_err=True)
    with pytest.raises(E.InvalidArgument):
        free.cauchy((lam, w), z, on="nope")


def test_r_transform_is_additive_under_boxplus_for_semicircles():
    """R of the semicircle of variance s is s·w; boxplus moments add the cumulants."""
    a = (np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    b = (np.array([-2.0, 0.0, 2.0]), np.array([0.25, 0.5, 0.25]))
    m = free.boxplus(a, b, order=4)
    k = free.cumulants(list(m))
    ka = free.cumulants([0.0, 1.0, 0.0, 1.0])
    kb = free.cumulants([0.0, 2.0, 0.0, 8.0])
    assert np.allclose(k, np.add(ka, kb), atol=1e-12)
    w = 0.1
    assert free.r_transform(a, w) == pytest.approx(w / (1 + np.sqrt(1 + 4 * w * w)) * 2, rel=1e-6)


def test_boxplus_spectrum_level_returns_a_core_spectrum():
    a = (np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    s = free.boxplus(a, a, order=6, level="spectrum")
    assert isinstance(s, Spectrum) and s.mass == pytest.approx(1.0)
    assert s.moment(2) == pytest.approx(2.0, rel=1e-10)
    with pytest.raises(E.InvalidArgument):
        free.boxplus(a, a, level="matrix")


def test_s_transform_unreachable_target_is_domain_error():
    s = (np.array([1.0, 2.0]), np.array([0.5, 0.5]))
    assert free.s_transform(s, 0.5) > 0
    with pytest.raises(E.DomainError):
        free.s_transform(s, -5.0)


def test_cumulants_of_the_symmetric_bernoulli():
    k = free.cumulants([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    assert k[0] == 0 and k[1] == pytest.approx(1.0) and k[3] == pytest.approx(-1.0)
    assert np.allclose(free.moments_from_cumulants(k), [0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    with pytest.raises(E.InvalidArgument):
        free.cumulants([1.0, 2.0], on="spectrum")


def test_pastur_subordination_codes_and_value():
    lam, w = np.array([-1.0, 1.0]), np.array([0.5, 0.5])
    GA = lambda z: free.cauchy((lam, w), z)
    z = 0.3 + 0.5j
    g = free.pastur_subordination(GA, z, 0.25)
    assert abs(g - GA(z - 0.25 * g)) < 1e-10
    with pytest.raises(E.InvalidArgument):
        free.pastur_subordination(GA, z, -1.0)


def test_burgers_flow_density_has_unit_mass():
    meas = (np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    xs = np.linspace(-4, 4, 4001)
    rho = free.burgers_flow(meas, 1.5, xs)
    mass = float(np.sum(rho) * (xs[1] - xs[0]))
    assert mass == pytest.approx(1.0, abs=2e-2)


def test_freeness_defect_separates_free_from_commuting():
    rng = np.random.default_rng(0)
    n = 300
    A = np.diag(np.sign(rng.standard_normal(n)))
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    B_free = Q @ A @ Q.T
    d_free = free.freeness_defect(lambda v: A @ v, lambda v: B_free @ v, n)
    d_same = free.freeness_defect(lambda v: A @ v, lambda v: A @ v, n)
    assert d_free < 0.2 < d_same


def test_brown_measure_shape_errors_are_coded():
    A = np.random.default_rng(0).standard_normal((20, 20)) / np.sqrt(20)
    with pytest.raises(E.ShapeError):
        free.brown_measure(A, grid=(0, 1, 2))
    with pytest.raises(E.OperatorAccessError):
        free.brown_measure(lambda v: A @ v)

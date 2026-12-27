"""dynamics.birkhoff_probe: weighted Birkhoff averages on a bare observation series."""
from __future__ import annotations

import inspect
import math
import sys
import types

import numpy as np
import pytest

from resona import dynamics
from resona._core import errors as E
from resona.dynamics import BirkhoffResult, birkhoff_probe

PHI = (math.sqrt(5) - 1) / 2


def circle_rotation(omega, T, phase=0.1):
    n = np.arange(T)
    th = 2 * math.pi * (phase + omega * n)
    return np.vstack([np.cos(th) + 0.3 * np.sin(2 * th), np.sin(th)])


def standard_map(K, theta0, p0, T):
    th, p = theta0, p0
    out = np.empty((2, T))
    for n in range(T):
        p = p + K * math.sin(th)
        th = (th + p) % (2 * math.pi)
        out[0, n], out[1, n] = math.cos(th), math.sin(p)
    return out


@pytest.fixture(scope="module")
def series():
    return {"torus": circle_rotation(PHI, 4096), "rational": circle_rotation(0.2, 4096),
            "sm_regular": standard_map(0.5, 0.0, 1.3, 20000), "sm_short": standard_map(0.5, 0.0, 1.3, 1024),
            "sm_chaos5": standard_map(5.0, 0.3, 0.2, 20000), "sm_chaos15": standard_map(1.5, 0.5, 0.5, 20000)}


EXPECTED = {"torus": "quasi_periodic", "rational": "periodic", "sm_regular": "quasi_periodic",
            "sm_chaos5": "chaotic", "sm_chaos15": "chaotic"}


def test_signature_is_the_locked_one():
    sig = inspect.signature(birkhoff_probe)
    assert list(sig.parameters) == ["trajectory", "max_period", "rtol"]
    assert sig.parameters["max_period"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["max_period"].default is None and sig.parameters["rtol"].default is None
    assert dynamics.birkhoff_probe is birkhoff_probe


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_classes_no_false_rejects(series, name):
    r = birkhoff_probe(series[name])
    assert isinstance(r, BirkhoffResult)
    assert r.orbit_class == EXPECTED[name]
    assert r.T_min == 256 and r.n_times == series[name].shape[1]


def test_constant_and_one_dimensional_input():
    r = birkhoff_probe(np.full(1000, 3.0))
    assert r.orbit_class == "constant" and r.drift_rel == 0.0 and r.period == 1
    x = circle_rotation(PHI, 1024)[0]
    assert birkhoff_probe(x).orbit_class == "quasi_periodic"


def test_separation_of_regular_and_chaotic(series):
    tor = birkhoff_probe(series["torus"]).drift_rel
    cha = birkhoff_probe(series["sm_chaos5"]).drift_rel
    assert math.log10(cha / tor) > 8


def test_period_and_rotation_number(series):
    r = birkhoff_probe(series["rational"])
    assert r.period == 5 and r.rotation_number == pytest.approx(0.2, abs=1e-9)
    q = birkhoff_probe(series["torus"])
    assert q.period is None and q.rotation_number == pytest.approx(1 - PHI, abs=1e-9)
    assert birkhoff_probe(series["sm_chaos5"]).rotation_number is None


def test_complex_rotation_number_keeps_the_sign():
    n = np.arange(2048)
    z = np.exp(2j * math.pi * 0.3 * n)
    assert birkhoff_probe(z).rotation_number == pytest.approx(0.3, abs=1e-9)
    assert birkhoff_probe(z.conj()).rotation_number == pytest.approx(0.7, abs=1e-9)


def test_tmin_curve():
    """T_min = 256: the golden torus needs it to fall below the default rtol."""
    d = {}
    for T in (128, 256, 512):
        x = circle_rotation(PHI, T)
        h = T // 2
        w = lambda N: (lambda s: np.exp(-1 / (s * (1 - s))) / np.exp(-1 / (s * (1 - s))).sum())((np.arange(N) + .5) / N)
        a, b = x[:, :h] @ w(h), x[:, h:2 * h] @ w(h)
        d[T] = float(np.max(np.abs(a - b) / x.std(axis=1)))
    assert d[128] > 1e-8 >= d[256] and d[512] < d[256]


# ----------------------------------------------------------------------------- certificate fields
def _recheck(r, x, rtol=1e-8):
    """Recompute drift_rel from the returned half averages and scale, and the class from the rule."""
    x = np.atleast_2d(x)
    a, b = r.half_averages
    live = r.scale > 1e-14 * np.abs(x).max(axis=1)
    drift = float(np.max(np.abs(a - b)[live] / r.scale[live]))
    ok = abs(drift - r.drift_rel) <= 1e-12 * max(drift, 1e-300)
    re = r.rtol_effective
    if r.period is not None and r.n_times >= 2 * r.period:
        want = {"periodic"}
    elif r.drift_rel <= re:
        want = {"periodic", "quasi_periodic"}
    elif r.drift_rel >= math.sqrt(re):
        want = {"chaotic"}
    else:
        want = {"undetermined"}
    if re >= 1e-3 and re > rtol and r.period is None:
        want = want | {"undetermined"}
    ok &= r.orbit_class in want
    ok &= (r.period is not None) == (r.orbit_class in ("periodic", "constant"))
    return ok


@pytest.mark.parametrize("name", ["torus", "rational", "sm_chaos5", "sm_short"])
def test_strong_recheck_and_corruption(series, name):
    r = birkhoff_probe(series[name])
    assert _recheck(r, series[name])
    import dataclasses
    bad = dataclasses.replace(r, drift_rel=r.drift_rel * 10 + 1e-3)
    assert not _recheck(bad, series[name])


# ----------------------------------------------------------------------------- planted faults
def test_planted_faults(series):
    x = series["torus"]
    faults = {}
    faults["noise_1e-6_on_torus"] = birkhoff_probe(x + 1e-6 * np.random.default_rng(3).standard_normal(x.shape))
    miss = int(faults["noise_1e-6_on_torus"].orbit_class == "quasi_periodic")
    for bad in (lambda: birkhoff_probe(x[:, :100]), lambda: birkhoff_probe(np.array([1.0, np.nan] * 200))):
        try:
            bad()
            miss += 1
        except E.ResonaError:
            pass
    # a slowly drifting torus (non-stationary) must not pass as regular
    drift = x + 1e-3 * np.linspace(0, 1, x.shape[1])
    miss += int(birkhoff_probe(drift).regular)
    # a periodic orbit called a torus at a lax period search
    miss += int(birkhoff_probe(series["rational"]).orbit_class != "periodic")
    assert miss == 0


# ----------------------------------------------------------------------------- essentiality
def test_each_parameter_changes_output(series):
    assert birkhoff_probe(series["torus"]).orbit_class != birkhoff_probe(series["sm_chaos5"]).orbit_class
    assert (birkhoff_probe(series["rational"], max_period=1).orbit_class
            != birkhoff_probe(series["rational"]).orbit_class)
    assert (birkhoff_probe(series["sm_short"], rtol=1e-8).orbit_class
            != birkhoff_probe(series["sm_short"], rtol=1e-5).orbit_class)


# ----------------------------------------------------------------------------- laws
@pytest.mark.parametrize("a, b", [(1.0, 0.0), (1e6, 3.0), (1e-6, 0.5), (-2.0, 100.0), (1e-30, 0.0), (1e30, 0.0)])
def test_affine_invariance(series, a, b):
    """drift_rel is invariant up to the digits a·x + b keeps.  Each sample of
    y = fl(a·x + b) is off by u·|y|, and each half average Σ w_n y_n (Σ w = 1, h
    terms, blocked or pairwise summation) by ⌈log₂ h⌉·u·max|y|; in units of
    std(y) = |a|·std(x) that is (2 + 2⌈log₂ h⌉)·u·max|y|/std(y) — for a = 1e-6,
    b = 0.5 the shift alone costs log₁₀(|b|/(|a|·std)) ≈ 5.8 digits, ≈ 2.4e-9
    absolute, far above rel = 1e-8 of a drift of 5e-3."""
    u = np.finfo(float).eps / 2
    for name in ("torus", "rational", "sm_chaos5"):
        x = series[name]
        y = a * x + b
        r0, r = birkhoff_probe(x), birkhoff_probe(y)
        assert r.orbit_class == r0.orbit_class and r.period == r0.period
        if r0.orbit_class == "chaotic":
            digits = (2 + 2 * math.ceil(math.log2(x.shape[1] // 2))) * u
            lost = digits * float(np.max(np.abs(y).max(axis=1) / y.std(axis=1))
                                  + np.max(np.abs(x).max(axis=1) / x.std(axis=1)))
            assert abs(r.drift_rel - r0.drift_rel) <= 1e-8 * r0.drift_rel + lost
        else:
            assert r.drift_rel <= r.rtol_effective


def test_time_shift_and_feature_permutation(series):
    for name in ("torus", "rational", "sm_chaos5"):
        x = series[name]
        assert birkhoff_probe(x[:, 37:]).orbit_class == birkhoff_probe(x).orbit_class
        r, rp = birkhoff_probe(x), birkhoff_probe(x[::-1])
        assert rp.orbit_class == r.orbit_class and rp.drift_rel == r.drift_rel and rp.period == r.period


def test_no_absolute_threshold(series):
    """The decision reads drift / std only: an absolute drift far above any fixed threshold is still regular."""
    r = birkhoff_probe(1e12 * series["torus"])
    assert r.orbit_class == "quasi_periodic"
    assert np.max(np.abs(r.half_averages[0] - r.half_averages[1])) > 1e-6


# ----------------------------------------------------------------------------- numeric-risk lattice
def _complex_rank_deficient(T=2048):
    n = np.arange(T)
    z = np.exp(2j * math.pi * (PHI * n + 0.1)) + 0.2 * np.exp(4j * math.pi * PHI * n)
    return np.vstack([z, 2 * z, z.real])            # rank-deficient feature set, complex dtype


@pytest.mark.parametrize("scale", [1e-30, 1e30])
def test_lattice_cells_complex_rank_deficient_scaled(scale):
    x = _complex_rank_deficient()
    r0, r = birkhoff_probe(x), birkhoff_probe(scale * x)
    assert r0.orbit_class == r.orbit_class == "quasi_periodic"
    assert r.rotation_number == pytest.approx(PHI, abs=1e-9)


def _fake_torch(monkeypatch):
    mod = types.ModuleType("torch")

    class Tensor:
        def __init__(self, a):
            self._a = np.asarray(a)
            self.shape, self.dtype, self.ndim, self.device = self._a.shape, self._a.dtype, self._a.ndim, "cpu"

    Tensor.__module__ = "torch"
    mod.Tensor = Tensor
    monkeypatch.setitem(sys.modules, "torch", mod)
    return Tensor


def test_guards(monkeypatch, series):
    with pytest.raises(E.ShapeError):
        birkhoff_probe(np.ones((2, 3, 300)))
    with pytest.raises(E.InvalidArgument):            # 1×1 edge and every series below T_min
        birkhoff_probe(np.ones((1, 1)))
    with pytest.raises(E.InvalidArgument):
        birkhoff_probe(np.ones(255) * np.arange(255))
    try:
        import torch
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
    except ImportError:
        T = _fake_torch(monkeypatch)
    with pytest.raises(E.BackendMismatch):
        birkhoff_probe(T(series["torus"]))


def test_errors(series):
    x = series["torus"]
    for kw in (dict(rtol=0.0), dict(rtol=1.0), dict(rtol="a"), dict(max_period=0), dict(max_period=2.5),
               dict(max_period=True)):
        with pytest.raises(E.InvalidArgument):
            birkhoff_probe(x, **kw)
    with pytest.raises(E.NonFiniteInput):
        birkhoff_probe(np.where(np.arange(x.shape[1]) == 7, np.inf, x))
    with pytest.raises(E.InvalidArgument):
        birkhoff_probe(np.array(["a"] * 300))


def test_record_is_frozen(series):
    r = birkhoff_probe(series["torus"])
    with pytest.raises(Exception):
        r.drift_rel = 0.0

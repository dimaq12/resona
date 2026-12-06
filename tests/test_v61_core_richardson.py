"""Shared Richardson kernel: Neville tableau, extrapolation estimate, observed orders."""
from __future__ import annotations

import math

import numpy as np
import pytest

from resona._core import _richardson as R
from resona._core.errors import InvalidArgument, NonFiniteInput, ShapeError


def _series(h, orders=(1, 2, 3), coef=(0.7, -1.3, 0.4), Q=2.5):
    return Q + sum(c * h ** p for c, p in zip(coef, orders))


def test_tableau_removes_known_expansion_exactly():
    hs = [0.1 / 2 ** k for k in range(4)]
    vals = [_series(h) for h in hs]
    est = R.richardson_extrapolate(vals, (1, 2, 3))
    assert abs(est.value - 2.5) < 1e-13
    assert est.orders == (1.0, 2.0, 3.0)
    assert len(est.tableau) == 4 and est.tableau[3][:3] == [None, None, None]


def test_even_orders_for_symmetric_scheme():
    hs = [0.2 / 2 ** k for k in range(3)]
    vals = [_series(h, orders=(2, 4), coef=(1.0, 0.5)) for h in hs]
    assert abs(R.richardson_extrapolate(vals, R.expansion_orders(None, 2)).value - 2.5) < 1e-14
    # wrong orders leave an O(h) residual
    assert abs(R.richardson_extrapolate(vals, (1, 2)).value - 2.5) > 1e-4


def test_estimate_bounds_error_in_asymptotic_regime():
    for m in (1, 2, 3):
        hs = [0.05 / 2 ** k for k in range(m + 1)]
        vals = [_series(h, orders=(1, 2, 3, 4), coef=(0.7, -1.3, 0.4, 2.0)) for h in hs]
        est = R.richardson_extrapolate(vals, (1, 2, 3, 4))
        assert abs(est.value - 2.5) <= est.estimate


def test_ratio_other_than_two():
    hs = [0.3 / 3 ** k for k in range(3)]
    vals = [_series(h, orders=(1, 2), coef=(1.0, 1.0)) for h in hs]
    assert abs(R.richardson_extrapolate(vals, (1, 2), ratio=3).value - 2.5) < 1e-14


def test_arrays_and_complex():
    hs = [0.1 / 2 ** k for k in range(3)]
    Q = np.array([1 + 2j, -3j, 0.5])
    vals = [Q + h * np.array([1, 1j, 2]) + h * h * np.array([0.3, -1, 1j]) for h in hs]
    est = R.richardson_extrapolate(vals, (1, 2))
    np.testing.assert_allclose(est.value, Q, atol=1e-14)
    assert est.value.shape == (3,)


def test_observed_orders_and_defects():
    hs = [0.1 / 2 ** k for k in range(5)]
    for p in (1, 2, 4):
        vals = [_series(h, orders=(p,), coef=(1.0,)) for h in hs]
        obs = R.observed_orders(vals)
        assert len(obs) == 3 and all(abs(o - p) < 1e-4 for o in obs)
        assert R.orders_consistent(obs, p) and not R.orders_consistent(obs, p + 1)
    d = R.successive_defects([1.0, 1.0, 0.5])
    assert d == [0.0, 0.5]
    assert math.isnan(R.observed_orders([1.0, 1.0, 0.5])[0])
    assert not R.orders_consistent([float("nan")], 1) and not R.orders_consistent([], 1)


def test_expansion_orders():
    assert R.expansion_orders(None, 3) == (2, 4, 6)
    assert R.expansion_orders(1, 3) == (1, 2, 3)
    assert R.expansion_orders(3, 3, even_base=True) == (2, 3, 4)
    assert R.expansion_orders(1, 4, even_base=True) == (1, 2, 3, 4)
    assert R.expansion_orders(4, 3, even_base=True) == (2, 4, 5)
    assert R.expansion_orders(2, 0) == ()
    for bad in (0, 1.5, -1):
        with pytest.raises(InvalidArgument):
            R.expansion_orders(bad, 2)
    with pytest.raises(InvalidArgument):
        R.expansion_orders(None, -1)


def test_laws_scaling_and_shift():
    hs = [0.1 / 2 ** k for k in range(4)]
    vals = [_series(h, orders=(1, 2, 3, 4), coef=(1, 1, 1, 1)) for h in hs]
    e = R.richardson_extrapolate(vals, (1, 2, 3))
    for c in (1e-30, -3.0, 1e30):
        ec = R.richardson_extrapolate([c * v for v in vals], (1, 2, 3))
        assert abs(ec.value - c * e.value) <= 1e-13 * abs(c * e.value)
        assert abs(ec.estimate - abs(c) * e.estimate) <= 1e-9 * abs(c) * e.estimate
        assert abs(ec.relative - e.relative) <= 1e-9 * e.relative
    es = R.richardson_extrapolate([v + 10.0 for v in vals], (1, 2, 3))
    assert abs(es.estimate - e.estimate) <= 1e-6 * e.estimate
    assert R.observed_orders([v + 10.0 for v in vals]) == pytest.approx(R.observed_orders(vals), rel=1e-6)


def test_each_parameter_changes_output():
    hs = [0.1 / 2 ** k for k in range(3)]
    vals = [_series(h) for h in hs]
    base = R.richardson_extrapolate(vals, (1, 2)).value
    assert R.richardson_extrapolate(vals, (2, 3)).value != base
    assert R.richardson_extrapolate(vals, (1, 2), ratio=3).value != base
    assert R.richardson_extrapolate(vals[:2], (1, 2)).value != base


def test_planted_faults_detected():
    """A sequence whose real order differs from the declared one is flagged by the observed orders."""
    hs = [0.01 / 2 ** k for k in range(5)]
    miss = 0
    # declared 2, real 1 / real 0.5 / real 3 / oscillating
    faults = [[_series(h, orders=(1,), coef=(1,)) for h in hs],
              [_series(h, orders=(0.5,), coef=(1,)) for h in hs],
              [_series(h, orders=(3,), coef=(1,)) for h in hs],
              [2.5 + (-1) ** k * hs[k] ** 2 * (1 + k) for k in range(5)]]
    for f in faults:
        miss += int(R.orders_consistent(R.observed_orders(f), 2))
    clean = [_series(h, orders=(2, 3), coef=(1, 0.1)) for h in hs]
    assert miss == 0
    assert R.orders_consistent(R.observed_orders(clean), 2)


def test_errors():
    with pytest.raises(InvalidArgument):
        R.richardson_extrapolate([1.0], (1,))
    with pytest.raises(InvalidArgument):
        R.richardson_tableau([1.0, 2.0], (0,))
    with pytest.raises(InvalidArgument):
        R.richardson_tableau([1.0, 2.0], (1,), ratio=1.0)
    with pytest.raises(ShapeError):
        R.richardson_tableau([np.zeros(2), np.zeros(3)], (1,))
    with pytest.raises(NonFiniteInput):
        R.richardson_extrapolate([1.0, np.inf], (1,))
    with pytest.raises(InvalidArgument):
        R.richardson_step(1.0, 2.0, 0)


def test_no_orders_returns_finest_value_and_raw_difference():
    e = R.richardson_extrapolate([1.0, 0.5, 0.25], ())
    assert e.value == 0.25 and e.estimate == 0.25 and e.orders == ()

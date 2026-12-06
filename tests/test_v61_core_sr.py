"""Shiryaev–Roberts stall detector kernel (resona._core._sr)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from resona._core import errors as E
from resona._core._sr import SRStall, sr_stall, sr_statistic


def test_recursion_equals_explicit_sum_certificate():
    rng = np.random.default_rng(0)
    for p0, p1 in [(0.1, 0.9), (0.05, 0.5), (0.3, 0.7)]:
        xi = rng.random(60) < 0.4
        r, best = [1.0], 1.0                              # residual history realising xi
        for x in xi:
            r.append(best * (1.05 if x else 0.9))
            best = min(best, r[-1])
        v = sr_stall(r, p0=p0, p1=p1, threshold=1e300, progress=0.99)
        assert np.array_equal(v.indicators, xi)
        np.testing.assert_allclose(v.statistic, sr_statistic(xi, p0=p0, p1=p1), rtol=1e-12)


def test_planted_recursion_fault_is_caught_by_the_explicit_sum():
    xi = np.array([1, 0, 1, 1, 0, 1, 1, 1], bool)
    good = sr_statistic(xi)
    det = SRStall()
    stat = []
    for x in xi:
        det.update(bool(x))
        stat.append(float(det.statistic))
    np.testing.assert_allclose(stat, good, rtol=1e-13)
    planted = np.array(stat) * (1 + 1e-6)                  # a corrupted statistic
    assert not np.allclose(planted, good, rtol=1e-9, atol=0)


def test_geometric_convergence_never_alarms():
    for rate in (0.98, 0.9, 0.5, 1e-3):
        r = rate ** np.arange(2000.0)
        r = r[r > 1e-300]
        v = sr_stall(r)
        assert not v.stalled and v.index is None


def test_noisy_convergence_with_rare_setbacks_does_not_alarm():
    rng = np.random.default_rng(1)
    steps = np.where(rng.random(3000) < 0.05, 1.02, 0.95)  # 5 % non-improving samples
    v = sr_stall(np.cumprod(steps))
    assert not v.stalled


@pytest.mark.parametrize("onset", [3, 40, 400])
def test_planted_plateau_is_detected_within_six_samples(onset):
    r = np.concatenate([0.9 ** np.arange(onset + 1.0), np.full(50, 0.9 ** onset)])
    v = sr_stall(r)
    assert v.stalled
    assert onset < v.index <= onset + 6


def test_limit_cycle_alarms():
    r = np.tile([1e-3, 2e-3], 40)                           # period-2 residual: never 1 % better
    assert sr_stall(r).stalled


def test_false_alarm_run_length_exceeds_threshold():
    """Under no change E[R_n] = n: the mean run length to a false alarm is at least the threshold."""
    rng = np.random.default_rng(2)
    thr, p0 = 50.0, 0.1
    runs = []
    for _ in range(300):
        det = SRStall(p0=p0, p1=0.9, threshold=thr)
        n = 0
        while not det.update(bool(rng.random() < p0)):
            n += 1
            if n > 100000:
                break
        runs.append(n)
    assert np.mean(runs) >= thr


def test_batched_detector_is_columnwise_and_select_keeps_state():
    det = SRStall(shape=(3,))
    for k in range(12):
        res = np.array([0.5 ** k, 1.0, 0.5 ** k])
        out = det.observe(res)
    assert out.tolist() == [False, True, False]
    det.select(np.array([True, True, False]))
    assert det.statistic.shape == (2,) and det.alarm.tolist() == [False, True]
    single = SRStall()
    for k in range(12):
        single.observe(1.0)
    assert single.alarm and float(single.statistic) == pytest.approx(float(det.statistic[1]))


def test_each_parameter_changes_the_verdict():
    r = np.concatenate([0.5 ** np.arange(5.0), np.full(4, 0.5 ** 4)])
    base = sr_stall(r)
    assert sr_stall(r, threshold=10.0).index != base.index
    assert not np.allclose(sr_stall(r, p0=0.4, p1=0.6).statistic, base.statistic)
    slow = 0.995 ** np.arange(30.0)
    assert sr_stall(slow, progress=0.99).stalled != sr_stall(slow, progress=0.999).stalled


@pytest.mark.parametrize("kw", [dict(p0=0.9, p1=0.1), dict(p0=0.0), dict(p1=1.0), dict(threshold=1.0),
                                dict(threshold=math.inf), dict(progress=0.0), dict(progress=1.5)])
def test_bad_parameters_raise_invalid_argument(kw):
    with pytest.raises(E.InvalidArgument):
        sr_stall([1.0, 0.5], **kw)


def test_nonfinite_residuals_raise():
    with pytest.raises(E.NonFiniteInput):
        sr_stall([1.0, np.nan])
    with pytest.raises(E.NonFiniteInput):
        SRStall().observe(np.nan)

"""Shiryaev–Roberts stall detector for fixed-point iterations.

An iteration that is still converging makes steady relative progress; one
that sits on a limit cycle or a slow plateau does not.  Each check reports a
binary indicator ξ_n = 1 ("no progress": the residual did not drop below
``progress`` times the best residual sampled so far, so a limit cycle counts
as no progress).  Before a change the
indicators are Bernoulli(p0) (occasional non-improving checks), after it
Bernoulli(p1).  The Shiryaev–Roberts statistic

    R_n = (1 + R_{n−1}) · Λ_n,   R_0 = 0,
    Λ_n = p1/p0 if ξ_n = 1, (1 − p1)/(1 − p0) otherwise,

is the sum over all candidate change points j ≤ n of the likelihood ratio
Π_{i=j..n} Λ_i, and the detector raises an alarm the first time R_n exceeds
``threshold``.  Under no change E[R_n] = n, so the mean time to a false alarm
is at least ``threshold`` checks; after a change the expected detection delay
is about log(threshold)/KL(p1‖p0) checks (≈ 4.3 at the defaults).

``SRStall`` is the online detector (scalar or vectorised over a batch of
independent iterations); ``sr_stall`` runs it over a recorded residual history
and ``sr_statistic`` recomputes R_n from the indicators by the explicit sum,
the closed form the recursion must reproduce.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .errors import InvalidArgument, NonFiniteInput

__all__ = ["SRStall", "SRVerdict", "sr_stall", "sr_statistic"]


def _check(p0, p1, threshold, progress):
    p0, p1, threshold, progress = float(p0), float(p1), float(threshold), float(progress)
    if not (0.0 < p0 < p1 < 1.0):
        raise InvalidArgument(f"need 0 < p0 < p1 < 1, got p0={p0}, p1={p1}")
    if not (threshold > 1.0 and math.isfinite(threshold)):
        raise InvalidArgument(f"threshold must be a finite number > 1, got {threshold}")
    if not (0.0 < progress <= 1.0):
        raise InvalidArgument(f"progress must lie in (0, 1], got {progress}")
    return p0, p1, threshold, progress


class SRStall:
    """Online Shiryaev–Roberts detector of a stalled iteration.

    SRStall(p0=0.1, p1=0.9, threshold=1e4, progress=0.99, shape=())

    ``update(no_progress)`` feeds one indicator (a bool, or a bool array of
    ``shape`` for a batch of iterations) and returns the alarm flag(s).
    ``observe(residual)`` derives the indicator from a sampled residual: no
    progress when ``residual > progress * best`` with ``best`` the smallest
    residual sampled so far (the first sample only stores the reference).  ``statistic`` is the current R_n, ``alarm`` the
    sticky alarm flag, ``n`` the number of indicators seen.
    """

    def __init__(self, p0: float = 0.1, p1: float = 0.9, threshold: float = 1e4,
                 progress: float = 0.99, shape=()):
        self.p0, self.p1, self.threshold, self.progress = _check(p0, p1, threshold, progress)
        self.log_up = math.log(self.p1 / self.p0)
        self.log_down = math.log((1.0 - self.p1) / (1.0 - self.p0))
        self.shape = np.zeros(shape).shape
        self.statistic = np.zeros(self.shape)
        self.alarm = np.zeros(self.shape, bool)
        self.best = np.full(self.shape, np.nan)
        self.n = 0
        self._seen = 0

    def update(self, no_progress):
        """Feed one indicator (True = no progress); return the alarm flag(s)."""
        xi = np.asarray(no_progress, bool)
        lam = np.where(xi, self.log_up, self.log_down)
        self.statistic = (1.0 + self.statistic) * np.exp(lam)
        self.alarm = self.alarm | (self.statistic > self.threshold)
        self.n += 1
        return bool(self.alarm) if self.alarm.ndim == 0 else self.alarm.copy()

    def observe(self, residual):
        """Feed one sampled residual; the first call only stores the reference."""
        r = np.array(np.broadcast_to(np.asarray(residual, float), self.shape))
        if np.isnan(r).any():
            raise NonFiniteInput("residual is NaN")
        if self._seen == 0:
            self.best, self._seen = r, 1
            return bool(self.alarm) if self.alarm.ndim == 0 else self.alarm.copy()
        out = self.update(r > self.progress * self.best)
        self.best = np.minimum(self.best, r)
        return out

    def select(self, keep):
        """Restrict a batched detector to the iterations ``keep`` (bool mask or indices)."""
        self.statistic = self.statistic[keep]
        self.alarm = self.alarm[keep]
        self.best = self.best[keep]
        self.shape = self.statistic.shape
        return self


@dataclass(frozen=True)
class SRVerdict:
    """Outcome of ``sr_stall`` over a residual history.

    ``stalled``     an alarm was raised
    ``index``       position (in the residual history) of the first alarm, or None
    ``statistic``   R_n after each indicator (length len(residuals) − 1)
    ``indicators``  the no-progress indicators ξ_n
    """

    stalled: bool
    index: Optional[int]
    statistic: np.ndarray
    indicators: np.ndarray


def sr_stall(residuals, *, p0: float = 0.1, p1: float = 0.9, threshold: float = 1e4,
             progress: float = 0.99) -> SRVerdict:
    """Run the Shiryaev–Roberts stall detector over a sampled residual history.

    sr_stall(residuals, *, p0=0.1, p1=0.9, threshold=1e4, progress=0.99) -> SRVerdict

    Indicator n compares residual n with the best earlier residual: no
    progress when ``residuals[n] > progress * min(residuals[:n])``.  Returns the first alarm
    position and the statistic trajectory.  A residual history that keeps
    dropping by more than 1 % per sample never alarms; a plateau alarms after
    about five samples at the defaults.
    """
    p0, p1, threshold, progress = _check(p0, p1, threshold, progress)
    r = np.asarray(residuals, float).ravel()
    if not np.all(np.isfinite(r)):
        raise NonFiniteInput("residual history must be finite")
    xi = r[1:] > progress * np.minimum.accumulate(r)[:-1]
    det = SRStall(p0, p1, threshold, progress)
    stat = np.empty(xi.size)
    index = None
    for i, x in enumerate(xi):
        if det.update(bool(x)) and index is None:
            index = i + 1
        stat[i] = float(det.statistic)
    stat.setflags(write=False)
    xi.setflags(write=False)
    return SRVerdict(index is not None, index, stat, xi)


def sr_statistic(indicators, *, p0: float = 0.1, p1: float = 0.9) -> np.ndarray:
    """R_n = Σ_{j ≤ n} Π_{i=j..n} Λ_i recomputed by the explicit sum (O(n²)).

    The certificate of the recursion: ``sr_stall(...).statistic`` equals this
    to rounding for the same indicators."""
    p0, p1, _, _ = _check(p0, p1, 2.0, 1.0)
    xi = np.asarray(indicators, bool).ravel()
    lam = np.where(xi, math.log(p1 / p0), math.log((1 - p1) / (1 - p0)))
    out = np.empty(xi.size)
    for n in range(xi.size):
        cs = np.cumsum(lam[n::-1])            # log Π_{i=j..n} Λ_i for j = n, n−1, …, 0
        out[n] = float(np.exp(cs).sum())
    return out

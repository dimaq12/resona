"""Weighted Birkhoff averages: regularity of an observation series.

The weighted average WB_N(x) = Σ w(n/N) x_n / Σ w(n/N) with the smooth bump
w(s) = exp(−1/(s(1 − s))) converges faster than any power of N along a
quasi-periodic orbit with Diophantine frequencies and only like N^{-1/2} along
a chaotic one.  The disagreement of the averages over the two halves of the
series, in units of the series' spread, separates the two by many orders of
magnitude once the series has a few hundred samples.
"""
from __future__ import annotations

import math

import numpy as np

from .._core._backend import _xp
from .._core.errors import BackendMismatch, InvalidArgument, NonFiniteInput, ShapeError
from ._records import BirkhoffResult

__all__ = ["birkhoff_probe", "T_MIN"]

T_MIN = 256          # golden-mean rotation: drift_rel 2.2e-7 at 128 samples, 8.8e-10 at 256
_EPS = np.finfo(float).eps
_PRECISION_CEILING = 1e-3      # above this floor the data cannot separate the bands


def _bump_weights(N):
    s = (np.arange(N) + 0.5) / N
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        w = np.exp(-1.0 / (s * (1.0 - s)))
    return w / w.sum()


def _wb(x):
    """Weighted Birkhoff average of each row of x."""
    return x @ _bump_weights(x.shape[1])


def _find_period(x, max_period, tol):
    """Least p ≤ max_period with |x[:, t+p] − x[:, t]| ≤ tol (per feature) for all t."""
    T = x.shape[1]
    tol = tol[:, None]
    head = min(T, 64)
    for p in range(1, min(max_period, T - 1) + 1):
        # cheap prefix test first; the full comparison only for surviving candidates
        if np.any(np.abs(x[:, p:p + head] - x[:, :min(head, T - p)]) > tol):
            continue
        if np.all(np.abs(x[:, p:] - x[:, :T - p]) <= tol):
            return p
    return None


def _rotation_number(y, cplx):
    """Dominant frequency (cycles per sample) of a centred series, windowed by the bump."""
    T = y.shape[0]
    w = _bump_weights(T)
    yw = w * y
    pad = 8 * T
    F = np.abs(np.fft.fft(yw, pad))
    freqs = np.arange(pad) / pad
    if not cplx:
        keep = freqs <= 0.5
        F, freqs = F[keep], freqs[keep]
    k = int(np.argmax(F))
    n = np.arange(T)

    def amp(om):
        return abs(complex(np.sum(yw * np.exp(-2j * math.pi * om * n))))

    lo, hi = freqs[k] - 1.0 / pad, freqs[k] + 1.0 / pad
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = amp(a), amp(b)
    for _ in range(60):
        if fa >= fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = amp(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = amp(b)
    om = 0.5 * (lo + hi)
    if cplx:
        return float(om % 1.0)
    om = abs(om) % 1.0
    return float(min(om, 1.0 - om))


def birkhoff_probe(trajectory, *, max_period=None, rtol=None) -> BirkhoffResult:
    """Classify an observation series as periodic, quasi-periodic or chaotic.

    birkhoff_probe(trajectory, *, max_period=None, rtol=None) -> BirkhoffResult

    ``trajectory`` has shape (n_features, n_times), like ``dynamics.koopman``
    snapshots, or (n_times,) for a single observable; real or complex.  It
    needs at least 256 samples.

    For each feature the weighted Birkhoff averages of the first and the
    second half of the series are compared: drift_i is their difference
    divided by the feature's standard deviation, and each feature carries its
    own resolution rtol_i = max(rtol, 16·eps·max|x_i|/std_i) (the precision the
    data themselves allow).  A feature with rtol_i ≥ 1e-3 cannot separate the
    bands and is left out of the decision (a nearly constant observable does
    not blind the others).  Over the remaining features

        some drift_i ≥ √rtol_i         'chaotic'
        every drift_i ≤ rtol_i         regular: 'periodic' if an exact recurrence
                                       x_{t+p} = x_t (to rtol_i·std_i) with
                                       p ≤ max_period exists, else 'quasi_periodic'
        otherwise, or no feature left  'undetermined'

    ``drift_rel`` is the largest drift_i and ``rtol_effective`` the largest
    rtol_i over the features in the decision (over all non-constant
    features when none is left).

    A series with zero spread is 'constant'.  ``rtol`` defaults to 1e-8,
    ``max_period`` to n_times // 8.  ``rotation_number`` is the dominant
    frequency of the most spread feature for a regular class.

    Errors: InvalidArgument (fewer than 256 samples, rtol outside (0, 1),
    max_period < 1), ShapeError (more than two axes), NonFiniteInput,
    BackendMismatch (device tensors: pass a host array).
    Laws: x ↦ a·x + b (a ≠ 0) leaves the class, period and drift_rel unchanged
    (while b/a stays within the data precision); a time shift keeps the
    class; permuting the features changes nothing.
    """
    if _xp(trajectory) is not None:
        raise BackendMismatch("birkhoff_probe: pass the series as a host (numpy) array")
    x = np.asarray(trajectory)
    if x.dtype.kind not in "biufc":
        raise InvalidArgument(f"birkhoff_probe: trajectory must be numeric, got dtype {x.dtype}")
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2:
        raise ShapeError(f"birkhoff_probe: trajectory must be (n_features, n_times) or (n_times,), "
                         f"got shape {np.shape(trajectory)}")
    cplx = x.dtype.kind == "c"
    x = x.astype(complex if cplx else float)
    if rtol is None:
        rtol = 1e-8
    try:
        rtol = float(rtol)
    except (TypeError, ValueError):
        raise InvalidArgument(f"birkhoff_probe: rtol must be a float in (0, 1), got {rtol!r}")
    if not (0.0 < rtol < 1.0):
        raise InvalidArgument(f"birkhoff_probe: rtol must be in (0, 1), got {rtol!r}")
    T = x.shape[1]
    if max_period is None:
        mp = T // 8
    else:
        if isinstance(max_period, bool) or int(max_period) != max_period or int(max_period) < 1:
            raise InvalidArgument(f"birkhoff_probe: max_period must be an int >= 1 or None, got {max_period!r}")
        mp = int(max_period)
    if not np.all(np.isfinite(x)):
        raise NonFiniteInput("birkhoff_probe: trajectory has non-finite entries")
    if x.shape[0] < 1 or T < T_MIN:
        raise InvalidArgument(f"birkhoff_probe: n_times = {T} < T_min = {T_MIN}")

    h = T // 2
    amax_raw = np.abs(x).max(axis=1)
    need_scale = bool(np.any((amax_raw > 0.0) & ((amax_raw < 1e-100) | (amax_raw > 1e100))))
    if need_scale:
        row_exps = [
            max(-1022, min(1022, math.frexp(float(am))[1])) if (am > 0.0 and (am < 1e-100 or am > 1e100)) else 0
            for am in amax_raw
        ]
        row_scale = np.array([math.ldexp(1.0, e) for e in row_exps], dtype=float)
        inv_row_scale = np.array([math.ldexp(1.0, -e) for e in row_exps], dtype=float)
        x_s = x * inv_row_scale[:, None]
        a_s, b_s = _wb(x_s[:, :h]), _wb(x_s[:, h:2 * h])
        avg_s = _wb(x_s)
        sd_s = x_s.std(axis=1)
        amax_s = np.abs(x_s).max(axis=1)
        a, b = a_s * row_scale, b_s * row_scale
        avg = avg_s * row_scale
        sd = sd_s * row_scale
    else:
        x_s = x
        a = a_s = _wb(x[:, :h])
        b = b_s = _wb(x[:, h:2 * h])
        avg = _wb(x)
        sd = sd_s = x.std(axis=1)
        amax_s = amax_raw
    is_const = np.all(x_s == x_s[:, :1], axis=1)
    if np.any(is_const):
        sd_s = np.where(is_const, 0.0, sd_s)
        sd = np.where(is_const, 0.0, sd)
    live = (~is_const) & (sd_s > 0.0)
    if not np.any(live):
        return BirkhoffResult(orbit_class="constant", drift_rel=0.0, period=1, rotation_number=None,
                              average=avg, half_averages=(a, b), scale=sd, rtol_effective=rtol,
                              T_min=T_MIN, n_times=T)
    # every feature carries its own precision floor 16·eps·max|x_i|/std_i: a nearly
    # constant observable (or a coarse rtol >= 1e-3) cannot resolve the bands and is
    # left out of the decision without being mislabelled 'constant'
    drift = np.zeros(x_s.shape[0], dtype=float)
    floor = np.full(x_s.shape[0], np.inf, dtype=float)
    np.divide(np.abs(a_s - b_s), sd_s, out=drift, where=live)
    np.divide(16.0 * _EPS * amax_s, sd_s, out=floor, where=live)
    rtol_i = np.maximum(rtol, floor)
    resolved = live & (rtol_i < _PRECISION_CEILING)
    if not np.any(resolved):
        period = None
        drift_rel = float(np.max(drift[live]))
        rtol_eff = float(np.max(rtol_i[live]))
        cls = "undetermined"
    else:
        tol_res = rtol_i[resolved] * sd_s[resolved]
        cand_p = _find_period(x_s[resolved], mp, tol_res)
        period = cand_p if (cand_p is not None and T >= 2 * cand_p) else None
        drift_rel = float(np.max(drift[resolved]))
        rtol_eff = float(np.max(rtol_i[resolved]))
        if period is not None:
            cls = "periodic"
        elif np.any(drift[resolved] >= np.sqrt(rtol_i[resolved])):
            cls = "chaotic"
        elif np.all(drift[resolved] <= rtol_i[resolved]):
            cls = "quasi_periodic"
        else:
            cls = "undetermined"
    rot = None
    if cls in ("periodic", "quasi_periodic"):
        i = int(np.argmax(np.where(resolved, sd_s, -1.0)))
        y = x_s[i] - x_s[i].mean()
        rot = _rotation_number(y if cplx else y.real, cplx)
    return BirkhoffResult(orbit_class=cls, drift_rel=drift_rel, period=period, rotation_number=rot,
                          average=avg, half_averages=(a, b), scale=sd, rtol_effective=rtol_eff,
                          T_min=T_MIN, n_times=T)

"""A-posteriori error certificate of a time-stepping scheme from three resolutions.

Run the one-step map S(dt) with n, 2n and 4n steps to time t:

    d1 = ‖U_n − U_2n‖,   d2 = ‖U_2n − U_4n‖,   p_obs = log2(d1/d2).

In the asymptotic regime of a p-th order scheme p_obs ≈ p and the error of the
finest run is ‖U_4n − u(t)‖ ≈ d2/(2^p − 1).  The certificate claims that
estimate (times a safety factor) only when the observed order matches the
nominal one; otherwise the run is reported as pre-asymptotic, unstable,
inconsistent or at the rounding level.
"""
from __future__ import annotations

import inspect
import math

import numpy as np

from .._core._backend import _host, _norm
from .._core._richardson import richardson_tableau
from .._core.errors import InvalidArgument, NonFiniteInput, ShapeError
from ._records import SemigroupCertificate

__all__ = ["semigroup_certificate"]

_EPS = np.finfo(float).eps
_GROWTH_LIMIT = 1e8            # a run growing past this factor is called unstable
_ROUNDOFF = 64.0               # rounding-level multiple of eps·‖U‖
_CONSISTENCY_MARGIN = 3.0      # extrapolated residual within this multiple of its own uncertainty
_ASYMPTOTIC = 0.5              # d1 above this fraction of ‖U_4n‖: no asymptotic regime yet


def _accepts_two_args(f) -> bool:
    try:
        sig = inspect.signature(f)
    except (TypeError, ValueError):            # builtins without a signature: assume it works
        return True
    try:
        sig.bind(0, 0)
    except TypeError:
        return False
    return True


def _propagate(step, u0, t, n, n0):
    """S(t/n)^n u0 and the largest ‖U_k‖/‖u0‖ (inf on a non-finite state)."""
    dt = t / n
    u = u0
    gmax = 1.0
    for _ in range(n):
        u = step(u, dt)
        nu = _norm(u)
        if not math.isfinite(nu):
            return u, math.inf
        gmax = max(gmax, nu / n0)
    return u, gmax


def _consistency(step, generator, u0, h):
    """Consistency of the step with the generator L at h, h/2, h/4.

    r(h) = (step(u0, h) − u0)/h − L u0 must vanish as h → 0.  Returns
    ([c(h), c(h/2), c(h/4)], c_0, ok) with c = ‖r‖/‖L u0‖ and c_0 the relative
    norm of the limit r(0) extrapolated over the powers h, h² (Neville
    tableau).  The step is consistent when that limit is indistinguishable
    from zero: within 3 times the last tableau correction, or at the rounding
    level of the difference quotient."""
    Lu = generator(u0)
    nu = _norm(u0)
    nL = _norm(Lu)
    hs = (h, h / 2, h / 4)
    rs = [(step(u0, hh) - u0) / hh - Lu for hh in hs]
    den = nL if nL > 0 else max(nu, 1e-300) / hs[-1]
    cs = [float(_norm(r) / den) for r in rs]
    if not all(math.isfinite(c) for c in cs):
        return cs, math.inf, False
    T = richardson_tableau(rs, (1, 2))
    c0 = float(_norm(T[2][2]) / den)
    unc = float(_norm(T[2][2] - T[1][2]) / den)            # size of the last correction
    # the difference quotient carries a rounding error ≈ eps·‖u0‖/(h·‖L u0‖)
    level = _ROUNDOFF * _EPS * (nu / (hs[-1] * den) + 1.0)
    return cs, c0, bool(c0 <= _CONSISTENCY_MARGIN * unc or c0 <= level)


def semigroup_certificate(step, u0, t, n_steps, *, nominal_order=1, rtol=None, safety=2.0,
                          generator=None) -> SemigroupCertificate:
    """Certify the error of S(t/n)^n u0 for a one-step map S of nominal order p.

    semigroup_certificate(step, u0, t, n_steps, *, nominal_order=1, rtol=None,
                          safety=2.0, generator=None) -> SemigroupCertificate

    ``step(u, dt)`` advances the state u by dt (any extra parameters bound by
    the caller); ``u0`` is a 1-D array (numpy, or a device tensor the step
    understands, real or complex); ``t > 0`` the final time; ``n_steps`` the
    base step count n.  The step is run with n, 2n and 4n steps; with
    d1 = ‖U_n − U_2n‖, d2 = ‖U_2n − U_4n‖ and p_obs = log2(d1/d2) the verdict is

        'unstable'        a state became non-finite or grew by more than 1e8
        'roundoff'        d1, d2 at the rounding level 64·eps·‖U_4n‖·√n
        'accept'          |p_obs − p| ≤ rtol·p and d1 ≤ ‖U_4n‖/2
        'pre_asymptotic'  otherwise (an observed order off the nominal one, or
                          coarse and fine runs differing by half the solution)
        'inconsistent'    (with ``generator``) an accepted run whose consistency
                          residual r(h) = (step(u0, h) − u0)/h − L u0, sampled at
                          h = t/4n, t/8n, t/16n and extrapolated to h → 0, does
                          not vanish (‖r(0)‖ above 3 times its extrapolation
                          uncertainty): the step converges, but not to e^{tL}

    ``E_est = max(safety·d2/(2^p − 1), 64·eps·‖U_4n‖·√(4n))`` estimates
    ‖U_4n − u(t)‖ and is returned only for an accepted run (for 'roundoff' the
    rounding level, at least safety·max(d1, d2)); every other verdict gives
    inf.  Without a generator
    u(t) is the limit of the step itself.  ``rtol`` defaults to 0.1,
    ``safety ≥ 1``.  ``solution`` is U_4n.

    Errors: InvalidArgument (n_steps < 1, nominal_order < 1, t ≤ 0, rtol
    outside (0, 1), safety < 1, step not callable with (u, dt)), ShapeError
    (u0 not 1-D), NonFiniteInput (u0).  A step returning non-finite values is
    not an error: the verdict is 'unstable'.
    Laws: for a linear step E_est(c·u0) = |c|·E_est(u0); rescaling time
    (L → αL, t → t/α) leaves E_est unchanged.
    """
    if not callable(step):
        raise InvalidArgument("semigroup_certificate: step must be a callable step(u, dt)")
    if not _accepts_two_args(step):
        raise InvalidArgument("semigroup_certificate: step must accept (u, dt); a one-argument "
                              "closure over a fixed dt cannot be refined")
    if generator is not None and not callable(generator):
        raise InvalidArgument("semigroup_certificate: generator must be a callable u -> L u or None")
    if isinstance(n_steps, bool) or int(n_steps) != n_steps or int(n_steps) < 1:
        raise InvalidArgument(f"semigroup_certificate: n_steps must be an int >= 1, got {n_steps!r}")
    if isinstance(nominal_order, bool) or int(nominal_order) != nominal_order or int(nominal_order) < 1:
        raise InvalidArgument(f"semigroup_certificate: nominal_order must be an int >= 1, got {nominal_order!r}")
    n, p = int(n_steps), int(nominal_order)
    try:
        t = float(t)
        rtol = 0.1 if rtol is None else float(rtol)
        safety = float(safety)
    except (TypeError, ValueError):
        raise InvalidArgument("semigroup_certificate: t, rtol and safety must be real numbers")
    if not (math.isfinite(t) and t > 0):
        raise InvalidArgument(f"semigroup_certificate: t must be > 0, got {t!r}")
    if not (0.0 < rtol < 1.0):
        raise InvalidArgument(f"semigroup_certificate: rtol must be in (0, 1), got {rtol!r}")
    if not (math.isfinite(safety) and safety >= 1.0):
        raise InvalidArgument(f"semigroup_certificate: safety must be >= 1, got {safety!r}")
    if np.ndim(u0) != 1:
        raise ShapeError(f"semigroup_certificate: u0 must be a 1-D state, got shape {tuple(np.shape(u0))}")
    if not np.all(np.isfinite(np.asarray(_host(u0)))):
        raise NonFiniteInput("semigroup_certificate: u0 has non-finite entries")

    n0 = max(_norm(u0), 1e-300)
    with np.errstate(over="ignore", invalid="ignore"):        # a blow-up is a verdict, not a warning
        U1, g1 = _propagate(step, u0, t, n, n0)
        U2, g2 = _propagate(step, u0, t, 2 * n, n0)
        U4, g4 = _propagate(step, u0, t, 4 * n, n0)
        growth = max(g1, g2, g4)
        if math.isfinite(growth):
            d1, d2 = float(_norm(U1 - U2)), float(_norm(U2 - U4))
        else:
            d1 = d2 = math.inf
    if d1 > 0 and d2 > 0 and math.isfinite(d1) and math.isfinite(d2):
        p_obs = math.log2(d1 / d2)
    else:
        p_obs = float("nan")
    scale = float(_norm(U4)) if math.isfinite(growth) else math.inf
    roundoff_level = _ROUNDOFF * _EPS * max(scale, 1e-300) * max(1.0, math.sqrt(4 * n))
    if not math.isfinite(growth) or growth > _GROWTH_LIMIT or not math.isfinite(d1 + d2):
        verdict = "unstable"
    elif max(d1, d2) <= roundoff_level:
        verdict = "roundoff"
    elif p_obs == p_obs and abs(p_obs - p) <= rtol * p and d1 <= _ASYMPTOTIC * scale:
        verdict = "accept"
    else:
        verdict = "pre_asymptotic"
    cons, cons0, cons_ok = None, None, None
    if generator is not None:
        cons, cons0, cons_ok = _consistency(step, generator, u0, t / (4 * n))
        if not cons_ok and verdict in ("accept", "roundoff"):
            verdict = "inconsistent"
    if verdict == "accept":
        E = max(safety * d2 / (2.0 ** p - 1.0), roundoff_level)
    elif verdict == "roundoff":
        E = max(roundoff_level, safety * max(d1, d2))
    else:
        E = math.inf
    return SemigroupCertificate(solution=U4, E_est=float(E), verdict=verdict,
                                accept=verdict in ("accept", "roundoff"), d1=d1, d2=d2, p_obs=p_obs,
                                nominal_order=p, rtol=rtol, safety=safety, n_steps=n, growth=float(growth),
                                consistency=cons, consistency_limit=cons0, consistent=cons_ok)

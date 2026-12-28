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

from .._core._backend import _host, _norm, _xp
from .._core._richardson import richardson_tableau
from .._core.errors import InvalidArgument, NonFiniteInput, ShapeError
from ._records import SemigroupCertificate

__all__ = ["semigroup_certificate"]

_EPS = np.finfo(float).eps
_GROWTH_LIMIT = 1e8            # a run growing past this factor is called unstable
_ROUNDOFF = 64.0               # rounding-level multiple of eps·‖U‖
_CONSISTENCY_MARGIN = 3.0      # extrapolated residual within this multiple of its own uncertainty
_ASYMPTOTIC = 0.5              # d1 above this fraction of ‖U_4n‖: no asymptotic regime yet
_LADDER_DEPTH = 40             # consistency residual sampled at most down to h/2^40
_CONSISTENCY_COLUMNS = 6       # powers η, …, η^6 eliminated at most
_GOLDEN_SPLIT = 0.6180339887498949  # irrational split (√5 − 1)/2 against dyadic grid aliasing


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


def _copy_state(u):
    if isinstance(u, np.ndarray):
        return u.copy()
    if hasattr(u, "clone"):
        return u.clone()
    if hasattr(u, "copy"):
        return u.copy()
    xp = _xp(u)
    if xp is not None:
        return xp.mod.asarray(u, copy=True)
    return np.array(u, copy=True)


def _propagate(step, u0, t, n, n0, capture=()):
    """S(t/n)^n u0 and the largest ‖U_k‖/‖u0‖ (inf on a non-finite state),
    plus optional intermediate states at step indices in ``capture``."""
    dt = t / n
    u = _copy_state(u0)
    gmax = 1.0
    snaps = {} if capture else None
    cap_set = set(capture) if capture else None
    for k in range(1, n + 1):
        u = step(u, dt)
        nu = _norm(u)
        if not math.isfinite(nu):
            return (u, math.inf, ()) if capture else (u, math.inf)
        gmax = max(gmax, nu / n0)
        if cap_set is not None and k in cap_set:
            snaps[k] = _copy_state(u)
    if capture:
        return u, gmax, tuple(snaps[k] for k in capture if k in snaps)
    return u, gmax


def _residual_limit(step, generator, u, h, up):
    """The consistency residual r(η) = (step(u, η) − u)/η − L u, extrapolated to η → 0.

    Returns (cs, r0, unc, ok, nL): cs the relative norms ‖r(η)‖/‖L u‖ at
    η = h, h/2, h/4; r0 the absolute norm of the limit r(0) and unc its
    absolute uncertainty; ok whether the step is consistent with L at u;
    nL = ‖L u‖.

    The difference quotient carries a rounding error ≈ eps·‖u‖/η while the
    truncation error of the extrapolation shrinks with η, so r is sampled on
    the ladder η = 2^j·h, j = up, up − 1, … (2^up the largest power of two
    ≤ 4n, so η starts near t) and every entry T[j][e] of its Neville tableau
    over the powers η, η², … (at most _CONSISTENCY_COLUMNS of them) is a
    candidate limit.  Its uncertainty is the larger of the last correction
    ‖T[j][e] − T[j−1][e]‖ and the change ‖T[j][e] − T[j][e−1]‖ when one more
    coarse sample enters, never below the rounding level 64·eps·(‖u‖/η_e +
    ‖L u‖) of the finest quotient it uses; the candidate with the smallest
    uncertainty is taken.  The ladder stops once that rounding level exceeds
    the best uncertainty (no finer sample can improve it).  A non-finite
    sample restarts the tableau.  The step is consistent when the residual
    decreases strictly on the three finest samples of the chosen candidate
    (or is at the rounding level there) and the limit is within 3 times its
    uncertainty or at the rounding level."""
    Lu = generator(u)
    nu = float(_norm(u))
    nL = float(_norm(Lu))
    den = nL if nL > 0 else max(nu, 1e-300) / h
    cs = []
    an, rs, start = [], [], 0
    best = None                                               # (unc, r0, e)
    for e, j_pow in enumerate(range(up, -_LADDER_DEPTH - 1, -1)):
        eta = h * 2.0 ** j_pow
        r = (step(_copy_state(u), eta) - u) / eta - Lu
        a = float(_norm(r))
        an.append(a)
        if j_pow <= 0 and len(cs) < 3:
            cs.append(a / den)
        level = _ROUNDOFF * _EPS * (nu / eta + nL)
        rs.append(r)
        if not math.isfinite(a):
            if j_pow <= 0:                                    # a fine sample blew up: no limit exists
                return (cs + [math.inf] * 3)[:3], math.inf, math.inf, False, nL
            start = e + 1
            continue
        if e - start >= 2:
            # the last two rows of the tableau over the finest samples so far
            win = rs[max(start, e - _CONSISTENCY_COLUMNS - 1):e + 1]
            T = richardson_tableau(win, tuple(range(1, min(_CONSISTENCY_COLUMNS, len(win) - 1) + 1)))
            for j in range(1, len(T)):
                est = float(_norm(T[j][-1] - T[j - 1][-1]))
                if T[j][-2] is not None:
                    est = max(est, float(_norm(T[j][-1] - T[j][-2])))
                unc = max(est, level)
                if best is None or unc < best[0]:
                    best = (unc, float(_norm(T[j][-1])), e)
        if j_pow <= -2 and best is not None and level >= best[0]:
            break
    if best is None or not math.isfinite(best[0]):
        return cs, math.inf, math.inf, False, nL
    unc, r0, e = best
    level = _ROUNDOFF * _EPS * (nu / (h * 2.0 ** (up - e)) + nL)
    tail = an[e - 2:e + 1]
    decreasing = (tail[2] < tail[1] < tail[0]) or tail[2] <= level
    # the residual must also shrink on the probed steps h, h/2, h/4 themselves
    fine = [c * den for c in cs]
    level_h = _ROUNDOFF * _EPS * (4.0 * nu / h + nL)
    decreasing = decreasing and ((fine[2] < fine[1] < fine[0]) or max(fine[1:]) <= level_h)
    ok = bool(decreasing and (r0 <= _CONSISTENCY_MARGIN * unc or r0 <= level))
    return cs, r0, unc, ok, nL


def _consistency(step, generator, states, h, up):
    """Consistency of the step with the generator L at the given states.

    Returns ([c(h), c(h/2), c(h/4)] at the first state, ‖r(0)‖/‖L u‖ at the
    first state, ok at every state, gen) with gen = max over the states of
    ‖r(0)‖ + 3·unc (6·unc on a consistent state, which bounds it): the size
    of the generator defect (L_step − L)u that a step converging to its own
    semigroup e^{t L_step} may carry per unit time."""
    cs0, c00, ok_all, gen = None, None, True, 0.0
    for u in states:
        cs, r0, unc, ok, nL = _residual_limit(step, generator, u, h, up)
        if cs0 is None:
            den = nL if nL > 0 else max(float(_norm(u)), 1e-300) / h
            cs0, c00 = cs, (r0 / den if math.isfinite(r0) else math.inf)
        ok_all = ok_all and ok
        # on a consistent state ‖r(0)‖ ≤ 3·unc, so ‖r(0)‖ + 3·unc ≤ 6·unc; the bound
        # uses 6·unc rather than the rounding-sensitive point value ‖r(0)‖
        gen = max(gen, 2.0 * _CONSISTENCY_MARGIN * unc if ok else r0 + _CONSISTENCY_MARGIN * unc)
    return cs0, c00, ok_all, gen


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
                          residual r(h) = (step(u, h) − u)/h − L u, at u = u0 and
                          u = U_4n, does not vanish as h → 0: its extrapolated
                          limit ‖r(0)‖ exceeds 3 times its uncertainty, or ‖r‖
                          fails to decrease strictly on h = t/4n, t/8n, t/16n
                          (above the rounding level): the step converges, but
                          not to e^{tL}

    ``E_est = max(safety·d2/(2^p − 1), 64·eps·‖U_4n‖·√(4n))`` estimates
    ‖U_4n − u(t)‖ and is returned only for an accepted run (for 'roundoff' the
    rounding level, at least safety·max(d1, d2)); every other verdict gives
    inf.  Without a generator u(t) is the limit of the step itself.  With a
    generator u(t) = e^{tL} u0 and E_est also carries the generator term
    |t|·(‖r(0)‖ + 3·unc)·max(1, growth), bounded by 6·unc per state (unc the
    extrapolation uncertainty of r(0), maximised over u0 and U_4n): the
    distance between the step's own limit and e^{tL} u0 that the consistency
    test cannot rule out.  ``rtol`` defaults to 0.1, ``safety ≥ 1``.
    ``solution`` is U_4n.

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
        if generator is not None:
            k_phi = max(1, min(4 * n - 1, int(round(4 * n * _GOLDEN_SPLIT))))
            k_s2 = max(1, min(4 * n - 1, int(round(4 * n / math.sqrt(2.0)))))
            cap_idx = tuple(dict.fromkeys(k for k in (1, k_phi, k_s2, n, 2 * n) if 1 <= k < 4 * n))
            U4, g4, mid_snaps = _propagate(step, u0, t, 4 * n, n0, capture=cap_idx)
        else:
            U4, g4 = _propagate(step, u0, t, 4 * n, n0)
            mid_snaps = ()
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

    cons, cons0, cons_ok, E_gen = None, None, None, 0.0
    if generator is not None:
        end_states = (u0, U4) if math.isfinite(growth) else (u0,)
        h_c = t / (4 * n)
        up_c = (4 * n).bit_length() - 1
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            cons, cons0, cons_ok, gen = _consistency(step, generator, end_states, h_c, up_c)
            probe_snaps = list(mid_snaps)
            if cons_ok:
                # Also probe at an irrational micro-step from u0 so frequencies commensurate
                # with every grid step k * h_c cannot return to span(u0) at all sampled states.
                u_irr = step(_copy_state(u0), h_c * _GOLDEN_SPLIT)
                if math.isfinite(float(_norm(u_irr))):
                    probe_snaps.append(u_irr)
            if cons_ok and probe_snaps:
                eta_a, eta_b = 0.25 * h_c, 0.125 * h_c
                for u_m in probe_snaps:
                    Lu_m = generator(u_m)
                    nu_m, nL_m = float(_norm(u_m)), float(_norm(Lu_m))
                    a_a = float(_norm((step(_copy_state(u_m), eta_a) - u_m) / eta_a - Lu_m))
                    a_b = float(_norm((step(_copy_state(u_m), eta_b) - u_m) / eta_b - Lu_m))
                    lvl_b = _ROUNDOFF * _EPS * (nu_m / eta_b + nL_m)
                    # Fast 2-point interior screen: consistent order p >= 1 shrinks by <= 0.5 per halving;
                    # any stagnation/discrepancy triggers the full Neville extrapolation ladder on u_m.
                    if not (math.isfinite(a_a + a_b) and (a_b <= lvl_b or a_b <= 0.65 * a_a)):
                        _, _, ok_m, gen_m = _consistency(step, generator, (u_m,), h_c, up_c)
                        cons_ok = cons_ok and ok_m
                        gen = max(gen, gen_m)
                        if not cons_ok:
                            break
        # a step converging to e^{t L_step} misses e^{tL} u0 by about
        # ∫ e^{(t-s) L_step} (L_step − L) e^{sL} u0 ds, estimated by |t|·gen·growth
        E_gen = abs(t) * gen * max(1.0, float(growth)) if cons_ok else math.inf
        if not cons_ok and verdict in ("accept", "roundoff"):
            verdict = "inconsistent"

    # Non-dyadic golden-ratio semigroup check S((1−φ)h₄)∘S(φ h₄) U₄ vs S(h₄) U₄:
    # three dyadic grids {n, 2n, 4n} sample only powers-of-two step sizes {h, h/2, h/4}
    # and can alias to zero difference when a step error vanishes on {h, h/2, h/4}
    # (e.g. r(h) = 1 − (1−h)(1−2h)(1−4h)).  Probing at the final damped state U₄ avoids
    # t=0 stiff-transient overestimation while breaking rational/dyadic step resonances in O(1) calls.
    if verdict in ("accept", "roundoff"):
        h4 = t / (4.0 * n)
        h_a = _GOLDEN_SPLIT * h4
        h_b = (1.0 - _GOLDEN_SPLIT) * h4
        denom_phi = max(1.0 - (_GOLDEN_SPLIT ** (p + 1)) - ((1.0 - _GOLDEN_SPLIT) ** (p + 1)), 1e-6)
        st_end = U4 if math.isfinite(growth) else u0
        with np.errstate(over="ignore", invalid="ignore"):
            w_full = step(_copy_state(st_end), h4)
            w_split = step(step(_copy_state(st_end), h_a), h_b)
            delta_phi = float(_norm(w_split - w_full))
        if not math.isfinite(delta_phi):
            verdict = "unstable"
        elif verdict == "roundoff":
            if delta_phi > 32.0 * roundoff_level:
                verdict = "pre_asymptotic"
        else:
            e_phi = (4.0 * n * delta_phi) / denom_phi
            e_rich = d2 / (2.0 ** p - 1.0)
            if e_phi > max(128.0 * safety * e_rich, 64.0 * roundoff_level):
                verdict = "pre_asymptotic"
    if verdict == "accept":
        E = max(safety * d2 / (2.0 ** p - 1.0), roundoff_level) + E_gen
    elif verdict == "roundoff":
        E = max(roundoff_level, safety * max(d1, d2)) + E_gen
    else:
        E = math.inf
    return SemigroupCertificate(solution=U4, E_est=float(E), verdict=verdict,
                                accept=verdict in ("accept", "roundoff"), d1=d1, d2=d2, p_obs=p_obs,
                                nominal_order=p, rtol=rtol, safety=safety, n_steps=n, growth=float(growth),
                                consistency=cons, consistency_limit=cons0, consistent=cons_ok)

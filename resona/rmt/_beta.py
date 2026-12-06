"""
resona.beta — the Beta-law spectral closure: support + 2 moments → full spectrum.

A local / structured operator's eigenvalue density is SMOOTH (a central-limit
effect over its many local terms).  On a bounded support [E0, Emax] the
MAXIMUM-ENTROPY density with a prescribed mean and variance is a BETA
distribution.  So the entire spectrum is fixed by FOUR numbers — the support
endpoints E0, Emax and the first two moments μ1 = Tr(A)/N, μ2 = Tr(A²)/N — every
one of them read matrix-free by resona.  The inverse-CDF unfolds all N levels in
O(N), one and two factors of N below dense eig (O(N²)) and diagonalization
(O(N³)).
"""
from __future__ import annotations

from .._core.errors import DomainError, NonFiniteInput, OperatorAccessError, ShapeError

import math

import numpy as np

__all__ = ["beta_spectrum", "beta_from"]


# ── Beta quantile, numpy only (continued fraction + Halley; matches scipy to ~4e-13) ──

def _betacf(x, a, b, itmax=300, eps=4 * np.finfo(float).eps):
    """Continued fraction for I_x(a, b) (modified Lentz), vectorised over x."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = np.ones_like(x); d = 1.0 - qab * x / qap
    d = np.where(np.abs(d) < tiny, tiny, d); d = 1.0 / d; h = d.copy()
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = np.where(np.abs(d) < tiny, tiny, d)
        c = 1.0 + aa / c; c = np.where(np.abs(c) < tiny, tiny, c)
        d = 1.0 / d; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = np.where(np.abs(d) < tiny, tiny, d)
        c = 1.0 + aa / c; c = np.where(np.abs(c) < tiny, tiny, c)
        d = 1.0 / d; de = d * c; h *= de
        if np.all(np.abs(de - 1.0) < eps):
            break
    return h


def _betainc(x, a, b):
    """Regularized incomplete beta I_x(a, b), vectorised over x (a, b scalars)."""
    x = np.asarray(x, float)
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    with np.errstate(divide='ignore', invalid='ignore'):
        bt = np.exp(a * np.log(x) + b * np.log1p(-x) - lbeta)
    sw = x >= (a + 1.0) / (a + b + 2.0)
    out = np.empty_like(x)
    xs = np.where(sw, 1.0 - x, x)
    cf = np.where(sw, _betacf(np.where(sw, xs, 0.5), b, a), _betacf(np.where(sw, 0.5, xs), a, b))
    out = np.where(sw, 1.0 - bt * cf / b, bt * cf / a)
    out = np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, out))
    return out


def _beta_ppf(p, a: float, b: float):
    """Inverse of the regularized incomplete beta (quantile of Beta(a, b)); p may be a
    scalar or an array of any shape.  The C99 kernel (resona._accel) is used when built;
    the numpy path evaluates large arrays exactly on a logit-spaced grid, interpolates,
    and polishes every point with Halley steps."""
    from .._core._backend import _ACCEL
    arr = np.asarray(p, float); shape = arr.shape; flat = np.ascontiguousarray(arr.ravel())
    if _ACCEL is not None:
        out = np.empty_like(flat); _ACCEL.beta_ppf(flat, float(a), float(b), out)
    elif flat.size >= 4096:
        g = 1.0 / (1.0 + np.exp(-np.linspace(-37.0, 37.0, 1025)))           # logit grid in p
        xg = _beta_ppf_np(g, a, b)
        lg = np.log(g) - np.log1p(-g)
        with np.errstate(divide='ignore'):
            lx = np.log(np.clip(xg, 1e-300, None)) - np.log1p(-np.clip(xg, None, 1 - 1e-16))
            lp = np.log(np.clip(flat, 1e-300, None)) - np.log1p(-np.clip(flat, None, 1 - 1e-16))
        x0 = 1.0 / (1.0 + np.exp(-np.interp(lp, lg, lx)))
        out = _beta_ppf_np(flat, a, b, x0=x0)
    else:
        out = _beta_ppf_np(flat, a, b)
    return float(out[0]) if shape == () else out.reshape(shape)


def _beta_ppf_np(p, a: float, b: float, x0=None):
    """numpy Beta quantile on a flat array: Numerical Recipes start (or x0), Halley."""
    p = np.asarray(p, float)
    a1, b1 = a - 1.0, b - 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    x = np.empty_like(p)
    if a >= 1.0 and b >= 1.0:
        pp = np.where(p < 0.5, p, 1.0 - p)
        t = np.sqrt(-2.0 * np.log(np.maximum(pp, 1e-300)))
        xg = (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t
        xg = np.where(p < 0.5, -xg, xg)
        al = (xg * xg - 3.0) / 6.0
        h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0))
        w = (xg * np.sqrt(al + h) / h - (1.0 / (2.0 * b - 1) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h)))
        x = a / (a + b * np.exp(2.0 * w))
    else:
        lna, lnb = math.log(a / (a + b)), math.log(b / (a + b))
        t = math.exp(a * lna) / a; u = math.exp(b * lnb) / b; w = t + u
        x = np.where(p < t / w, (a * w * p) ** (1.0 / a), 1.0 - (b * w * (1.0 - p)) ** (1.0 / b))
    if x0 is not None:
        x = np.asarray(x0, float).copy()
    x = np.clip(x, 1e-300, 1.0 - 1e-16)
    afac = -lbeta
    act = np.nonzero((p > 0) & (p < 1))[0]                  # Halley only on unconverged points
    for _ in range(60):
        if act.size == 0:
            break
        xa = x[act]
        err = _betainc(xa, a, b) - p[act]
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            tt = np.exp(a1 * np.log(xa) + b1 * np.log1p(-xa) + afac)
            u = err / tt
            step = u / (1.0 - 0.5 * np.minimum(1.0, u * (a1 / xa - b1 / (1.0 - xa))))
        step = np.where(np.isfinite(step), step, 0.0)
        xn = xa - step
        xn = np.where(xn <= 0.0, 0.5 * xa, xn)
        xn = np.where(xn >= 1.0, 0.5 * (xa + 1.0), xn)
        x[act] = xn
        act = act[np.abs(xn - xa) > 1e-15 * np.maximum(xn, 1e-300)]
    return np.where(p <= 0, 0.0, np.where(p >= 1, 1.0, x))

def _ref_residual(ref, N):
    """The Beta closure's shape residual C(q) = (λ_ref − Beta_ref)/span_ref of
    a REFERENCE spectrum (same operator class/family), on N quantiles."""
    r = np.sort(np.asarray(ref, float).ravel())
    if r.size < 2:
        raise ShapeError("ref needs at least 2 levels")
    if r.size != N:                                   # resample to N quantiles
        r = np.interp((np.arange(N) + 0.5) / N, (np.arange(r.size) + 0.5) / r.size, r)
    span = float(r[-1] - r[0])
    if span <= 0:
        return np.zeros(N)
    return (r - beta_spectrum(float(r[0]), float(r[-1]), float(r.mean()),
                              float(np.mean(r ** 2)), N)) / span


def _ab_of(levels):
    """Moment-fitted Beta(a, b) of a spectrum rescaled to [0, 1]."""
    r = np.sort(np.asarray(levels, float))
    x = (r - r[0]) / (r[-1] - r[0])
    m1, v = float(x.mean()), float(x.var())
    c = m1 * (1 - m1) / max(v, 1e-12) - 1
    return max(m1 * c, 1e-3), max((1 - m1) * c, 1e-3), x


def _is_size_pair(ref):
    return (isinstance(ref, (tuple, list)) and len(ref) == 2
            and all(np.ndim(r) == 1 for r in ref) and len(ref[0]) != len(ref[1]))


def _pair_residual(ref, N):
    """Two smaller sizes D₁ < D₂ → (γ·res₂ on N quantiles, (a_N, b_N) by
    1/ln D extrapolation).  res_r = shape − own-Beta of size r; the residual
    is ATTENUATED by its measured decay from D₁ to D₂ carried on to N,
        γ = clip(‖res₂‖/‖res₁‖, 0, 1)^{ln(N/D₂)/ln(D₂/D₁)} · exp(−2.5·drift),
    drift = (|a₂−a₁| + |b₂−b₁|)/(a₂+b₂): a thermodynamic shape (lattice
    van Hove, many-body bulk) persists (γ ~ 0.3–0.9), a discretization
    artifact (finite-difference continuum) decays away (γ ~ 0.1)."""
    r1, r2 = sorted((np.asarray(r, float).ravel() for r in ref), key=len)
    D1, D2 = len(r1), len(r2)
    if D1 < 3:
        raise ShapeError("ref pair: each reference spectrum needs ≥ 3 levels")
    a1, b1, x1 = _ab_of(r1)
    a2, b2, x2 = _ab_of(r2)
    q1, q2 = (np.arange(D1) + 0.5) / D1, (np.arange(D2) + 0.5) / D2
    qN = (np.arange(N) + 0.5) / N
    res1 = np.interp(qN, q1, x1 - _beta_ppf(q1, a1, b1))
    res2 = np.interp(qN, q2, x2 - _beta_ppf(q2, a2, b2))
    ratio = float(np.clip(np.linalg.norm(res2) / max(np.linalg.norm(res1), 1e-30), 0.0, 1.0))
    expo = np.log(max(N, D2 + 1) / D2) / max(np.log(D2 / D1), 1e-12)
    drift = (abs(a2 - a1) + abs(b2 - b1)) / max(a2 + b2, 1e-12)
    gamma = ratio ** expo * np.exp(-2.5 * drift)
    t1, t2, tN = 1 / np.log(D1), 1 / np.log(D2), 1 / np.log(N)
    lin = lambda y1, y2: max(y2 + (y2 - y1) / (t2 - t1) * (tN - t2), 0.01)
    return gamma * res2, (lin(a1, a2), lin(b1, b2))


def beta_spectrum(E0: float, Emax: float, mu1, mu2, N: int,
                  return_params: bool = False, ref=None):
    """Support [E0,Emax] + per-dimension moments (μ1,μ2) → the N Beta levels.

    μ1 = Tr(A)/N, μ2 = Tr(A²)/N.  Maximum-entropy closure on a bounded support.

    Guards (direct, out-of-domain calls only — the `beta_from` path feeds
    consistent moments and is unaffected): raises ValueError on non-finite
    E0/Emax/μ1/μ2 or μ1 ∉ [E0,Emax]; the implied variance is clamped to the
    Bernoulli bound m1·(1−m1) (the max variance of any measure on the support)
    so an over-dispersed μ2 can't silently invert the Beta concentration into a
    spurious U-shaped density.

    ``ref`` (a known spectrum of a SIBLING operator — the same family at
    another parameter, the same class at the same N): RESIDUAL TRANSFER.  The
    2-moment Beta misses a deterministic, class-specific edge profile; it is
    read once off the reference, C = (λ_ref − Beta_ref)/span_ref, and added
    back, λ̂ = Beta + span·C.  Default None: unchanged.
    Note: a calibration, not a law — it helps exactly as much as the
    reference shares the target's spectral class; an unrelated ref can hurt.

    ``ref=(lam_D1, lam_D2)`` — two EXACT spectra of the same model at smaller
    sizes D₁ < D₂ < N: CROSS-SIZE transfer.  The D₂ shape residual (spectrum
    − its own Beta) is added on top of the target Beta, ATTENUATED by the
    decay measured between D₁ and D₂ (γ, see `_pair_residual`): a
    thermodynamic shape (lattice van Hove, many-body bulk) is kept, a
    discretization artifact (finite-difference continuum) is let go.  With
    target moments mu1, mu2 the base Beta is the target's; with
    mu1 = mu2 = None the Beta parameters are extrapolated in 1/ln D.
    Measured with target moments (mean |error|/span, plain Beta → pair):
    TFIM 6,8→10 0.54 → 0.33%, TB2D 8²,16²→32² 2.61 → 0.83%, oscillator
    β=1e4 0.012 → 0.002%, β=1e5 0.115 → 0.074% (the 2.5 in γ was set on
    these four); held out — 10 further systems/sizes (TFIM 7,9→11 and
    periodic, TB2D 12,24→48, other oscillators, 1D Anderson, random-regular
    graph, an XXZ-type chain): 9 wins, 1 tie, no loss.  Note: a
    finite-size heuristic, not a theorem — check it once on a size you can
    diagonalize.
    """
    if _is_size_pair(ref):
        res, ab = _pair_residual(ref, int(N))
        if mu1 is None and mu2 is None:
            levels = E0 + (Emax - E0) * np.clip(
                np.sort(_beta_ppf((np.arange(N) + 0.5) / N, *ab) + res), 0.0, 1.0)
            return (levels, ab) if return_params else levels
        if mu1 is None or mu2 is None:
            raise OperatorAccessError("pass both mu1 and mu2, or neither")
        levels, ab = beta_spectrum(E0, Emax, mu1, mu2, N, return_params=True)
        levels = np.clip(np.sort(levels + (Emax - E0) * res), E0, Emax)
        return (levels, ab) if return_params else levels
    if mu1 is None or mu2 is None:
        raise OperatorAccessError("beta_spectrum needs mu1 and mu2 (or ref=(lam_D1, lam_D2))")
    if not all(np.isfinite([E0, Emax, mu1, mu2])):
        raise NonFiniteInput(f"beta_spectrum: non-finite input "
                         f"(E0={E0}, Emax={Emax}, mu1={mu1}, mu2={mu2})")
    span = Emax - E0
    if span <= 0:
        levels = np.full(N, float(E0))
        return (levels, (1.0, 1.0)) if return_params else levels
    # μ1 is a per-dimension mean: it MUST lie in the support [E0,Emax]
    # (a tiny tolerance absorbs roundoff from matrix-free moment reads).
    # relative to the support (and to the round-off of |E0|, |Emax|), never an
    # absolute 1: (E0, Emax, μ1, μ2) → (cE0, cEmax, cμ1, c²μ2) is exactly covariant.
    tol = 1e-9 * span + 4.0 * np.finfo(float).eps * max(abs(E0), abs(Emax))
    if not (E0 - tol <= mu1 <= Emax + tol):
        raise DomainError(f"beta_spectrum: mu1={mu1} outside support "
                         f"[E0={E0}, Emax={Emax}] — inconsistent moments")
    m1 = (mu1 - E0) / span                                  # mean on [0,1]
    m1 = min(max(m1, 0.0), 1.0)                             # clip roundoff into [0,1]
    m2 = (mu2 - 2 * E0 * mu1 + E0 ** 2) / span ** 2          # 2nd moment on [0,1]
    bernoulli = m1 * (1 - m1)                               # max variance on [0,1]
    # clamp variance to the Bernoulli bound: var > m1(1−m1) is impossible for a
    # measure on [0,1] (over-dispersed μ2) and would invert c below to negative.
    var = min(max(m2 - m1 ** 2, 1e-12), max(bernoulli, 1e-12))
    c = m1 * (1 - m1) / var - 1                              # Beta concentration
    a, b = max(m1 * c, 1e-3), max((1 - m1) * c, 1e-3)
    levels = E0 + span * _beta_ppf((np.arange(N) + 0.5) / N, a, b)
    if ref is not None:
        levels = np.clip(np.sort(levels + span * _ref_residual(ref, N)), E0, Emax)
    return (levels, (a, b)) if return_params else levels


def beta_from(spectral, N: int | None = None, return_params: bool = False,
              robust: bool = False, probes: int = 40, seed: int = 0, ref=None):
    """Beta spectrum straight from a Spectral object: pulls extreme() + moment(1,2).

    ``robust=True`` (when the Spectral carries its matvec) reads μ1, μ2 by a direct
    Rademacher–Hutchinson trace — Tr(A)=𝔼 zᵀAz, Tr(A²)=𝔼‖Az‖² — far less noisy than
    the SLQ-quadrature moments on light-tailed (GOE/GUE-like) densities: a GOE seed
    whose SLQ moments read 5.84% off drops to ~0.4% (measured).  Default (False)
    reproduces ``s.levels()`` exactly.  ``ref``: residual transfer from a
    sibling spectrum, or ``(lam_D1, lam_D2)`` for the γ-attenuated cross-size
    transfer (see `beta_spectrum`).
    """
    N = N or spectral.N
    E0, Emax = spectral.extreme()
    if robust and getattr(spectral, "matvec", None) is not None:
        rng = np.random.default_rng(seed); D = spectral.N
        from .._core._backend import _supports_block
        Zr = (rng.integers(0, 2, (probes, D)).astype(float) * 2.0 - 1.0).T  # same draws
        if probes > 1 and _supports_block(spectral.matvec, D):
            AZ = np.asarray(spectral.matvec(Zr))                          # one block matvec
        else:
            AZ = np.column_stack([np.asarray(spectral.matvec(Zr[:, p])) for p in range(probes)])
        t1 = np.real(np.einsum('np,np->p', Zr.conj(), AZ))
        t2 = np.real(np.einsum('np,np->p', AZ.conj(), AZ))
        mu1, mu2 = t1.mean() / D, t2.mean() / D
    else:
        mu1, mu2 = spectral.moment(1) / spectral.N, spectral.moment(2) / spectral.N
    return beta_spectrum(E0, Emax, mu1, mu2, N, return_params, ref=ref)

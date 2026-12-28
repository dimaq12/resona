"""
resona.free — free convolution as the complex Burgers flow; defect = shock = edge.

Free heat flow  μ_t = μ_0 ⊞ semicircle(variance t)  is the inviscid complex
BURGERS equation for the Cauchy transform,  ∂_t G + G ∂_z G = 0.  Its
characteristics are the subordination map; where they cross, a SHOCK forms — and
that shock is exactly a spectral EDGE / band merger.  So the program's central
object has one more face: the DEFECT is a literal PDE shock.

The flow is LINEAR in the lifted coordinate: R_{μ_t}(w) = R_{μ_0}(w) + t·w — the
shock lives only in the density G, never in the R-transform ("a shock is a sum of
linearities").  Two atoms ±1 merge into one band at the critical time t_c = 1.
"""
from __future__ import annotations

import math
import numpy as np
from . import _subordination as _sub

__all__ = ["burgers_density", "shock_time"]


def burgers_density(spectral, t: float, xs, eta: float = 1e-3, g0=None) -> np.ndarray:
    """Density of the free-heat-flowed measure μ_t = μ_0 ⊞ semicircle(t), on xs.

    (t is the semicircle VARIANCE; equivalently A + √t·GOE.)  A shock = band edge.
    Thin alias of `free.averaged_density(spectral, √t, xs)` — the flow face
    of the same fixed point.  `g0` warm-starts a t-sweep (see `shock_time`).
    """
    return _sub.averaged_dos(spectral, np.sqrt(max(t, 0.0)), xs, eta=eta, g0=g0)


def _brentq_flow(f, a: float, b: float, xtol: float, rtol: float, maxiter: int = 100) -> float:
    """Overflow/underflow-safe Brent root-finder on [a, b] using direct sign checks."""
    fa, fb = float(f(a)), float(f(b))
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if (fa > 0.0) == (fb > 0.0):
        raise ValueError("f(a) and f(b) must have opposite signs")
    c, fc = a, fa
    d = e = b - a
    for _ in range(maxiter):
        if (fb > 0.0) == (fc > 0.0):
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol1 = 2.0 * rtol * abs(b) + 0.5 * xtol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or fb == 0.0:
            return b
        if abs(e) >= tol1 and abs(fa) > abs(fb) and math.isfinite(fa) and math.isfinite(fc):
            s = fb / fa
            if a == c:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * xm * q - abs(tol1 * q), abs(e * q)):
                e, d = d, p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d
        a, fa = b, fb
        b = b + (d if abs(d) > tol1 else (tol1 if xm > 0.0 else -tol1))
        fb = float(f(b))
    return b


def _caustic_time(spectral, t_max):
    """Exact gap-closing time of the free heat flow (Biane): on a gap
    (λ_r, λ_{r+1}) of the atomic measure, the characteristic map
    x_t(u) = u + t·G₀(u) loses monotonicity first at the inflection point
    u* — the unique root of Σ w_i/(u−λ_i)³ = 0 in the gap (the sum is
    strictly decreasing there) — and the gap closes when x'_t(u*) = 0:
        t_c = 1 / Σ w_i/(u*−λ_i)².
    Solved in EVERY genuine gap; the earliest closure min t_c is returned.

    Genuine gaps: for an explicit discrete measure (no `probe_sizes`), or an SLQ
    spectrum whose probes all return the SAME node set (Lanczos breakdown on an
    atomic spectrum), every gap between distinct atoms is real.  Otherwise the
    Gauss–Lanczos nodes of a continuous band are spaced O(1/k): a gap counts only
    if it is wider than 3× the median per-probe node spacing AND every probe sees
    it (its own spanning gap ≤ 2× the merged one; band-edge Ritz values coincide
    across probes, interior ones interleave).  A gapless band returns None."""
    lam, w = _sub._nw(spectral)
    lam = np.asarray(lam, float); w = np.asarray(w, float)
    o = np.argsort(lam); lam, w = lam[o], w[o]
    keep = w > 0
    lam, w = lam[keep], w[keep]
    # merge atoms that coincide to rounding (SLQ repeats an eigenvalue per probe)
    tol = 1e-12 * ((float(np.abs(lam).max()) if lam.size else 0.0) or 1.0)   # relative: A → cA exact
    grp = np.concatenate([[0], np.cumsum(np.diff(lam) > tol)])
    lam = np.bincount(grp, weights=lam) / np.bincount(grp)
    w = np.bincount(grp, weights=w)
    if lam.size < 2:
        return None
    gaps = np.diff(lam)
    cand = np.nonzero(gaps > 0)[0]
    sizes = getattr(spectral, "probe_sizes", None)
    if sizes:
        nodes = np.asarray(spectral.nodes, float); off = np.concatenate([[0], np.cumsum(sizes)])
        per = [np.unique(nodes[off[i]:off[i + 1]]) for i in range(len(sizes)) if sizes[i] > 0]
        scale = float(np.abs(nodes).max()) or 1.0
        atomic = all(q.size == per[0].size and np.allclose(q, per[0], rtol=0, atol=1e-8 * scale) for q in per)
        if not atomic:
            diffs = [np.diff(q) for q in per if q.size > 1]
            med = float(np.median(np.concatenate(diffs))) if diffs else 0.0   # all probes broke down on

            def genuine(a, b):
                if b - a <= 3.0 * med:
                    return False
                for q in per:
                    lo = q[q <= a + tol]; hi = q[q >= b - tol]
                    if lo.size and hi.size and (hi.min() - lo.max()) > 2.0 * (b - a):
                        return False
                return True
            cand = np.array([r for r in cand if genuine(lam[r], lam[r + 1])], int)
    if cand.size == 0:
        return None
    scale = float(np.abs(lam).max()) or 1.0
    if 1e-30 <= scale <= 1e30:
        lam_s = lam
        exp2 = 0
    else:
        _, exp2 = math.frexp(scale)
        lam_s = np.ldexp(lam, -exp2)
    psi = lambda u: float(np.sum(w / (u - lam_s) ** 3))
    best = None
    for r in cand:
        a, b = lam_s[r], lam_s[r + 1]
        eps = 1e-12 * (b - a)
        u = _brentq_flow(psi, a + eps, b - eps, xtol=1e-15 * max(abs(a), abs(b)), rtol=4 * np.finfo(float).eps)
        tc_s = 1.0 / float(np.sum(w / (u - lam_s) ** 2))
        tc = tc_s if exp2 == 0 else math.ldexp(tc_s, 2 * exp2)
        best = tc if best is None else min(best, tc)
    return best if best is not None and best <= t_max else None


def shock_time(spectral, t_max: float = 4.0, eta: float = 2e-3,
               caustic: bool = False) -> float | None:
    """The band-merger / shock time t_c: the smallest t at which the spectral gap
    fills in under the free heat flow (two bands → one).  Returns t_c or None.

    Two dials (the 2.0 diet): `t_max` — how far to flow; `eta` — resolvent
    broadening (smaller = sharper gap detection, slower fixed point).  Grid
    resolution and the fill threshold are internal (32-point bracket + 18
    bisections, 400 x-points, 2% of peak):
    knobs nobody should have had to turn.

    MIDPOINT LIMITATION: the gap is probed at the ARITHMETIC midpoint
    mid = ½(min+max) of the support.  This is exact only when the gap sits there
    — i.e. for two equal-weight atoms (the symmetric ±a case).  For asymmetric /
    unequal-weight spectra the true gap is off-centre and this probe can miss it
    (read None when a merger did occur, or detect the wrong band).

    caustic=True: the EXACT closing time of the widest gap from the
    characteristics of the flow (Biane's criterion): t_c = 1/Σ wᵢ/(u*−λᵢ)²
    at the root u* of Σ wᵢ/(u−λᵢ)³ = 0 in the gap — no grid, no η, no
    midpoint assumption (unequal weights included).  Two atoms at ±a with
    weights w₁, w₂: t_c = (2a)²/(w₁^{1/3}+w₂^{1/3})³ (= a² when equal).
    It reads the measure AS GIVEN: for an SLQ-harvested Spectral the
    atoms are Gauss nodes, so the widest gap must be a genuine spectral gap
    (resolve the spectrum with enough k first).  The fill-threshold read
    (default) instead reports when the centre density reaches 2% of the
    peak — systematically EARLIER than t_c (≈0.88 for ±1 vs the exact 1).

    Scale law: t is a variance, so A → c·A gives t_c → c²·t_c.  Both reads
    honour it exactly (to rounding) for any c > 0 — the caustic as is, the
    grid read when t_max → c²·t_max and eta → c·eta are scaled with it.
    """
    if caustic:
        return _caustic_time(spectral, t_max)
    n_coarse, n_bisect, n_x, thresh = 32, 18, 400, 0.02
    nodes, _ = _sub._nw(spectral)
    lo, hi = float(nodes.min()), float(nodes.max())
    mid = 0.5 * (lo + hi)
    if not hi > lo:                              # a single atom has no gap to close
        return None
    # lengths are tied to the support width and the first time to t_max, never
    # to an absolute 1: A → cA with t_max → c²·t_max, eta → c·eta returns exactly
    # c²·t_c.  A unit-width support at t_max = 4 keeps the old pad 1.0 / start 1e-3.
    pad = hi - lo
    xs = np.linspace(lo - pad, hi + pad, n_x)
    centre = np.abs(xs - mid) < 0.05 * (hi - lo)
    if not centre.any():
        return None

    def filled(t):
        # gap is filled when the density near the centre exceeds a fraction of its peak
        rho = burgers_density(spectral, t, xs, eta=eta)
        return rho[centre].min() > thresh * rho.max()

    # coarse bracket, then bisection on the first [not filled, filled] cell —
    # the returned t_c is no longer quantized to the scan step
    ts = np.linspace(1e-3 * (t_max / 4.0), t_max, n_coarse)
    if filled(float(ts[0])):
        return float(ts[0])
    a = float(ts[0])
    for t in ts[1:]:
        if filled(float(t)):
            b = float(t)
            break
        a = float(t)
    else:
        return None
    for _ in range(n_bisect):
        m = 0.5 * (a + b)
        if filled(m):
            b = m
        else:
            a = m
    return 0.5 * (a + b)

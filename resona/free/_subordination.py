"""
resona.subordination — the resolvent-branch engine: disorder averaging & free
addition with a semicircle, in CLOSED FORM (no realization loop, no eig).

The disorder-averaged resolvent g(z) = ⟨Tr (z − H)⁻¹⟩/N of  H = A + σ·W  (W a
GOE-like noise / free semicircular element of variance σ²) solves the PASTUR
self-consistent (subordination / matrix-Dyson) fixed point

        g(z) = G_A( z − σ²·g(z) ),      G_A(ζ) = ∫ dμ_A(λ)/(ζ − λ),

and the averaged density of states is  ρ(x) = −Im g(x + i0)/π.  This is free
ADDITIVE convolution with a semicircle — μ_A ⊞ semicircle(σ²) — computed from the
spectrum of A alone.  The contraction of the fixed point is fast in the bulk and
slows to a crawl at the spectral EDGE (critical slowing) — the defect / edge of
chaos of free probability's own computation.
"""
from __future__ import annotations

from .._core.errors import InvalidArgument

import warnings

import numpy as np
from ._transforms import _nw, cauchy as _cauchy

__all__ = ["pastur", "pastur_grid", "averaged_dos", "contraction"]


def _check_fixed_point_args(sigma2, iters, tol, damp):
    if not np.isfinite(sigma2) or sigma2 < 0:
        raise InvalidArgument(f"sigma2 must be a finite number >= 0, got {sigma2!r}")
    if int(iters) != iters or iters < 0:
        raise InvalidArgument(f"iters must be a non-negative integer, got {iters!r}")
    if not tol >= 0:
        raise InvalidArgument(f"tol must be >= 0, got {tol!r}")
    if not 0 < damp <= 1:
        raise InvalidArgument(f"damp must lie in (0, 1], got {damp!r}")


# a fixed point whose relative residual (sampled every _CHECK iterations) has
# not improved by 1 % within _STALL iterations is stalled (limit cycle /
# caustic plateau): stop and warn
_STALL = 400
_CHECK = 25


def pastur(GA, z, sigma2: float, iters: int = 2000, tol: float = 1e-13,
           damp: float = 0.5):
    """Solve the subordination fixed point g = G_A(z − σ²·g) for complex z.

    Convergence is RELATIVE: |g_{n+1} − g_n| ≤ tol·|g_{n+1}| — g carries the units
    1/λ, so A → c·A (z → c·z, σ² → c²·σ²) takes exactly the same iterations
    and returns g/c (an absolute tol was unreachable for c ≪ 1 and void for
    c ≫ 1).

    Warns (RuntimeWarning) if the fixed point has not contracted below `tol`
    within `iters` — near a spectral edge the iteration critically slows and the
    returned g is then only an approximation (a wrong branch would read as a
    silent ρ = 0, not an error).  A stalled iteration (no 1 % progress of the
    relative residual, sampled every 25 steps, within 400 steps: a limit
    cycle or a caustic plateau) stops early with the same warning instead of
    running out `iters`."""
    _check_fixed_point_args(sigma2, iters, tol, damp)
    g = GA(z)
    rel = np.inf
    best, best_it = np.inf, 0
    n_done = 0
    stalled = False
    for it in range(iters):
        gn = GA(z - sigma2 * g)
        res = abs(gn - g)
        ref = abs(gn)
        if res <= tol * ref:
            return gn
        if it % _CHECK == 0 or it == iters - 1:
            n_done = it + 1
            rel = float(res / ref) if ref > 0 else np.inf
            if rel < 0.99 * best:
                best, best_it = rel, it
            elif it - best_it >= _STALL:
                stalled = True
                break
        g = (1 - damp) * g + damp * gn
    else:
        n_done = iters
    if n_done == 0 or not (rel <= tol):
        why = "stalled after" if stalled else "in"
        warnings.warn(
            f"pastur: fixed point did not converge {why} {n_done} iters "
            f"(relative residual {float(rel):.2e} > tol {tol:.1e}); g may be "
            f"inaccurate near the spectral edge",
            RuntimeWarning, stacklevel=2)
    return g


def pastur_grid(spectral, zs, sigma2: float, iters: int = 2000,
                tol: float = 1e-13, damp: float = 0.5, g0=None):
    """The subordination fixed point g = G_A(z − σ²·g) solved on a whole grid of
    complex z AT ONCE — one vectorized damped iteration with an active mask
    (converged points freeze), instead of len(zs) scalar solves.  Same fixed
    point, same (relative) tolerance and stall rule as `pastur`, ~10× faster.
    `g0` warm-starts (e.g. from the previous step of a t-sweep).  Stalled
    points freeze too (no warning here: the grid readers `averaged_dos` /
    `contraction` probe edges on purpose — see their BRANCH notes; use the
    scalar `pastur` for a convergence warning at one z).  Returns g(zs)."""
    _check_fixed_point_args(sigma2, iters, tol, damp)
    nodes, w = _nw(spectral)
    w = w / w.sum()
    Z = np.asarray(zs, complex)
    GA = lambda zz: (w[None, :] / (zz[:, None] - nodes[None, :])).sum(1)
    g = GA(Z) if g0 is None else np.array(g0, complex)
    # compacted active set: only unconverged points are gathered, iterated and
    # stored; arrays shrink when points freeze (no per-step mask scatter)
    idx = np.arange(len(Z))
    ga = g.copy()
    Za = Z.copy()
    best = np.full(len(Z), np.inf)
    best_it = np.zeros(len(Z), int)
    tol2 = tol * tol
    for it in range(iters):
        gn = GA(Za - sigma2 * ga)
        d = gn - ga
        d2 = d.real * d.real + d.imag * d.imag
        r2 = gn.real * gn.real + gn.imag * gn.imag
        done = d2 <= tol2 * r2
        upd = ga + damp * d                        # = (1 − damp)·g + damp·G_A(…)
        if it % _CHECK == 0 or it == iters - 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.where(r2 > 0, np.sqrt(d2 / r2), np.inf)
            better = rel < 0.99 * best
            best[better] = rel[better]
            best_it[better] = it
            stall = ~done & ~better & (it - best_it >= _STALL)
            upd[stall] = ga[stall]                 # parity: pastur returns the last iterate
            stop = done | stall
        else:
            stop = done
        if stop.any():
            upd[done] = gn[done]                   # parity with the scalar `pastur`
            g[idx[stop]] = upd[stop]
            keep = ~stop
            idx, ga, Za = idx[keep], upd[keep], Za[keep]
            best, best_it = best[keep], best_it[keep]
            if idx.size == 0:
                break
        else:
            ga = upd
    else:
        g[idx] = ga
    return g


def averaged_dos(spectral, sigma: float, xs, eta: float = 1e-3, g0=None):
    """Density of  μ_A ⊞ semicircle(σ²)  (= A + σ·GOE, disorder-averaged), on xs.

    Closed form via the Pastur fixed point — no disorder realizations, no eig.
    Vectorized over the whole grid (see `pastur_grid`).

    BRANCH NOTE: the physical solution has Im g ≤ 0 in the upper half-plane;
    the ρ = max(−Im g/π, 0) clip below assumes the damped iteration stayed on
    that branch.  Near edges (where `contraction` → 1) verify convergence —
    a wrong-branch g would read as silent ρ = 0, not as an error.
    """
    g = pastur_grid(spectral, np.asarray(xs, float) + 1j * eta, sigma ** 2, g0=g0)
    return np.maximum(-g.imag / np.pi, 0.0)
    # (the moment version μ_A ⊞ semicircle is just resona.lift.free_convolution
    #  with a semicircle, or read off as m₂ = m₂(A) + σ² — no separate function.)


def contraction(spectral, xs, sigma2: float, eta: float = 1e-9):
    """|T′(g*)| — the stability of the Pastur fixed point at each x.

    The subordination iteration g ← G_A(z − σ²g) contracts at rate
    |T′(g*)| = σ²·|G_A′(z − σ²g*)|.  Near a spectral EDGE of μ_A ⊞ sc(σ²)
    this number approaches 1 and the computation critically slows — the
    defect / edge-of-chaos of free probability's own fixed point.  This is
    a PURE READ: it returns the measured contraction, nothing else; compare
    to 1 yourself (≳0.95 ⇒ expect slow convergence, you are near an edge).
    Note this is a SOLVER-STABILITY diagnostic (of the fixed-point iteration
    itself), not a property of the spectral measure.

    Note (measured): the critical window where
    |T′| visibly rises is NOT universal — it narrows with σ² and the edge's
    curvature (a soft edge at σ²=0.1 reads only ~0.3 at distance 1e-3).
    The observable is exact regardless; the window is physics.
    """
    nodes, w = _nw(spectral)
    w = w / w.sum()
    Z = np.atleast_1d(np.asarray(xs, float)) + 1j * eta
    g = pastur_grid(spectral, Z, sigma2)
    zeff = Z - sigma2 * g
    Gp = -(w[None, :] / (zeff[:, None] - nodes[None, :]) ** 2).sum(1)
    out = sigma2 * np.abs(Gp)
    return out if out.size > 1 else float(out[0])

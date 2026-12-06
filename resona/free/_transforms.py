"""
resona.free — the LIFT: make a nonlinear / composed map LINEAR in a lifted basis.

"A shock / nonlinearity is a SUM OF LINEARITIES."  Three concrete lifts:

• R-TRANSFORM  R(w) = G⁻¹(w) − 1/w   (G = Cauchy transform of the spectrum).
  It linearizes FREE ADDITION: R_{A⊞B} = R_A + R_B — the Cole–Hopf of free
  probability.  A spectral SHOCK (band edge) is smooth and additive in R.
• S-TRANSFORM  S(w)  linearizes FREE MULTIPLICATION: S_{A⊠B} = S_A · S_B
  (products of operators — e.g. deep-net weight products).
• CARLEMAN lift — for a polynomial vector field ẋ = Σ c_k xᵏ, the monomials
  z_j = xʲ evolve LINEARLY ż = M z (truncated): solve a nonlinear ODE by one
  matrix exponential exp(tM)·z0 (resona.apply).  Over a finite field GF(p) the
  same lift makes ANY logic function an EXACT linear polynomial (x^p ≡ x).

And one BRIDGE: `koopman` — data → operator (the data-driven Carleman): a
trajectory matrix becomes the ACTION of its own propagator, so the whole
library's spectral reads land on dynamics data.
"""
from __future__ import annotations

from .._core.errors import DomainError

from typing import Callable, Sequence, Union

import numpy as np

__all__ = ["cauchy", "r_transform", "s_transform", "r_inverse", "s_inverse", "free_convolution"]
_OLD_ALL = ["cauchy", "r_transform", "s_transform", "r_inverse", "s_inverse", "free_convolution",
           "carleman_scalar", "conserved_charge", "carleman_gf", "koopman", "shadow_rom"]

Spectrum = Union["object", tuple]
ArrayLike = Union[float, Sequence[float], np.ndarray]


def _nw(s):
    if hasattr(s, "nodes"):
        return np.asarray(s.nodes, float), np.asarray(s.weights, float)
    nodes, weights = s
    return np.asarray(nodes, float), np.asarray(weights, float)


def cauchy(s: Spectrum, z) -> Union[complex, np.ndarray]:
    """Stieltjes/Cauchy transform G(z) = Σ w_i/(z − λ_i) of a spectrum;
    z scalar or array (the result has z's shape)."""
    nodes, w = _nw(s); w = w / w.sum()
    zz = np.asarray(z)
    if zz.ndim == 0:
        return np.sum(w / (z - nodes))
    return np.sum(w / (zz[..., None] - nodes), axis=-1)


def r_transform(s: Spectrum, w: ArrayLike, tol: float = 1e-7) -> Union[float, np.ndarray]:
    """R-transform R(w) = G⁻¹(w) − 1/w (scalar or array w>0). R_{A⊞B}=R_A+R_B.

    Vectorized bisection on the monotone G (55 halvings → machine-tight for
    float64), all query points solved at once.  After the bisection the root
    residual |G(z*) − w| is checked against `tol·max(1/scale,|w|)`; a target that no
    z* in the domain (z > λmax) can realize raises ValueError instead of
    silently returning a bracket endpoint.

    PRECISION NOTE: the root z* ≈ 1/w is found in absolute coordinates and
    1/w subtracted — for w ≪ 1 this cancels ~|log₁₀ w| digits (R(1e-10)
    carries ~6 significant digits, not 16).  w ≤ 0 returns R(0) = mean (the
    analytic limit at 0⁺; strictly negative w is outside the domain).

    Scale law: G_{cA}(z) = G_A(z/c)/c, hence R_{cA}(w) = c·R_A(c·w) for c > 0
    (and R_{A+b} = R_A + b).  The bracket and the residual check are measured
    in the spectrum's own scale (its width, else max|λ|, else 1), never in an
    absolute unit, so the law holds to rounding for any c."""
    nodes, wt = _nw(s); wt = wt / wt.sum(); lam = float(nodes.max())
    span = float(lam - nodes.min())
    scale = span or float(np.abs(nodes).max()) or 1.0      # the spectrum's own length unit
    wq = np.atleast_1d(np.asarray(w, float))
    out = np.empty(len(wq))
    pos = wq > 0
    out[~pos] = float(np.sum(wt * nodes))                   # R(0) = mean
    if pos.any():
        wp = wq[pos]
        G = lambda z: (wt[None, :] / (z[:, None] - nodes[None, :])).sum(1)
        lo = np.full(len(wp), lam + 1e-12 * scale)
        hi = np.full(len(wp), lam + scale)
        for _ in range(200):                                # bracket: G↓ from +∞ to 0
            mask = G(hi) > wp
            if not mask.any():
                break
            hi[mask] = lam + (hi[mask] - lam) * 2.0 + scale
        for _ in range(55):                                 # bisection, machine-tight
            mid = 0.5 * (lo + hi)
            high = G(mid) > wp                              # root right of mid
            lo = np.where(high, mid, lo)
            hi = np.where(high, hi, mid)
        mid = 0.5 * (lo + hi)
        if np.any(np.abs(G(mid) - wp) > tol * np.maximum(1.0 / scale, np.abs(wp))):
            raise DomainError("r_transform: target out of achievable range "
                             "(no z > λmax realizes this w)")
        out[pos] = mid - 1.0 / wp
    return float(out[0]) if np.isscalar(w) else out


def s_transform(s: Spectrum, w: ArrayLike, tol: float = 1e-7) -> Union[float, np.ndarray]:
    """S-transform (positive spectrum). S_{A⊠B}=S_A·S_B. scalar or array w>0.

    Vectorized bisection on the monotone ψ (55 halvings → machine-tight for
    float64).  The bracket (lo, hi) hugs the pole at z = 1/λmax RELATIVELY
    (lo = inv·1e-12, hi = inv·(1−1e-12)) so it never inverts even when λmax is
    huge (inv ≈ 1e-13); the old absolute `inv − 1e-12` flipped lo>hi once
    1/λmax ≤ 1e-12 and returned a silent 2×-wrong answer.  After bisection the
    residual |ψ(z*) − w| is checked against `tol·max(1,|w|)`; an unreachable
    target raises ValueError instead of returning a wrong value."""
    nodes, wt = _nw(s); wt = wt / wt.sum(); inv = 1.0 / float(nodes.max())
    wq = np.atleast_1d(np.asarray(w, float))
    psi = lambda z: (wt[None, :] * nodes[None, :] * z[:, None]
                     / (1 - nodes[None, :] * z[:, None])).sum(1)
    lo = np.full(len(wq), inv * 1e-12)
    hi = np.full(len(wq), inv * (1 - 1e-12))
    assert np.all(hi > lo), "s_transform: degenerate bracket (λmax ≤ 0?)"
    for _ in range(55):                                     # ψ: 0→∞ on (0, 1/λmax)
        mid = 0.5 * (lo + hi)
        low = psi(mid) < wq
        lo = np.where(low, mid, lo)
        hi = np.where(low, hi, mid)
    mid = 0.5 * (lo + hi)
    if np.any(np.abs(psi(mid) - wq) > tol * np.maximum(1.0, np.abs(wq))):
        raise DomainError("s_transform: target out of achievable range")
    out = (1 + wq) / wq * mid
    return float(out[0]) if np.isscalar(w) else out


def r_inverse(s: Spectrum, value: ArrayLike, w_max: float = 1.0,
              n: int = 2001) -> Union[float, np.ndarray]:
    """w such that R(w) = value — the dual of `r_transform`, for spectral
    DESIGN (choose the coordinate w that realizes a target R).  Scalar or
    array `value`.

    Samples R on (0, w_max], requires monotonicity there (raises otherwise —
    the inverse is ill-posed; shrink `w_max`), then bisects to machine
    tightness.  R is analytic with R'(0) = κ₂ > 0, so a monotone window
    always exists near 0."""
    ws = np.linspace(w_max / n, w_max, n)
    rs = r_transform(s, ws)
    return _monotone_invert(lambda w: r_transform(s, w), ws, rs, value,
                            "R", w_max)


def s_inverse(s: Spectrum, value: ArrayLike, w_max: float = 1.0,
              n: int = 2001) -> Union[float, np.ndarray]:
    """w such that S(w) = value — the dual of `s_transform` (positive
    spectra), same contract as `r_inverse`."""
    ws = np.linspace(w_max / n, w_max, n)
    rs = s_transform(s, ws)
    return _monotone_invert(lambda w: s_transform(s, w), ws, rs, value,
                            "S", w_max)


def _monotone_invert(fn, ws, rs, value, name, w_max):
    d = np.diff(rs)
    if not (np.all(d > 0) or np.all(d < 0)):
        raise DomainError(f"{name} is not monotone on (0, {w_max}]: the "
                         "inverse is ill-posed there — shrink w_max")
    sign = 1.0 if d[0] > 0 else -1.0
    v = np.atleast_1d(np.asarray(value, float))
    lo_r, hi_r = min(rs[0], rs[-1]), max(rs[0], rs[-1])
    if v.min() < lo_r or v.max() > hi_r:
        raise DomainError(f"value outside {name}'s range [{lo_r:.6g}, "
                         f"{hi_r:.6g}] on (0, {w_max}]")
    idx = np.searchsorted(sign * rs, sign * v).clip(1, len(ws) - 1)
    lo, hi = ws[idx - 1].astype(float), ws[idx].astype(float)
    for _ in range(60):                                     # machine-tight
        mid = 0.5 * (lo + hi)
        below = sign * np.atleast_1d(fn(mid)) < sign * v
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    out = 0.5 * (lo + hi)
    return float(out[0]) if np.isscalar(value) else out


def free_convolution(sA: Spectrum, sB: Spectrum, order: int = 6) -> np.ndarray:
    """Moments of  A ⊞ B  (free additive convolution) from the two spectra ALONE.

    Composition linearizes in the free cumulants: κ_n(A⊞B) = κ_n(A) + κ_n(B).  So
    the spectrum of the sum is read off WITHOUT a joint matvec — just the two
    measures.  (This is the free-probability theorem behind `Spectral.__add__`,
    here at the measure level instead of re-probing the combined operator.)
    Returns the moments m_1..m_order of A⊞B; feed to resona.beta for a spectrum.

    Accuracy is set by the input moments: exact-in / exact-out, but HIGH orders
    are sensitive — with noisy SLQ input keep order ≲ 4 (or pass accurate moments).
    """
    from ._cumulants import free_cumulants, moments_from_cumulants
    nA, wA = _nw(sA); wA = wA / wA.sum()
    nB, wB = _nw(sB); wB = wB / wB.sum()
    mA = [float(np.sum(wA * nA ** n)) for n in range(1, order + 1)]
    mB = [float(np.sum(wB * nB ** n)) for n in range(1, order + 1)]
    kAB = np.array(free_cumulants(mA)) + np.array(free_cumulants(mB))
    return moments_from_cumulants(kAB)



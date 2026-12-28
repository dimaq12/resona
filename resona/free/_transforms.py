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

from .._core.errors import DomainError, InvalidArgument, NonFiniteInput, ShapeError

from typing import Callable, Sequence, Union

import numpy as np

__all__ = ["cauchy", "r_transform", "s_transform", "r_inverse", "s_inverse", "free_convolution"]
_OLD_ALL = ["cauchy", "r_transform", "s_transform", "r_inverse", "s_inverse", "free_convolution",
           "carleman_scalar", "conserved_charge", "carleman_gf", "koopman", "shadow_rom"]

Spectrum = Union["object", tuple]
ArrayLike = Union[float, Sequence[float], np.ndarray]


def _nw(s):
    if hasattr(s, "nodes"):
        raw_n, raw_w = s.nodes, s.weights
    else:
        try:
            raw_n, raw_w = s
        except (TypeError, ValueError):
            raise InvalidArgument("spectrum must be a Spectrum or a (nodes, weights) pair") from None
    if np.iscomplexobj(raw_n) or np.iscomplexobj(raw_w):
        raise DomainError("spectral measure nodes and weights must be real")
    return np.asarray(raw_n, float), np.asarray(raw_w, float)


def _clean_measure(s, caller: str):
    """Validate 1-D probability measure, strip zero-weight atoms, and normalise
    weights safely without intermediate overflow (e.g. w = [1e308, 1e308])."""
    nodes, w = _nw(s)
    if nodes.ndim != 1 or w.ndim != 1 or nodes.shape != w.shape:
        raise ShapeError(f"{caller}: nodes and weights must be 1-D arrays of equal length, "
                         f"got {nodes.shape} and {w.shape}")
    if nodes.size == 0:
        raise DomainError(f"{caller}: spectrum must have at least one atom")
    if not (np.all(np.isfinite(nodes)) and np.all(np.isfinite(w))):
        raise NonFiniteInput(f"{caller}: nodes and weights must be finite")
    if np.any(w < 0.0):
        raise DomainError(f"{caller}: weights must be non-negative")
    w_max = float(np.max(w))
    if not (w_max > 0.0):
        raise DomainError(f"{caller}: spectrum total weight must be strictly positive")
    pos = w > 0.0
    nodes = nodes[pos]
    w_scaled = w[pos] / w_max
    w = w_scaled / float(np.sum(w_scaled))
    return nodes, w


def cauchy(s: Spectrum, z) -> Union[complex, np.ndarray]:
    """Stieltjes/Cauchy transform G(z) = Σ w_i/(z − λ_i) of a spectrum;
    z scalar or array (the result has z's shape)."""
    nodes, w = _clean_measure(s, "cauchy")
    zz = np.asarray(z)
    if zz.ndim == 0:
        return np.sum(w / (z - nodes))
    return np.sum(w / (zz[..., None] - nodes), axis=-1)


def r_transform(s: Spectrum, w: ArrayLike, tol: float = 1e-7) -> Union[float, np.ndarray]:
    """R-transform R(w) = G⁻¹(w) − 1/w (scalar or array w>0). R_{A⊞B}=R_A+R_B.

    Substitutes z = 1/w + λ_max − δ (so R(w) = λ_max − δ directly), turning
    G(z) = w into the cancellation-free, pole-free monotone equation

        Φ̃(δ) = Σ_i wt_i · (δ − g_i) / (1 + w · (g_i − δ)) = 0

    with g_i = λ_max − λ_i ≥ 0, bracketed analytically on the compact interval
    δ ∈ [0, min(λ_max − μ_1, (1 − p_max)/w)] where every denominator is ≥ p_max > 0.
    This eliminates 1/w subtraction cancellation completely, giving full machine
    precision across all w ∈ (0, ∞) (down to w = 1e-300 and up to w = 1e300).
    w ≤ 0 returns R(0) = mean (the analytic limit at 0⁺).

    Scale & shift laws: R_{cA}(w) = c·R_A(c·w) for c > 0 and R_{A+b}(w) = R_A(w) + b."""
    nodes, wt = _clean_measure(s, "r_transform")
    if np.iscomplexobj(w):
        raise DomainError("r_transform: query w must be real")
    w_arr = np.asarray(w, float)
    if not np.all(np.isfinite(w_arr)):
        raise NonFiniteInput("r_transform: query w must be finite")
    scalar = w_arr.ndim == 0
    orig_shape = w_arr.shape
    wq = w_arr.ravel()

    lam_max = float(nodes.max())
    lam_min = float(nodes.min())
    g = np.maximum(lam_max - nodes, 0.0)                    # g_i = λ_max − λ_i >= 0
    mean_gap = float(np.sum(wt * g))                        # λ_max − μ_1 >= 0
    mean_val = lam_max - mean_gap

    if lam_max == lam_min or mean_gap == 0.0:
        out = np.full(wq.size, lam_max, dtype=float)
        return float(out[0]) if scalar else out.reshape(orig_shape)

    out = np.empty(wq.size, dtype=float)
    pos = wq > 0.0
    out[~pos] = mean_val
    if pos.any():
        wp = wq[pos]
        p_max = float(wt[g == 0.0].sum())
        one_minus_p = max(1.0 - p_max, 0.0)
        lo = np.zeros(wp.size, dtype=float)
        with np.errstate(divide="ignore", over="ignore"):
            bound_w = np.where(wp > 0.0, one_minus_p / wp, mean_gap)
        hi = np.minimum(mean_gap, bound_w)

        def phi_and_dphi(delta):
            diff = g[None, :] - delta[:, None]              # g_i − δ
            den = 1.0 + wp[:, None] * diff                  # >= p_max > 0 on [0, hi]
            inv_den = 1.0 / den
            f_val = ((-diff) * inv_den) @ wt                # Σ wt_i (δ − g_i) / (1 + w(g_i − δ))
            fp_val = (inv_den * inv_den) @ wt               # Φ̃'(δ) > 0
            return f_val, fp_val

        def phi_only(delta):
            diff = g[None, :] - delta[:, None]
            inv_den = 1.0 / (1.0 + wp[:, None] * diff)
            return ((-diff) * inv_den) @ wt

        # Φ̃ is strictly increasing and strictly convex (Φ̃' > 0, Φ̃'' > 0) on [0, hi]:
        # starting at delta = hi (where Φ̃(hi) >= 0) gives monotone quadratic
        # Newton convergence from above without overshooting the root.
        delta = hi.copy()
        conv = False
        for _ in range(16):
            fv, fpv = phi_and_dphi(delta)
            lo = np.where(fv < 0.0, np.maximum(lo, delta), lo)
            hi = np.where(fv > 0.0, np.minimum(hi, delta), hi)
            exact_hit = fv == 0.0
            if np.any(exact_hit):
                lo = np.where(exact_hit, delta, lo)
                hi = np.where(exact_hit, delta, hi)
            if np.all((np.abs(fv) <= 1e-14 * np.maximum(hi, mean_gap * 1e-16))
                      | ((hi - lo) <= 4.0 * np.finfo(float).eps * np.maximum(hi, 1e-300))):
                conv = True
                break
            cand = np.where(fpv > 0.0, delta - fv / np.where(fpv > 0.0, fpv, 1.0), 0.5 * (lo + hi))
            inside = (cand > lo) & (cand < hi)
            delta = np.where(inside, cand, 0.5 * (lo + hi))
        if not conv:
            for _ in range(55):
                mid = 0.5 * (lo + hi)
                fm = phi_only(mid)
                neg = fm < 0.0
                lo = np.where(neg, mid, lo)
                hi = np.where(neg, hi, mid)
            delta = 0.5 * (lo + hi)
        fv_final = phi_only(delta)
        scale = float(lam_max - lam_min) or float(np.abs(nodes).max()) or 1.0
        if np.any(np.abs(fv_final) > tol * scale):
            raise DomainError("r_transform: target out of achievable range "
                              "(no z > λmax realizes this w)")
        out[pos] = lam_max - delta
    return float(out[0]) if scalar else out.reshape(orig_shape)


def s_transform(s: Spectrum, w: ArrayLike, tol: float = 1e-7) -> Union[float, np.ndarray]:
    """S-transform (non-negative spectrum with positive mean). S_{A⊠B}=S_A·S_B. scalar or array w>0.

    Normalises λ̃_i = λ_i / λ_max ∈ [0, 1] and substitutes z̃ = w η / (1 + w η)
    (η > 0), turning ψ(z) = w into the pole-free, subtraction-free monotone
    equation

        F(η) = Σ_i wt_i · (λ̃_i η) / (1 + (1 − λ̃_i) w η) = 1,

    whose unique root lies in the analytic bracket [1/m̃_1, 1/p_max] for ALL
    w > 0 (down to 1e-300 and up to 1e300), giving S(w) = ((1 + w) η) /
    (λ_max (1 + w η))."""
    nodes, wt = _clean_measure(s, "s_transform")
    if np.iscomplexobj(w):
        raise DomainError("s_transform: query w must be real")
    w_arr = np.asarray(w, float)
    if not np.all(np.isfinite(w_arr)):
        raise NonFiniteInput("s_transform: nodes, weights and w must be finite")
    if float(nodes.min()) < 0.0:
        raise DomainError("s_transform requires a non-negative spectrum (found negative atom)")
    lam_max = float(nodes.max())
    if not (lam_max > 0.0):
        raise DomainError("s_transform requires a strictly positive first moment (sole atom at 0 is invalid)")
    x = nodes / lam_max                                         # x_i in [0, 1], max(x) == 1
    m1_x = float(np.sum(wt * x))
    if not (m1_x > 0.0):
        raise DomainError("s_transform requires a strictly positive first moment (m_1 > 0)")
    wq = np.atleast_1d(w_arr).ravel()
    if np.any(wq <= 0.0):
        raise DomainError("s_transform: target out of achievable range (w must be > 0)")

    one_minus_x = np.maximum(1.0 - x, 0.0)                      # exact 0 at top atom(s) x == 1
    p_max = float(wt[one_minus_x == 0.0].sum())
    wt_x = wt * x
    if np.ndim(w) == 0:
        w0 = float(wq[0])
        b_1d = w0 * one_minus_x
        lo0 = (1.0 / m1_x) * (1.0 - 1e-12)
        hi0 = (1.0 / max(p_max, 1e-300)) * (1.0 + 1e-12)
        f_1d = lambda e: float(np.dot(wt_x, 1.0 / (1.0 + e * b_1d))) * e
        if f_1d(lo0) > 1.0:
            for _ in range(64):
                if f_1d(lo0) <= 1.0:
                    break
                lo0 *= 0.5
        if f_1d(hi0) < 1.0:
            for _ in range(64):
                if f_1d(hi0) >= 1.0:
                    break
                hi0 *= 2.0
        eta0 = min(max(1.0 / m1_x, lo0), hi0)
        conv0 = False
        for _ in range(16):
            inv_d = 1.0 / (1.0 + eta0 * b_1d)
            fv0 = float(np.dot(wt_x, inv_d)) * eta0
            res0 = fv0 - 1.0
            if res0 < 0.0 and eta0 > lo0:
                lo0 = eta0
            elif res0 > 0.0 and eta0 < hi0:
                hi0 = eta0
            if abs(res0) <= 1e-14:
                conv0 = True
                break
            fp0 = float(np.dot(wt_x, inv_d * inv_d))
            cand0 = (eta0 - res0 / fp0) if fp0 > 0.0 else 0.5 * (lo0 + hi0)
            eta0 = cand0 if (lo0 < cand0 < hi0) else 0.5 * (lo0 + hi0)
        if not conv0:
            if f_1d(lo0) > 1.0 or f_1d(hi0) < 1.0:
                raise DomainError("s_transform: target out of achievable range")
            for _ in range(54):
                mid0 = 0.5 * (lo0 + hi0)
                if f_1d(mid0) < 1.0:
                    lo0 = mid0
                else:
                    hi0 = mid0
            eta0 = 0.5 * (lo0 + hi0)
        if abs(f_1d(eta0) - 1.0) > tol:
            raise DomainError("s_transform: target out of achievable range")
        w_eta0 = w0 * eta0
        ratio0 = ((1.0 + 1.0 / w0) / (1.0 + 1.0 / w_eta0)) if w_eta0 > 1e150 else (((1.0 + w0) * eta0) / (1.0 + w_eta0))
        return float(ratio0 / lam_max)

    bw_omx = wq[:, None] * one_minus_x[None, :]                 # (Q, M) >= 0

    def F_and_Fp(eta):
        inv_den = 1.0 / (1.0 + eta[:, None] * bw_omx)
        f_val = (inv_den @ wt_x) * eta
        fp_val = (inv_den * inv_den) @ wt_x
        return f_val, fp_val

    def F(eta):
        return ((1.0 / (1.0 + eta[:, None] * bw_omx)) @ wt_x) * eta

    lo = np.full(len(wq), (1.0 / m1_x) * (1.0 - 1e-12))
    hi = np.full(len(wq), (1.0 / max(p_max, 1e-300)) * (1.0 + 1e-12))
    if np.any(F(lo) > 1.0):
        for _ in range(64):
            low_mask = F(lo) > 1.0
            if not np.any(low_mask):
                break
            lo = np.where(low_mask, 0.5 * lo, lo)
    if np.any(F(hi) < 1.0):
        for _ in range(64):
            high_mask = F(hi) < 1.0
            if not np.any(high_mask):
                break
            hi = np.where(high_mask, 2.0 * hi, hi)
    # Safeguarded Newton-Raphson on strictly increasing, strictly concave F(eta) = 1:
    # starting from lo (F(lo) <= 1), Newton converges monotonically in 4-6 iterations.
    eta = np.clip(np.full(len(wq), 1.0 / m1_x), lo, hi)
    converged_nr = False
    for _ in range(16):
        fv, fpv = F_and_Fp(eta)
        res = fv - 1.0
        lo = np.where(res < 0.0, np.maximum(lo, eta), lo)
        hi = np.where(res > 0.0, np.minimum(hi, eta), hi)
        if np.all(np.abs(res) <= 1e-14):
            converged_nr = True
            break
        step_nr = np.where(fpv > 0.0, eta - res / np.where(fpv > 0.0, fpv, 1.0), 0.5 * (lo + hi))
        inside = (step_nr > lo) & (step_nr < hi)
        eta = np.where(inside, step_nr, 0.5 * (lo + hi))
    if not converged_nr:
        if np.any(F(lo) > 1.0) or np.any(F(hi) < 1.0):
            raise DomainError("s_transform: target out of achievable range")
        for _ in range(54):
            mid = 0.5 * (lo + hi)
            low = F(mid) < 1.0
            lo = np.where(low, mid, lo)
            hi = np.where(low, hi, mid)
        eta = 0.5 * (lo + hi)
    if np.any(np.abs(F(eta) - 1.0) > tol):
        raise DomainError("s_transform: target out of achievable range")
    # ((1 + w) * eta) / (1 + w * eta) evaluated without overflow when w * eta >> 1:
    w_eta = wq * eta
    big = w_eta > 1e150
    ratio = np.where(big, (1.0 + 1.0 / np.where(big, wq, 1.0)) / (1.0 + 1.0 / np.where(big, w_eta, 1.0)),
                     ((1.0 + wq) * eta) / (1.0 + w_eta))
    out = ratio / lam_max
    return float(out[0]) if np.ndim(w) == 0 else out.reshape(w_arr.shape)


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
    nA, wA = _clean_measure(sA, "free_convolution")
    nB, wB = _clean_measure(sB, "free_convolution")
    mA = [float(np.sum(wA * nA ** n)) for n in range(1, order + 1)]
    mB = [float(np.sum(wB * nB ** n)) for n in range(1, order + 1)]
    kAB = np.array(free_cumulants(mA)) + np.array(free_cumulants(mB))
    return moments_from_cumulants(kAB)



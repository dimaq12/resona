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

import math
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


def _compensated_mean(nodes: np.ndarray, wt: np.ndarray) -> float:
    """Cancellation-safe first moment Σ wt_i λ_i across [-1e308, 1e308]."""
    m0 = float(np.sum(wt * nodes))
    with np.errstate(over="ignore", invalid="ignore"):
        d0 = nodes - m0
    if np.all(np.isfinite(d0)):
        return m0 + float(np.sum(wt * d0))
    return m0


def cauchy(s: Spectrum, z) -> Union[complex, np.ndarray]:
    """Stieltjes/Cauchy transform G(z) = Σ w_i/(z − λ_i) of a spectrum;
    z scalar or array (the result has z's shape)."""
    nodes, w = _clean_measure(s, "cauchy")
    zz = np.asarray(z)
    nodes_max = float(np.max(np.abs(nodes)))
    if zz.ndim == 0:
        is_c = np.iscomplexobj(zz)
        z_abs = abs(complex(zz)) if is_c else abs(float(zz))
        if math.isfinite(z_abs) and max(z_abs, nodes_max) <= 1e150:
            return np.sum(w / (z - nodes))
        if math.isfinite(z_abs):
            _, exp_max = math.frexp(max(z_abs, nodes_max))
            nodes_s = np.ldexp(nodes, -exp_max)
            if is_c:
                zc = complex(zz)
                z_s = complex(math.ldexp(zc.real, -exp_max), math.ldexp(zc.imag, -exp_max))
                res_s = complex(np.sum(w / (z_s - nodes_s)))
                return np.complex128(complex(math.ldexp(res_s.real, -exp_max), math.ldexp(res_s.imag, -exp_max)))
            z_s = math.ldexp(float(zz), -exp_max)
            res_s = float(np.sum(w / (z_s - nodes_s)))
            return np.float64(math.ldexp(res_s, -exp_max))
        return np.sum(w / (z - nodes))
    if zz.size == 0:
        return np.empty(zz.shape, dtype=np.result_type(zz.dtype, float))
    z_max = float(np.max(np.abs(zz)))
    if math.isfinite(z_max) and max(z_max, nodes_max) <= 1e150:
        return np.sum(w / (zz[..., None] - nodes), axis=-1)
    is_c = np.iscomplexobj(zz)
    zf = zz.reshape(-1)
    out = np.empty(zf.size, dtype=np.complex128 if is_c else np.float64)
    for idx in range(zf.size):
        zv = zf[idx]
        z_abs = abs(complex(zv)) if is_c else abs(float(zv))
        if math.isfinite(z_abs) and max(z_abs, nodes_max) > 1e150:
            _, exp_max = math.frexp(max(z_abs, nodes_max))
            nodes_s = np.ldexp(nodes, -exp_max)
            if is_c:
                zc = complex(zv)
                z_s = complex(math.ldexp(zc.real, -exp_max), math.ldexp(zc.imag, -exp_max))
                res_s = complex(np.sum(w / (z_s - nodes_s)))
                out[idx] = complex(math.ldexp(res_s.real, -exp_max), math.ldexp(res_s.imag, -exp_max))
            else:
                z_s = math.ldexp(float(zv), -exp_max)
                res_s = float(np.sum(w / (z_s - nodes_s)))
                out[idx] = math.ldexp(res_s, -exp_max)
        else:
            out[idx] = np.sum(w / (zv - nodes))
    return out.reshape(zz.shape)


def _r_transform_positive(nodes: np.ndarray, wt: np.ndarray, wp: np.ndarray, tol: float) -> np.ndarray:
    """R(w) on strictly positive w > 0 with max(|nodes|) <= 1.2e307."""
    lam_max = float(nodes.max())
    lam_min = float(nodes.min())
    m1 = _compensated_mean(nodes, wt)
    s = nodes - m1
    s_max = float(s.max())
    if lam_max == lam_min or s_max <= 0.0:
        return np.full(wp.size, lam_max, dtype=float)

    out = np.empty(wp.size, dtype=float)
    with np.errstate(over="ignore"):
        ws_max = wp * s_max
    small = ws_max <= 0.5

    # Regime 1 (w · (λ_max − m_1) <= 0.5): exact subtracted Voiculescu identity
    #   r − m_1 = Σ_i p_i · [w(s_i − Δr)] · (s_i − Δr) / (1 − w(s_i − Δr)),  Δr = r − m_1 >= 0.
    # Here 1 − w(s_i − Δr) >= 0.5 everywhere on Δr >= 0: zero λ_max − δ cancellation
    # and zero (s_i − Δr)² overflow across the entire IEEE-754 range.
    if np.any(small):
        ws = wp[small]
        lo = np.zeros(ws.size, dtype=float)
        hi = np.full(ws.size, s_max, dtype=float)
        # Tight upper bracket from Δr = 0 evaluation (since 1 − w(s_i − Δr) increases with Δr):
        u0 = ws[:, None] * s[None, :]
        dr0 = ((u0 * s[None, :]) / (1.0 - u0)) @ wt
        hi = np.minimum(hi, np.maximum(2.0 * np.maximum(dr0, 0.0), np.finfo(float).tiny))
        dr = np.clip(dr0, lo, hi)
        conv_s = False
        for _ in range(24):
            diff = s[None, :] - dr[:, None]
            u = ws[:, None] * diff
            inv_den = 1.0 / (1.0 - u)
            fv = dr - ((u * diff * inv_den) @ wt)
            fpv = (inv_den * inv_den) @ wt
            lo = np.where(fv < 0.0, np.maximum(lo, dr), lo)
            hi = np.where(fv > 0.0, np.minimum(hi, dr), hi)
            exact = fv == 0.0
            if np.any(exact):
                lo = np.where(exact, dr, lo)
                hi = np.where(exact, dr, hi)
            scale_dr = np.maximum(np.abs(dr), np.finfo(float).tiny)
            if np.all((np.abs(fv) <= 4.0 * np.finfo(float).eps * scale_dr)
                      | ((hi - lo) <= 4.0 * np.finfo(float).eps * scale_dr)):
                conv_s = True
                break
            cand = np.where(fpv > 0.0, dr - fv / np.where(fpv > 0.0, fpv, 1.0), 0.5 * (lo + hi))
            inside = (cand > lo) & (cand < hi)
            dr = np.where(inside, cand, 0.5 * (lo + hi))
        if not conv_s:
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                diff = s[None, :] - mid[:, None]
                u = ws[:, None] * diff
                fm = mid - ((u * diff / (1.0 - u)) @ wt)
                neg = fm < 0.0
                lo = np.where(neg, mid, lo)
                hi = np.where(neg, hi, mid)
            dr = 0.5 * (lo + hi)
        out[small] = m1 + dr

    # Regime 2 (w · (λ_max − m_1) > 0.5): solve directly in inverse pole-distance
    # coordinate t = 1 / (w · (z − λ_max)) ∈ [1, 1 / p_max] (so z − λ_max = 1 / (w t) > 0):
    #   K̂(t) = p_max · t + Σ_{g_i > 0} p_i / (1/t + w g_i) − 1 = 0,
    # which is pole-free, subtraction-free in g_i + 1/(w t), strictly increasing and
    # strictly concave on [1, ∞) for every discrete measure and every w > 0.
    if np.any(~small):
        wl = wp[~small]
        g = np.maximum(lam_max - nodes, 0.0)
        top_mask = g == 0.0
        p_max = float(wt[top_mask].sum())
        g_pos = g[~top_mask]
        p_pos = wt[~top_mask]
        with np.errstate(over="ignore"):
            wg = wl[:, None] * g_pos[None, :]

        if p_max >= 1e-300:
            lo = np.ones(wl.size, dtype=float)
            hi = np.full(wl.size, (1.0 / p_max) * (1.0 + 1e-12), dtype=float)
            t = lo.copy()
            for _ in range(40):
                inv_t = 1.0 / t
                den = inv_t[:, None] + wg
                inv_den = 1.0 / den
                fv = p_max * t + (inv_den @ p_pos) - 1.0
                q = inv_t[:, None] * inv_den
                fpv = p_max + ((q * q) @ p_pos)
                lo = np.where(fv < 0.0, np.maximum(lo, t), lo)
                hi = np.where(fv > 0.0, np.minimum(hi, t), hi)
                exact = fv == 0.0
                if np.any(exact):
                    lo = np.where(exact, t, lo)
                    hi = np.where(exact, t, hi)
                if np.all((np.abs(fv) <= 1e-14) | ((hi - lo) <= 4.0 * np.finfo(float).eps * t)):
                    break
                cand = t - fv / fpv
                mid = np.where(hi > 16.0 * lo, np.sqrt(lo * hi), 0.5 * (lo + hi))
                inside = (cand > lo) & (cand < hi)
                t = np.where(inside, cand, mid)
            else:
                for _ in range(64):
                    mid = np.where(hi > 16.0 * lo, np.sqrt(lo * hi), 0.5 * (lo + hi))
                    fm = p_max * mid + ((1.0 / ((1.0 / mid)[:, None] + wg)) @ p_pos) - 1.0
                    neg = fm < 0.0
                    lo = np.where(neg, mid, lo)
                    hi = np.where(neg, hi, mid)
                t = 0.5 * (lo + hi)
            fv_end = p_max * t + ((1.0 / ((1.0 / t)[:, None] + wg)) @ p_pos) - 1.0
            if np.any(np.abs(fv_end) > tol):
                raise DomainError("r_transform: target out of achievable range "
                                  "(no z > λmax realizes this w)")
            u_pole = 1.0 / t                                    # u = w · (z − λ_max) ∈ [p_max, 1]
        else:
            # Sub-1e-300 top weight: solve directly in u = w · (z − λ_max) ∈ [p_max, 1].
            lo_u = np.full(wl.size, p_max, dtype=float)
            hi_u = np.ones(wl.size, dtype=float)
            for _ in range(80):
                mid_u = np.where((lo_u > 0.0) & (hi_u > 16.0 * lo_u), np.sqrt(lo_u * hi_u), 0.5 * (lo_u + hi_u))
                fm_u = p_max + ((mid_u[:, None] / (mid_u[:, None] + wg)) @ p_pos) - mid_u
                pos_u = fm_u > 0.0
                lo_u = np.where(pos_u, mid_u, lo_u)
                hi_u = np.where(pos_u, hi_u, mid_u)
            u_pole = 0.5 * (lo_u + hi_u)

        with np.errstate(divide="ignore", over="ignore"):
            inv_w = 1.0 / wl
            eta = u_pole * inv_w
        r_val = np.where(
            inv_w == 0.0,
            lam_max,
            np.where(u_pole < 0.5, (lam_max - inv_w) + eta, lam_max - ((1.0 - u_pole) * inv_w)),
        )
        # Polish via subtracted identity if |r − m_1| << s_max (eliminates residual cancellation):
        dr_cand = np.maximum(r_val - m1, 0.0)
        polish = (dr_cand < 0.1 * s_max) & ((1.0 - wl * (s_max - dr_cand)) > 0.01)
        if np.any(polish):
            wp_p = wl[polish]
            dr_p = dr_cand[polish]
            for _ in range(4):
                diff_p = s[None, :] - dr_p[:, None]
                u_p = wp_p[:, None] * diff_p
                inv_d = 1.0 / (1.0 - u_p)
                fv_p = dr_p - ((u_p * diff_p * inv_d) @ wt)
                fpv_p = (inv_d * inv_d) @ wt
                dr_p = np.maximum(dr_p - fv_p / fpv_p, 0.0)
            r_val[polish] = m1 + dr_p
        out[~small] = r_val
    return out


def r_transform(s: Spectrum, w: ArrayLike, tol: float = 1e-7) -> Union[float, np.ndarray]:
    """R-transform R(w) = G⁻¹(w) − 1/w (scalar or array w>0). R_{A⊞B}=R_A+R_B.

    Combines the exact subtracted Voiculescu fixed-point equation
        r − m_1 = w · Σ_i wt_i (λ_i − r)² / (1 − w(λ_i − r))
    for w(λ_max − m_1) ≤ 0.5 (zero λ_max − δ cancellation on symmetric / small-w
    queries) with the pole-free inverse-distance equation
        p_max · t + Σ_{g_i > 0} wt_i / (1/t + w g_i) = 1,   t = 1 / (w(z − λ_max))
    for w(λ_max − m_1) > 0.5 (full precision arbitrarily close to tiny top-atom poles).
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
    mean_val = _compensated_mean(nodes, wt)

    if lam_max == lam_min:
        out = np.full(wq.size, lam_max, dtype=float)
        return float(out[0]) if scalar else out.reshape(orig_shape)

    out = np.empty(wq.size, dtype=float)
    pos = wq > 0.0
    out[~pos] = mean_val
    if pos.any():
        wp = wq[pos]
        nodes_max = max(abs(lam_max), abs(lam_min))
        if nodes_max > 1e300:
            res_pos = np.empty(wp.size, dtype=float)
            huge_w = wp > 1e300
            res_pos[huge_w] = lam_max
            if np.any(~huge_w):
                res_s = _r_transform_positive(np.ldexp(nodes, -4), wt, np.ldexp(wp[~huge_w], 4), tol)
                res_pos[~huge_w] = np.ldexp(res_s, 4)
            out[pos] = res_pos
        else:
            out[pos] = _r_transform_positive(nodes, wt, wp, tol)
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


def _inverse_grid(w_max: float, n: int):
    if not (math.isfinite(w_max) and w_max > 0.0):
        raise InvalidArgument(f"w_max must be a finite positive number, got {w_max!r}")
    n = int(n)
    if n < 2:
        raise InvalidArgument(f"n must be an integer >= 2, got {n!r}")
    w_lin = np.linspace(w_max / n, w_max, n)
    lo_exp = min(1e-15, 0.25 / n)
    hi_exp = max(lo_exp * 2.0, 0.5 / n)
    w_log = w_max * np.geomspace(lo_exp, hi_exp, 32)
    w_log = w_log[w_log < w_lin[0]]
    return w_log, w_lin


def r_inverse(s: Spectrum, value: ArrayLike, w_max: float = 1.0,
              n: int = 2001) -> Union[float, np.ndarray]:
    """w such that R(w) = value — the dual of `r_transform`, for spectral
    DESIGN (choose the coordinate w that realizes a target R).  Scalar or
    array `value`.

    Samples R on (0, w_max] anchored at the exact analytic limit R(0⁺) = m₁,
    requires monotonicity there (raises otherwise — the inverse is ill-posed;
    shrink `w_max`), then bisects to machine tightness.  R is analytic with
    R'(0) = κ₂ > 0, so a monotone window always exists near 0."""
    nodes, wt = _clean_measure(s, "r_inverse")
    m1 = _compensated_mean(nodes, wt)
    w_log, w_lin = _inverse_grid(float(w_max), n)
    w_pos = np.concatenate([w_log, w_lin])
    r_pos = r_transform((nodes, wt), w_pos)
    ws = np.concatenate([[0.0], w_pos])
    rs = np.concatenate([[m1], r_pos])
    return _monotone_invert(lambda w: r_transform((nodes, wt), w), ws, rs, len(w_log) + 1,
                            value, "R", w_max)


def s_inverse(s: Spectrum, value: ArrayLike, w_max: float = 1.0,
              n: int = 2001) -> Union[float, np.ndarray]:
    """w such that S(w) = value — the dual of `s_transform` (positive
    spectra), same contract as `r_inverse` (anchored at S(0⁺) = 1/m₁)."""
    nodes, wt = _clean_measure(s, "s_inverse")
    if float(nodes.min()) < 0.0:
        raise DomainError("s_inverse requires a non-negative spectrum (found negative atom)")
    m1 = _compensated_mean(nodes, wt)
    if not (m1 > 0.0):
        raise DomainError("s_inverse requires a strictly positive first moment (m_1 > 0)")
    w_log, w_lin = _inverse_grid(float(w_max), n)
    w_pos = np.concatenate([w_log, w_lin])
    r_pos = s_transform((nodes, wt), w_pos)
    ws = np.concatenate([[0.0], w_pos])
    rs = np.concatenate([[1.0 / m1], r_pos])
    return _monotone_invert(lambda w: s_transform((nodes, wt), w), ws, rs, len(w_log) + 1,
                            value, "S", w_max)


def _monotone_invert(fn, ws, rs, lin_start, value, name, w_max):
    d_lin = np.diff(rs[lin_start:])
    if not (np.all(d_lin > 0) or np.all(d_lin < 0)):
        raise DomainError(f"{name} is not monotone on (0, {w_max}]: the "
                         "inverse is ill-posed there — shrink w_max")
    sign = 1.0 if d_lin[0] > 0 else -1.0
    d_all = sign * np.diff(rs)
    if np.any(d_all < -4.0 * np.finfo(float).eps * np.maximum(np.abs(rs[:-1]), 1.0)):
        raise DomainError(f"{name} is not monotone on (0, {w_max}]: the "
                         "inverse is ill-posed there — shrink w_max")
    rs_mono = sign * np.maximum.accumulate(sign * rs)
    v_arr = np.asarray(value, float)
    if not np.all(np.isfinite(v_arr)):
        raise NonFiniteInput(f"{name}_inverse: target value must be finite")
    scalar = v_arr.ndim == 0
    v = v_arr.ravel()
    lo_r, hi_r = float(min(rs_mono[0], rs_mono[-1])), float(max(rs_mono[0], rs_mono[-1]))
    if v.size and (float(v.min()) < lo_r or float(v.max()) > hi_r):
        raise DomainError(f"value outside {name}'s range [{lo_r:.6g}, "
                         f"{hi_r:.6g}] on (0, {w_max}]")
    sv = sign * v
    sr = sign * rs_mono
    idx_hi = np.searchsorted(sr, sv, side="left").clip(0, len(ws) - 1)
    idx_lo = (np.searchsorted(sr, sv, side="right") - 1).clip(0, len(ws) - 1)
    # Ensure strict enclosure when sv falls strictly between grid levels:
    idx_lo = np.where(sr[idx_lo] >= sv, np.maximum(idx_lo - 1, 0), idx_lo)
    idx_hi = np.where(sr[idx_hi] < sv, np.minimum(idx_hi + 1, len(ws) - 1), idx_hi)
    exact_zero = sv == sr[0]
    lo = np.where(exact_zero, 0.0, ws[idx_lo].astype(float))
    hi = np.where(exact_zero, 0.0, np.maximum(ws[idx_hi].astype(float), ws[1]))
    act = hi > lo
    if np.any(act):
        lo_a, hi_a, sv_a = lo[act], hi[act], sv[act]
        for _ in range(64):
            mid = np.where((lo_a > 0.0) & (hi_a > 8.0 * lo_a), np.sqrt(lo_a * hi_a), 0.5 * (lo_a + hi_a))
            below = sign * np.atleast_1d(fn(mid)) < sv_a
            lo_a = np.where(below, mid, lo_a)
            hi_a = np.where(below, hi_a, mid)
        lo[act], hi[act] = lo_a, hi_a
    out = 0.5 * (lo + hi)
    return float(out[0]) if scalar else out.reshape(v_arr.shape)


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



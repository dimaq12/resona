"""
resona.rmt — two-moment bounded-support spectral closures: support + (μ1, μ2) → N levels.

Four numbers — the support endpoints E0, Emax and the first two moments
μ1 = Tr(A)/N, μ2 = Tr(A²)/N — do NOT uniquely determine a discrete spectrum of
N ≥ 3 eigenvalues, and a Beta density does NOT in general maximize differential
entropy under prescribed algebraic moments (μ1, μ2).  Instead, two well-defined
parametric closures on [E0, Emax] are provided:

• ``family='beta'`` (default): the Pearson Type-I (Beta) two-moment closure
  (which maximizes differential entropy under prescribed *logarithmic* barrier
  expectations E[ln(X − E0)] and E[ln(Emax − X)], calibrated here by method of
  moments to match (μ1, μ2)).
• ``family='maxent'``: the true Jaynes maximum-entropy density
  p(x) = exp(λ0 + λ1 x + λ2 x²) on [E0, Emax] maximizing −∫ p ln p subject to
  the algebraic moment constraints ∫ x p(x) dx = μ1 and ∫ x² p(x) dx = μ2.

At the Markov–Krein variance boundaries σ² = 0 and σ² = (Emax − μ1)(μ1 − E0),
the probability measure on [E0, Emax] IS unique (δ_{μ1} and the two-point
Bernoulli measure (1 − m1)δ_{E0} + m1 δ_{Emax}, respectively), and both closures
reduce to that exact boundary measure.
"""
from __future__ import annotations

from .._core.errors import (DomainError, InvalidArgument, NonFiniteInput, OperatorAccessError,
                            PrecisionLoss, ShapeError)

import math

import numpy as np

__all__ = ["beta_spectrum", "beta_from"]

_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_GL24_X, _GL24_W = np.polynomial.legendre.leggauss(24)
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)

_ME_LEFT = np.array([
    0.0, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5,
    3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25,
])
_ME_EDGES = np.concatenate([_ME_LEFT, [0.5], 1.0 - _ME_LEFT[::-1]])


def _build_panel_quad(edges: np.ndarray, gl_x: np.ndarray, gl_w: np.ndarray):
    c = 0.5 * (edges[:-1] + edges[1:])
    h = 0.5 * (edges[1:] - edges[:-1])
    pts = c[:, None] + h[:, None] * gl_x[None, :]
    wts = h[:, None] * gl_w[None, :]
    return pts, wts, pts.ravel(), wts.ravel()


_ME16_PANEL_X, _ME16_PANEL_W, _ME16_X, _ME16_W = _build_panel_quad(_ME_EDGES, _GL16_X, _GL16_W)
_, _, _ME24_X, _ME24_W = _build_panel_quad(_ME_EDGES, _GL24_X, _GL24_W)


def _binet_delta(z: float) -> float:
    """Stirling–Binet remainder ln Γ(z) − ((z − ½) ln z − z + ½ ln(2π)) for large z."""
    inv = 1.0 / z
    inv2 = inv * inv
    return inv * (
        1.0 / 12.0
        + inv2 * (-1.0 / 360.0 + inv2 * (1.0 / 1260.0 + inv2 * (-1.0 / 1680.0 + inv2 * (1.0 / 1188.0))))
    )


def _delta_lgamma_sum(a: float, b: float) -> float:
    """Cancellation-free ln Γ(1 + a) + ln Γ(1 + b) − ln Γ(1 + a + b) down to subnormal a, b."""
    s = a + b
    if s < 1e-3:
        return -a * b * (
            1.6449340668482264 - 1.2020569031595942 * s + 0.27058080842778455 * (2.0 * (a * a + b * b) + 3.0 * a * b)
        )
    return math.lgamma(1.0 + a) + math.lgamma(1.0 + b) - math.lgamma(1.0 + s)


def _log_beta_fn(a: float, b: float) -> float:
    """Cancellation-free ln B(a, b) = ln Γ(a) + ln Γ(b) − ln Γ(a + b)."""
    if a < 50.0 and b < 50.0:
        if min(a, b) < 1.0:
            return math.log(a + b) - math.log(a) - math.log(b) + _delta_lgamma_sum(a, b)
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if a > b:
        a, b = b, a
    if a < 50.0:
        # a < 50 <= b: avoid lgamma(b) - lgamma(a + b) cancellation via log1p(a / b)
        s = a + b
        lga = (math.lgamma(1.0 + a) - math.log(a)) if a < 1.0 else math.lgamma(a)
        return (
            lga
            - (b - 0.5) * math.log1p(a / b)
            - a * math.log(s)
            + a
            + _binet_delta(b)
            - _binet_delta(s)
        )
    s = a + b
    x0, q0 = a / s, b / s
    return (
        a * math.log(x0)
        + b * math.log(q0)
        - 0.5 * math.log((s * x0 * q0) / (2.0 * math.pi))
        + _binet_delta(a)
        + _binet_delta(b)
        - _binet_delta(s)
    )


def _lgamma1p(a: float) -> float:
    """ln Γ(1 + a) without 1 + a mantissa loss for tiny a > 0."""
    if a < 1e-3:
        return a * (-0.5772156649015329 + a * (0.8224670334241132 - 0.40068563438653143 * a))
    return math.lgamma(1.0 + a)


def _binet_diff(b: float, a: float) -> float:
    """_binet_delta(b) − _binet_delta(b + a) without cancellation when a << b."""
    s = b + a
    if a < 1e-2 * b:
        bs = b * s
        bs3 = bs * bs * bs
        return a * (1.0 / (12.0 * bs) - (3.0 * b * s + a * a) / (360.0 * bs3) + 1.0 / (252.0 * bs3 * bs * b))
    return _binet_delta(b) - _binet_delta(s)


def _log_a_beta_fn(a: float, b: float) -> float:
    """Cancellation-free ln(a · B(a, b)) across all a, b > 0 (down to subnormals)."""
    if a < 50.0 and b < 50.0:
        return math.log1p(a / b) + _delta_lgamma_sum(a, b)
    if a < 50.0 <= b:
        s = a + b
        # -(b - 0.5)*log1p(a/b) - a*log(s) + a without a - a cancellation when a << b:
        u = a / b
        stirling_rem = -(b - 0.5) * float(_psi2(u)) + 0.5 * u - a * (math.log(b) + math.log1p(u))
        return _lgamma1p(a) + stirling_rem + _binet_diff(b, a)
    return math.log(a) + _log_beta_fn(a, b)


def _psi2(u):
    """ln(1 + u) − u without catastrophic cancellation near u = 0."""
    u = np.asarray(u, dtype=float)
    small = np.abs(u) < 1e-2
    us = np.where(small, u, 0.0)
    poly = -us * us * (
        0.5
        + us * (-1.0 / 3.0 + us * (0.25 + us * (-0.2 + us * (1.0 / 6.0 + us * (-1.0 / 7.0 + us * (0.125 - us / 9.0))))))
    )
    ul = np.where(small, 0.0, u)
    with np.errstate(divide="ignore", invalid="ignore"):
        large = np.log1p(ul) - ul
    return np.where(small, poly, large)


def _log_beta_pdf_delta(delta, a: float, b: float):
    """Exact ln f_{a,b}(x0 + delta) in offset coordinate delta = x − a/(a+b) for min(a, b) >= 50."""
    delta = np.asarray(delta, dtype=float)
    s = a + b
    x0 = a / s
    q0 = b / s
    u = delta / x0
    v = -delta / q0
    c0 = 0.5 * math.log(s / (2.0 * math.pi * x0 * q0)) + _binet_delta(s) - _binet_delta(a) - _binet_delta(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        return c0 - (np.log1p(u) + np.log1p(v)) + a * _psi2(u) + b * _psi2(v)


def _betainc_delta_left(dx, a: float, b: float):
    """16-digit regularized incomplete beta I_{x0 + dx}(a, b) for min(a, b) >= 200 and dx <= 4·σ
    by 2-panel 24-node Gauss–Legendre quadrature directly in offset coordinate δ = t − x0."""
    dx = np.asarray(dx, dtype=float)
    s = a + b
    x0 = a / s
    q0 = b / s
    sig = math.sqrt(x0 * q0 / (s + 1.0))
    xv = np.maximum(x0 + dx, 1e-300)
    qv = np.maximum(q0 - dx, 1e-300)
    gp = np.maximum((a - 1.0) / xv - (b - 1.0) / qv, 1.0 / sig)
    sig_loc = np.minimum(sig, 1.0 / gp)
    span_left = np.minimum(12.0 * sig, 45.0 * sig_loc)
    dL1 = np.maximum(-x0, dx - span_left)
    dM1 = np.maximum(dL1, dx - 3.5 * sig_loc)
    c1, h1 = 0.5 * (dL1 + dM1), 0.5 * (dM1 - dL1)
    c2, h2 = 0.5 * (dM1 + dx), 0.5 * (dx - dM1)
    dt1 = c1[:, None] + h1[:, None] * _GL24_X[None, :]
    dt2 = c2[:, None] + h2[:, None] * _GL24_X[None, :]
    f1 = np.where((dt1 > -x0) & (dt1 < q0), np.exp(_log_beta_pdf_delta(dt1, a, b)), 0.0)
    f2 = np.where((dt2 > -x0) & (dt2 < q0), np.exp(_log_beta_pdf_delta(dt2, a, b)), 0.0)
    return h1 * (f1 @ _GL24_W) + h2 * (f2 @ _GL24_W)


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
    if min(a, b) >= 200.0:
        shape = x.shape
        xf = x.ravel()
        out = np.empty_like(xf)
        x0 = a / (a + b)
        left = (xf > 0.0) & (xf <= x0)
        right = (xf > x0) & (xf < 1.0)
        if np.any(left):
            out[left] = _betainc_delta_left(xf[left] - x0, a, b)
        if np.any(right):
            q0 = b / (a + b)
            out[right] = 1.0 - _betainc_delta_left((1.0 - xf[right]) - q0, b, a)
        out = np.where(xf <= 0.0, 0.0, np.where(xf >= 1.0, 1.0, out))
        return out.reshape(shape)
    log_ab = _log_a_beta_fn(a, b)
    log_ba = log_ab if a == b else _log_a_beta_fn(b, a)
    sw = x >= (a + 1.0) / (a + b + 2.0)
    xs = np.where(sw, 1.0 - x, x)
    cf = np.where(sw, _betacf(np.where(sw, xs, 0.0), b, a), _betacf(np.where(sw, 0.0, xs), a, b))
    with np.errstate(divide='ignore', invalid='ignore'):
        lx = np.log(x)
        l1x = np.log1p(-x)
        out = np.where(
            sw,
            1.0 - np.exp(a * lx + b * l1x - log_ba) * cf,
            np.exp(a * lx + b * l1x - log_ab) * cf,
        )
    out = np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, out))
    return out


def _beta_hyp_delta(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Non-negative tail a · Σ_{k>=1} ((1 − b)_k / (k! (a + k))) x^k for x ∈ [0, 0.5], b <= 1."""
    s_tail = np.zeros_like(x)
    term = np.ones_like(x)
    for k in range(1, 128):
        term = term * (((k - b) / k) * x)
        add = term / (a + k)
        s_tail = s_tail + add
        if np.all(add <= 1e-16 * np.maximum(s_tail, 1e-300)):
            break
    return a * s_tail


def _beta_ppf_small_left(q: np.ndarray, one_minus_q: np.ndarray, a: float, b: float) -> np.ndarray:
    """Solve ln I_{e^u}(a, b) = ln q in log-space u = ln x <= ln(0.5) without underflow or cancellation."""
    q = np.asarray(q, dtype=float)
    one_minus_q = np.asarray(one_minus_q, dtype=float)
    if q.size == 0:
        return np.empty_like(q)
    log_ab = _log_a_beta_fn(a, b)
    log_ba = log_ab if a == b else _log_a_beta_fn(b, a)
    log_q = np.where(q <= 0.5, np.log(q), np.log1p(-one_minus_q))
    if a < 50.0 and b < 50.0:
        dlg = _delta_lgamma_sum(a, b)
        near_p0 = q >= 0.5 * (b / (a + b))
        rhs = np.where(
            near_p0,
            np.log1p((a * q - b * one_minus_q) / b) + dlg,
            log_q + math.log1p(a / b) + dlg,
        )
    else:
        rhs = log_q + log_ab

    u_sub = -744.4400719213812                                   # ln(nextafter(0.0, 1.0))
    rhs_half_sub = a * (u_sub - math.log(2.0))
    out = np.zeros_like(q)
    keep = rhs > rhs_half_sub
    if not np.any(keep):
        return out

    rhsa = rhs[keep]
    u_hi_val = math.log(0.5) + 1e-15
    u_lo = np.full_like(rhsa, -745.2)
    u_hi = np.full_like(rhsa, u_hi_val)
    u = np.clip(rhsa / a, -744.4, math.log(0.5))
    use_hyp = b <= 1.0
    thresh = (a + 1.0) / (a + b + 2.0)
    eps = float(np.finfo(float).eps)
    act = np.arange(rhsa.size)

    for _ in range(48):
        if act.size == 0:
            break
        ua = u[act]
        ra = rhsa[act]
        xv = np.exp(ua)
        if use_hyp:
            dser = _beta_hyp_delta(xv, a, b)
            err = (a * ua + np.log1p(dser)) - ra
            dl = a * np.exp((b - 1.0) * np.log1p(-xv)) / (1.0 + dser)
        else:
            sw = xv >= thresh
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                cf_l = _betacf(np.where(sw, 0.0, xv), a, b)
                lhs_l = a * ua + b * np.log1p(-xv) + np.log(cf_l)
                dl_l = a / ((1.0 - xv) * cf_l)
                if np.any(sw):
                    cf_r = _betacf(np.where(sw, 1.0 - xv, 0.0), b, a)
                    comp = np.clip(np.exp(a * ua + b * np.log1p(-xv) - log_ba) * cf_r, 0.0, 1.0 - 1e-300)
                    lhs_r = np.log1p(-comp) + log_ab
                    dl_r = a * np.exp(a * ua + (b - 1.0) * np.log1p(-xv) - log_ab) / np.maximum(1.0 - comp, 1e-300)
                    lhs = np.where(sw, lhs_r, lhs_l)
                    dl = np.where(sw, dl_r, dl_l)
                else:
                    lhs = lhs_l
                    dl = dl_l
            err = lhs - ra
        exact_hit = err == 0.0
        if np.any(exact_hit):
            act = act[~exact_hit]
            if act.size == 0:
                break
            ua = u[act]
            err = err[~exact_hit]
            dl = dl[~exact_hit]
        lo_a = np.where(err < 0.0, np.maximum(u_lo[act], ua), u_lo[act])
        hi_a = np.where(err > 0.0, np.minimum(u_hi[act], ua), u_hi[act])
        u_lo[act] = lo_a
        u_hi[act] = hi_a
        with np.errstate(divide="ignore", invalid="ignore"):
            step_u = err / np.maximum(dl, 1e-300)
            cand = ua - step_u
        tol_ua = 2.0 * eps * np.maximum(1.0, np.abs(ua))
        stalled = np.isfinite(cand) & ((cand == ua) | (np.abs(step_u) <= tol_ua))
        inside = np.isfinite(cand) & (cand > lo_a) & (cand < hi_a)
        un = np.where(inside, cand, np.where(stalled, ua, 0.5 * (lo_a + hi_a)))
        u[act] = un
        tol_u = 2.0 * eps * np.maximum(1.0, np.abs(un))
        converged = stalled | (np.abs(un - ua) <= tol_u) | ((hi_a - lo_a) <= tol_u)
        act = act[~converged]

    out[keep] = np.clip(np.exp(u), 0.0, 0.5)
    return out


def _beta_ppf_half(p, a: float, b: float, x0_init=None, return_delta: bool = False):
    """Monotone bracketed Halley solver for I_x(a, b) = p on the left tail."""
    p = np.asarray(p, dtype=float)
    if p.size == 0:
        return np.empty_like(p)
    if min(a, b) >= 200.0:
        # Solve directly in offset coordinate dx = x - a/(a+b) so |dx| << x0 keeps all 53 bits.
        s = a + b
        x0 = a / s
        q0 = b / s
        sig = math.sqrt(x0 * q0 / (s + 1.0))
        q_tail = np.minimum(p, 1.0 - p)
        t = np.sqrt(-2.0 * np.log(np.maximum(q_tail, 1e-300)))
        z_abs = t - (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481))
        z = np.where(p == 0.5, 0.0, np.where(p < 0.5, -z_abs, z_abs))
        gam1 = 2.0 * (b - a) * math.sqrt(s + 1.0) / ((s + 2.0) * math.sqrt(a * b))
        dx = sig * (z + (gam1 / 6.0) * (z * z - 1.0))
        d_lo = np.full_like(p, -x0 * (1.0 - 1e-16))
        d_hi = np.full_like(p, min(q0 * (1.0 - 1e-16), 4.0 * sig))
        dx = np.clip(dx, d_lo, d_hi)
        act = np.arange(p.size)
        for _ in range(25):
            if act.size == 0:
                break
            dxa = dx[act]
            pa = p[act]
            cdf = _betainc_delta_left(dxa, a, b)
            err = cdf - pa
            exact_hit = err == 0.0
            if np.any(exact_hit):
                act = act[~exact_hit]
                if act.size == 0:
                    break
                dxa = dx[act]
                pa = p[act]
                err = err[~exact_hit]
            lo_a = np.where(err < 0.0, np.maximum(d_lo[act], dxa), d_lo[act])
            hi_a = np.where(err > 0.0, np.minimum(d_hi[act], dxa), d_hi[act])
            d_lo[act] = lo_a
            d_hi[act] = hi_a
            lpdf = _log_beta_pdf_delta(dxa, a, b)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                pdf = np.exp(lpdf)
                u = err / pdf
                gp = (a - 1.0) / (x0 + dxa) - (b - 1.0) / (q0 - dxa)
                step = u / (1.0 - 0.5 * np.clip(u * gp, -1.0, 1.0))
            cand = dxa - step
            stalled = np.isfinite(cand) & (cand == dxa)
            inside = np.isfinite(cand) & (cand > lo_a) & (cand < hi_a)
            dxn = np.where(stalled, dxa, np.where(inside, cand, 0.5 * (lo_a + hi_a)))
            dx[act] = dxn
            converged = stalled | (inside & (np.abs(dxn - dxa) <= 1e-15 * np.maximum(np.abs(dxn), sig * 1e-14)))
            act = act[~converged]
        if return_delta:
            return dx
        out = np.clip(x0 + dx, 0.0, 1.0)
        if a == b:
            out = np.where(p == 0.5, 0.5, out)
        return out

    a1, b1 = a - 1.0, b - 1.0
    lbeta = _log_beta_fn(a, b)
    if x0_init is not None:
        x = np.asarray(x0_init, dtype=float).copy()
    elif a >= 1.0 and b >= 1.0:
        q_tail = np.minimum(p, 1.0 - p)
        t = np.sqrt(-2.0 * np.log(np.maximum(q_tail, 1e-300)))
        xg_abs = t - (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481))
        xg = np.where(p == 0.5, 0.0, np.where(p < 0.5, -xg_abs, xg_abs))
        al = (xg * xg - 3.0) / 6.0
        h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0))
        w = xg * np.sqrt(al + h) / h - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (
            al + 5.0 / 6.0 - 2.0 / (3.0 * h)
        )
        x = a / (a + b * np.exp(2.0 * w))
    else:
        lna, lnb = math.log(a / (a + b)), math.log(b / (a + b))
        lt = a * lna - math.log(a)
        lu = b * lnb - math.log(b)
        lm = max(lt, lu)
        t = math.exp(lt - lm)
        u = math.exp(lu - lm)
        w = t + u
        log_aw = lm + math.log(w) + math.log(a)
        log_bw = lm + math.log(w) + math.log(b)
        with np.errstate(divide="ignore", over="ignore"):
            xl = np.exp((log_aw + np.log(np.maximum(p, 1e-300))) / a)
            xr = -np.expm1((log_bw + np.log1p(-p)) / b)
        x = np.where(p < t / w, xl, xr)
    x_lo = np.zeros_like(p)
    x_hi = np.ones_like(p)
    x = np.clip(x, 1e-300, 1.0 - 1e-16)
    afac = -lbeta
    act = np.arange(p.size)
    for _ in range(60):
        if act.size == 0:
            break
        xa = x[act]
        pa = p[act]
        err = _betainc(xa, a, b) - pa
        exact_hit = err == 0.0
        if np.any(exact_hit):
            act = act[~exact_hit]
            if act.size == 0:
                break
            xa = x[act]
            pa = p[act]
            err = err[~exact_hit]
        lo_a = np.where(err < 0.0, np.maximum(x_lo[act], xa), x_lo[act])
        hi_a = np.where(err > 0.0, np.minimum(x_hi[act], xa), x_hi[act])
        x_lo[act] = lo_a
        x_hi[act] = hi_a
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            tt = np.exp(a1 * np.log(xa) + b1 * np.log1p(-xa) + afac)
            u = err / tt
            step = u / (1.0 - 0.5 * np.clip(u * (a1 / xa - b1 / (1.0 - xa)), -1.0, 1.0))
        cand = xa - step
        stalled = np.isfinite(cand) & (cand == xa)
        inside = np.isfinite(cand) & (cand > lo_a) & (cand < hi_a)
        xn = np.where(stalled, xa, np.where(inside, cand, 0.5 * (lo_a + hi_a)))
        x[act] = xn
        converged = stalled | (inside & (np.abs(xn - xa) <= 1e-15 * np.maximum(xn, 1e-300)))
        act = act[~converged]
    if a == b:
        x = np.where(p == 0.5, 0.5, x)
    return x


def _beta_ppf(p, a: float, b: float):
    """Inverse of the regularized incomplete beta (quantile of Beta(a, b)); p may be a
    scalar or an array of any shape.  The C99 kernel (resona._accel) is used when built
    for moderate parameters; the numpy path enforces exact reflection symmetry
    Q(1 − p; b, a) = 1 − Q(p; a, b) and cancellation-free Stirling–Binet–Temme inversion."""
    from .._core._backend import _ACCEL
    a, b = float(a), float(b)
    arr = np.asarray(p, float); shape = arr.shape; flat = np.ascontiguousarray(arr.ravel())
    if _ACCEL is not None:
        out = np.empty_like(flat); _ACCEL.beta_ppf(flat, a, b, out)
    elif flat.size >= 4096 and min(a, b) < 200.0:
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
    """Symmetry-exact, strictly monotone numpy Beta quantile on a flat array."""
    p = np.asarray(p, dtype=float)
    a, b = float(a), float(b)
    out = np.empty_like(p)
    out = np.where(p <= 0.0, 0.0, np.where(p >= 1.0, 1.0, out))
    if min(a, b) >= 200.0:
        x_mode = a / (a + b)
        p_split = 0.5 if a == b else float(_betainc(x_mode, a, b))
        left = (p > 0.0) & (p <= p_split)
        right = (p > p_split) & (p < 1.0)
        if np.any(left):
            out[left] = _beta_ppf_half(p[left], a, b)
        if np.any(right):
            dy = _beta_ppf_half(1.0 - p[right], b, a, return_delta=True)
            out[right] = np.clip(x_mode - dy, 0.0, 1.0)
    elif min(a, b) < 1.0:
        p_mid = 0.5 if a == b else float(_betainc(0.5, a, b))
        left = (p > 0.0) & (p <= p_mid)
        right = (p > p_mid) & (p < 1.0)
        if np.any(left):
            pl = p[left]
            out[left] = _beta_ppf_small_left(pl, 1.0 - pl, a, b)
        if np.any(right):
            pr = p[right]
            out[right] = 1.0 - _beta_ppf_small_left(1.0 - pr, pr, b, a)
    else:
        p_mid = 0.5 if a == b else float(_betainc(0.5, a, b))
        left = (p > 0.0) & (p <= p_mid)
        right = (p > p_mid) & (p < 1.0)
        x0_arr = None if x0 is None else np.asarray(x0, dtype=float)
        if np.any(left):
            out[left] = _beta_ppf_half(p[left], a, b, None if x0_arr is None else x0_arr[left])
        if np.any(right):
            x0_r = None if x0_arr is None else (1.0 - x0_arr[right])
            out[right] = 1.0 - _beta_ppf_half(1.0 - p[right], b, a, x0_r)
    if a == b:
        out = np.where(p == 0.5, 0.5, out)
    return out


def _maxent_ppf_01(q: np.ndarray, m1: float, var: float) -> tuple[np.ndarray, float, float]:
    """Quantiles on [0, 1] and centered exponential parameters (θ1, θ2) of the Jaynes
    maximum-entropy density p(x) ∝ exp(θ1 (x − m1) + θ2 (x − m1)²) matching (m1, var)."""
    sig = math.sqrt(var)
    if sig < 0.05:
        extra = [
            max(0.0, m1 - 12.0 * sig),
            max(0.0, m1 - 3.0 * sig),
            m1,
            min(1.0, m1 + 3.0 * sig),
            min(1.0, m1 + 12.0 * sig),
        ]
        raw_edges = np.sort(np.concatenate([_ME_EDGES, extra]))
        keep_e = np.concatenate([[True], np.diff(raw_edges) > 1e-15])
        edges = raw_edges[keep_e]
        edges[-1] = 1.0
        panel_x, panel_w, xg, wg = _build_panel_quad(edges, _GL16_X, _GL16_W)
        _, _, xg_chk, wg_chk = _build_panel_quad(edges, _GL24_X, _GL24_W)
    else:
        edges = _ME_EDGES
        panel_x, panel_w, xg, wg = _ME16_PANEL_X, _ME16_PANEL_W, _ME16_X, _ME16_W
        xg_chk, wg_chk = _ME24_X, _ME24_W

    dg = xg - m1
    dg2 = dg * dg
    d0, d1_end = -m1, 1.0 - m1
    d0_2, d1_2 = d0 * d0, d1_end * d1_end

    def _safe_lw_max(th1: float, th2: float, lw_nodes: np.ndarray) -> float:
        m_val = max(float(np.max(lw_nodes)), th1 * d0 + th2 * d0_2, th1 * d1_end + th2 * d1_2)
        if th2 < 0.0:
            xv = min(max(m1 - 0.5 * th1 / th2, 0.0), 1.0)
            dv = xv - m1
            m_val = max(m_val, th1 * dv + th2 * dv * dv)
        return m_val

    def dual_obj_grad_hess(th1: float, th2: float):
        lw = th1 * dg + th2 * dg2
        lw_max = _safe_lw_max(th1, th2, lw)
        ew = wg * np.exp(lw - lw_max)
        z_tilde = float(np.sum(ew))
        if not (z_tilde > 0.0 and math.isfinite(z_tilde)):
            return math.inf, 0.0, 0.0, 0.0, 0.0, 0.0
        psi = lw_max + math.log(z_tilde) - th2 * var
        prob = ew / z_tilde
        c1 = float(np.sum(prob * dg))
        c2 = float(np.sum(prob * dg2))
        c3 = float(np.sum(prob * dg2 * dg))
        c4 = float(np.sum(prob * dg2 * dg2))
        g1, g2 = c1, c2 - var
        h11 = c2 - c1 * c1
        h12 = c3 - c1 * c2
        h22 = c4 - c2 * c2
        return psi, g1, g2, h11, h12, h22

    sym = m1 == 0.5
    bernoulli = m1 * (1.0 - m1)
    eps_b = bernoulli - var
    if sig < 0.2 * min(m1, 1.0 - m1):
        th1, th2 = 0.0, -0.5 / var
    elif eps_b < 0.05 * bernoulli and eps_b > 0.0:
        th2 = min(1.0 / eps_b, 1e11)
        th1 = 0.0 if sym else (-(1.0 - 2.0 * m1) * th2 + math.log(m1 / (1.0 - m1)))
    else:
        th1, th2 = 0.0, 0.0

    tol_g = 1e-14 * max(1.0, sig)
    tol_v = 1e-14 * max(var, 1e-30)
    for _ in range(80):
        psi, g1, g2, h11, h12, h22 = dual_obj_grad_hess(th1, th2)
        if sym:
            g1, h12 = 0.0, 0.0
        if abs(g1) <= tol_g and abs(g2) <= tol_v:
            break
        if sym:
            if h22 <= 1e-30:
                break
            d1, d2 = 0.0, g2 / h22
        else:
            det = h11 * h22 - h12 * h12
            reg = 1e-14 * max(h11 + h22, 1e-30)
            if det <= reg * reg:
                h11 += reg
                h22 += reg
                det = h11 * h22 - h12 * h12
            if det <= 0.0:
                break
            d1 = (h22 * g1 - h12 * g2) / det
            d2 = (-h12 * g1 + h11 * g2) / det
        slope = g1 * d1 + g2 * d2
        gnorm2 = g1 * g1 + g2 * g2
        eps_psi = 16.0 * float(np.finfo(float).eps) * max(1.0, abs(psi))
        alpha = 1.0
        for _ in range(40):
            n1, n2 = (0.0 if sym else th1 - alpha * d1), th2 - alpha * d2
            if abs(n1) + abs(n2) < 1e15:
                psi_n, ng1, ng2, _, _, _ = dual_obj_grad_hess(n1, n2)
                if sym:
                    ng1 = 0.0
                if math.isfinite(psi_n) and (
                    psi_n <= psi - 1e-4 * alpha * slope
                    or (psi_n <= psi + eps_psi and (ng1 * ng1 + ng2 * ng2) < 0.5 * gnorm2)
                ):
                    th1, th2 = n1, n2
                    break
            alpha *= 0.5
        else:
            break

    # Independent 24-node-per-panel moment closure verification:
    dg_chk = xg_chk - m1
    lw_chk = th1 * dg_chk + th2 * (dg_chk * dg_chk)
    lw_max_chk = _safe_lw_max(th1, th2, lw_chk)
    ew_chk = wg_chk * np.exp(lw_chk - lw_max_chk)
    z_chk = float(np.sum(ew_chk))
    if not (z_chk > 0.0 and math.isfinite(z_chk)):
        raise PrecisionLoss("beta_spectrum(family='maxent'): dual normalization collapsed; moment closure unreachable in float64")
    prob_chk = ew_chk / z_chk
    m1_chk = float(np.sum(prob_chk * xg_chk))
    m2_chk = float(np.sum(prob_chk * (xg_chk * xg_chk)))
    m2_target = var + m1 * m1
    if abs(m1_chk - m1) > 1e-8 or abs(m2_chk - m2_target) > 1e-8:
        raise PrecisionLoss(
            f"beta_spectrum(family='maxent'): moment closure residual exceeded 1e-8 "
            f"(|E[X]−μ1|={abs(m1_chk - m1):.3g}, |E[X²]−μ2|={abs(m2_chk - m2_target):.3g})"
        )

    lw = th1 * dg + th2 * dg2
    lw_max = _safe_lw_max(th1, th2, lw)
    ew_panel = panel_w * np.exp((th1 * (panel_x - m1) + th2 * (panel_x - m1) ** 2) - lw_max)
    z_tilde = float(np.sum(ew_panel))
    panel_probs = np.sum(ew_panel, axis=1) / z_tilde
    panel_cum = np.concatenate([[0.0], np.cumsum(panel_probs)])
    panel_cum[-1] = 1.0

    probs_g = ew_panel.ravel() / z_tilde
    cum_g = np.concatenate([[0.0], np.cumsum(probs_g)])
    cum_g[-1] = 1.0
    x_edges = np.concatenate([[0.0], 0.5 * (xg[:-1] + xg[1:]), [1.0]])

    def solve_quantiles(qq: np.ndarray) -> np.ndarray:
        if qq.size == 0:
            return np.empty_like(qq)
        p_idx = (np.searchsorted(panel_cum, qq, side="right") - 1).clip(0, len(edges) - 2)
        a_p = edges[p_idx]
        b_p = edges[p_idx + 1]
        base_cdf = panel_cum[p_idx]
        x = np.clip(np.interp(qq, cum_g, x_edges), a_p, b_p)
        x_lo = a_p.copy()
        x_hi = b_p.copy()
        act = np.arange(qq.size)
        for _ in range(28):
            if act.size == 0:
                break
            xa = x[act]
            qa = qq[act]
            ap = a_p[act]
            bc = base_cdf[act]
            c_e = 0.5 * (ap + xa)
            h_e = 0.5 * (xa - ap)
            pts = c_e[:, None] + h_e[:, None] * _GL16_X[None, :]
            dp = pts - m1
            sub_int = h_e * (np.exp(th1 * dp + th2 * dp * dp - lw_max) @ _GL16_W)
            F_x = bc + sub_int / z_tilde
            dx_a = xa - m1
            f_x = np.exp(th1 * dx_a + th2 * dx_a * dx_a - lw_max) / z_tilde
            err = F_x - qa
            exact_hit = err == 0.0
            if np.any(exact_hit):
                act = act[~exact_hit]
                if act.size == 0:
                    break
                xa = x[act]
                f_x = f_x[~exact_hit]
                err = err[~exact_hit]
            lo_a = np.where(err < 0.0, np.maximum(x_lo[act], xa), x_lo[act])
            hi_a = np.where(err > 0.0, np.minimum(x_hi[act], xa), x_hi[act])
            x_lo[act] = lo_a
            x_hi[act] = hi_a
            with np.errstate(divide="ignore", invalid="ignore"):
                cand = xa - err / np.maximum(f_x, 1e-300)
            stalled = np.isfinite(cand) & (cand == xa)
            inside = np.isfinite(cand) & (cand > lo_a) & (cand < hi_a)
            xn = np.where(stalled, xa, np.where(inside, cand, 0.5 * (lo_a + hi_a)))
            x[act] = xn
            tol_x = 1e-15 * np.maximum(xn, 1e-300)
            converged = stalled | (inside & (np.abs(xn - xa) <= tol_x)) | ((hi_a - lo_a) <= tol_x)
            act = act[~converged]
        return np.clip(x, 0.0, 1.0)

    if sym:
        out = np.empty_like(q)
        left = q < 0.5
        right = q > 0.5
        out = np.where(q == 0.5, 0.5, out)
        if np.any(left):
            out[left] = solve_quantiles(q[left])
        if np.any(right):
            out[right] = 1.0 - solve_quantiles(1.0 - q[right])
        return out, 0.0, float(th2)
    return solve_quantiles(q), float(th1), float(th2)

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
                  return_params: bool = False, ref=None, *, family: str = "beta"):
    """Support [E0, Emax] + per-dimension moments (μ1, μ2) → N unfolded levels.

    μ1 = Tr(A)/N, μ2 = Tr(A²)/N.  Note that four numbers (E0, Emax, μ1, μ2) do
    not uniquely determine a discrete spectrum of N ≥ 3 levels; instead they
    select a two-moment continuous closure on [E0, Emax]:

    ``family='beta'`` (default)
        Pearson Type-I (Beta) two-moment closure (which maximizes differential
        entropy under fixed *logarithmic* barrier expectations
        E[ln(X − E0)], E[ln(Emax − X)], calibrated to (μ1, μ2)).  When
        ``return_params=True``, returns ``(levels, (a, b))``.
    ``family='maxent'``
        True Jaynes maximum-entropy density p(x) = exp(λ0 + λ1 x + λ2 x²) on
        [E0, Emax] maximizing −∫ p ln p subject to the algebraic moment
        constraints ∫ x p(x) dx = μ1 and ∫ x² p(x) dx = μ2.  When
        ``return_params=True``, returns ``(levels, (λ1, λ2))``.

    Guards: raises NonFiniteInput on non-finite E0/Emax/μ1/μ2, DomainError on
    reversed support Emax < E0, μ1 ∉ [E0, Emax], or negative variance μ2 < μ1²,
    and InvalidArgument on N < 1 or unknown ``family``.  At the Markov–Krein
    upper variance boundary σ² ≥ (Emax − μ1)(μ1 − E0) (including clamped
    over-dispersed moment estimates), the unique boundary measure on [E0, Emax]
    is the two-point Bernoulli measure (1 − m1)δ_{E0} + m1 δ_{Emax}, whose exact
    mid-quantiles are returned directly instead of clamping (a, b) to a symmetric
    U-shape.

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
    """
    if family not in ("beta", "maxent"):
        raise InvalidArgument(f"beta_spectrum: family must be 'beta' or 'maxent', got {family!r}")
    if isinstance(N, (bool, np.bool_)) or not isinstance(N, (int, np.integer)) or int(N) < 1:
        raise InvalidArgument(f"beta_spectrum: N must be an integer >= 1, got {N!r}")
    N = int(N)
    if _is_size_pair(ref):
        if not (np.isfinite(E0) and np.isfinite(Emax)):
            raise NonFiniteInput(f"beta_spectrum: non-finite support (E0={E0}, Emax={Emax})")
        if Emax < E0:
            raise DomainError(f"beta_spectrum: reversed support Emax={Emax} < E0={E0}")
        res, ab = _pair_residual(ref, N)
        if mu1 is None and mu2 is None:
            levels = E0 + (Emax - E0) * np.clip(
                np.sort(_beta_ppf((np.arange(N) + 0.5) / N, *ab) + res), 0.0, 1.0)
            return (levels, ab) if return_params else levels
        if mu1 is None or mu2 is None:
            raise OperatorAccessError("pass both mu1 and mu2, or neither")
        levels, ab = beta_spectrum(E0, Emax, mu1, mu2, N, return_params=True, family=family)
        levels = np.clip(np.sort(levels + (Emax - E0) * res), E0, Emax)
        return (levels, ab) if return_params else levels
    if mu1 is None or mu2 is None:
        raise OperatorAccessError("beta_spectrum needs mu1 and mu2 (or ref=(lam_D1, lam_D2))")
    if not all(np.isfinite([E0, Emax, mu1, mu2])):
        raise NonFiniteInput(f"beta_spectrum: non-finite input "
                             f"(E0={E0}, Emax={Emax}, mu1={mu1}, mu2={mu2})")
    E0, Emax, mu1, mu2 = float(E0), float(Emax), float(mu1), float(mu2)
    span = Emax - E0
    if span < 0.0:
        raise DomainError(f"beta_spectrum: reversed support Emax={Emax} < E0={E0}")
    if span == 0.0:
        tol0 = 1e-9 * max(1.0, abs(E0))
        if abs(mu1 - E0) > tol0 or abs(mu2 - E0 * E0) > 2.0 * tol0 * max(1.0, abs(E0)):
            raise DomainError(f"beta_spectrum: moments (mu1={mu1}, mu2={mu2}) incompatible with point support E0=Emax={E0}")
        levels = np.full(N, E0)
        return (levels, (1.0, 1.0)) if return_params else levels
    # μ1 is a per-dimension mean: it MUST lie in the support [E0, Emax]
    # (a tiny scale-covariant tolerance absorbs roundoff from matrix-free moment reads).
    tol = 1e-9 * span + 4.0 * np.finfo(float).eps * max(abs(E0), abs(Emax))
    if not (E0 - tol <= mu1 <= Emax + tol):
        raise DomainError(f"beta_spectrum: mu1={mu1} outside support "
                          f"[E0={E0}, Emax={Emax}] — inconsistent moments")
    m1 = min(max((mu1 - E0) / span, 0.0), 1.0)
    # Compute normalized variance Var((X − E0)/span) = (μ2 − μ1²)/span² without span² overflow:
    mu1_s = mu1 / span
    raw_var = (mu2 / span) / span - mu1_s * mu1_s
    var_tol = 2e-9 * (1.0 + max(abs(E0), abs(Emax)) / span)
    if raw_var < -var_tol:
        raise DomainError(f"beta_spectrum: mu2={mu2} < mu1²={mu1 * mu1} — negative variance")
    bernoulli = m1 * (1.0 - m1)
    q_grid = (np.arange(N) + 0.5) / N

    if bernoulli == 0.0 or raw_var <= 1e-15:
        # Lower Markov–Krein boundary σ² = 0: unique point mass δ_{μ1}
        levels = np.full(N, E0 + span * m1)
        ab = (0.0, 0.0) if bernoulli == 0.0 else (math.inf, math.inf)
    elif raw_var >= bernoulli - 1e-14 * max(bernoulli, 1.0):
        # Upper Markov–Krein boundary σ² = m1(1 − m1) (and clamped over-dispersed moments):
        # unique probability measure on [E0, Emax] is Bernoulli (1 − m1)δ_{E0} + m1 δ_{Emax}.
        p0 = 1.0 - m1
        tie = np.abs(q_grid - p0) <= 4.0 * np.finfo(float).eps
        levels = np.where(tie, 0.5 * (E0 + Emax), np.where(q_grid < p0, E0, Emax))
        ab = (0.0, 0.0)
    elif family == "maxent":
        q_me, th1, th2 = _maxent_ppf_01(q_grid, m1, raw_var)
        levels = E0 + span * q_me
        lam2 = (th2 / span) / span
        lam1 = th1 / span - 2.0 * lam2 * (E0 + span * m1)
        ab = (float(lam1), float(lam2))
    else:
        var = raw_var
        c = bernoulli / var - 1.0
        a = m1 * c
        b = a if m1 == 0.5 else (1.0 - m1) * c
        levels = E0 + span * _beta_ppf(q_grid, a, b)
        ab = (a, b)

    if ref is not None:
        levels = np.clip(np.sort(levels + span * _ref_residual(ref, N)), E0, Emax)
    return (levels, ab) if return_params else levels


def beta_from(spectral, N: int | None = None, return_params: bool = False,
              robust: bool = False, probes: int = 40, seed: int = 0, ref=None, *,
              family: str = "beta"):
    """Unfolded spectrum straight from a Spectral object: pulls extreme() + moment(1, 2).

    ``robust=True`` (when the Spectral carries its matvec) reads μ1, μ2 by a direct
    Rademacher–Hutchinson trace — Tr(A)=𝔼 zᵀAz, Tr(A²)=𝔼‖Az‖² — far less noisy than
    the SLQ-quadrature moments on light-tailed (GOE/GUE-like) densities: a GOE seed
    whose SLQ moments read 5.84% off drops to ~0.4% (measured).  Default (False)
    reproduces ``s.levels()`` exactly.  ``ref``: residual transfer from a
    sibling spectrum, or ``(lam_D1, lam_D2)`` for the γ-attenuated cross-size
    transfer; ``family`` ∈ {'beta', 'maxent'} selects Pearson Type-I vs Jaynes MaxEnt
    (see `beta_spectrum`).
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
    return beta_spectrum(E0, Emax, mu1, mu2, N, return_params, ref=ref, family=family)

"""Marchenko–Pastur noise fit and singular-value shrinkage weights.

One kernel serves every subsystem that denoises a data matrix (``rmt``,
``algebra``, ``dynamics``): the bulk-median noise read of Gavish & Donoho, the
fixed point that takes counted spikes out of the bulk, and the shrinkers
(OptShrink, Gavish–Donoho Frobenius-optimal, hard, soft).
"""
from __future__ import annotations

import functools
import math
from typing import NamedTuple, Sequence

import numpy as np

from .errors import InvalidArgument, NonFiniteInput, PrecisionLoss

_LEGGAUSS_64 = np.polynomial.legendre.leggauss(64)


def _mp_cdf(x: float, beta: float) -> float:
    """CDF of the Marchenko–Pastur law (ratio β ≤ 1, unit variance) at x.
    With t = λ₋ + (λ₊−λ₋)(1−cos θ)/2 the square-root edges become sin²θ — a
    smooth integrand, so 64-point Gauss–Legendre is exact to rounding."""
    lo, hi = (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2
    if x <= lo:
        return 0.0
    if x >= hi:
        return 1.0
    th1 = np.arccos(1.0 - 2.0 * (x - lo) / (hi - lo))
    g, w = _LEGGAUSS_64
    th = 0.5 * th1 * (g + 1.0)
    t = lo + 0.5 * (hi - lo) * (1.0 - np.cos(th))
    h = 0.5 * (hi - lo)
    return float(0.5 * th1 * np.sum(w * (h * np.sin(th)) ** 2 / (2 * np.pi * beta * t)))


def _mp_median(beta: float) -> float:
    """Median μ_β of the unit-variance Marchenko–Pastur law (bisection on the CDF).
    Memoised on float(β): `mp_spikes` asks for the same few ratios on every call."""
    beta = float(beta)
    if not 0.0 < beta <= 1.0:
        raise InvalidArgument(f"the Marchenko–Pastur ratio β must lie in (0, 1], got {beta}")
    return _mp_median_cached(beta)


@functools.lru_cache(maxsize=4096)
def _mp_median_cached(beta: float) -> float:
    a, b = (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2
    for _ in range(60):
        c = 0.5 * (a + b)
        a, b = (c, b) if _mp_cdf(c, beta) < 0.5 else (a, c)
    return 0.5 * (a + b)


def _gd_lambda2(beta: float) -> float:
    """λ*(β)², the Gavish–Donoho optimal hard threshold in units of σ²·max(m, n)."""
    return 2 * (beta + 1) + 8 * beta / ((beta + 1) + np.sqrt(beta ** 2 + 14 * beta + 1))


class MPSpikes(NamedTuple):
    """`mp_spikes` result.  ``spikes``: eigenvalues of the Gram above the MP edge;
    ``gd_rank``: above the Gavish–Donoho optimal hard threshold (≥ the edge);
    ``edge``: the bulk edge in the units of XᴴX/max(m, n); ``sigma2``: the noise variance σ̂²."""
    spikes: int
    gd_rank: int
    edge: float
    sigma2: float


def _mp_fit(lam: np.ndarray, d: int, D: int, rel_floor: float) -> MPSpikes:
    """The Marchenko–Pastur read of the d eigenvalues `lam` of XᴴX/D (host).

    Eigenvalues are clamped at 0 (the Gram is PSD; eigvalsh round-off is not).
    eps_floor = rel_floor·λ_max is the round-off level of the computed λ
    (64ε from eigvalsh of a Gram, (32ε)² from squared singular values): a bulk
    median at or below it means no noise is present (an exact matrix of rank < d),
    and the read is σ̂² = 0, edge = eps_floor, spikes = gd_rank = #{λ > eps_floor}."""
    lam = np.maximum(np.sort(np.asarray(lam, dtype=np.float64)), 0.0)
    if not np.all(np.isfinite(lam)):
        raise NonFiniteInput("the data matrix contains non-finite entries")
    floor = rel_floor * float(lam[-1])
    beta = d / D
    r, seen = 0, set()
    while r not in seen:                         # bulk-quantile fixed point (a few rounds)
        seen.add(r)
        med = float(np.median(lam[:d - r]))
        if med <= floor:                         # noiseless: the bulk is round-off
            k = int(np.sum(lam > floor))
            return MPSpikes(k, k, float(floor), 0.0)
        b_r = (d - r) / (D - r)                  # the bulk: σZ on the (D−r)×(d−r) complement
        sigma2 = med / ((D - r) / D * _mp_median(b_r))
        edge = sigma2 * (D - r) / D * (1 + np.sqrt(b_r)) ** 2
        r = min(int(np.sum(lam > edge)), d - 1)
    return MPSpikes(int(np.sum(lam > edge)), int(np.sum(lam > sigma2 * _gd_lambda2(beta))),
                    float(edge), float(sigma2))



_SHRINK_MODES = ("optshrink", "gavish_donoho", "hard", "soft")


def _d_transform(z: np.ndarray, bulk: np.ndarray, rows: int, cols: int):
    """Empirical D-transform of a rows×cols noise block with singular values `bulk`
    (the remaining min(rows, cols) − len(bulk) values are zero), and its derivative:
        φ_k(z) = (1/k)·[Σ_j z/(z² − b_j²) + (k − q)/z],   k ∈ {rows, cols},  q = len(bulk),
        D(z) = φ_rows(z)·φ_cols(z).
    z: (p,) points above the bulk.  Returns (D, D′) as (p,) arrays."""
    q = bulk.size
    z2, b2 = z[:, None] ** 2, bulk[None, :] ** 2
    t = np.sum(z[:, None] / (z2 - b2), axis=1)
    dt = -np.sum((z2 + b2) / (z2 - b2) ** 2, axis=1)
    p1, p2 = (t + (rows - q) / z) / rows, (t + (cols - q) / z) / cols
    d1, d2 = (dt - (rows - q) / z ** 2) / rows, (dt - (cols - q) / z ** 2) / cols
    return p1 * p2, d1 * p2 + p1 * d2


def _shrink_values(s: np.ndarray, m: int, n: int, mode: str, sigma, eps: float) -> np.ndarray:
    """Shrunk singular values η(s) of one m×n matrix (s descending, host float64)."""
    if s.size == 0:
        return s.copy()
    s_scale = float(s[0])
    if s_scale <= 0.0:
        return np.zeros_like(s)
    if sigma is not None:
        sig_f = float(sigma)
        if sig_f >= s_scale:
            return np.zeros_like(s)
        sigma_u = sig_f / s_scale
    else:
        sigma_u = None
    s_u = s / s_scale
    d, D = min(m, n), max(m, n)
    beta = d / D
    lam = s_u ** 2 / D
    if sigma_u is None:
        fit = _mp_fit(lam, d, D, (32.0 * eps) ** 2)
        sigma2, edge, r = fit.sigma2, fit.edge, min(fit.spikes, d - 1)
    else:
        sigma2 = sigma_u ** 2
        edge = sigma2 * (1 + np.sqrt(beta)) ** 2
        r = min(int(np.sum(lam > edge)), d - 1)
    if sigma2 == 0.0:                            # noiseless: keep every mode above round-off
        eta_u = np.where(s_u > 32.0 * eps, s_u, 0.0)
        with np.errstate(under="ignore"):
            return eta_u * s_scale
    mp_scale = np.sqrt(sigma2 * D)               # σ√D: the unit of the MP edge 1 + √β
    if mode == "hard":
        eta_u = np.where(lam > sigma2 * _gd_lambda2(beta), s_u, 0.0)
    elif mode == "soft":
        eta_u = np.maximum(s_u - np.sqrt(edge * D), 0.0)
    elif mode == "gavish_donoho":
        y = s_u / mp_scale
        above = y > 1 + np.sqrt(beta)
        ya = np.where(above, y, 2.0 + beta)      # placeholder keeps the sqrt real
        eta = np.sqrt(np.maximum((ya ** 2 - beta - 1) ** 2 - 4 * beta, 0.0)) / ya
        eta_u = np.where(above, mp_scale * eta, 0.0)
    else:
        eta_u = np.zeros_like(s_u)               # optshrink
        if r > 0:
            z, bulk = s_u[:r], s_u[r:]
            Dz, dDz = _d_transform(z, bulk, m - r, n - r)
            with np.errstate(divide="ignore", invalid="ignore"):
                w = -2.0 * Dz / dDz
            bad = (~np.isfinite(Dz)) | (~np.isfinite(dDz)) | (dDz == 0.0) | (~np.isfinite(w))
            if np.any(bad):
                b_max = float(bulk[0]) if bulk.size else 0.0
                if np.any(bad & (z > b_max * (1.0 + 16.0 * eps))):
                    raise PrecisionLoss("OptShrink D-transform evaluation lost numerical precision")
                w = np.where(bad, 0.0, w)
            eta_u[:r] = np.clip(w, 0.0, z)
    with np.errstate(under="ignore"):
        return eta_u * s_scale




_WEIGHT_METHODS = ("optshrink", "gavish_donoho", "hard", "soft")


def shrink_weights(singular_values, shape, *, method: str = "gavish_donoho",
                   noise_sigma=None, rtol=None):
    """Shrinkage weights w_i ∈ [0, 1] with η(s_i) = w_i·s_i.

    ``singular_values``: the descending singular values of one m×n data matrix
    (``shape = (m, n)``).  ``method`` ∈ {'optshrink', 'gavish_donoho', 'hard',
    'soft'} is the shrinkage law; ``noise_sigma`` (entry-wise noise standard
    deviation, unit of the data) is read from the bulk when None.  A noiseless
    matrix (zero bulk median) keeps the modes above ``rtol``·s_max
    (``rtol=None`` → 32·eps).  Dimensionless output: invariant under
    s → αs, noise_sigma → α·noise_sigma.
    """
    if method not in _WEIGHT_METHODS:
        from .errors import InvalidArgument
        raise InvalidArgument(f"method must be one of {_WEIGHT_METHODS}, got {method!r}")
    s = np.asarray(singular_values, dtype=np.float64).ravel()
    m, n = int(shape[0]), int(shape[1])
    if s.size == 0:
        return s.copy()
    if not np.all(np.isfinite(s)):
        from .errors import NonFiniteInput
        raise NonFiniteInput("singular values must be finite")
    eps = float(np.finfo(np.float64).eps)
    if s[0] <= 0.0:
        return np.zeros_like(s)
    s_scale = float(s[0])
    s_u = s / s_scale
    sig_u = None if noise_sigma is None else float(noise_sigma) / s_scale if float(noise_sigma) < s_scale else 1.0
    eta_u = _shrink_values(s_u, m, n, method, sig_u, eps)
    if rtol is not None and noise_sigma is None and float(np.median(s_u)) == 0.0:
        eta_u = np.where(s_u > float(rtol), s_u, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(s_u > 0, eta_u / np.where(s_u > 0, s_u, 1.0), 0.0)
    return np.clip(w, 0.0, 1.0)

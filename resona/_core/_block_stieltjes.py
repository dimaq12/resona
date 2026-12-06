"""Block Stieltjes transforms and the weighted block variance operator.

Model: H = A + X with A = diag(A_1, …, A_b) block-diagonal Hermitian (block k
of size n_k, N = Σ n_k, weight w_k = n_k/N) and X a Hermitian Wigner-type
matrix with Var(X_ij) = S_kl/N for i in block k, j in block l.  The block
Stieltjes transforms g_k(z) = (1/n_k) tr_k (z − H)⁻¹ solve the vector Dyson
equation

    g_k = G_k(z − S[g]_k),   S[g]_k = Σ_l S_kl (n_l/N) g_l,

with G_k(u) = Σ_i p_ki/(u − λ_ki) the Cauchy transform of block k (atoms
λ_ki, weights p_ki of unit mass).  The n_l/N weights make a uniform profile
S ≡ σ² act as σ²·ḡ with ḡ = Σ_k w_k g_k, the scalar Pastur equation of the
whole spectrum, for any block sizes.

``variance_operator``  W = S·diag(n/N), so that S[g] = W g
``block_stieltjes``    G_k(u_k) and its derivatives, vectorised over query columns
``dyson_map``          F(g) = G(z − W g)
``dyson_residual``     max_k |g_k − F(g)_k| / max_k |g_k|, per query point (the
                       recomputable certificate of a block solution)
"""
from __future__ import annotations

import math

import numpy as np

from .errors import DomainError, InvalidArgument, NonFiniteInput, ShapeError

__all__ = ["variance_operator", "block_stieltjes", "dyson_map", "dyson_residual"]

_CHUNK = 1 << 21              # query points × atoms per vectorised block


def variance_operator(variance_profile, sizes) -> np.ndarray:
    """W = S·diag(n_l/N): the matrix of g ↦ S[g], S[g]_k = Σ_l S_kl (n_l/N) g_l.

    ``variance_profile`` real symmetric b×b with entries ≥ 0 (unit Op²),
    ``sizes`` the b block sizes n_k (positive; need not be integers, e.g. the
    masses of weighted spectra).  Negative or asymmetric profiles raise
    DomainError, a shape mismatch ShapeError."""
    n = np.asarray(sizes, float).ravel()
    S = np.asarray(variance_profile)
    if np.iscomplexobj(S):
        if np.any(np.imag(S) != 0):
            raise DomainError("variance_profile must be real")
        S = S.real
    S = np.asarray(S, float)
    b = n.size
    if S.shape != (b, b):
        raise ShapeError(f"variance_profile must be {b}×{b} for {b} blocks, got shape {S.shape}")
    if not (np.all(np.isfinite(S)) and np.all(np.isfinite(n))):
        raise NonFiniteInput("variance_profile and block sizes must be finite")
    if np.any(n <= 0):
        raise InvalidArgument("block sizes must be positive")
    if np.any(S < 0):
        raise DomainError("variance_profile has a negative entry")
    if np.max(np.abs(S - S.T), initial=0.0) > 8 * np.finfo(float).eps * np.max(np.abs(S), initial=0.0):
        raise DomainError("variance_profile is not symmetric")
    return S * (n / n.sum())[None, :]


def block_stieltjes(nodes, weights, u, *, order: int = 0) -> np.ndarray:
    """d^order/du^order of G_k(u) = Σ_i p_ki/(u − λ_ki), for every block k.

    ``nodes``/``weights``: length-b lists of 1-D arrays (each weight vector of
    unit mass); ``u``: array whose first axis has length b (u[k] are the query
    points of block k, real or complex).  Returns an array of u's shape:
    order 0 → G, 1 → G′ = −Σ p/(u−λ)², 2 → G″ = 2Σ p/(u−λ)³, k → (−1)^k k! Σ p/(u−λ)^{k+1}."""
    if int(order) != order or order < 0:
        raise InvalidArgument(f"order must be a non-negative integer, got {order!r}")
    order = int(order)
    u = np.asarray(u)
    if u.shape[:1] != (len(nodes),):
        raise ShapeError(f"u must have first axis of length {len(nodes)}, got shape {u.shape}")
    coef = (-1.0) ** order * math.factorial(order)
    out = np.empty(u.shape, dtype=np.result_type(u.dtype, float))
    for k, (lam, p) in enumerate(zip(nodes, weights)):
        uk = u[k].reshape(-1)
        res = np.empty(uk.shape, dtype=out.dtype)
        step = max(1, _CHUNK // max(lam.size, 1))
        for i in range(0, uk.size, step):
            d = uk[i:i + step, None] - lam[None, :]
            res[i:i + step] = coef * (p[None, :] / d ** (order + 1)).sum(axis=1)
        out[k] = res.reshape(u[k].shape)
    return out


def dyson_map(nodes, weights, W, z, g) -> np.ndarray:
    """F(g) = G(z − W g): one application of the block Dyson map.

    ``g`` has shape (b,) or (b, m); ``z`` is broadcast against g's trailing axis."""
    g = np.asarray(g)
    return block_stieltjes(nodes, weights, np.asarray(z) - np.asarray(W) @ g)


def dyson_residual(nodes, weights, W, z, g) -> np.ndarray:
    """max_k |g_k − F(g)_k| / max_k |g_k| for every query column (recomputable certificate)."""
    g = np.asarray(g)
    F = dyson_map(nodes, weights, W, z, g)
    num = np.max(np.abs(g - F), axis=0)
    den = np.maximum(np.max(np.abs(g), axis=0), np.finfo(float).tiny)
    return num / den

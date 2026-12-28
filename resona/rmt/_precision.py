"""Rotation-invariant estimators of the precision matrix Σ⁻¹.

Two estimators are provided: the reciprocal 1/ξ of the direct cleaned
covariance eigenvalues (``reciprocal_precision``), and the direct formula ζ
below (``rie_precision``).  Measured against the oracle uᵢᵀΣ⁻¹uᵢ on two-level
Wisharts, 1/ξ has the lower error for q ≳ 0.5 and ζ for q ≲ 0.25.

For a sample covariance E = XXᵀ/T with q = N/T < 1 and eigenpairs (λ_i, u_i),
the rotation-invariant estimator of uᵢᵀ Σ⁻¹ uᵢ is

    ζ_i = (1 − q + 2 q λ_i Re g_E(λ_i − iη)) / λ_i ,

g_E the Stieltjes transform of the empirical spectrum (Ledoit–Péché, in the
form of Bun–Bouchaud–Potters).  For Σ = I and the Marchenko–Pastur limit
Re g = (λ − 1 + q)/(2qλ), so ζ ≡ 1 exactly.  It is not the reciprocal of the
cleaned covariance eigenvalues: 1/ξ_i is biased low by Jensen's inequality
(E[uᵀΣ⁻¹u] > 1/E[uᵀΣu]), and the naive 1/λ_i is far worse near the hard edge.

g_E is evaluated in bulk units (λ / median λ, η = N^{-1/2} there), so the
estimator is scale-covariant, ζ(αλ) = ζ(λ)/α.  Values below 1/λ_max are
raised to it (uᵀΣ⁻¹u ≥ 1/‖Σ‖), which keeps the estimate positive definite.
"""
from __future__ import annotations

import numpy as np

from .._core.errors import DomainError, InvalidArgument
from ._rie import rie_clean

__all__ = ["rie_precision", "reciprocal_precision"]


def rie_precision(lam, q, eta=None, loo=True):
    """Precision eigenvalues ζ (unit [λ]⁻¹) of a full-rank sample spectrum.

    ``eta`` is the resolvent shift in the units of λ (default N^{-1/2} in bulk
    units); ``loo`` drops the atom's own term from g_E (its contribution to
    Re g is zero; the normalisation becomes 1/(N − 1))."""
    lam = np.asarray(lam, float)
    n = lam.size
    if n == 0:
        return lam.copy()
    if not (lam > 0).all():
        raise DomainError("inverse=True needs a positive-definite spectrum (all eigenvalues > 0)")
    if eta is not None and not (np.isfinite(eta) and eta > 0):
        raise InvalidArgument(f"eta must be positive; got {eta}")
    s = float(np.median(lam))
    x = lam / s
    eta_r = n ** -0.5 if eta is None else float(eta) / s
    D = x[:, None] - x[None, :]
    # Re 1/(d − iη) = d/(d² + η²); any d = 0 term (the diagonal i = j, plus exact ties)
    # contributes Re(i/η) = 0 identically for all η > 0 and must never form 0/0 when η² underflows.
    if 1e-140 <= eta_r <= 1e140:
        ker = D / (D * D + eta_r * eta_r)
    else:
        nz = D != 0.0
        M = np.where(nz, np.maximum(np.abs(D), eta_r), 1.0)
        Ds = np.where(nz, D / M, 0.0)
        es = np.where(nz, eta_r / M, 1.0)
        ker = np.where(nz, Ds / (M * (Ds * Ds + es * es)), 0.0)
    if loo and n > 1:
        re = ker.sum(axis=1) / (n - 1)
    else:
        re = ker.sum(axis=1) / n
    zeta = (1.0 - q + 2.0 * q * x * re) / x
    # uᵀΣ⁻¹u ≥ 1/‖Σ‖ ≥ 1/λ_max(E) (the top sample eigenvalue is biased upwards): near
    # q → 1 the finite-η formula dips below zero at the soft edge; the floor keeps
    # Ξ_inv positive definite and scale-covariant
    zeta = np.maximum(zeta, 1.0 / float(x.max()))
    return zeta / s


def reciprocal_precision(lam, q, eta=None, loo=True, preserve_trace=True):
    """Precision eigenvalues 1/ξ (unit [λ]⁻¹) from the direct cleaned spectrum.

    ξ = the rotation-invariant cleaned eigenvalues (leave-one-out read,
    renormalised to Σξ = Σλ when ``preserve_trace``), raised to at least
    λ_min(E) before inversion: uᵀΣu ≥ λ_min(Σ) and the bottom sample eigenvalue
    is biased downwards, so 1/ξ ≤ 1/λ_min.  Scale-covariant like ξ.
    Returns (ζ, preserve_trace_applied)."""
    lam = np.asarray(lam, float)
    if lam.size == 0:
        return lam.copy(), bool(preserve_trace)
    if not (lam > 0).all():
        raise DomainError("inverse=True needs a positive-definite spectrum (all eigenvalues > 0)")
    if eta is not None and not (np.isfinite(eta) and eta > 0):
        raise InvalidArgument(f"eta must be positive; got {eta}")
    xi = np.asarray(rie_clean(lam, q, eta=eta, loo=loo, preserve_trace=bool(preserve_trace)), float)
    xi = np.maximum(xi, float(lam.min()))
    return 1.0 / xi, bool(preserve_trace)

"""Direct rotation-invariant estimator of the precision matrix Σ⁻¹.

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

__all__ = ["rie_precision"]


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
    if loo and n > 1:
        # Re 1/(d − iη) = d/(d² + η²); the self-term d = 0 contributes nothing
        re = (D / (D * D + eta_r * eta_r)).sum(axis=1) / (n - 1)
    else:
        re = (D / (D * D + eta_r * eta_r)).sum(axis=1) / n
    zeta = (1.0 - q + 2.0 * q * x * re) / x
    # uᵀΣ⁻¹u ≥ 1/‖Σ‖ ≥ 1/λ_max(E) (the top sample eigenvalue is biased upwards): near
    # q → 1 the finite-η formula dips below zero at the soft edge; the floor keeps
    # Ξ_inv positive definite and scale-covariant
    zeta = np.maximum(zeta, 1.0 / float(x.max()))
    return zeta / s

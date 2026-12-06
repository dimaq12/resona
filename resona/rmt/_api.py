"""Public 6.0 entry points of the rmt subsystem."""
from __future__ import annotations

import numpy as np

from .._core._backend import _asarray, _host, _xp
from .._core.errors import DomainError, InvalidArgument, ModeNotSupported, ShapeError
from .._core.records import MPDecomposition
from ._beta import beta_from
from ._cost import mp_shrink, mp_spikes
from ._records import CleanCovarianceResult, SpikeModel
from ._rie import rie_clean, rie_clean_additive

__all__ = ["shrink_singular", "spikes", "marchenko_pastur", "clean_covariance", "levels",
           "dyson_ensemble", "conditional_covariance_spikes"]


def shrink_singular(X, *, method="optshrink", center=False, noise_sigma=None):
    """Optimal singular-value shrinkage of a noisy data matrix X = S + σZ.

    shrink_singular(X, *, method='optshrink', center=False, noise_sigma=None)

    ``method`` ∈ {'optshrink', 'gavish_donoho', 'hard', 'soft'} is the
    shrinkage law; ``noise_sigma`` the entry-wise noise standard deviation
    (unit of X; read from the MP bulk when None); ``center`` removes column
    means first.  Batched (..., m, n) input; shape, dtype and device of X are
    kept."""
    return mp_shrink(X, mode=method, center=center, sigma=noise_sigma)


def _backend_name(X):
    xp = _xp(X)
    return "numpy" if xp is None else getattr(xp.mod, "__name__", "array_api").partition(".")[0]


def spikes(X, *, center=False) -> SpikeModel:
    """Marchenko–Pastur spike count of a data matrix (see ``SpikeModel``)."""
    r = mp_spikes(X, center=center)
    return SpikeModel(r.spikes, r.gd_rank, r.edge, r.sigma2, r.edge, float(np.sqrt(r.sigma2)),
                      r.gd_rank, _backend_name(X))


def marchenko_pastur(X, *, center=False) -> MPDecomposition:
    """Marchenko–Pastur decomposition of an m×n data matrix: singular values,
    noise level (σ̂, σ̂²), bulk edge on the eigenvalue scale (``bulk_edge``) and
    on the singular scale (``bulk_edge_singular``), spike counts."""
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = _asarray(X)
    if len(X.shape) != 2:
        raise ShapeError("marchenko_pastur needs a 2-D data matrix")
    r = mp_spikes(X, center=center)
    Xc = X - X.mean(axis=0, keepdims=True) if center and _xp(X) is None else X
    sv = np.linalg.svd(np.asarray(_host(Xc)), compute_uv=False)
    return MPDecomposition.from_fit(sv, X.shape, r.spikes, r.gd_rank, r.edge, r.sigma2)


def clean_covariance(C, aspect_ratio=None, *, mode="multiplicative", inverse=False,
                     preserve_trace=None, noise_sigma=None, loo=True, eta=None) -> CleanCovarianceResult:
    """Rotation-invariant cleaning of a sample covariance.

    clean_covariance(C, aspect_ratio=None, *, mode='multiplicative', inverse=False,
                     preserve_trace=None, noise_sigma=None, loo=True, eta=None)

    ``C``: eigenvalues (n,) or a symmetric matrix (n, n).  ``mode`` is the
    noise model: 'multiplicative' (sample covariance, needs ``aspect_ratio``
    q = N/T) or 'additive' (C = A + noise, needs ``noise_sigma``, unit [C]).
    ``inverse=True`` returns the direct precision estimate
    ζ_i = (1 − q + 2qλ_i Re g(λ_i − iη))/λ_i (unit [C]⁻¹; multiplicative only,
    q < 1).  ``preserve_trace=None`` renormalises Σξ = Σλ for the direct
    estimate only.  ``loo`` (multiplicative) selects the leave-one-out
    Stieltjes read; ``eta`` is the resolvent shift (unit [C]).

    Guards: inverse with aspect_ratio ≥ 1 → DomainError; additive with inverse
    → ModeNotSupported; inverse with preserve_trace=True → InvalidArgument.
    """
    if mode not in ("multiplicative", "additive"):
        raise InvalidArgument(f"mode must be 'multiplicative' or 'additive', got {mode!r}")
    if inverse and mode == "additive":
        raise ModeNotSupported("inverse=True is defined for mode='multiplicative' only")
    if inverse and preserve_trace is True:
        raise InvalidArgument("preserve_trace=True does not apply to the precision estimate (inverse=True)")
    if mode == "multiplicative":
        if aspect_ratio is None:
            raise InvalidArgument("mode='multiplicative' needs aspect_ratio (q = N/T)")
        if inverse and float(aspect_ratio) >= 1.0:
            raise DomainError("inverse=True needs aspect_ratio < 1 (the sample covariance is singular)")
    elif noise_sigma is None:
        raise InvalidArgument("mode='additive' needs noise_sigma")
    if inverse:
        raise NotImplementedError("clean_covariance(inverse=True) is not implemented yet")
    A = np.asarray(C, dtype=float)
    if A.ndim == 1:
        lam, V = A, None
    elif A.ndim == 2 and A.shape[0] == A.shape[1]:
        lam, V = np.linalg.eigh(0.5 * (A + A.T))
    else:
        raise ShapeError("C must be eigenvalues (n,) or a square symmetric matrix (n, n)")
    if mode == "multiplicative":
        pt = True if preserve_trace is None else bool(preserve_trace)
        xi = rie_clean(lam, aspect_ratio, eta=eta, loo=loo, preserve_trace=pt)
    else:
        pt = False
        xi = rie_clean_additive(lam, noise_sigma, eta=eta)
    xi = np.asarray(xi)
    M = None if V is None else (V * xi) @ V.T
    return CleanCovarianceResult(xi, M, pt, False)


def levels(spectrum, n=None):
    """All n eigenvalues from the support and first two moments of a probed
    spectrum (maximum-entropy Beta closure)."""
    return beta_from(spectrum, n)


def dyson_ensemble(beta, n, *, seed=0):
    """Sorted, semicircle-normalised eigenvalues of a Dyson β-ensemble.

    dyson_ensemble(beta, n, *, seed=0)

    β ∈ {1, 2, 4}: dense classical ensembles (GOE / GUE / GSE); any other β > 0:
    the Dumitriu–Edelman tridiagonal model.  β ≤ 0 → DomainError.
    """
    raise NotImplementedError("rmt.dyson_ensemble is not implemented yet")


def conditional_covariance_spikes(*args, **kwargs):
    """Spikes of a conditional covariance (sliced average variance estimation, SAVE)."""
    raise NotImplementedError("rmt.conditional_covariance_spikes is not implemented yet")

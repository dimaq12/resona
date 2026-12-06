"""Public 6.0 entry points of the rmt subsystem."""
from __future__ import annotations

import math

import numpy as np

from .._core._backend import _asarray, _host, _xp
from .._core.errors import DomainError, InvalidArgument, ModeNotSupported, NonFiniteInput, ShapeError
from .._core.records import MPDecomposition
from ._beta import beta_from
from ._cost import mp_shrink, mp_spikes
from ._ensembles import dyson_eigenvalues, save_spikes
from ._precision import rie_precision
from ._records import CleanCovarianceResult, ConditionalSpikes, SpikeModel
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


def _clean_vector(lam, aspect_ratio, mode, inverse, preserve_trace, noise_sigma, loo, eta):
    """Cleaned eigenvalues of one spectrum and whether the trace was renormalised."""
    if inverse:
        return np.asarray(rie_precision(lam, float(aspect_ratio), eta=eta, loo=loo)), False
    if mode == "multiplicative":
        pt = True if preserve_trace is None else bool(preserve_trace)
        return np.asarray(rie_clean(lam, aspect_ratio, eta=eta, loo=loo, preserve_trace=pt)), pt
    return np.asarray(rie_clean_additive(lam, noise_sigma, eta=eta)), False


def clean_covariance(C, aspect_ratio=None, *, mode="multiplicative", inverse=False,
                     preserve_trace=None, noise_sigma=None, loo=True, eta=None) -> CleanCovarianceResult:
    """Rotation-invariant cleaning of a sample covariance.

    clean_covariance(C, aspect_ratio=None, *, mode='multiplicative', inverse=False,
                     preserve_trace=None, noise_sigma=None, loo=True, eta=None)

    ``C``: eigenvalues (..., n) or symmetric matrices (..., n, n), chosen by the
    trailing shape: a square trailing pair is a matrix (it must be symmetric),
    anything else a stack of eigenvalue vectors.  Batches are cleaned one
    spectrum at a time and returned with the batch shape.

    ``mode`` is the noise model: 'multiplicative' (sample covariance, needs
    ``aspect_ratio`` q = N/T) or 'additive' (C = A + noise, needs
    ``noise_sigma``, unit [C]).  ``inverse=True`` returns the direct precision
    estimate ζ_i = (1 − q + 2qλ_i Re g(λ_i − iη))/λ_i (unit [C]⁻¹;
    multiplicative only, q < 1, C positive definite) and, for matrix input,
    Ξ_inv = V diag(ζ) Vᵀ.  It is not the inverse of the cleaned covariance:
    1/ξ is biased low (Jensen), and the naive 1/λ diverges at the hard edge.
    ``preserve_trace=None`` renormalises Σξ = Σλ for the direct
    multiplicative estimate and never for the precision.  ``loo``
    (multiplicative) selects the leave-one-out Stieltjes read; ``eta`` is the
    resolvent shift (unit [C]; default N^{-1/2} in bulk units).

    Laws: Ξ(αC) = αΞ(C), Ξ_inv(αC) = Ξ_inv(C)/α, Ξ(QCQᵀ) = QΞ(C)Qᵀ.
    Guards: inverse with aspect_ratio ≥ 1 → DomainError; additive with inverse
    → ModeNotSupported; inverse with preserve_trace=True → InvalidArgument;
    non-finite C → NonFiniteInput; a non-symmetric square matrix → ShapeError.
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
        q = float(aspect_ratio)
        if not (math.isfinite(q) and q > 0):
            raise InvalidArgument(f"aspect_ratio must be a positive number, got {aspect_ratio!r}")
        if inverse and q >= 1.0:
            raise DomainError("inverse=True needs aspect_ratio < 1 (the sample covariance is singular)")
    elif noise_sigma is None:
        raise InvalidArgument("mode='additive' needs noise_sigma")
    A = np.asarray(_host(C) if not isinstance(C, (list, tuple)) else C, dtype=float)
    if A.ndim == 0:
        raise ShapeError("C must be eigenvalues (..., n) or symmetric matrices (..., n, n)")
    if not np.isfinite(A).all():
        raise NonFiniteInput("C contains non-finite entries")
    is_matrix = A.ndim >= 2 and A.shape[-1] == A.shape[-2]
    if is_matrix:
        dev = np.abs(A - np.swapaxes(A, -1, -2)).max() if A.size else 0.0
        if dev > 1e-10 * max(float(np.abs(A).max()) if A.size else 0.0, np.finfo(float).tiny):
            raise ShapeError("a square C is read as a symmetric matrix and this one is not symmetric "
                             "(to clean a stack of n eigenvalue vectors of length n, pass them one at a time)")
        lam_all, V = np.linalg.eigh(0.5 * (A + np.swapaxes(A, -1, -2)))
    else:
        lam_all, V = A, None
    batch = lam_all.shape[:-1]
    flat = lam_all.reshape(-1, lam_all.shape[-1])
    rows, pts = [], []
    for lam in flat:
        xi, pt = _clean_vector(lam, aspect_ratio, mode, inverse, preserve_trace, noise_sigma, loo, eta)
        rows.append(xi)
        pts.append(pt)
    xi = np.stack(rows).reshape(lam_all.shape) if rows else lam_all.copy()
    if not batch:
        xi = xi.reshape(lam_all.shape)
    M = None if V is None else (V * xi[..., None, :]) @ np.swapaxes(V, -1, -2)
    applied = bool(pts[0]) if pts else (preserve_trace is not False and mode == "multiplicative" and not inverse)
    return CleanCovarianceResult(xi, M, applied, bool(inverse))


def levels(spectrum, n=None):
    """All n eigenvalues from the support and first two moments of a probed
    spectrum (maximum-entropy Beta closure)."""
    return beta_from(spectrum, n)


def dyson_ensemble(beta, n, *, seed=0):
    """Sorted, semicircle-normalised eigenvalues of a Dyson β-ensemble.

    dyson_ensemble(beta, n, *, seed=0)

    β ∈ {1, 2, 4}: dense classical ensembles (GOE / GUE / GSE; the GSE returns
    one level per Kramers doublet); any other β > 0: the Dumitriu–Edelman
    tridiagonal model.  The limiting density is the semicircle on [−2, 2] for
    every β; the mean spacing ratio ⟨r⟩ is ≈ 0.536 (β = 1), 0.603 (β = 2),
    0.676 (β = 4).  β ≤ 0 → DomainError; a non-real β or n < 1 →
    InvalidArgument.  Not to be confused with ``beta_levels`` (levels from a
    support and two moments).
    """
    return dyson_eigenvalues(beta, n, seed)


def conditional_covariance_spikes(X, y, *, n_slices=10, n_permutations=20, seed=0) -> ConditionalSpikes:
    """Directions along which the conditional covariance of X given y departs
    from the identity (sliced average variance estimation, SAVE).

    conditional_covariance_spikes(X, y, *, n_slices=10, n_permutations=20, seed=0)

    X (samples, features) is whitened, z = Σ̂^{-1/2}(x − x̄); y is sliced into
    its distinct values when it has at most ``n_slices`` of them, otherwise
    into ``n_slices`` equal-count quantile slices.  M = Σ_h p_h (I − Cov(z|h))²
    sees second-moment dependence (y = x₁², y = x₁·x₂, sign switches) that the
    slice means miss.  The noise level is the largest top eigenvalue of M over
    ``n_permutations`` random permutations of y; ``spikes`` counts the
    eigenvalues above it.  Directions are returned in the coordinates of X.

    Errors: wrong shapes → ShapeError; n ≤ d + 1 or a singular Σ̂ or a
    constant y → DomainError; bad counts → InvalidArgument.
    """
    lam, D, k, thr, h = save_spikes(X, y, n_slices, n_permutations, seed)
    return ConditionalSpikes(lam, D, k, thr, h)

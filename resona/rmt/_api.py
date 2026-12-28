"""Public 6.0 entry points of the rmt subsystem."""
from __future__ import annotations

import math

import numpy as np

from .._core._backend import _asarray, _astype, _dtype_of, _host, _mean0, _put, _xp
from .._core.errors import (DomainError, InvalidArgument, ModeNotSupported, NonFiniteInput,
                            OperatorAccessError, ShapeError, UnsupportedType)
from .._core.records import MPDecomposition
from ._beta import beta_from
from ._cost import mp_shrink, mp_spikes
from ._ensembles import dyson_eigenvalues, save_spikes
from ._precision import reciprocal_precision, rie_precision
from ._records import CleanCovarianceResult, ConditionalSpikes, SpikeModel
from ._rie import _rie_clean_with_flag, rie_clean, rie_clean_additive

__all__ = ["shrink_singular", "spikes", "marchenko_pastur", "clean_covariance", "levels",
           "dyson_ensemble", "conditional_covariance_spikes"]


def shrink_singular(X, *, method="optshrink", center=False, noise_sigma=None):
    """Optimal singular-value shrinkage of a noisy data matrix X = S + σZ.

    shrink_singular(X, *, method='optshrink', center=False, noise_sigma=None)

    ``method`` ∈ {'optshrink', 'gavish_donoho', 'hard', 'soft'} is the
    shrinkage law; ``noise_sigma`` the entry-wise noise standard deviation
    (unit of X; read from the MP bulk when None); ``center`` removes column
    means first.  Batched (..., m, n) input; shape, dtype and device of X are
    kept.  A callable or matrix-free operator raises ``OperatorAccessError``
    (shrinkage needs the singular vectors of an explicit matrix)."""
    _require_entries(X, "shrink_singular")
    return mp_shrink(X, mode=method, center=center, sigma=noise_sigma)


def _require_entries(x, name):
    if callable(x) or (hasattr(x, "matvec") and not hasattr(x, "__array__")):
        raise OperatorAccessError(f"{name} needs an explicit array, not a callable or matrix-free operator")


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
    xp = _xp(X)
    dt = _dtype_of(X)
    if dt == object or not (np.issubdtype(dt, np.number) or dt == np.bool_):
        raise UnsupportedType(f"marchenko_pastur needs a numeric data matrix, got dtype {dt}")
    if xp is None:
        if not np.issubdtype(X.dtype, np.inexact):
            X = X.astype(np.float64)
        elif X.dtype == np.float16:
            X = X.astype(np.float32)
    elif dt.kind in "biu" or dt == np.float16:
        X = _astype(X, np.float64 if dt.kind in "biu" else np.float32)
    r = mp_spikes(X, center=center)
    Xc = X - X.mean(axis=0, keepdims=True) if center and xp is None else (X - _mean0(X) if center else X)
    sv = np.linalg.svd(np.asarray(_host(Xc)), compute_uv=False)
    return MPDecomposition.from_fit(sv, X.shape, r.spikes, r.gd_rank, r.edge, r.sigma2)


def _matrix_transpose(mod, X):
    linalg = getattr(mod, "linalg", None)
    if linalg is not None and hasattr(linalg, "matrix_transpose"):
        return linalg.matrix_transpose(X)
    if hasattr(mod, "swapaxes"):
        return mod.swapaxes(X, -1, -2)
    axes = tuple(range(len(X.shape) - 2)) + (len(X.shape) - 1, len(X.shape) - 2)
    return mod.permute_dims(X, axes)


def _amax_last2(mod, X):
    if hasattr(mod, "max") and not hasattr(X, "clone"):
        return mod.max(X, axis=(-2, -1))
    if hasattr(mod, "amax"):
        return mod.amax(X, (-2, -1))
    return mod.max(X, axis=(-2, -1))


def _clean_vector(lam, aspect_ratio, mode, inverse, preserve_trace, noise_sigma, loo, eta,
                  precision="reciprocal"):
    """Cleaned eigenvalues of one spectrum and whether the trace was renormalised."""
    pt_flag = True if preserve_trace is None else bool(preserve_trace)
    if inverse and precision == "zeta":
        return np.asarray(rie_precision(lam, float(aspect_ratio), eta=eta, loo=loo)), False
    if inverse:
        return reciprocal_precision(lam, float(aspect_ratio), eta=eta, loo=loo,
                                    preserve_trace=pt_flag)
    if mode == "multiplicative":
        xi, applied = _rie_clean_with_flag(lam, aspect_ratio, eta=eta, loo=loo, preserve_trace=pt_flag)
        return np.asarray(xi), bool(applied)
    return np.asarray(rie_clean_additive(lam, noise_sigma, eta=eta)), False


def clean_covariance(C, aspect_ratio=None, *, mode="multiplicative", inverse=False,
                     preserve_trace=None, noise_sigma=None, loo=True, eta=None,
                     precision="reciprocal") -> CleanCovarianceResult:
    """Rotation-invariant cleaning of a sample covariance.

    clean_covariance(C, aspect_ratio=None, *, mode='multiplicative', inverse=False,
                     preserve_trace=None, noise_sigma=None, loo=True, eta=None,
                     precision='reciprocal')

    ``C``: eigenvalues (..., n) or Hermitian (real symmetric or complex)
    matrices (..., n, n), chosen by the trailing shape: a square trailing pair
    is a matrix (it must be Hermitian),
    anything else a stack of eigenvalue vectors.  Batches are cleaned one
    spectrum at a time and returned with the batch shape.

    ``mode`` is the noise model: 'multiplicative' (sample covariance, needs
    ``aspect_ratio`` q = N/T) or 'additive' (C = A + noise, needs
    ``noise_sigma``, unit [C]).

    ``inverse=True`` returns a precision estimate (unit [C]⁻¹; multiplicative
    only, q < 1, C positive definite) and, for matrix input, Ξ_inv = V diag(ζ) Vᴴ.
    ``precision`` selects the estimator:

    'reciprocal' (default)  ζ_i = 1/ξ_i, the reciprocal of the direct
                            (leave-one-out, trace-preserving) cleaned eigenvalues,
                            floored at ξ ≥ λ_min so ζ ≤ 1/λ_min.  On spiked and
                            two-level Wisharts it has the lower error against the
                            oracle uᵢᵀΣ⁻¹uᵢ for q ≳ 0.5 (e.g. MSE 0.021 vs 0.053 at
                            N/T = 200/400, 0.046 vs 2.45 at 300/330).
    'zeta'                  the direct precision formula
                            ζ_i = (1 − q + 2qλ_i Re g(λ_i − iη))/λ_i, floored at
                            1/λ_max.  It is better only at small q (≲ 0.25), where the
                            reciprocal is biased low (Jensen); near the hard edge the
                            finite-η Re g degrades it.

    Both beat the naive 1/λ by one to two orders of magnitude in MSE.

    ``preserve_trace=None`` renormalises Σξ = Σλ for the direct multiplicative
    estimate, including the ξ that 'reciprocal' inverts; ``preserve_trace=False``
    skips it.  The 'zeta' precision is never renormalised.  ``loo``
    (multiplicative) selects the leave-one-out Stieltjes read; ``eta`` is the
    resolvent shift (unit [C]; default N^{-1/2} in bulk units).

    Laws: Ξ(αC) = αΞ(C), Ξ_inv(αC) = Ξ_inv(C)/α, Ξ(QCQᴴ) = QΞ(C)Qᴴ.
    A device array (e.g. a torch tensor) is cleaned on the host and the
    results are returned in its namespace and on its device.
    Guards: a callable or matrix-free C → OperatorAccessError; n < 2 →
    ShapeError; inverse with aspect_ratio ≥ 1 → DomainError; additive with inverse
    → ModeNotSupported; inverse with precision='zeta' and preserve_trace=True →
    InvalidArgument; an unknown precision → InvalidArgument; non-finite C →
    NonFiniteInput; a non-symmetric square matrix → ShapeError.
    """
    if isinstance(inverse, (bool, np.bool_)):
        inverse = bool(inverse)
    if preserve_trace is not None:
        if not isinstance(preserve_trace, (bool, np.bool_)):
            raise InvalidArgument(f"preserve_trace must be True, False or None, got {preserve_trace!r}")
        preserve_trace = bool(preserve_trace)
    if mode not in ("multiplicative", "additive"):
        raise InvalidArgument(f"mode must be 'multiplicative' or 'additive', got {mode!r}")
    if inverse and mode == "additive":
        raise ModeNotSupported("inverse=True is defined for mode='multiplicative' only")
    if precision not in ("reciprocal", "zeta"):
        raise InvalidArgument(f"precision must be 'reciprocal' or 'zeta', got {precision!r}")
    if inverse and precision == "zeta" and preserve_trace is True:
        raise InvalidArgument("preserve_trace=True does not apply to the 'zeta' precision estimate "
                              "(use precision='reciprocal' to invert a trace-preserving estimate)")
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
    if noise_sigma is not None:
        if isinstance(noise_sigma, bool) or not isinstance(noise_sigma, (int, float, np.integer, np.floating)):
            raise InvalidArgument(f"noise_sigma must be a real non-negative number, got {noise_sigma!r}")
        sig_f = float(noise_sigma)
        if not math.isfinite(sig_f):
            raise NonFiniteInput(f"noise_sigma must be finite, got {noise_sigma!r}")
        if sig_f < 0.0:
            raise InvalidArgument(f"noise_sigma must be >= 0, got {noise_sigma!r}")
    _require_entries(C, "clean_covariance")
    xc = _xp(C)
    dev_V = None
    if xc is not None and len(getattr(C, "shape", ())) >= 2 and C.shape[-1] == C.shape[-2] \
            and hasattr(getattr(xc.mod, "linalg", None), "eigh"):
        dt_c = _dtype_of(C)
        if dt_c == object or not (np.issubdtype(dt_c, np.number) or dt_c == np.bool_):
            raise UnsupportedType(f"clean_covariance needs a numeric array, got dtype {dt_c}")
        if C.shape[-1] < 2:
            raise ShapeError("clean_covariance needs n >= 2 eigenvalues (a 1×1 covariance has no bulk to "
                             "deconvolve)")
        Cd = C if dt_c.kind in "fc" else xc._make(xc.mod.asarray, C, dtype=xc.dtype(np.float64), like=C)
        if np.prod(Cd.shape) > 0 and not bool(xc.mod.all(xc.mod.isfinite(Cd))):
            raise NonFiniteInput("C contains non-finite entries")
        if Cd.shape[-1] > 0 and np.prod(Cd.shape) > 0:
            CdH = _matrix_transpose(xc.mod, xc.conj(Cd))
            diff_h = np.asarray(xc.host(_amax_last2(xc.mod, xc.mod.abs(Cd - CdH))))
            sc_h = np.maximum(
                np.asarray(xc.host(_amax_last2(xc.mod, xc.mod.abs(Cd)))),
                np.finfo(float).tiny,
            )
            if np.any(diff_h > 1e-10 * sc_h):
                raise ShapeError("a square C is read as a Hermitian matrix and this one is not Hermitian "
                                 "(to clean a stack of n eigenvalue vectors of length n, pass them one at a time)")
            lam_d, dev_V = xc.mod.linalg.eigh(0.5 * Cd + 0.5 * CdH)
            lam_all = np.asarray(xc.host(lam_d), dtype=float)
            V = None
        else:
            lam_all = np.empty(tuple(Cd.shape[:-1]), dtype=float)
            V = None
    else:
        A = np.asarray(_host(C) if not isinstance(C, (list, tuple)) else C)
        if A.dtype == object or not (np.issubdtype(A.dtype, np.number) or A.dtype == np.bool_):
            raise UnsupportedType(f"clean_covariance needs a numeric array, got dtype {A.dtype}")
        A = A.astype(complex if np.iscomplexobj(A) else float)
        if A.ndim == 0:
            raise ShapeError("C must be eigenvalues (..., n) or Hermitian matrices (..., n, n)")
        if not np.isfinite(A).all():
            raise NonFiniteInput("C contains non-finite entries")
        is_matrix = A.ndim >= 2 and A.shape[-1] == A.shape[-2]
        if is_matrix:
            if A.size:
                amax_batch = np.abs(A).max(axis=(-2, -1))
                amax_global = float(amax_batch.max())
                if amax_global > 1e140 or (0.0 < amax_global < 1e-140):
                    flat_A = A.reshape(-1, A.shape[-2], A.shape[-1])
                    lams_list, Vs_list = [], []
                    for sl in flat_A:
                        sl_max = float(np.abs(sl).max())
                        if sl_max > 0.0:
                            _, e2 = math.frexp(sl_max)
                            sl_s = (
                                (np.ldexp(sl.real, -e2) + 1j * np.ldexp(sl.imag, -e2))
                                if np.iscomplexobj(sl)
                                else np.ldexp(sl, -e2)
                            )
                            sl_sH = sl_s.T.conj()
                            if float(np.abs(sl_s - sl_sH).max()) > 1e-10 * float(np.abs(sl_s).max()):
                                raise ShapeError(
                                    "a square C is read as a Hermitian matrix and this one is not Hermitian "
                                    "(to clean a stack of n eigenvalue vectors of length n, pass them one at a time)"
                                )
                            ls, vs = np.linalg.eigh(0.5 * sl_s + 0.5 * sl_sH)
                            lams_list.append(np.ldexp(ls, e2))
                            Vs_list.append(vs)
                        else:
                            lams_list.append(np.zeros(sl.shape[0], dtype=float))
                            Vs_list.append(np.eye(sl.shape[0], dtype=sl.dtype))
                    lam_all = np.stack(lams_list).reshape(A.shape[:-1])
                    V = np.stack(Vs_list).reshape(A.shape)
                else:
                    AH = np.swapaxes(A, -1, -2).conj()
                    dev = np.abs(A - AH).max(axis=(-2, -1))
                    sc = np.maximum(amax_batch, np.finfo(float).tiny)
                    if np.any(dev > 1e-10 * sc):
                        raise ShapeError(
                            "a square C is read as a Hermitian matrix and this one is not Hermitian "
                            "(to clean a stack of n eigenvalue vectors of length n, pass them one at a time)"
                        )
                    lam_all, V = np.linalg.eigh(0.5 * A + 0.5 * AH)
            else:
                AH = np.swapaxes(A, -1, -2).conj()
                lam_all, V = np.linalg.eigh(0.5 * A + 0.5 * AH)
        else:
            if np.iscomplexobj(A):
                if np.abs(A.imag).max(initial=0.0) > 0.0:
                    raise DomainError("eigenvalues of a covariance are real; got complex values")
                A = A.real
            lam_all, V = A, None
    if lam_all.shape[-1] < 2:
        raise ShapeError("clean_covariance needs n >= 2 eigenvalues (a 1×1 covariance has no bulk to "
                         "deconvolve)")
    batch = lam_all.shape[:-1]
    flat = lam_all.reshape(-1, lam_all.shape[-1])
    rows, pts = [], []
    for lam in flat:
        xi, pt = _clean_vector(lam, aspect_ratio, mode, inverse, preserve_trace, noise_sigma, loo, eta,
                               precision)
        rows.append(xi)
        pts.append(pt)
    xi = np.stack(rows).reshape(lam_all.shape) if rows else lam_all.copy()
    if not batch:
        xi = xi.reshape(lam_all.shape)
    applied = bool(all(pts)) if pts else False
    if dev_V is not None:                    # device matrix: eigenvectors never left the device
        xi_d = _put(np.ascontiguousarray(xi), C)
        xi_cast = _astype(xi_d, _dtype_of(dev_V), copy=False)
        xi_exp = xc.mod.expand_dims(xi_cast, axis=-2) if hasattr(xc.mod, "expand_dims") else xi_cast[..., None, :]
        Md = (dev_V * xi_exp) @ _matrix_transpose(xc.mod, xc.conj(dev_V))
        return CleanCovarianceResult(xi_d, Md, applied, bool(inverse))
    M = None if V is None else (V * xi[..., None, :]) @ np.swapaxes(V, -1, -2).conj()
    if xc is not None:                       # device input: results go back to its device and namespace
        xi = _put(np.ascontiguousarray(xi), C)
        M = None if M is None else _put(np.ascontiguousarray(M), C)
    return CleanCovarianceResult(xi, M, applied, bool(inverse))


def levels(spectrum, n=None):
    """All n eigenvalues unfolded from the support and first two moments of a
    probed spectrum (Pearson Type-I Beta two-moment closure)."""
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

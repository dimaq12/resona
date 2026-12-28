"""Koopman / DMD reduced operator with optional singular-value shrinkage and a self-certificate.

Snapshot pairs (X₀, X₁) = (x_0 … x_{T−2}, x_1 … x_{T−1}) are fitted by the
least-squares propagator K = X₁X₀⁺ in the rank-r POD basis U of X₀:

    M = Uᴴ X₁ V diag(1/η),      X₀ = U diag(s) Vᴴ (thin SVD, r leading modes),

with η = s (plain DMD) or η = w ∘ s, the shrunk singular values of X₀ when
``denoise`` selects a shrinker (the snapshot matrix X₀ is replaced by its
shrinkage estimate X̂₀ = U diag(η) Vᴴ, which removes the noise attenuation
of the least-squares fit).  The weights entering the inverse are floored at
1/2: a kept mode with w < 1/2 is noise-dominated, and 1/w would turn it into
a spurious multiplier.  The rank is the relative cut s > rtol·s₁, then
min(rank, r_MP) where r_MP is the number of modes the shrinker keeps.

``affine=True`` fits x_{t+1} = K x_t + c on the increments Δx_t, where the
unknown offset cancels exactly.

The certificate checks UᴴU = I and the normal equation of the fit by
Gaussian probes (O(k·n·T)), and decides Schur stability of the stored M
exactly (Schur–Cohn over the rationals).
"""
from __future__ import annotations

import numbers

import numpy as np

from .._core._backend import _host, _put, _xp
from .._core._freivalds import FREIVALDS_K, FREIVALDS_SEED, freivalds_identity, unit_roundoff
from .._core._shrink import shrink_weights
from .._core.errors import InvalidArgument, NonFiniteInput, ShapeError, UnsupportedType
from ._records import KoopmanCertificate, KoopmanResult
from ._schur import SCHUR_EXACT_MAX_DIM, schur_stable_exact

__all__ = ["koopman_fit", "certify_koopman"]

_DENOISE = {True: "optshrink", "optshrink": "optshrink", "gavish_donoho": "gavish_donoho"}
#: slack of the normal-equation probe over the a-priori rounding bound (the SVD that produced M
#: contributes its own backward error, not covered by the product bound alone)
_NORMAL_EQUATION_SLACK = 8.0
#: floor of the weights used in the inverse 1/η = 1/(w·s): a mode the shrinker keeps with w < 1/2 is
#: noise-dominated (its estimated signal part is under half the observed singular value) and would be
#: amplified by 1/w into a spurious, often unstable, multiplier
_MIN_INVERSE_WEIGHT = 0.5


def _check_args(dt, affine, denoise, rank, rtol):
    if isinstance(dt, bool) or not isinstance(dt, numbers.Real) or not np.isfinite(dt) or dt <= 0:
        raise InvalidArgument(f"dt must be a finite float > 0, got {dt!r}")
    if not isinstance(affine, (bool, np.bool_)):
        raise InvalidArgument(f"affine must be True or False, got {affine!r}")
    if isinstance(denoise, np.bool_):
        denoise = bool(denoise)
    if denoise is not False and not (isinstance(denoise, (bool, str)) and denoise in _DENOISE):
        raise InvalidArgument(f"denoise must be False, 'optshrink' or 'gavish_donoho', got {denoise!r}")
    if rank is not None and (isinstance(rank, bool) or not isinstance(rank, numbers.Integral) or rank < 1):
        raise InvalidArgument(f"rank must be an int >= 1 or None, got {rank!r}")
    if isinstance(rtol, bool) or not isinstance(rtol, numbers.Real) or not np.isfinite(rtol) or rtol <= 0:
        raise InvalidArgument(f"rtol must be a finite float > 0, got {rtol!r}")


def _as_snapshots(snapshots):
    X = np.asarray(_host(snapshots))
    if X.dtype == object or X.dtype == np.bool_ or X.dtype.kind in "bUSVMm":
        raise UnsupportedType(f"snapshots must be a numeric array, got dtype {X.dtype}")
    if X.dtype == np.float16 or not np.issubdtype(X.dtype, np.inexact):
        X = X.astype(np.float64)                 # integer and float16 data promoted losslessly to float64
    elif X.dtype not in (np.float32, np.float64, np.complex64, np.complex128):
        X = X.astype(np.complex128 if np.iscomplexobj(X) else np.float64)
    if X.ndim != 2:
        raise ShapeError(f"snapshots must be a 2-D (n_features, n_times) array, got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise NonFiniteInput("snapshots contain NaN or infinite entries")
    return X


def certify_koopman(X0, X1, M, U, weights=None, *, k: int = FREIVALDS_K, seed: int = FREIVALDS_SEED,
                    slack: float = _NORMAL_EQUATION_SLACK) -> dict:
    """Worst probe ratios of the two identities of a reduced Koopman fit.

    ``'orthogonality'``    Uᴴ(U r) = r
    ``'normal_equation'``  M(w ∘ Uᴴ(X₀ g)) = Uᴴ(X₁ g),  g = X₀ᴴ(U(w ∘ r))

    i.e. (M Ŷ₀ − Y₁)Ŷ₀ᴴ = 0 with Ŷ₀ = diag(w)UᴴX₀, Y₁ = UᴴX₁ — the least-squares
    normal equation of M.  ``weights`` w defaults to ones (plain DMD).  Each
    ratio is the residual over the a-priori rounding bound of evaluating both
    sides (≤ 1 accepts).  O(k·n·T); host arrays.
    """
    X0, X1, M, U = (np.asarray(_host(a)) for a in (X0, X1, M, U))
    n, T = X0.shape
    r = M.shape[0]
    if r == 0:
        return {"orthogonality": 0.0, "normal_equation": 0.0}
    w = np.ones(r) if weights is None else np.asarray(weights, dtype=float)
    rng = np.random.default_rng(seed)
    aU, aX0, aX1, aM = np.abs(U), np.abs(X0), np.abs(X1), np.abs(M)
    Uh = U.conj().T
    u = unit_roundoff(X0, X1, M, U)
    orth = freivalds_identity(lambda q: Uh @ (U @ q), lambda q: q, r, inner=n,
                              lhs_bound=lambda aq: aU.T @ (aU @ aq), rhs_bound=lambda aq: aq,
                              k=k, rng=rng, u=u)
    g = lambda q: X0.conj().T @ (U @ (w * q))
    ag = lambda aq: aX0.T @ (aU @ (w * aq))
    normal = freivalds_identity(lambda q: M @ (w * (Uh @ (X0 @ g(q)))), lambda q: Uh @ (X1 @ g(q)), r,
                                inner=n + T,
                                lhs_bound=lambda aq: aM @ (w * (aU.T @ (aX0 @ ag(aq)))),
                                rhs_bound=lambda aq: aU.T @ (aX1 @ ag(aq)),
                                k=k, slack=slack, rng=rng, u=u)
    return {"orthogonality": float(orth), "normal_equation": float(normal)}


def _sorted_multipliers(M):
    if M.shape[0] == 0:
        return np.zeros(0, dtype=complex)
    lam = np.linalg.eigvals(M).astype(complex)
    order = np.lexsort((np.angle(lam), -np.abs(lam)))
    return lam[order]


def koopman_fit(snapshots, *, dt=1.0, affine=True, denoise=False, rank=None, rtol=1e-10) -> KoopmanResult:
    """Implementation of ``dynamics.koopman`` (see its docstring)."""
    _check_args(dt, affine, denoise, rank, rtol)
    ref = snapshots if _xp(snapshots) is not None else None
    X = _as_snapshots(snapshots)
    n_times = X.shape[1]
    if affine and n_times < 3:
        raise ShapeError(f"koopman(affine=True) needs >= 3 snapshots, got {n_times}")
    if n_times < 2:
        raise ShapeError(f"koopman needs >= 2 snapshots, got {n_times}")
    if X.shape[0] < 1:
        raise ShapeError("snapshots must have at least one feature row")
    if affine:
        X = np.diff(X, axis=1)                   # increments: the offset cancels
    X0, X1 = X[:, :-1], X[:, 1:]
    # same operation order as the 5.2.1 fit, so the plain path is bit-identical to it
    U, sv, Vt = np.linalg.svd(X0, full_matrices=False)
    r = int(np.sum(sv > rtol * sv[0]))
    r_mp = None
    w = None
    if denoise is not False:
        w = shrink_weights(sv, X0.shape, method=_DENOISE[denoise])
        r_mp = int(np.sum(w > 0))
        r = min(r, r_mp)
    if rank is not None:
        r = min(r, int(rank))
    U, sv, Vt = U[:, :r], sv[:r], Vt[:r]
    if w is None:
        M = U.conj().T @ X1 @ Vt.conj().T / sv[None, :]
        weights = np.ones(r)
    else:
        weights = np.maximum(np.asarray(w[:r], dtype=float), _MIN_INVERSE_WEIGHT)
        M = U.conj().T @ X1 @ Vt.conj().T / (weights * sv)[None, :]
    lam = _sorted_multipliers(M)
    rho = float(np.abs(lam).max()) if lam.size else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = np.log(lam) / float(dt)
    ratios = certify_koopman(X0, X1, M, U, weights)
    exact = schur_stable_exact(M, max_dim=SCHUR_EXACT_MAX_DIM)
    cert = KoopmanCertificate(accept=all(v <= 1.0 for v in ratios.values()), ratios=ratios,
                              weights=weights, schur_cohn=exact, schur_exact=exact is not None,
                              k=FREIVALDS_K, seed=FREIVALDS_SEED)
    stable = bool(exact) if exact is not None else bool(rho < 1.0)
    return KoopmanResult(multipliers=_put(lam, ref), rates=_put(rates, ref), basis=_put(U, ref),
                         M=_put(M, ref), rank=int(r), r_mp=r_mp, schur_stable=stable,
                         spectral_radius=rho, dt=float(dt), certificate=cert)

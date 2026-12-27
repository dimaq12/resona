"""Public 6.0 entry points of the dynamics subsystem."""
from __future__ import annotations

from .._core.errors import InvalidArgument
from ._cloud_flow import cloud_track as _cloud_track
from ._koopman import koopman_fit as _koopman_fit
from ._records import KoopmanResult
from ._wkernel import track as _track

__all__ = ["koopman", "track_branches"]


def koopman(snapshots, *, dt=1.0, affine=True, denoise=False, rank=None, rtol=1e-10) -> KoopmanResult:
    """Koopman / DMD reduced operator of a snapshot sequence.

    koopman(snapshots, *, dt=1.0, affine=True, denoise=False, rank=None, rtol=1e-10) -> KoopmanResult

    ``snapshots``: (n_features, n_times) trajectory matrix, real or complex.
    The pairs X₀ = snapshots[:, :-1], X₁ = snapshots[:, 1:] are fitted by the
    least-squares propagator in the rank-r POD basis U of X₀ (thin SVD
    X₀ = U diag(s) Vᴴ):  M = Uᴴ X₁ V diag(1/η)  with η = s.

    ``affine=True`` fits x_{t+1} = K x_t + c on the increments (the offset
    cancels, so the spectrum is shift-invariant); it needs ≥ 3 snapshots.
    ``denoise`` ∈ {False, 'optshrink', 'gavish_donoho'} (``True`` means
    'optshrink') replaces X₀ by its shrinkage estimate, η = w ∘ s with the
    weights of the chosen shrinker (floored at 1/2 in the inverse, so a
    barely kept, noise-dominated mode is not amplified into a spurious
    multiplier); r_mp is the number of modes the shrinker keeps.  In the
    heavy-noise, wide-record regime (many features, few snapshots, noise
    comparable to the mean signal) the 1/w correction over-corrects the
    attenuation and can push the multipliers of a stable system out of the
    unit disc; plain truncation (``denoise=False, rank=r_mp``) is the better
    choice there.
    ``rtol`` is the relative singular-value cut s > rtol·s₁; ``rank`` caps the
    signal rank, so r = min(r_rtol, rank, r_mp).  ``dt`` turns multipliers
    into rates = log(multipliers)/dt.

    Returns ``KoopmanResult`` with multipliers (eigenvalues of M, decreasing
    modulus), rates, basis U, M, rank, r_mp, spectral_radius, schur_stable and
    a ``KoopmanCertificate``: Gaussian probes of UᴴU = I and of the normal
    equation (M Ŷ₀ − Y₁)Ŷ₀ᴴ = 0, plus the exact Schur–Cohn verdict on M
    (decided over the rationals for real dimension ≤ 24; ``schur_stable``
    is that verdict, else max|multipliers| < 1).

    Errors: ShapeError (not 2-D, too few snapshots), InvalidArgument (a
    parameter outside its domain), NonFiniteInput, UnsupportedType.
    Device arrays are processed on the host and returned on their device.
    """
    return _koopman_fit(snapshots, dt=dt, affine=affine, denoise=denoise, rank=rank, rtol=rtol)


def track_branches(A0, perturbations, path, *args, hermitian=True, **kwargs):
    """Follow eigen-branches of A(λ) = A0 + Σ λ_j B_j along ``path``.

    ``hermitian=True``: real symmetric or complex Hermitian eigenvalue
    continuation with eigenvector matching (arguments of the Hermitian tracker:
    ``steps``, ``modes``, ``guard``).
    ``hermitian=False``: biorthogonal tracking of selected non-Hermitian
    ``modes`` (``matrix_free``, ``sigma``, ``return_rigidity``)."""
    if hermitian is True:
        return _track(A0, perturbations, path, *args, **kwargs)
    if hermitian is False:
        return _cloud_track(A0, perturbations, path, *args, **kwargs)
    raise InvalidArgument(f"hermitian must be True or False, got {hermitian!r}")

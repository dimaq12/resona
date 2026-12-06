"""Public 6.0 entry points of the dynamics subsystem."""
from __future__ import annotations

from .._core.errors import InvalidArgument
from ._cloud_flow import cloud_track as _cloud_track
from ._records import KoopmanResult
from ._wkernel import track as _track

__all__ = ["koopman", "track_branches"]


def koopman(snapshots, *, dt=1.0, affine=True, denoise=False, rank=None, rtol=1e-10) -> KoopmanResult:
    """Koopman / DMD operator of a snapshot sequence (n_features, n_times).

    koopman(snapshots, *, dt=1.0, affine=True, denoise=False, rank=None, rtol=1e-10) -> KoopmanResult

    ``affine=True`` fits x_{t+1} = K x_t + c (shift-invariant spectrum; needs
    ≥ 3 snapshots); ``denoise`` ∈ {False, 'optshrink', 'gavish_donoho'};
    ``rank`` caps the signal rank (r = min(rank, r_MP) with denoising);
    ``rtol`` is the relative singular-value cut.  ``dt`` turns multipliers into
    rates = log(multipliers)/dt.
    """
    raise NotImplementedError("dynamics.koopman is not implemented yet")


def track_branches(A0, perturbations, path, *args, hermitian=True, **kwargs):
    """Follow eigen-branches of A(λ) = A0 + Σ λ_j B_j along ``path``.

    ``hermitian=True``: eigenvalue continuation with eigenvector matching
    (arguments of the Hermitian tracker: ``steps``, ``modes``, ``guard``).
    ``hermitian=False``: biorthogonal tracking of selected non-Hermitian
    ``modes`` (``matrix_free``, ``sigma``, ``return_rigidity``)."""
    if hermitian is True:
        return _track(A0, perturbations, path, *args, **kwargs)
    if hermitian is False:
        return _cloud_track(A0, perturbations, path, *args, **kwargs)
    raise InvalidArgument(f"hermitian must be True or False, got {hermitian!r}")

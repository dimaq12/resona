"""Public 6.0 entry points of the algebra subsystem that are new in 6.0."""
from __future__ import annotations

from ._records import PolarResult

__all__ = ["polar", "joint_diag", "hermitian_dilation", "procrustes", "subspace_angles", "orthogonal_projector",
           "streaming_svd"]


def polar(X, *, denoise=False, solver="auto", rank=None, power_iterations=1, rtol=None) -> PolarResult:
    """Polar factor of X (..., m, n) with optional singular-value shrinkage.

    polar(X, *, denoise=False, solver='auto', rank=None, power_iterations=1, rtol=None) -> PolarResult

    ``denoise`` ∈ {False, 'optshrink', 'gavish_donoho', 'bulk_filter'} is the
    shrinkage law; ``solver`` ∈ {'auto', 'svd', 'randomized', 'polynomial'} the
    algorithm (``rank`` and ``power_iterations`` apply to 'randomized');
    ``rtol=None`` → max(m, n)·ε (partial-isometry cut; denoise ∈ {False,
    'gavish_donoho'}).  Returns a ``PolarResult`` with the eigen-witness (V, s)
    and its Freivalds certificate.
    """
    raise NotImplementedError("algebra.polar is not implemented yet")


def hermitian_dilation(X):
    """The Hermitian dilation [[0, X], [Xᴴ, 0]] of X, whose spectrum is ±σ(X) (unit of X)."""
    raise NotImplementedError("algebra.hermitian_dilation is not implemented yet")


def procrustes(*args, **kwargs):
    """Orthogonal Procrustes problem."""
    raise NotImplementedError("algebra.procrustes is not implemented yet")


def subspace_angles(*args, **kwargs):
    """Principal angles between subspaces."""
    raise NotImplementedError("algebra.subspace_angles is not implemented yet")


def orthogonal_projector(*args, **kwargs):
    """Orthogonal projector onto a subspace."""
    raise NotImplementedError("algebra.orthogonal_projector is not implemented yet")


def streaming_svd(*args, **kwargs):
    """Streaming truncated SVD of a data stream (signal rank ``rank``)."""
    raise NotImplementedError("algebra.streaming_svd is not implemented yet")


def joint_diag(ops, *, unitary=False, tol=1e-9, max_iter=100):
    """Approximate joint diagonaliser of a stack of Hermitian (or, ``unitary=True``,
    normal) operators by Jacobi sweeps.

    joint_diag(ops, *, unitary=False, tol=1e-9, max_iter=100) -> JointDiagResult

    ``tol`` is the absolute rotation sine at which a sweep counts as converged,
    ``max_iter`` the sweep budget.  The result unpacks as ``(basis, diagonals)``.
    """
    from ._records import JointDiagResult
    from ._solve_v5 import joint_diag as _jd
    U, D = _jd(ops, unitary=unitary, tol=tol, max_iter=max_iter)
    return JointDiagResult(U, D)

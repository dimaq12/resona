"""The single probing verb of the operator subsystem."""
from __future__ import annotations

import numpy as np

from .._core.errors import NotHermitian, InvalidArgument
from ._cloud import cloud as _cloud
from ._spectrum import HermitianSpectrum

__all__ = ["probe"]


def _dense_hermiticity_defect(A):
    """‖A − Aᴴ‖_F / ‖A‖_F for a dense square numpy operand, else None."""
    if not isinstance(A, np.ndarray) or A.ndim != 2 or A.shape[0] != A.shape[1]:
        return None
    nrm = float(np.linalg.norm(A))
    if nrm == 0.0:
        return 0.0
    return float(np.linalg.norm(A - A.conj().T)) / nrm


def probe(A, n=None, *, hermitian=True, krylov_dim=48, probes=None, seed=0, **options):
    """Probe an operator and return its spectral read.

    probe(A, n=None, *, hermitian=True, krylov_dim=48, probes=None, seed=0, ...)

    ``A``: a dense array, a sparse matrix / LinearOperator, or a callable
    matvec (then ``n`` is the dimension).  ``hermitian=True`` runs stochastic
    Lanczos quadrature and returns a ``HermitianSpectrum``; ``hermitian=False``
    pools Arnoldi Ritz values and returns a ``NonHermitianSpectrum``.
    ``probes`` defaults to 8 (Hermitian) or 4 (non-Hermitian).  Further keyword
    options are those of the chosen engine (``engine``, ``reorth``, ``deflate``,
    … for the Hermitian read).

    Raises ``NotHermitian`` for a dense operand with
    ‖A − Aᴴ‖_F > 8·ε·√n·‖A‖_F under ``hermitian=True``.
    """
    if hermitian not in (True, False):
        raise InvalidArgument(f"hermitian must be True or False, got {hermitian!r}")
    if probes is None:
        probes = 8 if hermitian else 4
    if hermitian:
        d = _dense_hermiticity_defect(A)
        if d is not None:
            eps = float(np.finfo(np.result_type(A.dtype, np.float32)).eps)
            if d > 8.0 * eps * np.sqrt(A.shape[0]):
                raise NotHermitian(
                    f"dense operand is not Hermitian (‖A − Aᴴ‖_F/‖A‖_F = {d:.3g}); "
                    "use probe(A, hermitian=False)")
        return HermitianSpectrum.of(A, n, k=krylov_dim, probes=probes, seed=seed, **options)
    if options:
        raise InvalidArgument(f"unknown options for hermitian=False: {sorted(options)}")
    return _cloud(A, n, k=krylov_dim, probes=probes, seed=seed)

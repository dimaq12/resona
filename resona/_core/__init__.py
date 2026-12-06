"""resona._core — the shared kernel every subsystem builds on.

Subsystems (``operator``, ``free``, ``rmt``, ``algebra``, ``dynamics``,
``defect``, ``solve``) import from here and never from each other.

Kernels
    namespace          array namespace of the operands (numpy / torch / CuPy / array API)
    shrink_weights     Gavish–Donoho / OptShrink / hard / soft shrinkage weights
    cgs2               two-pass classical Gram–Schmidt
    stieltjes          Cauchy transform of a discrete measure, G(z) = Σ w/(z − λ)
    freivalds          randomised certificate of a polar factorisation with eigen-witness
    brentq, hessenberg, linear_sum_assignment   small dense helpers (``_krylov``)
Records
    Spectrum, MPDecomposition, KrylovCert
Errors
    ResonaError and its eleven codes (``resona._core.errors``)
"""
from __future__ import annotations

from . import errors
from ._backend import namespace, asarray, is_numpy
from ._cgs2 import cgs2
from ._freivalds import freivalds, freivalds_identity, FreivaldsCertificate
from ._krylov import brentq, hessenberg, linear_sum_assignment
from ._shrink import shrink_weights
from ._stieltjes import stieltjes
from .errors import (ResonaError, NonFiniteInput, InvalidArgument, ShapeError, OperatorAccessError,
                     BackendMismatch, PrecisionLoss, UnsupportedType, DomainError, ModeNotSupported,
                     NotHermitian, DemandViolated, ERROR_CODES)
from .records import Spectrum, MPDecomposition, KrylovCert

__all__ = ["namespace", "asarray", "is_numpy", "cgs2", "freivalds", "freivalds_identity",
           "FreivaldsCertificate", "brentq", "hessenberg", "linear_sum_assignment", "shrink_weights",
           "stieltjes", "Spectrum", "MPDecomposition", "KrylovCert", "errors", "ResonaError",
           "NonFiniteInput", "InvalidArgument", "ShapeError", "OperatorAccessError", "BackendMismatch",
           "PrecisionLoss", "UnsupportedType", "DomainError", "ModeNotSupported", "NotHermitian",
           "DemandViolated", "ERROR_CODES"]

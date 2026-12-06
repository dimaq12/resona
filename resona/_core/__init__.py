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
    chebyshev_propagate   exp(sA)v by a Chebyshev series on a spectral interval, no inner products
    bessel, bessel_scaled   J_k / I_k by Miller backward recurrence
    richardson_extrapolate, richardson_tableau, observed_orders   Neville tableau and observed orders
    block_stieltjes, variance_operator   block Cauchy transforms and the weighted block variance operator
    sr_stall, SRStall   Shiryaev–Roberts stall detector for iterative residuals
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
from ._chebyshev import chebyshev_propagate, ChebyshevCert, bessel, bessel_scaled
from ._richardson import (richardson_step, richardson_tableau, richardson_extrapolate, RichardsonEstimate,
                          neville_limit, successive_defects, observed_orders, expansion_orders,
                          orders_consistent)
from ._block_stieltjes import block_stieltjes, variance_operator, dyson_map, dyson_residual
from ._sr import sr_stall, SRStall, SRVerdict, sr_statistic

__all__ = ["namespace", "asarray", "is_numpy", "cgs2", "freivalds", "freivalds_identity",
           "FreivaldsCertificate", "brentq", "hessenberg", "linear_sum_assignment", "shrink_weights",
           "stieltjes", "Spectrum", "MPDecomposition", "KrylovCert", "errors", "ResonaError",
           "NonFiniteInput", "InvalidArgument", "ShapeError", "OperatorAccessError", "BackendMismatch",
           "PrecisionLoss", "UnsupportedType", "DomainError", "ModeNotSupported", "NotHermitian",
           "DemandViolated", "ERROR_CODES",
           "chebyshev_propagate", "ChebyshevCert", "bessel", "bessel_scaled",
           "richardson_step", "richardson_tableau", "richardson_extrapolate", "RichardsonEstimate",
           "neville_limit", "successive_defects", "observed_orders", "expansion_orders", "orders_consistent",
           "block_stieltjes", "variance_operator", "dyson_map", "dyson_residual",
           "sr_stall", "SRStall", "SRVerdict", "sr_statistic"]

"""The resona error taxonomy: one base class, eleven mutually exclusive codes.

Every exception resona raises on purpose is a ``ResonaError`` (itself a
``ValueError``, so ``except ValueError`` keeps working) carrying exactly one
code, exposed both as the subclass and as the ``code`` attribute.  The codes
partition the failure modes:

=====================  ==============================================================
NonFiniteInput         an operand, operator output or coefficient is NaN / ±inf
InvalidArgument        a parameter value outside its documented domain or combination
ShapeError             array rank / shape / length incompatibility
OperatorAccessError    the operator cannot be applied as declared (matvec, rmatvec, N)
BackendMismatch        operands live on different array namespaces or devices
PrecisionLoss          the working precision cannot represent the requested result
UnsupportedType        an operand type or dtype the routine does not accept
DomainError            a well-formed input outside the mathematical domain of the map
ModeNotSupported       a valid mode that this routine does not implement for that input
NotHermitian           a dense operand declared Hermitian that is not (to rounding)
DemandViolated         a matrix-free operator broke a documented demand (e.g. symmetry)
=====================  ==============================================================

Iterative non-convergence is not an error: results report ``converged``,
``stop_reason`` and ``stalled`` instead.

``UnsupportedType`` is also a ``TypeError`` and ``PrecisionLoss`` also an
``ArithmeticError``, the built-in classes the corresponding 5.x raise sites used.

One raise site deliberately stays outside the taxonomy: the banded shift-invert
solve of ``dynamics.biorthogonal_eigs(matrix_free=True)`` (and of the routines
built on it) raises ``numpy.linalg.LinAlgError`` when M − σI is exactly
singular, a numerical event during iteration rather than a bad input.
"""
from __future__ import annotations

__all__ = ["ResonaError", "NonFiniteInput", "InvalidArgument", "ShapeError", "OperatorAccessError",
           "BackendMismatch", "PrecisionLoss", "UnsupportedType", "DomainError", "ModeNotSupported",
           "NotHermitian", "DemandViolated", "ERROR_CODES"]


class ResonaError(ValueError):
    """Base class of every deliberate resona failure; ``code`` names the leaf class."""

    code: str = "ResonaError"

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        cls.code = cls.__name__


class NonFiniteInput(ResonaError):
    """An operand, operator output or coefficient is NaN or infinite."""


class InvalidArgument(ResonaError):
    """A parameter value outside its documented domain, or a forbidden combination."""


class ShapeError(ResonaError):
    """Array rank, shape or length incompatibility."""


class OperatorAccessError(ResonaError):
    """The operator cannot be applied as declared (matvec / rmatvec / dimension)."""


class BackendMismatch(ResonaError):
    """Operands live on different array namespaces or devices."""


class PrecisionLoss(ResonaError, ArithmeticError):
    """The working precision cannot represent the requested result."""


class UnsupportedType(ResonaError, TypeError):
    """An operand type or dtype the routine does not accept."""


class DomainError(ResonaError):
    """A well-formed input outside the mathematical domain of the map."""


class ModeNotSupported(ResonaError):
    """A valid mode that this routine does not implement for the given input."""


class NotHermitian(ResonaError):
    """A dense operand declared Hermitian that is not Hermitian to rounding."""


class DemandViolated(ResonaError):
    """A matrix-free operator broke a documented demand (e.g. self-adjointness)."""


#: the eleven codes, in canonical order
ERROR_CODES = ("NonFiniteInput", "InvalidArgument", "ShapeError", "OperatorAccessError",
               "BackendMismatch", "PrecisionLoss", "UnsupportedType", "DomainError",
               "ModeNotSupported", "NotHermitian", "DemandViolated")

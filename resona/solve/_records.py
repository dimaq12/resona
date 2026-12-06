"""Result records of the solve subsystem."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

__all__ = ["RavineResult", "RootsResult", "RayleighResult"]


@dataclass(frozen=True)
class RavineResult:
    """Result of ``solve.nonsmooth_ravine``.

    ``x``, ``f``          best point and value
    ``iterations``        r-algorithm iterations; ``calls`` oracle calls
    ``stop_reason``       'zero_subgradient' | 'ftol' | 'stagnation' | 'max_iter' | 'max_calls'
    ``converged``         True only for a certified stop (stagnation is not convergence)
    ``stalled``           Shiryaev–Roberts stagnation alarm fired
    ``quasidiff``         {refuted, witness, cert_level} (None unless verify_quasidiff)
    ``memory_floats``     O(memory_rank·d) floats held by the metric
    """

    x: Any
    f: float
    iterations: int
    calls: int
    stop_reason: str
    converged: bool
    stalled: bool = False
    quasidiff: Optional[dict] = None
    memory_floats: Optional[int] = None


@dataclass(frozen=True)
class RootsResult:
    """Result of ``solve.polynomial_roots_exact``.

    ``roots``                certified roots; ``multiplicity`` per root
    ``q``                    cluster order; ``dps`` working digits q·target_digits + 15
    ``cluster_tol``          the threshold used (the parameter-free split when 'auto')
    ``isolating_intervals``  certified inclusion intervals / discs
    ``engine``               arithmetic used
    """

    roots: Any
    q: int
    dps: int
    cluster_tol: Any
    multiplicity: Any = None
    isolating_intervals: Any = None
    engine: str = ""


class RayleighResult(float):
    """Polished eigenvalue (a float) carrying its diagnostics.

    ``eigenvalue`` λ; ``iterations``; ``converged`` (residual ≤ tol);
    ``stop_reason`` 'converged' | 'budget'; ``residual``.
    """

    def __new__(cls, eigenvalue, iterations=None, converged=None, stop_reason=None, residual=None):
        obj = super().__new__(cls, eigenvalue)
        obj.iterations = iterations
        obj.converged = converged
        obj.stop_reason = stop_reason
        obj.residual = residual
        return obj

    @property
    def eigenvalue(self) -> float:
        return float(self)

"""Result records of the operator subsystem's fractional power and Z-resolvent."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

__all__ = ["FractionalPowerResult", "ZResolventResult"]


@dataclass(frozen=True)
class FractionalPowerResult:
    """A^β·v by the Balakrishnan sinc quadrature (``operator.fractional_power``).

    ``y``               A^β·v (unit Op^β·Vec), the finer rule when certified
    ``exponent``        β ∈ (0, 1)
    ``n_nodes``         nodes M of the first rule (derived from rtol unless given)
    ``h``               node spacing of the first rule in y = ln t
    ``window``          (y0, y1), the first rule's window in ln t
    ``estimate``        ‖Q_{h,W} − Q_{h/2,W+ΔW}‖ / ‖Q_{h/2,W+ΔW}‖: the second rule halves h AND
                        widens the window by ΔW = ln 10⁴ on both sides, so a truncated
                        window shows up as well as a coarse step (None with certify=False)
    ``accept``          estimate ≤ rtol (None with certify=False)
    ``shift_solves``    shifted solves (t + A)⁻¹ spent by both rules
    ``n_nodes_fine``    nodes of the second rule (None with certify=False)
    ``rtol``            the accuracy target, relative to ‖A^β v‖
    ``lambda_max``      the spectral scale the window is anchored at

    A positive semi-definite singular A is admissible (zero modes map to 0) but
    A^β is only β-Hölder at 0: the attainable accuracy is about (n·ε)^β, and the
    estimate reports it.  ``bool(result)`` is ``accept``.
    """

    y: Any
    exponent: float
    n_nodes: int
    h: float
    window: Tuple[float, float]
    estimate: Optional[float]
    accept: Optional[bool]
    shift_solves: int
    n_nodes_fine: Optional[int] = None
    rtol: float = 1e-10
    lambda_max: float = 0.0

    def __bool__(self):
        return bool(self.accept)


@dataclass(frozen=True)
class ZResolventResult:
    """(zI − L)⁻¹·rhs from a time stepper of S(dt) = e^{dt·L} (``operator.z_resolvent``).

    ``y``                 the Richardson-extrapolated resolvent (unit Time·Vec)
    ``orders_assumed``    error orders eliminated by the Richardson table
    ``defects``           ‖R(dt/2^j) − R(dt/2^{j+1})‖ of the successive levels
    ``orders_observed``   log2 of successive defect ratios
    ``estimate``          relative last-level Richardson defect (None with one level)
    ``accept``            the first observed order lies within 0.5 of the leading assumed
                          order (or every defect sits at the rounding floor) AND
                          estimate ≤ rtol
    ``terms``             length of the Laplace / Z series at each level
    ``dt``                the coarsest step
    ``nominal_order``     the declared order of the stepper (None = exact semigroup)
    ``richardson_levels`` number of step sizes dt, dt/2, …
    ``rtol``              the acceptance target

    ``bool(result)`` is ``accept``.
    """

    y: Any
    orders_assumed: Tuple[int, ...]
    defects: Tuple[float, ...]
    orders_observed: Tuple[float, ...]
    estimate: Optional[float]
    accept: bool
    terms: Tuple[int, ...]
    dt: float
    nominal_order: Optional[int]
    richardson_levels: int
    rtol: float = 1e-10

    def __bool__(self):
        return bool(self.accept)

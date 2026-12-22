"""Result records of the defect subsystem."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

from .._core.records import CertificateSpec

__all__ = ["SemigroupCertificate"]


@dataclass(frozen=True)
class SemigroupCertificate:
    """A-posteriori error certificate of a time-stepping run (``defect.semigroup_certificate``).

    The step is run with n, 2n and 4n steps to time t: U_n, U_2n, U_4n.

    ``solution``         U_4n, the finest run
    ``E_est``            max(safety·d2/(2^p − 1), 64·eps·‖U_4n‖·√(4n)), the estimated error
                         ‖U_4n − u(t)‖ (absolute, in the units of u0); a bound only when
                         ``accept`` (inf otherwise)
    ``verdict``          'accept' | 'roundoff' | 'pre_asymptotic' | 'unstable' | 'inconsistent'
    ``accept``           verdict in ('accept', 'roundoff')
    ``d1``, ``d2``       ‖U_n − U_2n‖ and ‖U_2n − U_4n‖
    ``p_obs``            log2(d1/d2), the observed order (nan when not observable)
    ``nominal_order``    the declared order p
    ``rtol``             order tolerance: accept iff |p_obs − p| ≤ rtol·p and d1 ≤ ‖U_4n‖/2
    ``safety``           safety factor of ``E_est``
    ``n_steps``          the base step count n
    ``growth``           max_k ‖U_k‖/‖u0‖ over the three runs (transient growth witness)
    ``consistency``      [c(h), c(h/2), c(h/4)] with c(h) = ‖r(h)‖/‖L u0‖, h = t/4n, when a
                         generator L was given, else None
    ``consistency_limit`` ‖r(0)‖/‖L u0‖, the residual r(h) = (step(u0, h) − u0)/h − L u0
                         extrapolated to h → 0 by a Neville tableau over a ladder of steps from
                         η ≈ t downward, stopped at the rounding level (None without a generator)
    ``consistent``       the residuals decrease strictly down the ladder and consistency_limit is
                         within 3 times its extrapolation uncertainty, or at the rounding level of
                         the difference quotient; checked at u0 and at the final state (None
                         without a generator). With a generator, E_est also carries the generator
                         error |t|·(‖r(0)‖ + 3·uncertainty)

    Without a generator the error is measured against the limit semigroup of
    the step itself; with one, an inconsistent step (converging to the wrong
    flow) is reported as 'inconsistent'.
    """

    solution: Any
    E_est: float
    verdict: str
    accept: bool
    d1: float
    d2: float
    p_obs: float
    nominal_order: int
    rtol: float
    safety: float
    n_steps: int
    growth: float
    consistency: Optional[list] = None
    consistency_limit: Optional[float] = None
    consistent: Optional[bool] = None

    def __bool__(self):
        return bool(self.accept)

    @property
    def value(self):
        return self.solution

    @property
    def certified(self) -> bool:
        return bool(self.accept)

    @property
    def tier(self) -> str:
        return "a_posteriori_estimate"

    @property
    def kind(self) -> str:
        return "a_posteriori_richardson_estimate"

    @property
    def assumptions(self) -> Tuple[str, ...]:
        return ("smooth_asymptotic_error_expansion", "no_higher_order_step_resonance")

    @property
    def error_bound(self) -> float:
        return float(self.E_est)

    @property
    def failure_probability(self) -> Optional[float]:
        return None

    @property
    def roundoff_accounted(self) -> bool:
        return True

    @property
    def scope(self) -> str:
        return "three_grid_richardson_and_golden_split_semigroup_defect"

    @property
    def certificate(self) -> CertificateSpec:
        return CertificateSpec(
            kind=self.kind,
            accept=self.accept,
            assumptions=self.assumptions,
            error_bound=self.error_bound,
            failure_probability=None,
            roundoff_accounted=True,
            scope=self.scope,
            tier=self.tier,
        )

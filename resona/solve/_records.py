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

    @property
    def value(self):
        """Primary result payload (``x``)."""
        return self.x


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

    def certifies(self, claimed, multiplicity=None) -> bool:
        """True iff the claimed roots are exactly the certified ones.

        ``claimed``: root values.  With ``multiplicity`` (one per claim) each
        distinct root must be claimed once with its exact multiplicity;
        without it, each root must appear as many times as its multiplicity.
        A claim matches a root when it lies in the root's isolating interval
        (widened by one ulp at each end) or disc (radius plus one ulp).
        """
        import numpy as np
        claimed = list(np.atleast_1d(np.asarray(claimed)))
        mult = list(np.asarray(self.multiplicity, dtype=int))
        ivs = list(self.isolating_intervals)
        if multiplicity is not None:
            raw_m = list(multiplicity) if isinstance(multiplicity, (list, tuple)) else list(
                np.atleast_1d(np.asarray(multiplicity, dtype=object)))
            if len(raw_m) != len(claimed):
                return False
            checked_m = []
            for m_val in raw_m:
                if isinstance(m_val, (bool, np.bool_)) or not isinstance(m_val, (int, np.integer)):
                    return False
                mi = int(m_val)
                if mi < 1:
                    return False
                checked_m.append(mi)
            multiplicity = checked_m
        hits = [0] * len(ivs)
        for k, z in enumerate(claimed):
            z = complex(z)
            found = None
            for i, iv in enumerate(ivs):
                if isinstance(iv[0], complex):
                    c, r = iv
                    ok = abs(z - c) <= np.nextafter(r, np.inf) + np.spacing(max(abs(c), 1e-300))
                else:
                    lo, hi = iv
                    ok = (z.imag == 0 and np.nextafter(lo, -np.inf) <= z.real <= np.nextafter(hi, np.inf))
                if ok:
                    found = i
                    break
            if found is None:
                return False
            if multiplicity is not None:
                if multiplicity[k] != mult[found] or hits[found]:
                    return False
                hits[found] = 1
            else:
                hits[found] += 1
        if multiplicity is not None:
            return all(hits)
        return hits == mult

    @property
    def value(self):
        """Primary result payload (``roots``)."""
        return self.roots

    @property
    def converged(self) -> bool:
        return True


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

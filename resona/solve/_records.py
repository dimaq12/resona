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

        ``claimed``: root values (floats, ints, Fractions or complex numbers).
        With ``multiplicity`` (one positive integer per claim) each distinct root
        must be claimed once with its exact multiplicity; without it, each root
        must appear as many times as its multiplicity.  When distinct roots are
        separable in IEEE 754 float64, a 1-ulp float margin is permitted (bounded
        strictly below half the gap to neighboring intervals); when roots lie
        closer than float64 precision (``float64_separable == False``), exact
        rational inclusion is required so duplicate collapsed floats are rejected.
        """
        from decimal import Decimal
        from fractions import Fraction as Fr
        import math
        import numpy as np

        if isinstance(claimed, (list, tuple)):
            claimed_list = list(claimed)
        elif isinstance(claimed, np.ndarray):
            if claimed.ndim == 0:
                claimed_list = [claimed.item()]
            else:
                claimed_list = list(claimed)
        else:
            claimed_list = [claimed]
        mult = list(np.asarray(self.multiplicity, dtype=int))
        ivs = list(self.isolating_intervals)
        exact_ivs = getattr(self, "_exact_intervals", None)
        f64_sep = getattr(self, "_float64_separable", True)

        if multiplicity is not None:
            raw_m = list(multiplicity) if isinstance(multiplicity, (list, tuple)) else list(
                np.atleast_1d(np.asarray(multiplicity, dtype=object)))
            if len(raw_m) != len(claimed_list):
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
            caps = [1] * len(ivs)
        else:
            if len(claimed_list) != sum(mult):
                return False
            caps = list(mult)

        def _to_exact_real(v):
            if isinstance(v, (bool, np.bool_)):
                return None
            if isinstance(v, Fr):
                return v
            if isinstance(v, (int, np.integer)):
                return Fr(int(v))
            if isinstance(v, Decimal):
                return Fr(v) if v.is_finite() else None
            if isinstance(v, (float, np.floating)):
                fv = float(v)
                return Fr(fv) if math.isfinite(fv) else None
            if isinstance(v, (complex, np.complexfloating)):
                if v.imag != 0.0 or not math.isfinite(v.real):
                    return None
                return Fr(float(v.real))
            return None

        hits = [0] * len(ivs)
        for k, z in enumerate(claimed_list):
            if isinstance(z, (bool, np.bool_)):
                return False
            found = None
            for i, iv in enumerate(ivs):
                if hits[i] >= caps[i]:
                    continue
                if isinstance(iv[0], Fr) or (not f64_sep and exact_ivs is not None and isinstance(exact_ivs[i][0], Fr)):
                    elo, ehi = exact_ivs[i] if exact_ivs is not None else iv
                    zr = _to_exact_real(z)
                    ok = (zr is not None and elo <= zr <= ehi)
                elif isinstance(iv[0], complex):
                    try:
                        zc = complex(z)
                    except (TypeError, ValueError):
                        return False
                    if not (math.isfinite(zc.real) and math.isfinite(zc.imag)):
                        return False
                    c, r = iv
                    ok = abs(zc - c) <= np.nextafter(r, np.inf) + np.spacing(max(abs(c), 1e-300))
                else:
                    zr = _to_exact_real(z)
                    if zr is None:
                        ok = False
                    else:
                        lo, hi = iv
                        lo_pad = Fr(float(np.nextafter(lo, -np.inf)))
                        hi_pad = Fr(float(np.nextafter(hi, np.inf)))
                        ok = (lo_pad <= zr <= hi_pad)
                if ok:
                    found = i
                    break
            if found is None:
                return False
            if multiplicity is not None:
                if multiplicity[k] != mult[found]:
                    return False
                hits[found] = 1
            else:
                hits[found] += 1
        return hits == caps

    @property
    def exact_intervals(self):
        """Exact rational isolating intervals / discs prior to float64 rounding."""
        return getattr(self, "_exact_intervals", tuple(self.isolating_intervals))

    @property
    def exact_roots(self):
        """Exact rational root midpoints / centers prior to float64 rounding."""
        return getattr(self, "_exact_roots", tuple(self.roots))

    @property
    def float64_separable(self) -> bool:
        """True iff all distinct certified roots and intervals are pairwise separable in IEEE 754 float64."""
        return bool(getattr(self, "_float64_separable", True))

    @property
    def tier(self) -> str:
        return "proven_enclosure"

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

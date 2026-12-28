"""Result records of the solve subsystem."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as _Fr
import math
from typing import Any, Optional

import numpy as np

__all__ = ["RavineResult", "RootsResult", "RayleighResult"]


def _clean_fr(x) -> _Fr:
    """Rebuild any Fraction / integer / float with pure Python ``int`` numerator & denominator."""
    if isinstance(x, _Fr):
        return _Fr(int(x.numerator), int(x.denominator))
    if isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
        return _Fr(int(x), 1)
    return _Fr(x)


def _isqrt_ceil_frac(r2: _Fr) -> _Fr:
    """Exact rational upper bound R >= sqrt(r2) for non-negative Fraction r2 (never overflows float)."""
    r2 = _clean_fr(r2)
    if r2 <= 0:
        return _Fr(0)
    num, den = r2.numerator, r2.denominator
    k = max(64, (den.bit_length() - num.bit_length()) // 2 + 64)
    if k >= 0:
        q = ((num << (2 * k)) + den - 1) // den
        s = math.isqrt(q)
        if s * s < q:
            s += 1
        return _Fr(s, 1 << k)
    sh = -k
    den_s = den << (2 * sh)
    q = (num + den_s - 1) // den_s
    s = math.isqrt(q)
    if s * s < q:
        s += 1
    return _Fr(s << sh)


def _complex_accept_radius_f64(cen: complex, rad: float) -> float:
    """Exact float64 acceptance radius around complex center cen for isolating radius rad."""
    if not (math.isfinite(cen.real) and math.isfinite(cen.imag) and math.isfinite(rad)):
        return math.inf
    with np.errstate(all="ignore"):
        ulp_c = math.hypot(math.ulp(cen.real), math.ulp(cen.imag))
        if not math.isfinite(ulp_c):
            return math.inf
        r1 = float(np.nextafter(rad, np.inf)) if rad > 0.0 else 0.0
        return float(np.nextafter(r1 + ulp_c, np.inf))


class _ExactComplex:
    """Hashable exact Gaussian rational re + im*i for sub-ULP / post-float64 complex roots."""
    __slots__ = ("real", "imag")

    def __init__(self, real, imag=0):
        self.real = _clean_fr(real)
        self.imag = _clean_fr(imag)

    @property
    def re(self) -> _Fr:
        return self.real

    @property
    def im(self) -> _Fr:
        return self.imag

    def __complex__(self) -> complex:
        return complex(float(self.real), float(self.imag))

    def __abs__(self) -> float:
        return math.hypot(float(self.real), float(self.imag))

    def conjugate(self) -> "_ExactComplex":
        return _ExactComplex(self.real, -self.imag)

    def _coerce(self, other):
        if isinstance(other, _ExactComplex):
            return other.real, other.imag
        if isinstance(other, (bool, np.bool_)):
            return None
        if isinstance(other, (int, np.integer, _Fr)):
            return _clean_fr(other), _Fr(0, 1)
        if isinstance(other, (float, np.floating)):
            fv = float(other)
            return (_Fr(fv), _Fr(0)) if math.isfinite(fv) else None
        if isinstance(other, (complex, np.complexfloating)):
            zr, zi = float(other.real), float(other.imag)
            return (_Fr(zr), _Fr(zi)) if (math.isfinite(zr) and math.isfinite(zi)) else None
        return None

    def __eq__(self, other) -> bool:
        c = self._coerce(other)
        if c is None:
            return False
        return self.real == c[0] and self.imag == c[1]

    def __hash__(self) -> int:
        if self.imag == 0:
            return hash(self.real)
        try:
            fr, fi = float(self.real), float(self.imag)
            if math.isfinite(fr) and math.isfinite(fi) and _Fr(fr) == self.real and _Fr(fi) == self.imag:
                return hash(complex(fr, fi))
        except OverflowError:
            pass
        return hash((self.real, self.imag))

    def __neg__(self) -> "_ExactComplex":
        return _ExactComplex(-self.real, -self.imag)

    def __add__(self, other):
        c = self._coerce(other)
        if c is None:
            return NotImplemented
        return _ExactComplex(self.real + c[0], self.imag + c[1])

    __radd__ = __add__

    def __sub__(self, other):
        c = self._coerce(other)
        if c is None:
            return NotImplemented
        return _ExactComplex(self.real - c[0], self.imag - c[1])

    def __rsub__(self, other):
        c = self._coerce(other)
        if c is None:
            return NotImplemented
        return _ExactComplex(c[0] - self.real, c[1] - self.imag)

    def __mul__(self, other):
        c = self._coerce(other)
        if c is None:
            return NotImplemented
        return _ExactComplex(self.real * c[0] - self.imag * c[1], self.real * c[1] + self.imag * c[0])

    __rmul__ = __mul__

    def __truediv__(self, other):
        c = self._coerce(other)
        if c is None:
            return NotImplemented
        den = c[0] * c[0] + c[1] * c[1]
        return _ExactComplex((self.real * c[0] + self.imag * c[1]) / den,
                             (self.imag * c[0] - self.real * c[1]) / den)

    def __repr__(self) -> str:
        return f"ExactComplex({self.real!r}, {self.imag!r})"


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

    def __post_init__(self):
        if isinstance(self.roots, np.ndarray):
            r_arr = self.roots.copy()
            r_arr.setflags(write=False)
            object.__setattr__(self, "roots", r_arr)
        if self.multiplicity is not None:
            m_arr = np.array(self.multiplicity, dtype=int, copy=True)
            m_arr.setflags(write=False)
            object.__setattr__(self, "multiplicity", m_arr)
            object.__setattr__(self, "_cert_multiplicity", tuple(int(v) for v in m_arr))
        if self.isolating_intervals is not None:
            iv_tup = tuple(tuple(iv) for iv in self.isolating_intervals)
            object.__setattr__(self, "isolating_intervals", iv_tup)
            object.__setattr__(self, "_cert_intervals", iv_tup)

    def certifies(self, claimed, multiplicity=None) -> bool:
        """True iff the claimed roots are exactly the certified ones.

        ``claimed``: root values (floats, ints, Fractions or complex numbers).
        With ``multiplicity`` (one positive integer per claim) each distinct root
        must be claimed once with its exact multiplicity; without it, each root
        must appear as many times as its multiplicity.  Exact claims (``int``,
        ``Fraction``, ``Decimal``) are checked directly against the exact rational
        isolating intervals / discs without floating-point ULP inflation.  For
        floating-point (``float`` / ``complex``) claims, when distinct roots are
        separable in IEEE 754 float64, a 1-ulp float margin around the represented
        interval / center is permitted (bounded strictly below half the gap to
        neighboring intervals); when roots lie closer than float64 precision
        (``float64_separable == False``), exact rational inclusion is required so
        duplicate collapsed floats are rejected.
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
        snap_mult = getattr(self, "_cert_multiplicity", None)
        mult = list(snap_mult) if snap_mult is not None else list(np.asarray(self.multiplicity, dtype=int))
        snap_ivs = getattr(self, "_cert_intervals", None)
        ivs = list(snap_ivs) if snap_ivs is not None else list(self.isolating_intervals)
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

        def _is_exact_scalar(v) -> bool:
            if isinstance(v, (bool, np.bool_)):
                return False
            if isinstance(v, (int, np.integer, Fr, Decimal, _ExactComplex)):
                return True
            if hasattr(v, "re") and hasattr(v, "im") and not isinstance(v, (int, float, complex, Fr)):
                return True
            if isinstance(v, tuple) and len(v) == 2:
                return _is_exact_scalar(v[0]) and _is_exact_scalar(v[1])
            return False

        def _to_exact_real(v):
            if isinstance(v, (bool, np.bool_)):
                return None
            if isinstance(v, _ExactComplex):
                return v.real if v.imag == 0 else None
            if isinstance(v, Fr):
                return Fr(int(v.numerator), int(v.denominator))
            if isinstance(v, (int, np.integer)):
                return Fr(int(v), 1)
            if isinstance(v, Decimal):
                if not v.is_finite():
                    return None
                num, den = v.as_integer_ratio()
                return Fr(int(num), int(den))
            if isinstance(v, np.longdouble):
                if not np.isfinite(v):
                    return None
                if v == 0:
                    return Fr(0, 1)
                m_ld, e_ld = np.frexp(v)
                nm_ld = int(np.finfo(np.longdouble).nmant) + 1
                man_ld = int(np.ldexp(m_ld, nm_ld))
                sh_ld = int(e_ld) - nm_ld
                return Fr(man_ld << sh_ld, 1) if sh_ld >= 0 else Fr(man_ld, 1 << (-sh_ld))
            if isinstance(v, (float, np.floating)):
                fv = float(v)
                return Fr(fv) if math.isfinite(fv) else None
            if isinstance(v, (complex, np.complexfloating)):
                if v.imag != 0 or not np.isfinite(v.real):
                    return None
                return _to_exact_real(v.real)
            return None

        def _to_exact_complex(v):
            if isinstance(v, (bool, np.bool_)):
                return None
            if isinstance(v, _ExactComplex):
                return (v.real, v.imag)
            if hasattr(v, "re") and hasattr(v, "im") and not isinstance(v, (int, float, complex, Fr)):
                r_ex, i_ex = _to_exact_real(v.re), _to_exact_real(v.im)
                return (r_ex, i_ex) if (r_ex is not None and i_ex is not None) else None
            if isinstance(v, tuple) and len(v) == 2:
                r_ex, i_ex = _to_exact_real(v[0]), _to_exact_real(v[1])
                return (r_ex, i_ex) if (r_ex is not None and i_ex is not None) else None
            if isinstance(v, (complex, np.complexfloating)):
                r_ex, i_ex = _to_exact_real(v.real), _to_exact_real(v.imag)
                return (r_ex, i_ex) if (r_ex is not None and i_ex is not None) else None
            r_ex = _to_exact_real(v)
            return (r_ex, Fr(0, 1)) if r_ex is not None else None

        hits = [0] * len(ivs)
        for k, z in enumerate(claimed_list):
            if isinstance(z, (bool, np.bool_)):
                return False
            z_is_exact = _is_exact_scalar(z)
            found = None
            for i, iv in enumerate(ivs):
                if hits[i] >= caps[i]:
                    continue
                eiv = exact_ivs[i] if exact_ivs is not None else None
                if (not f64_sep or z_is_exact) and eiv is not None:
                    if isinstance(eiv[0], Fr):
                        elo, ehi = eiv
                        zr = _to_exact_real(z)
                        ok = (zr is not None and elo <= zr <= ehi)
                    else:
                        (cx, cy), r2n = eiv
                        zc_ex = _to_exact_complex(z)
                        ok = (zc_ex is not None and (zc_ex[0] - cx) ** 2 + (zc_ex[1] - cy) ** 2 <= r2n)
                elif isinstance(iv[0], Fr):
                    elo, ehi = eiv if (eiv is not None and isinstance(eiv[0], Fr)) else iv
                    zr = _to_exact_real(z)
                    ok = (zr is not None and elo <= zr <= ehi)
                elif isinstance(iv[0], _ExactComplex):
                    if eiv is not None and not isinstance(eiv[0], Fr):
                        (cx, cy), r2n = eiv
                    else:
                        cx, cy = iv[0].real, iv[0].imag
                        r2n = Fr(iv[1]) ** 2
                    zc_ex = _to_exact_complex(z)
                    ok = (zc_ex is not None and (zc_ex[0] - cx) ** 2 + (zc_ex[1] - cy) ** 2 <= r2n)
                elif isinstance(iv[0], complex):
                    zc_ex = _to_exact_complex(z)
                    if zc_ex is None:
                        ok = False
                    elif z_is_exact:
                        c, r = iv
                        r_fr = Fr(r) if math.isfinite(r) else None
                        ok = (r_fr is not None and (zc_ex[0] - Fr(c.real)) ** 2 + (zc_ex[1] - Fr(c.imag)) ** 2 <= r_fr * r_fr)
                    else:
                        c, r = iv
                        r_acc = _complex_accept_radius_f64(c, r)
                        if not math.isfinite(r_acc):
                            ok = False
                        else:
                            r_acc_fr = Fr(r_acc)
                            ok = ((zc_ex[0] - Fr(c.real)) ** 2 + (zc_ex[1] - Fr(c.imag)) ** 2 <= r_acc_fr * r_acc_fr)
                else:
                    zr = _to_exact_real(z)
                    if zr is None:
                        ok = False
                    elif z_is_exact:
                        lo, hi = iv
                        ok = (math.isfinite(lo) and math.isfinite(hi) and Fr(lo) <= zr <= Fr(hi))
                    else:
                        lo, hi = iv
                        lo_pad_f = float(np.nextafter(lo, -np.inf))
                        hi_pad_f = float(np.nextafter(hi, np.inf))
                        if not (math.isfinite(lo_pad_f) and math.isfinite(hi_pad_f)):
                            ok = False
                        else:
                            ok = (Fr(lo_pad_f) <= zr <= Fr(hi_pad_f))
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

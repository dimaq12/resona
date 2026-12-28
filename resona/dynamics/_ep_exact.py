"""Zero-bit-loss exact algebraic Exceptional Point (EP_q) and Diagonalizable Point (DP_q) atlas.

Given a linear matrix pencil ``A(mu) = A0 + mu * A1`` over exact rationals ``Q`` (or Gaussian
rationals ``Q(i)``), locates and classifies EVERY finite eigenvalue collision ``(mu*, lambda*)``
with zero floating-point precision loss:

1. Exact bivariate characteristic polynomial ``P(lambda, mu) = det(lambda I - (A0 + mu A1))``
   and discriminant ``Delta(mu) = Res_lambda(P, dP/dlambda)`` via integer-scaled Faddeev-LeVerrier
   and polynomial remainder resultant interpolation, verified at independent check nodes.
2. Exact Yun square-free decomposition ``Delta(mu) = c * prod_{m>=1} f_m(mu)^m``.
3. Exact irreducible factorization over ``Q[mu]`` (combining high-precision stdlib ``Decimal``
   Aberth-Ehrlich root recombination with Gauss-Lemma denominator ``lc(F)`` and exact rational
   division ``pdivmod`` remainder ``== 0`` certification).
4. Exact Jordan/Weyr nullity profile ``nu_k = n - rank((A(mu*) - lambda* I)^k)`` and Arnold
   transversality jet ``dP/dmu(lambda*, mu*)`` in the exact quotient field ``K = Q[mu]/(h(mu))``
   (and dynamic D5 tower extension ``L = K[lambda]/(w(lambda))`` when needed), separating
   ``EP_q`` (single Jordan block of size ``q``), ``DP_q`` (semisimple crossing), and ``mixed_EP``
   even when ``EP_3`` and ``DP_2`` share identical double roots in ``Delta(mu)``.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
import itertools
import math
from typing import Any

import numpy as np

from .._core.errors import InvalidArgument, NonFiniteInput, PrecisionLoss, ShapeError, UnsupportedType
from ._records import ExactEPAtlasResult, ExactEPCertificate, ExactEPPoint

__all__ = ["exceptional_points_exact"]


# ==============================================================================
# Gaussian rational field Q(i) for exact complex inputs
# ==============================================================================
def _canon_fraction(q: Fraction) -> Fraction:
    """Ensure Fraction numerator and denominator are unbound Python ints (never narrow NumPy ints)."""
    if type(q.numerator) is int and type(q.denominator) is int:
        return q
    return Fraction(int(q.numerator), int(q.denominator))


class _GaussQ:
    """Exact Gaussian rational re + im * i with re, im in Q."""

    __slots__ = ("re", "im")

    def __init__(self, re: Fraction | int = 0, im: Fraction | int = 0):
        self.re = _canon_fraction(re) if isinstance(re, Fraction) else Fraction(int(re), 1) if isinstance(re, (int, np.integer)) else Fraction(re)
        self.im = _canon_fraction(im) if isinstance(im, Fraction) else Fraction(int(im), 1) if isinstance(im, (int, np.integer)) else Fraction(im)

    @classmethod
    def _coerce(cls, other: Any) -> "_GaussQ":
        if isinstance(other, _GaussQ):
            return other
        if isinstance(other, (int, Fraction)):
            return cls(other, Fraction(0))
        raise TypeError(f"Cannot coerce {type(other)!r} to _GaussQ")

    def __add__(self, other: Any) -> "_GaussQ":
        o = self._coerce(other)
        return _GaussQ(self.re + o.re, self.im + o.im)

    __radd__ = __add__

    def __sub__(self, other: Any) -> "_GaussQ":
        o = self._coerce(other)
        return _GaussQ(self.re - o.re, self.im - o.im)

    def __rsub__(self, other: Any) -> "_GaussQ":
        o = self._coerce(other)
        return _GaussQ(o.re - self.re, o.im - self.im)

    def __neg__(self) -> "_GaussQ":
        return _GaussQ(-self.re, -self.im)

    def __mul__(self, other: Any) -> "_GaussQ":
        if isinstance(other, (int, Fraction)):
            f = other if isinstance(other, Fraction) else Fraction(other)
            return _GaussQ(self.re * f, self.im * f)
        o = self._coerce(other)
        return _GaussQ(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    __rmul__ = __mul__

    def conj(self) -> "_GaussQ":
        return _GaussQ(self.re, -self.im)

    def norm_sq(self) -> Fraction:
        return self.re * self.re + self.im * self.im

    def __truediv__(self, other: Any) -> "_GaussQ":
        if isinstance(other, (int, Fraction)):
            f = other if isinstance(other, Fraction) else Fraction(other)
            if f == 0:
                raise ZeroDivisionError("division by zero in Q(i)")
            return _GaussQ(self.re / f, self.im / f)
        o = self._coerce(other)
        ns = o.norm_sq()
        if ns == 0:
            raise ZeroDivisionError("division by zero in Q(i)")
        num = self * o.conj()
        return _GaussQ(num.re / ns, num.im / ns)

    def __rtruediv__(self, other: Any) -> "_GaussQ":
        return self._coerce(other) / self

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, _GaussQ):
            return self.re == other.re and self.im == other.im
        if isinstance(other, (int, Fraction)):
            return self.im == 0 and self.re == other
        return False

    def __bool__(self) -> bool:
        return not (self.re == 0 and self.im == 0)

    def __repr__(self) -> str:
        if self.im == 0:
            return str(self.re)
        if self.re == 0:
            if self.im == 1:
                return "i"
            if self.im == -1:
                return "-i"
            return f"({self.im})*i" if self.im.denominator != 1 else f"{self.im}*i"
        sgn = " + " if self.im > 0 else " - "
        aim = abs(self.im)
        im_s = "i" if aim == 1 else (f"({aim})*i" if aim.denominator != 1 else f"{aim}*i")
        return f"{self.re}{sgn}{im_s}"


# ==============================================================================
# Exact input parsing & validation
# ==============================================================================
def _longdouble_to_fraction(val: np.longdouble) -> Fraction:
    """Losslessly convert a finite np.longdouble to an exact Fraction without intermediate float64 cast."""
    if not np.isfinite(val):
        raise NonFiniteInput("exceptional_points_exact received NaN or infinite entry")
    if val == 0:
        return Fraction(0, 1)
    bits = int(np.finfo(np.longdouble).nmant) + 1
    mant, exp = np.frexp(val)
    scaled = np.ldexp(mant, bits)
    num = int(scaled)
    e = int(exp)
    if np.ldexp(np.longdouble(num), e - bits) != val:
        if hasattr(val, "as_integer_ratio"):
            nr, dr = val.as_integer_ratio()
            return Fraction(int(nr), int(dr))
        raise PrecisionLoss("exceptional_points_exact could not convert longdouble entry losslessly")
    return Fraction(num << (e - bits), 1) if e >= bits else Fraction(num, 1 << (bits - e))


def _to_exact_scalar(val: Any) -> tuple[Fraction, Fraction]:
    """Convert a scalar entry to an exact (re, im) pair of Fractions, validating type & finiteness."""
    if isinstance(val, (bool, np.bool_)):
        raise UnsupportedType("exceptional_points_exact does not accept boolean entries")
    if isinstance(val, Fraction):
        return _canon_fraction(val), Fraction(0, 1)
    if isinstance(val, _GaussQ):
        return _canon_fraction(val.re), _canon_fraction(val.im)
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val), 1), Fraction(0, 1)
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise NonFiniteInput("exceptional_points_exact received non-finite Decimal entry")
        return Fraction(val), Fraction(0, 1)
    if isinstance(val, np.longdouble):
        return _longdouble_to_fraction(val), Fraction(0, 1)
    if isinstance(val, np.clongdouble):
        return (
            _longdouble_to_fraction(np.longdouble(val.real)),
            _longdouble_to_fraction(np.longdouble(val.imag)),
        )
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            raise NonFiniteInput("exceptional_points_exact received NaN or infinite entry")
        nr, dr = fv.as_integer_ratio()
        return Fraction(int(nr), int(dr)), Fraction(0, 1)
    if isinstance(val, (complex, np.complexfloating)):
        re_f = float(np.real(val))
        im_f = float(np.imag(val))
        if not (math.isfinite(re_f) and math.isfinite(im_f)):
            raise NonFiniteInput("exceptional_points_exact received NaN or infinite complex entry")
        nr, dr = re_f.as_integer_ratio()
        ni, di = im_f.as_integer_ratio()
        return Fraction(int(nr), int(dr)), Fraction(int(ni), int(di))
    if isinstance(val, str):
        try:
            return Fraction(val.strip()), Fraction(0, 1)
        except Exception as exc:
            raise UnsupportedType(f"exceptional_points_exact cannot parse rational string {val!r}") from exc
    raise UnsupportedType(f"exceptional_points_exact does not support entry of type {type(val).__name__}")


def _extract_2d_rows(M: Any, name: str) -> list[list[Any]]:
    if M is None or callable(M) or isinstance(M, (str, bytes)):
        raise UnsupportedType(f"exceptional_points_exact: {name} must be a 2D square matrix")
    if hasattr(M, "toarray"):
        M = M.toarray()
    if isinstance(M, np.ndarray):
        if M.ndim != 2:
            raise ShapeError(f"exceptional_points_exact: {name} must be 2D, got shape {M.shape}")
        if M.dtype == np.bool_:
            raise UnsupportedType(f"exceptional_points_exact: {name} cannot have boolean dtype")
        rows_n, cols_n = M.shape
        return [[M[i, j] for j in range(cols_n)] for i in range(rows_n)]
    if not isinstance(M, (list, tuple)):
        arr = np.asarray(M)
        if arr.ndim != 2:
            raise ShapeError(f"exceptional_points_exact: {name} must be 2D, got ndim={arr.ndim}")
        rows_n, cols_n = arr.shape
        return [[arr[i, j] for j in range(cols_n)] for i in range(rows_n)]
    if len(M) == 0:
        raise ShapeError(f"exceptional_points_exact: {name} must have dimension n >= 2, got empty")
    rows = []
    ncols = None
    for row in M:
        if not isinstance(row, (list, tuple, np.ndarray)) or isinstance(row, (str, bytes)):
            raise ShapeError(f"exceptional_points_exact: {name} must be a 2D matrix")
        r_list = list(row) if not isinstance(row, np.ndarray) else [
            row[j] for j in range(row.shape[0])
        ] if row.ndim == 1 else None
        if r_list is None:
            raise ShapeError(f"exceptional_points_exact: {name} must be a 2D matrix")
        if ncols is None:
            ncols = len(r_list)
        elif len(r_list) != ncols:
            raise ShapeError(f"exceptional_points_exact: {name} has ragged rows")
        rows.append(r_list)
    return rows


def _parse_exact_matrices(A0: Any, A1: Any):
    r0 = _extract_2d_rows(A0, "A0")
    r1 = _extract_2d_rows(A1, "A1")
    n0, m0 = len(r0), len(r0[0]) if r0 else 0
    n1, m1 = len(r1), len(r1[0]) if r1 else 0
    if n0 != m0 or n1 != m1 or n0 != n1:
        raise ShapeError(
            f"exceptional_points_exact requires square matrices of identical shape, got ({n0}, {m0}) and ({n1}, {m1})"
        )
    if n0 < 2:
        raise ShapeError(f"exceptional_points_exact requires matrix dimension n >= 2, got n={n0}")

    parsed0 = [[_to_exact_scalar(r0[i][j]) for j in range(n0)] for i in range(n0)]
    parsed1 = [[_to_exact_scalar(r1[i][j]) for j in range(n0)] for i in range(n0)]
    has_imag = any(
        parsed0[i][j][1] != 0 or parsed1[i][j][1] != 0
        for i in range(n0)
        for j in range(n0)
    )
    if not has_imag:
        M0 = [[parsed0[i][j][0] for j in range(n0)] for i in range(n0)]
        M1 = [[parsed1[i][j][0] for j in range(n0)] for i in range(n0)]
        return M0, M1, False
    M0 = [[_GaussQ(parsed0[i][j][0], parsed0[i][j][1]) for j in range(n0)] for i in range(n0)]
    M1 = [[_GaussQ(parsed1[i][j][0], parsed1[i][j][1]) for j in range(n0)] for i in range(n0)]
    return M0, M1, True


# ==============================================================================
# Generic polynomial arithmetic over any exact field F (lists low -> high)
# ==============================================================================
def _ptrim(p: list[Any], zero: Any) -> list[Any]:
    out = list(p)
    while len(out) > 1 and out[-1] == zero:
        out.pop()
    return out if out else [zero]


def _pis_zero(p: list[Any], zero: Any) -> bool:
    return len(p) == 1 and p[0] == zero


def _padd(a: list[Any], b: list[Any], zero: Any) -> list[Any]:
    m = max(len(a), len(b))
    out = [(a[i] if i < len(a) else zero) + (b[i] if i < len(b) else zero) for i in range(m)]
    return _ptrim(out, zero)


def _psub(a: list[Any], b: list[Any], zero: Any) -> list[Any]:
    m = max(len(a), len(b))
    out = [(a[i] if i < len(a) else zero) - (b[i] if i < len(b) else zero) for i in range(m)]
    return _ptrim(out, zero)


def _pmul(a: list[Any], b: list[Any], zero: Any) -> list[Any]:
    a = _ptrim(a, zero)
    b = _ptrim(b, zero)
    if _pis_zero(a, zero) or _pis_zero(b, zero):
        return [zero]
    out = [zero] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai != zero:
            for j, bj in enumerate(b):
                if bj != zero:
                    out[i + j] = out[i + j] + ai * bj
    return _ptrim(out, zero)


def _pdivmod(a: list[Any], b: list[Any], zero: Any) -> tuple[list[Any], list[Any]]:
    r = _ptrim(a, zero)
    b = _ptrim(b, zero)
    if _pis_zero(b, zero):
        raise ZeroDivisionError("polynomial division by zero")
    db = len(b) - 1
    if _pis_zero(r, zero) or len(r) - 1 < db:
        return [zero], r
    q = [zero] * (len(r) - db)
    inv_lcb = b[-1]
    while not _pis_zero(r, zero) and len(r) - 1 >= db:
        sh = len(r) - 1 - db
        coef = r[-1] / inv_lcb
        q[sh] = coef
        # Force the leading term to exact zero and trim
        new_len = len(r) - 1
        if new_len == 0:
            r = [zero]
            break
        nr = r[:new_len]
        for j in range(db):
            bj = b[j]
            if bj != zero:
                nr[sh + j] = nr[sh + j] - coef * bj
        r = _ptrim(nr, zero)
    return _ptrim(q, zero), r


def _pgcd(a: list[Any], b: list[Any], zero: Any) -> list[Any]:
    a = _ptrim(a, zero)
    b = _ptrim(b, zero)
    while not _pis_zero(b, zero):
        _, r = _pdivmod(a, b, zero)
        a, b = b, r
    if _pis_zero(a, zero):
        return [zero]
    lc = a[-1]
    return [c / lc for c in a]


def _pxgcd(a: list[Any], b: list[Any], zero: Any, one: Any) -> tuple[list[Any], list[Any], list[Any]]:
    """Extended Euclidean algorithm over field F: returns monic g and (s, t) with s*a + t*b == g."""
    r0, r1 = _ptrim(a, zero), _ptrim(b, zero)
    s0, s1 = [one], [zero]
    t0, t1 = [zero], [one]
    while not _pis_zero(r1, zero):
        q, r2 = _pdivmod(r0, r1, zero)
        r0, r1 = r1, r2
        s0, s1 = s1, _psub(s0, _pmul(q, s1, zero), zero)
        t0, t1 = t1, _psub(t0, _pmul(q, t1, zero), zero)
    if _pis_zero(r0, zero):
        return [zero], [zero], [zero]
    lc = r0[-1]
    return [c / lc for c in r0], [c / lc for c in s0], [c / lc for c in t0]


def _pderiv(a: list[Any], zero: Any) -> list[Any]:
    if len(a) <= 1:
        return [zero]
    return _ptrim([a[i] * i for i in range(1, len(a))], zero)


def _peval(p: list[Any], x: Any, zero: Any) -> Any:
    acc = zero
    for c in reversed(p):
        acc = acc * x + c
    return acc


def _ppow(p: list[Any], exp: int, zero: Any, one: Any) -> list[Any]:
    res = [one]
    base = _ptrim(p, zero)
    e = exp
    while e > 0:
        if e & 1:
            res = _pmul(res, base, zero)
        e >>= 1
        if e > 0:
            base = _pmul(base, base, zero)
    return res


def _presultant(a: list[Any], b: list[Any], zero: Any, one: Any) -> Any:
    """Exact Sylvester resultant Res(a, b) over field F via Euclidean remainder sequence."""
    a = _ptrim(a, zero)
    b = _ptrim(b, zero)
    if _pis_zero(a, zero) or _pis_zero(b, zero):
        return zero
    res = one
    while True:
        da = len(a) - 1
        db = len(b) - 1
        if db == 0:
            # b is nonzero constant b[0]
            c = b[0]
            for _ in range(da):
                res = res * c
            return res
        _, r = _pdivmod(a, b, zero)
        if _pis_zero(r, zero):
            return zero
        dr = len(r) - 1
        if (da * db) & 1:
            res = -res
        lcb = b[-1]
        for _ in range(da - dr):
            res = res * lcb
        a, b = b, r


def _yun_sqf(p: list[Any], zero: Any) -> list[tuple[list[Any], int]]:
    """Exact Yun square-free decomposition over char-0 field F: returns [(monic_f_m, m), ...]."""
    p = _ptrim(p, zero)
    if len(p) <= 1:
        return []
    lc = p[-1]
    pm = [c / lc for c in p]
    dp = _pderiv(pm, zero)
    g = _pgcd(pm, dp, zero)
    w, _ = _pdivmod(pm, g, zero)
    out: list[tuple[list[Any], int]] = []
    m = 1
    while len(w) > 1:
        y = _pgcd(w, g, zero)
        z, _ = _pdivmod(w, y, zero)
        if len(z) > 1:
            lcz = z[-1]
            out.append(([c / lcz for c in z], m))
        m += 1
        w = y
        g, _ = _pdivmod(g, y, zero)
    return out


def _lagrange_interp(xs: list[Any], ys: list[Any], zero: Any, one: Any) -> list[Any]:
    """Exact Lagrange interpolation of (xs[i], ys[i]) over field F."""
    m = len(xs)
    # Build master product M(x) = prod_j (x - xs[j])
    master = [one]
    for xj in xs:
        master = _pmul(master, [-xj, one], zero)
    coef = [zero] * m
    for i in range(m):
        if ys[i] == zero:
            continue
        basis, _ = _pdivmod(master, [-xs[i], one], zero)
        den = one
        xi = xs[i]
        for j in range(m):
            if j != i:
                den = den * (xi - xs[j])
        scale = ys[i] / den
        for k, bk in enumerate(basis):
            coef[k] = coef[k] + scale * bk
    return _ptrim(coef, zero)


# ==============================================================================
# Fast exact Faddeev-LeVerrier characteristic polynomial at rational nodes
# ==============================================================================
def _charpoly_q_fast(M: list[list[Fraction]]) -> list[Fraction]:
    """Exact monic det(lambda I - M) over Q via denominator-cleared integer Faddeev-LeVerrier."""
    n = len(M)
    lcm_den = 1
    for i in range(n):
        for j in range(n):
            d = M[i][j].denominator
            if d != 1:
                lcm_den = (lcm_den * d) // math.gcd(lcm_den, d)
    A = [[int(M[i][j].numerator) * (lcm_den // M[i][j].denominator) for j in range(n)] for i in range(n)]
    c_int = [0] * (n + 1)
    c_int[n] = 1
    Mk = [[0] * n for _ in range(n)]
    for k in range(1, n + 1):
        if k == 1:
            Mk = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
        else:
            prev_c = c_int[n - k + 1]
            AM_prev = [
                [sum(A[i][t] * Mk[t][j] for t in range(n)) + (prev_c if i == j else 0) for j in range(n)]
                for i in range(n)
            ]
            Mk = AM_prev
        # tr(A * Mk)
        tr = 0
        for i in range(n):
            Ai = A[i]
            tr += sum(Ai[t] * Mk[t][i] for t in range(n))
        q, rem = divmod(-tr, k)
        if rem != 0:
            raise PrecisionLoss("Exact integer Faddeev-LeVerrier division was non-integral")
        c_int[n - k] = q
    if lcm_den == 1:
        return [Fraction(c_int[j]) for j in range(n + 1)]
    return [Fraction(c_int[j], lcm_den ** (n - j)) for j in range(n + 1)]


def _charpoly_field(M: list[list[Any]], zero: Any, one: Any) -> list[Any]:
    """Exact monic det(lambda I - M) over any exact field F."""
    n = len(M)
    c = [zero] * (n + 1)
    c[n] = one
    Mk = [[one if i == j else zero for j in range(n)] for i in range(n)]
    for k in range(1, n + 1):
        if k > 1:
            prev_c = c[n - k + 1]
            Mk = [
                [
                    sum((M[i][t] * Mk[t][j] for t in range(n)), zero) + (prev_c if i == j else zero)
                    for j in range(n)
                ]
                for i in range(n)
            ]
        tr = zero
        for i in range(n):
            for t in range(n):
                tr = tr + M[i][t] * Mk[t][i]
        c[n - k] = (-tr) / k
    return c


# ==============================================================================
# High-precision stdlib Decimal Aberth-Ehrlich & Exact Q[mu] Factorization
# ==============================================================================
def _primitive_z_poly(f: list[Fraction]) -> tuple[list[int], int]:
    """Convert monic Q[x] polynomial f to primitive Z[x] polynomial F with lc(F) = F[-1] > 0."""
    lcm_d = 1
    for c in f:
        d = c.denominator
        if d != 1:
            lcm_d = (lcm_d * d) // math.gcd(lcm_d, d)
    ints = [int(c.numerator) * (lcm_d // c.denominator) for c in f]
    g = 0
    for v in ints:
        g = math.gcd(g, abs(v))
    if g > 1:
        ints = [v // g for v in ints]
    if ints[-1] < 0:
        ints = [-v for v in ints]
    return ints, ints[-1]


def _cdec_add(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    return a[0] + b[0], a[1] + b[1]


def _cdec_sub(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    return a[0] - b[0], a[1] - b[1]


def _cdec_mul(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def _cdec_div(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    denom = b[0] * b[0] + b[1] * b[1]
    if denom == 0:
        return Decimal(0), Decimal(0)
    return (a[0] * b[0] + a[1] * b[1]) / denom, (a[1] * b[0] - a[0] * b[1]) / denom


def _cdec_abs2(a: tuple[Decimal, Decimal]) -> Decimal:
    return a[0] * a[0] + a[1] * a[1]


def _frac_to_dec(q: Fraction) -> Decimal:
    return Decimal(q.numerator) / Decimal(q.denominator)


def _aberth_roots_decimal(
    coeffs: list[Fraction | _GaussQ],
    prec_digits: int = 80,
) -> list[tuple[Decimal, Decimal]]:
    """High-precision Aberth-Ehrlich solver for a monic square-free polynomial over Q or Q(i)."""
    d = len(coeffs) - 1
    if d <= 0:
        return []
    with localcontext() as ctx:
        ctx.prec = prec_digits
        zero_d = Decimal(0)
        one_d = Decimal(1)
        lc = coeffs[-1]
        norm_c: list[tuple[Decimal, Decimal]] = []
        for c in coeffs:
            cn = c / lc
            if isinstance(cn, _GaussQ):
                norm_c.append((_frac_to_dec(cn.re), _frac_to_dec(cn.im)))
            else:
                norm_c.append((_frac_to_dec(cn), zero_d))
        if d == 1:
            return [(-norm_c[0][0], -norm_c[0][1])]

        # Cauchy radius estimate for asymmetric non-colliding initial ring
        rad = 1.0
        for j in range(d):
            mag = math.hypot(float(norm_c[j][0]), float(norm_c[j][1]))
            if mag > 0.0:
                rad = max(rad, 1.0 + mag ** (1.0 / (d - j)))
        z: list[tuple[Decimal, Decimal]] = []
        golden = 2.39996322972865332
        for k in range(d):
            rk = rad * (0.85 + 0.31 * (((7 * k + 3) % 13) / 13.0))
            th = golden * k + 0.3141592653589793
            z.append((Decimal.from_float(rk * math.cos(th)), Decimal.from_float(rk * math.sin(th))))

        tol_sq = Decimal(10) ** (-(2 * (prec_digits - 12)))
        for _ in range(180):
            max_step_sq = zero_d
            new_z: list[tuple[Decimal, Decimal]] = []
            for i in range(d):
                zi = z[i]
                # Horner for p(zi) and p'(zi)
                pval = (one_d, zero_d)
                dpval = (zero_d, zero_d)
                for j in range(d - 1, -1, -1):
                    dpval = _cdec_add(_cdec_mul(dpval, zi), pval)
                    pval = _cdec_add(_cdec_mul(pval, zi), norm_c[j])
                if _cdec_abs2(pval) == zero_d:
                    new_z.append(zi)
                    continue
                if _cdec_abs2(dpval) == zero_d:
                    # Tiny asymmetric perturbation if derivative happens to vanish at guess
                    new_z.append((zi[0] + Decimal("1e-7"), zi[1] + Decimal("1.3e-7")))
                    max_step_sq = one_d
                    continue
                w_newton = _cdec_div(pval, dpval)
                s_rep = (zero_d, zero_d)
                for j in range(d):
                    if j != i:
                        diff = _cdec_sub(zi, z[j])
                        if _cdec_abs2(diff) > zero_d:
                            s_rep = _cdec_add(s_rep, _cdec_div((one_d, zero_d), diff))
                denom_ab = _cdec_sub((one_d, zero_d), _cdec_mul(w_newton, s_rep))
                step = _cdec_div(w_newton, denom_ab) if _cdec_abs2(denom_ab) > zero_d else w_newton
                zi_next = _cdec_sub(zi, step)
                new_z.append(zi_next)
                step_sq = _cdec_abs2(step)
                if step_sq > max_step_sq:
                    max_step_sq = step_sq
            z = new_z
            if max_step_sq <= tol_sq:
                break
        return z


def _round_dec_to_int(val: Decimal) -> tuple[int, Decimal]:
    """Return nearest integer n and residual |val - n|."""
    n = int(val.to_integral_value(rounding="ROUND_HALF_EVEN"))
    return n, abs(val - Decimal(n))


def _factor_monic_sqf_q(f: list[Fraction]) -> list[list[Fraction]]:
    """Exact factorization of a monic square-free polynomial f in Q[x] into monic irreducibles."""
    F0 = Fraction(0)
    F1 = Fraction(1)
    g = _ptrim(f, F0)
    deg = len(g) - 1
    if deg <= 0:
        return []
    if deg == 1:
        return [g]

    factors: list[list[Fraction]] = []

    # Fast check for x == 0 root
    if g[0] == F0:
        factors.append([F0, F1])
        g = g[1:]
        deg -= 1
        if deg == 1:
            factors.append(g)
            return factors

    prim_z, Fd = _primitive_z_poly(g)
    max_bits = max(abs(v).bit_length() for v in prim_z) + Fd.bit_length()
    prec_digits = max(80, int(max_bits * 0.5) + 56)

    with localcontext() as ctx:
        ctx.prec = prec_digits
        roots = _aberth_roots_decimal(g, prec_digits=prec_digits)
        imag_thresh = Decimal(10) ** (-(prec_digits // 3))
        int_thresh = Decimal(10) ** (-14)
        Fd_dec = Decimal(Fd)

        # 1) Extract all exact rational linear roots (deg == 1)
        rem_roots: list[tuple[Decimal, Decimal]] = []
        for zr, zi in roots:
            if abs(zi) <= imag_thresh:
                num_i, err_i = _round_dec_to_int(Fd_dec * zr)
                if err_i <= int_thresh:
                    cand = Fraction(num_i, Fd)
                    if _peval(g, cand, F0) == F0:
                        factors.append([-cand, F1])
                        g, _ = _pdivmod(g, [-cand, F1], F0)
                        prim_z, Fd = _primitive_z_poly(g)
                        Fd_dec = Decimal(Fd)
                        continue
            rem_roots.append((zr, zi))

        deg = len(g) - 1
        if deg <= 0:
            return factors
        if deg == 1:
            factors.append(g)
            return factors
        if deg <= 3:
            # No linear roots remain, so degree 2 or 3 is automatically irreducible over Q!
            factors.append(g)
            return factors

        # 2) Group remaining roots into atomic real pieces: single real roots & conjugate pairs
        # Each atom is stored as (deg_atom, dec_poly_coeffs_low_to_high_real)
        used = [False] * len(rem_roots)
        atoms: list[tuple[int, list[Decimal]]] = []
        for i, (zr, zi) in enumerate(rem_roots):
            if used[i]:
                continue
            if abs(zi) <= imag_thresh:
                used[i] = True
                atoms.append((1, [-zr, Decimal(1)]))
            else:
                # Find closest conjugate partner
                best_j = -1
                best_dist = None
                for j in range(i + 1, len(rem_roots)):
                    if not used[j]:
                        jr, ji = rem_roots[j]
                        dist = abs(zr - jr) + abs(zi + ji)
                        if best_dist is None or dist < best_dist:
                            best_dist = dist
                            best_j = j
                if best_j >= 0 and best_dist is not None and best_dist <= Decimal(10) ** (-10):
                    used[i] = True
                    used[best_j] = True
                    jr, ji = rem_roots[best_j]
                    # (x - z)(x - conj(z)) = x^2 - (zr + jr) x + (zr*jr - zi*ji)
                    c1 = -(zr + jr)
                    c0 = zr * jr - zi * ji
                    atoms.append((2, [c0, c1, Decimal(1)]))
                else:
                    used[i] = True
                    atoms.append((1, [-zr, Decimal(1)]))

        def _dec_pmul(p1: list[Decimal], p2: list[Decimal]) -> list[Decimal]:
            out_d = [Decimal(0)] * (len(p1) + len(p2) - 1)
            for ia, va in enumerate(p1):
                for ib, vb in enumerate(p2):
                    out_d[ia + ib] += va * vb
            return out_d

        # 3) Exact subset recombination up to floor(deg(g) / 2), certified by pdivmod remainder == 0
        target_s = 2
        while target_s <= (len(g) - 1) // 2 and len(atoms) >= 2:
            found = False
            n_atoms = len(atoms)
            # Enumerate subsets of atoms whose degrees sum to target_s
            for r_cnt in range(1, min(target_s, n_atoms) + 1):
                for idxs in itertools.combinations(range(n_atoms), r_cnt):
                    if sum(atoms[idx][0] for idx in idxs) != target_s:
                        continue
                    # Fast O(1) constant-term filter via Gauss Lemma denominator Fd
                    c0_prod = Decimal(1)
                    for idx in idxs:
                        c0_prod *= atoms[idx][1][0]
                    n0, err0 = _round_dec_to_int(Fd_dec * c0_prod)
                    if err0 > int_thresh:
                        continue
                    # Full decimal polynomial product
                    cand_dec = [Decimal(1)]
                    for idx in idxs:
                        cand_dec = _dec_pmul(cand_dec, atoms[idx][1])
                    cand_q: list[Fraction] = []
                    ok = True
                    for cd in cand_dec[:-1]:
                        ni, erri = _round_dec_to_int(Fd_dec * cd)
                        if erri > int_thresh:
                            ok = False
                            break
                        cand_q.append(Fraction(ni, Fd))
                    if not ok:
                        continue
                    cand_q.append(F1)
                    q_div, r_div = _pdivmod(g, cand_q, F0)
                    if _pis_zero(r_div, F0):
                        factors.append(cand_q)
                        g = q_div
                        prim_z, Fd = _primitive_z_poly(g)
                        Fd_dec = Decimal(Fd)
                        idx_set = set(idxs)
                        atoms = [at for k_at, at in enumerate(atoms) if k_at not in idx_set]
                        found = True
                        break
                if found:
                    break
            if not found:
                target_s += 1

        if len(g) > 1:
            factors.append(g)

    # Sort irreducible factors deterministically by (degree, coefficients)
    factors.sort(key=lambda poly: (len(poly), tuple(poly)))
    return factors


def _factor_monic_sqf_gaussq(f: list[_GaussQ]) -> list[list[_GaussQ]]:
    """Exact factorization of a monic square-free polynomial f in Q(i)[x] into monic irreducibles."""
    G0 = _GaussQ(0, 0)
    G1 = _GaussQ(1, 0)
    g = _ptrim(f, G0)
    deg = len(g) - 1
    if deg <= 0:
        return []
    if deg == 1:
        return [g]

    # Clear Gaussian denominators: LCM of all rational denominators in real and imag parts
    def _gauss_denom_and_bits(poly: list[_GaussQ]) -> tuple[int, int]:
        # Norm N(poly) = poly * conj(poly) lies in Q[x]; primitive Z[x] leading coeff bounds denom
        p_conj = [_GaussQ(c.re, -c.im) for c in poly]
        norm_g = _pmul(poly, p_conj, G0)
        norm_q = [c.re for c in norm_g]
        prim_n, fd_norm = _primitive_z_poly(norm_q)
        bits_n = max(abs(v).bit_length() for v in prim_n) + fd_norm.bit_length()
        return fd_norm, bits_n

    Fd, bits_g = _gauss_denom_and_bits(g)
    prec_digits = max(80, int(bits_g * 0.5) + 60)
    factors: list[list[_GaussQ]] = []

    with localcontext() as ctx:
        ctx.prec = prec_digits
        roots = _aberth_roots_decimal(g, prec_digits=prec_digits)
        Fd_dec = Decimal(Fd)
        int_thresh = Decimal(10) ** (-12)

        def _cdec_pmul(
            p1: list[tuple[Decimal, Decimal]],
            p2: list[tuple[Decimal, Decimal]],
        ) -> list[tuple[Decimal, Decimal]]:
            out_c = [(Decimal(0), Decimal(0))] * (len(p1) + len(p2) - 1)
            for ia, va in enumerate(p1):
                for ib, vb in enumerate(p2):
                    out_c[ia + ib] = _cdec_add(out_c[ia + ib], _cdec_mul(va, vb))
            return out_c

        rem_roots = list(roots)
        s = 1
        while s <= (len(g) - 1) // 2 and len(rem_roots) >= s:
            found = False
            for idxs in itertools.combinations(range(len(rem_roots)), s):
                # Constant term check
                c0 = (Decimal(1), Decimal(0))
                for idx in idxs:
                    zr, zi = rem_roots[idx]
                    c0 = _cdec_mul(c0, (-zr, -zi))
                nr0, er0 = _round_dec_to_int(Fd_dec * c0[0])
                ni0, ei0 = _round_dec_to_int(Fd_dec * c0[1])
                if er0 > int_thresh or ei0 > int_thresh:
                    continue
                cand_dec = [(Decimal(1), Decimal(0))]
                for idx in idxs:
                    zr, zi = rem_roots[idx]
                    cand_dec = _cdec_pmul(cand_dec, [(-zr, -zi), (Decimal(1), Decimal(0))])
                cand_g: list[_GaussQ] = []
                ok = True
                for cr, ci in cand_dec[:-1]:
                    nr, er = _round_dec_to_int(Fd_dec * cr)
                    ni, ei = _round_dec_to_int(Fd_dec * ci)
                    if er > int_thresh or ei > int_thresh:
                        ok = False
                        break
                    cand_g.append(_GaussQ(Fraction(nr, Fd), Fraction(ni, Fd)))
                if not ok:
                    continue
                cand_g.append(G1)
                q_div, r_div = _pdivmod(g, cand_g, G0)
                if _pis_zero(r_div, G0):
                    factors.append(cand_g)
                    g = q_div
                    Fd, _ = _gauss_denom_and_bits(g)
                    Fd_dec = Decimal(Fd)
                    idx_set = set(idxs)
                    rem_roots = [rt for k_rt, rt in enumerate(rem_roots) if k_rt not in idx_set]
                    found = True
                    break
            if not found:
                s += 1
        if len(g) > 1:
            factors.append(g)

    return factors


# ==============================================================================
# Exact Quotient Field K = F[x] / (mod_poly(x)) with Dynamic D5 Splitting
# ==============================================================================
class _ZeroDivisorSplit(Exception):
    """Raised during dynamic D5 evaluation when xgcd uncovers an exact factor of mod_poly."""

    def __init__(self, factor: list[Any]):
        super().__init__("Zero divisor split")
        self.factor = factor


class _QuotField:
    """Arithmetic context for K = F[x] / (mod_poly(x)) over base field F."""

    def __init__(self, mod_poly: list[Any], base_zero: Any, base_one: Any):
        self.mod_poly = mod_poly
        self.deg = len(mod_poly) - 1
        self.base_zero = base_zero
        self.base_one = base_one
        self.zero = _QuotElem(self, [base_zero])
        self.one = _QuotElem(self, [base_one])
        if self.deg == 1:
            self.gen = _QuotElem(self, [-mod_poly[0]])
        else:
            self.gen = _QuotElem(self, [base_zero, base_one])

    def elem(self, coeffs: list[Any]) -> "_QuotElem":
        c = _ptrim(coeffs, self.base_zero)
        if len(c) - 1 >= self.deg:
            _, c = _pdivmod(c, self.mod_poly, self.base_zero)
        return _QuotElem(self, c)

    def from_base(self, val: Any) -> "_QuotElem":
        return _QuotElem(self, [val])


class _QuotElem:
    """Element of _QuotField represented by reduced polynomial coefficients low -> high."""

    __slots__ = ("ctx", "c")

    def __init__(self, ctx: _QuotField, coeffs: list[Any]):
        self.ctx = ctx
        self.c = coeffs

    def _coerce(self, other: Any) -> "_QuotElem":
        if isinstance(other, _QuotElem) and other.ctx is self.ctx:
            return other
        if isinstance(other, int):
            return self.ctx.from_base(self.ctx.base_one * other)
        return self.ctx.from_base(other)

    def __add__(self, other: Any) -> "_QuotElem":
        o = self._coerce(other)
        return _QuotElem(self.ctx, _padd(self.c, o.c, self.ctx.base_zero))

    __radd__ = __add__

    def __sub__(self, other: Any) -> "_QuotElem":
        o = self._coerce(other)
        return _QuotElem(self.ctx, _psub(self.c, o.c, self.ctx.base_zero))

    def __rsub__(self, other: Any) -> "_QuotElem":
        o = self._coerce(other)
        return _QuotElem(self.ctx, _psub(o.c, self.c, self.ctx.base_zero))

    def __neg__(self) -> "_QuotElem":
        return _QuotElem(self.ctx, [-x for x in self.c])

    def __mul__(self, other: Any) -> "_QuotElem":
        if isinstance(other, int):
            if other == 0:
                return self.ctx.zero
            return _QuotElem(self.ctx, _ptrim([x * other for x in self.c], self.ctx.base_zero))
        o = self._coerce(other)
        prod = _pmul(self.c, o.c, self.ctx.base_zero)
        return self.ctx.elem(prod)

    __rmul__ = __mul__

    def inv(self) -> "_QuotElem":
        if _pis_zero(self.c, self.ctx.base_zero):
            raise ZeroDivisionError("division by zero in quotient field")
        g, s, _ = _pxgcd(self.c, self.ctx.mod_poly, self.ctx.base_zero, self.ctx.base_one)
        if len(g) - 1 > 0:
            raise _ZeroDivisorSplit(g)
        return self.ctx.elem(s)

    def __truediv__(self, other: Any) -> "_QuotElem":
        if isinstance(other, int):
            if other == 0:
                raise ZeroDivisionError("division by zero")
            return _QuotElem(self.ctx, [x / other for x in self.c])
        o = self._coerce(other)
        return self * o.inv()

    def __rtruediv__(self, other: Any) -> "_QuotElem":
        return self._coerce(other) / self

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, _QuotElem) and other.ctx is self.ctx:
            return self.c == other.c
        if isinstance(other, int) and other == 0:
            return _pis_zero(self.c, self.ctx.base_zero)
        o = self._coerce(other)
        return self.c == o.c

    def __bool__(self) -> bool:
        return not _pis_zero(self.c, self.ctx.base_zero)

    def __repr__(self) -> str:
        return f"_QuotElem({self.c!r})"


# ==============================================================================
# Exact Linear Algebra (Rank, Powers, Weyr-to-Jordan Partition) over any Field L
# ==============================================================================
def _mat_rank(M: list[list[Any]], zero: Any) -> int:
    A = [row[:] for row in M]
    rows = len(A)
    cols = len(A[0])
    rk = 0
    for j in range(cols):
        piv = None
        for r in range(rk, rows):
            if A[r][j] != zero:
                piv = r
                break
        if piv is None:
            continue
        if piv != rk:
            A[rk], A[piv] = A[piv], A[rk]
        pv = A[rk][j]
        inv_pv = (pv ** -1) if not hasattr(pv, "inv") else pv.inv()
        A[rk] = [val * inv_pv if k >= j else zero for k, val in enumerate(A[rk])]
        for r in range(rows):
            if r != rk and A[r][j] != zero:
                fac = A[r][j]
                Ark = A[rk]
                Ar = A[r]
                for k in range(j, cols):
                    Ar[k] = Ar[k] - fac * Ark[k]
        rk += 1
    return rk


def _mat_mul(A: list[list[Any]], B: list[list[Any]], zero: Any) -> list[list[Any]]:
    n = len(A)
    out = [[zero] * n for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        Oi = out[i]
        for t in range(n):
            ait = Ai[t]
            if ait != zero:
                Bt = B[t]
                for j in range(n):
                    bj = Bt[j]
                    if bj != zero:
                        Oi[j] = Oi[j] + ait * bj
    return out


def _weyr_to_jordan_blocks(nullity_profile: tuple[int, ...]) -> tuple[int, ...]:
    """Convert cumulative nullities (nu_1, nu_2, ..., nu_r) into sorted Jordan block sizes."""
    weyr: list[int] = []
    prev = 0
    for nu in nullity_profile:
        weyr.append(nu - prev)
        prev = nu
    if not weyr or weyr[0] <= 0:
        return ()
    n_blocks = weyr[0]
    blocks = tuple(sum(1 for w in weyr if w >= b) for b in range(1, n_blocks + 1))
    return blocks


# ==============================================================================
# Radical / Algebraic String Formatting & Certified Root Embeddings
# ==============================================================================
def _squarefree_decompose_int(n: int) -> tuple[int, int]:
    """Factor integer n != 0 into (s, d_sf) with s >= 1, n == s^2 * d_sf, and d_sf square-free."""
    if n == 0:
        return 0, 0
    sgn = -1 if n < 0 else 1
    rem = abs(n)
    s = 1
    d_acc = 1
    cnt2 = 0
    while (rem & 1) == 0:
        rem >>= 1
        cnt2 += 1
    if cnt2 >= 2:
        s <<= cnt2 // 2
    if cnt2 & 1:
        d_acc *= 2
    t = 3
    while t * t <= rem and t <= 1_000_000:
        if rem % t == 0:
            cnt = 0
            while rem % t == 0:
                rem //= t
                cnt += 1
            if cnt >= 2:
                s *= t ** (cnt // 2)
            if cnt & 1:
                d_acc *= t
        t += 2
    if rem > 1:
        rq = math.isqrt(rem)
        if rq * rq == rem:
            s *= rq
            rem = 1
    return s, sgn * d_acc * rem


def _format_qsqrt(p: Fraction, q: Fraction, d_sf: int) -> str:
    """Human-readable canonical string for p + q*sqrt(d_sf) with p, q in Q."""
    if q == 0:
        return str(p)
    rad = f"sqrt({d_sf})"
    aq = abs(q)
    if aq == 1:
        q_term = rad
    elif aq.denominator == 1:
        q_term = f"{aq.numerator}*{rad}"
    else:
        q_term = f"({aq})*{rad}"
    if p == 0:
        return q_term if q > 0 else f"-{q_term}"
    op = " + " if q > 0 else " - "
    return f"{p}{op}{q_term}"


def _format_poly_q(poly: list[Any], var: str = "mu") -> str:
    """Format monic or general polynomial over Q or Q(i) cleanly in descending powers."""
    terms: list[str] = []
    for deg in range(len(poly) - 1, -1, -1):
        c = poly[deg]
        if isinstance(c, _GaussQ):
            if not c:
                continue
            if c.im == 0:
                c = c.re
            else:
                vpart = "" if deg == 0 else (var if deg == 1 else f"{var}^{deg}")
                piece = f"({c})*{vpart}" if vpart else f"({c})"
                terms.append(f" + {piece}" if terms else piece)
                continue
        if c == 0:
            continue
        sgn_neg = c < 0
        ac = abs(c)
        if deg == 0:
            body = str(ac)
        else:
            vpart = var if deg == 1 else f"{var}^{deg}"
            if ac == 1:
                body = vpart
            elif ac.denominator == 1:
                body = f"{ac.numerator}*{vpart}"
            else:
                body = f"({ac})*{vpart}"
        if not terms:
            terms.append(f"-{body}" if sgn_neg else body)
        else:
            terms.append(f" - {body}" if sgn_neg else f" + {body}")
    return "".join(terms) if terms else "0"


def _is_certified_real_root_q(h: list[Fraction], zr: Decimal, prec_digits: int) -> bool:
    """Exact sign-change certification that square-free h in Q[x] has a real root at zr."""
    F0 = Fraction(0)
    # Approximate zr as exact Fraction and check opposite signs at zr +- delta
    scale = 10 ** min(25, max(12, prec_digits // 3))
    num = int((zr * Decimal(scale)).to_integral_value(rounding="ROUND_HALF_EVEN"))
    x_mid = Fraction(num, scale)
    if _peval(h, x_mid, F0) == F0:
        return True
    delta = Fraction(1, 10 ** 12)
    v_lo = _peval(h, x_mid - delta, F0)
    v_hi = _peval(h, x_mid + delta, F0)
    return (v_lo < 0 < v_hi) or (v_hi < 0 < v_lo)


def _eval_poly_cdec(
    coeffs: list[Any],
    z: tuple[Decimal, Decimal],
) -> tuple[Decimal, Decimal]:
    """Evaluate polynomial with Fraction or _GaussQ coefficients at complex Decimal z."""
    acc = (Decimal(0), Decimal(0))
    for c in reversed(coeffs):
        acc = _cdec_mul(acc, z)
        if isinstance(c, _GaussQ):
            cd = (_frac_to_dec(c.re), _frac_to_dec(c.im))
        else:
            cd = (_frac_to_dec(c), Decimal(0))
        acc = _cdec_add(acc, cd)
    return acc


def _aberth_cdec_raw(
    coeffs_cdec: list[tuple[Decimal, Decimal]],
    prec_digits: int = 80,
) -> list[tuple[Decimal, Decimal]]:
    """High-precision Aberth-Ehrlich on monic complex-Decimal polynomial coeffs_cdec."""
    d = len(coeffs_cdec) - 1
    if d <= 0:
        return []
    with localcontext() as ctx:
        ctx.prec = prec_digits
        zero_d = Decimal(0)
        one_d = Decimal(1)
        if d == 1:
            return [(-coeffs_cdec[0][0], -coeffs_cdec[0][1])]
        rad = 1.0
        for j in range(d):
            mag = math.hypot(float(coeffs_cdec[j][0]), float(coeffs_cdec[j][1]))
            if mag > 0.0:
                rad = max(rad, 1.0 + mag ** (1.0 / (d - j)))
        z: list[tuple[Decimal, Decimal]] = []
        golden = 2.39996322972865332
        for k in range(d):
            rk = rad * (0.85 + 0.31 * (((7 * k + 3) % 13) / 13.0))
            th = golden * k + 0.3141592653589793
            z.append((Decimal.from_float(rk * math.cos(th)), Decimal.from_float(rk * math.sin(th))))
        tol_sq = Decimal(10) ** (-(2 * (prec_digits - 12)))
        for _ in range(180):
            max_step_sq = zero_d
            new_z = []
            for i in range(d):
                zi = z[i]
                pval = (one_d, zero_d)
                dpval = (zero_d, zero_d)
                for j in range(d - 1, -1, -1):
                    dpval = _cdec_add(_cdec_mul(dpval, zi), pval)
                    pval = _cdec_add(_cdec_mul(pval, zi), coeffs_cdec[j])
                if _cdec_abs2(pval) == zero_d:
                    new_z.append(zi)
                    continue
                if _cdec_abs2(dpval) == zero_d:
                    new_z.append((zi[0] + Decimal("1e-7"), zi[1] + Decimal("1.3e-7")))
                    max_step_sq = one_d
                    continue
                w_n = _cdec_div(pval, dpval)
                s_r = (zero_d, zero_d)
                for j in range(d):
                    if j != i:
                        diff = _cdec_sub(zi, z[j])
                        if _cdec_abs2(diff) > zero_d:
                            s_r = _cdec_add(s_r, _cdec_div((one_d, zero_d), diff))
                den_ab = _cdec_sub((one_d, zero_d), _cdec_mul(w_n, s_r))
                step = _cdec_div(w_n, den_ab) if _cdec_abs2(den_ab) > zero_d else w_n
                new_z.append(_cdec_sub(zi, step))
                sq = _cdec_abs2(step)
                if sq > max_step_sq:
                    max_step_sq = sq
            z = new_z
            if max_step_sq <= tol_sq:
                break
        return z


# ==============================================================================
# Public API: exceptional_points_exact(A0, A1)
# ==============================================================================
def exceptional_points_exact(A0: Any, A1: Any) -> ExactEPAtlasResult:
    """Compute the complete zero-bit-loss algebraic EP/DP atlas of ``A(mu) = A0 + mu * A1``.

    Parameters
    ----------
    A0, A1 : array_like of shape (n, n), n >= 2
        Square matrices defining the linear pencil ``A(mu) = A0 + mu * A1``. Entries may be
        ``int``, ``Fraction``, ``Decimal``, rational ``str``, ``float`` (converted losslessly
        via ``as_integer_ratio()``), or ``complex`` (Gaussian rationals ``Q(i)``).

    Returns
    -------
    ExactEPAtlasResult
        Frozen record containing all algebraic collision points ``points`` (partitioned into
        ``ep_points`` and ``dp_points``), exact Weyr/Jordan profiles, Arnold transversality
        verdicts ``arnold_dP_dmu_nonzero``, Yun square-free decomposition of ``Delta(mu)``,
        and an ``ExactEPCertificate``.
    """
    M0, M1, is_complex_base = _parse_exact_matrices(A0, A1)
    n = len(M0)
    base_zero: Any = _GaussQ(0, 0) if is_complex_base else Fraction(0)
    base_one: Any = _GaussQ(1, 0) if is_complex_base else Fraction(1)

    def _pencil_at(mu_val: Any, one_val: Any) -> list[list[Any]]:
        return [
            [one_val * M0[i][j] + mu_val * M1[i][j] for j in range(n)]
            for i in range(n)
        ]

    # 1. Interpolate exact bivariate characteristic polynomial P(lambda, mu) and discriminant Delta(mu)
    # deg_mu(c_j(mu)) <= n - j <= n; deg_mu(Delta(mu)) <= n*(n - 1)
    n_disc_nodes = n * (n - 1) + 2
    half_span = n_disc_nodes // 2
    nodes: list[Any] = [
        (_GaussQ(Fraction(k), Fraction(0)) if is_complex_base else Fraction(k))
        for k in range(-half_span, -half_span + n_disc_nodes)
    ]

    cp_samples: list[list[Any]] = []
    disc_samples: list[Any] = []
    for mu_node in nodes:
        if not is_complex_base:
            cp = _charpoly_q_fast(_pencil_at(mu_node, Fraction(1)))
        else:
            cp = _charpoly_field(_pencil_at(mu_node, base_one), base_zero, base_one)
        cp_samples.append(cp)
        disc_samples.append(_presultant(cp, _pderiv(cp, base_zero), base_zero, base_one))

    # Interpolate c_0(mu), ..., c_{n-1}(mu); c_n(mu) == 1
    p_nodes = nodes[: n + 1]
    c_mu_polys: list[list[Any]] = []
    for j in range(n):
        yj = [cp_samples[k][j] for k in range(n + 1)]
        c_mu_polys.append(_lagrange_interp(p_nodes, yj, base_zero, base_one))
    c_mu_polys.append([base_one])
    dc_dmu_polys: list[list[Any]] = [_pderiv(cj, base_zero) for cj in c_mu_polys[:n]]

    delta_poly = _lagrange_interp(nodes, disc_samples, base_zero, base_one)

    # Independent rational check-node verification (zero-trust exactness certificate!)
    chk_rats = (Fraction(7, 11), Fraction(-13, 17))
    check_ok = True
    for r_chk in chk_rats:
        mu_chk = _GaussQ(r_chk, Fraction(0)) if is_complex_base else r_chk
        cp_true = (
            _charpoly_q_fast(_pencil_at(mu_chk, Fraction(1)))
            if not is_complex_base
            else _charpoly_field(_pencil_at(mu_chk, base_one), base_zero, base_one)
        )
        cp_interp = [_peval(c_mu_polys[j], mu_chk, base_zero) for j in range(n)] + [base_one]
        disc_true = _presultant(cp_true, _pderiv(cp_true, base_zero), base_zero, base_one)
        disc_interp = _peval(delta_poly, mu_chk, base_zero)
        if cp_true != cp_interp or disc_true != disc_interp:
            check_ok = False
            raise PrecisionLoss("Exact bivariate interpolation failed independent check-node verification")

    # 2. Check for identically degenerate pencil (Delta(mu) === 0 for all mu)
    identically_degenerate = _pis_zero(delta_poly, base_zero)
    yun_factors_export: list[tuple[tuple[Fraction, ...], int]] = []
    active_disc_poly = delta_poly

    if identically_degenerate:
        # Extract isolated secondary collisions of the lambda-monic square-free radical P_red(lambda, mu)
        gcd_degs = []
        sqf_samples = []
        for k in range(len(nodes)):
            cpk = cp_samples[k]
            gk = _pgcd(cpk, _pderiv(cpk, base_zero), base_zero)
            gcd_degs.append(len(gk) - 1)
            qk, _ = _pdivmod(cpk, gk, base_zero)
            sqf_samples.append(qk)
        min_gdeg = min(gcd_degs)
        n_red = n - min_gdeg
        if n_red >= 2:
            good_idxs = [k for k, dg in enumerate(gcd_degs) if dg == min_gdeg]
            if len(good_idxs) >= n_red + 1:
                use_idxs = good_idxs[: n_red + 1]
                red_nodes = [nodes[idx] for idx in use_idxs]
                red_c_polys = [
                    _lagrange_interp(red_nodes, [sqf_samples[idx][j] for idx in use_idxs], base_zero, base_one)
                    for j in range(n_red)
                ] + [[base_one]]
                # Evaluate resultant of P_red(., mu) at n_red*(n_red - 1) + 2 nodes
                n_red_disc = n_red * (n_red - 1) + 2
                r_nodes = [
                    (_GaussQ(Fraction(k, 2), Fraction(0)) if is_complex_base else Fraction(k, 2))
                    for k in range(1, n_red_disc + 1)
                ]
                r_vals = []
                for rn in r_nodes:
                    pr = [_peval(red_c_polys[j], rn, base_zero) for j in range(n_red)] + [base_one]
                    r_vals.append(_presultant(pr, _pderiv(pr, base_zero), base_zero, base_one))
                active_disc_poly = _lagrange_interp(r_nodes, r_vals, base_zero, base_one)

    disc_degree = 0 if _pis_zero(active_disc_poly, base_zero) else (len(active_disc_poly) - 1)
    if identically_degenerate:
        reported_disc_degree = 0
    else:
        reported_disc_degree = disc_degree

    # 3. Yun square-free decomposition
    yun_raw = _yun_sqf(active_disc_poly, base_zero) if disc_degree >= 1 else []

    if not identically_degenerate and yun_raw:
        # Exact self-verification: lc(Delta) * prod_m f_m(mu)^m == Delta(mu)
        recon = [active_disc_poly[-1]]
        for fm, mult in yun_raw:
            recon = _pmul(recon, _ppow(fm, mult, base_zero, base_one), base_zero)
        if recon != active_disc_poly:
            raise PrecisionLoss("Yun square-free decomposition failed exact reconstruction check")
        if not is_complex_base:
            yun_factors_export = [(tuple(fm), mult) for fm, mult in yun_raw]
        else:
            # Project to rational norm polynomial tuple if complex base
            yun_factors_export = [
                (tuple(c.re for c in fm), mult) if all(c.im == 0 for c in fm) else ((), mult)
                for fm, mult in yun_raw
            ]

    # 4. Factor each square-free f_m(mu) into irreducibles and classify every collision point exactly
    collected_points: list[ExactEPPoint] = []

    for fm_poly, disc_mult in yun_raw:
        irred_list = (
            _factor_monic_sqf_q(fm_poly)
            if not is_complex_base
            else _factor_monic_sqf_gaussq(fm_poly)
        )
        for h_poly in irred_list:
            deg_h = len(h_poly) - 1
            K = _QuotField(h_poly, base_zero, base_one)
            mu_K = K.gen

            # Characteristic polynomial P(lambda, mu_K) in K[lambda]
            P_K = [K.elem(c_mu_polys[j]) for j in range(n)] + [K.one]
            yun_lam = _yun_sqf(P_K, K.zero)

            # High-precision embeddings of all deg_h roots of h_poly(mu) = 0
            if not is_complex_base:
                prim_h, fd_h = _primitive_z_poly(h_poly)
                h_bits = max(abs(v).bit_length() for v in prim_h) + fd_h.bit_length()
            else:
                h_conj_b = [_GaussQ(c.re, -c.im) for c in h_poly]
                prim_nh, fd_nh = _primitive_z_poly([c.re for c in _pmul(h_poly, h_conj_b, base_zero)])
                h_bits = max(80, max(abs(v).bit_length() for v in prim_nh) + fd_nh.bit_length())
            prec_h = max(84, int(h_bits * 0.5) + 56)

            with localcontext() as ctx:
                ctx.prec = prec_h
                if deg_h == 1:
                    c0_h = h_poly[0]
                    if isinstance(c0_h, _GaussQ):
                        mu_roots_dec = [(-_frac_to_dec(c0_h.re), -_frac_to_dec(c0_h.im))]
                    else:
                        mu_roots_dec = [(-_frac_to_dec(c0_h), Decimal(0))]
                elif deg_h == 2 and not is_complex_base:
                    # Exact radical formula for quadratic h(mu) = mu^2 + c1*mu + c0 over Q
                    c0_q, c1_q = h_poly[0], h_poly[1]
                    disc2 = c1_q * c1_q - 4 * c0_q
                    s_rad, d_sf = _squarefree_decompose_int(disc2.numerator * disc2.denominator)
                    p_mu = -c1_q / 2
                    q_mu_pos = Fraction(s_rad, 2 * disc2.denominator)
                    sqrt_abs = Decimal(abs(d_sf)).sqrt()
                    if d_sf > 0:
                        mu_roots_dec = [
                            (_frac_to_dec(p_mu) + _frac_to_dec(q_mu_pos) * sqrt_abs, Decimal(0)),
                            (_frac_to_dec(p_mu) - _frac_to_dec(q_mu_pos) * sqrt_abs, Decimal(0)),
                        ]
                    else:
                        mu_roots_dec = [
                            (_frac_to_dec(p_mu), _frac_to_dec(q_mu_pos) * sqrt_abs),
                            (_frac_to_dec(p_mu), -_frac_to_dec(q_mu_pos) * sqrt_abs),
                        ]
                else:
                    mu_roots_dec = _aberth_roots_decimal(h_poly, prec_digits=prec_h)

            # Determine minimal polynomial over Q and field / exact mu strings
            if not is_complex_base:
                min_poly_q = tuple(h_poly)
                if deg_h == 1:
                    field_name = "Q"
                elif deg_h == 2:
                    c0_q, c1_q = h_poly[0], h_poly[1]
                    disc2 = c1_q * c1_q - 4 * c0_q
                    s_rad, d_sf = _squarefree_decompose_int(disc2.numerator * disc2.denominator)
                    p_mu = -c1_q / 2
                    q_mu_pos = Fraction(s_rad, 2 * disc2.denominator)
                    field_name = f"Q(sqrt({d_sf}))"
                else:
                    h_str = _format_poly_q(h_poly, "mu")
                    field_name = f"Q[mu]/({h_str})"
            else:
                # Over Q(i): minimal polynomial over Q divides h * conj(h)
                h_conj = [_GaussQ(c.re, -c.im) for c in h_poly]
                if h_poly == h_conj:
                    min_poly_q = tuple(c.re for c in h_poly)
                else:
                    norm_h = _pmul(h_poly, h_conj, base_zero)
                    min_poly_q = tuple(_pgcd([c.re for c in norm_h], [Fraction(0)], Fraction(0)))
                if deg_h == 1 and h_poly[0].im == 0:
                    field_name = "Q"
                elif deg_h == 1:
                    field_name = "Q(sqrt(-1))"
                else:
                    field_name = f"Q(i)[mu]/({_format_poly_q(h_poly, 'mu')})"

            # Process every multiple eigenvalue factor g_q(lambda) with algebraic multiplicity q >= 2
            for g_q, alg_q in yun_lam:
                if alg_q < 2:
                    continue

                # Initial splitting of g_q over K when K == Q
                if deg_h == 1 and not is_complex_base:
                    g_q_rat = [ce.c[0] for ce in g_q]
                    worklist = [[K.from_base(c) for c in fac] for fac in _factor_monic_sqf_q(g_q_rat)]
                elif deg_h == 1 and is_complex_base:
                    g_q_gq = [ce.c[0] for ce in g_q]
                    worklist = [[K.from_base(c) for c in fac] for fac in _factor_monic_sqf_gaussq(g_q_gq)]
                else:
                    worklist = [g_q]

                while worklist:
                    w_poly = worklist.pop(0)
                    deg_w = len(w_poly) - 1
                    try:
                        if deg_w == 1:
                            # Eigenvalue lambda* lies directly in K!
                            lam_L = -w_poly[0] / w_poly[1]
                            zero_L: Any = K.zero
                            one_L: Any = K.one
                            mu_L: Any = mu_K
                            A_mu = _pencil_at(mu_L, one_L)
                        else:
                            # Tower extension L = K[lambda] / (w_poly(lambda)) with dynamic D5 splitting
                            L_ctx = _QuotField(w_poly, K.zero, K.one)
                            lam_L = L_ctx.gen
                            zero_L = L_ctx.zero
                            one_L = L_ctx.one
                            mu_L = L_ctx.from_base(mu_K)
                            A_mu = [
                                [L_ctx.from_base(K.from_base(M0[i][j])) + mu_L * L_ctx.from_base(K.from_base(M1[i][j]))
                                 for j in range(n)]
                                for i in range(n)
                            ]

                        # Form shifted pencil M_shift = A(mu*) - lambda* I_n over L
                        M_shift = [
                            [A_mu[i][j] - (lam_L if i == j else zero_L) for j in range(n)]
                            for i in range(n)
                        ]

                        # Exact Weyr / Jordan cumulative nullity sequence nu_k = n - rank_L(M_shift^k)
                        nullities: list[int] = []
                        M_pow = M_shift
                        for step_k in range(1, alg_q + 1):
                            if step_k > 1:
                                M_pow = _mat_mul(M_pow, M_shift, zero_L)
                            nu_k = n - _mat_rank(M_pow, zero_L)
                            nullities.append(nu_k)
                            if nu_k >= alg_q:
                                break

                        if not nullities or nullities[-1] != alg_q:
                            raise PrecisionLoss(
                                f"Exact Jordan nullity sequence {nullities} did not stabilize at multiplicity {alg_q}"
                            )

                        nullity_profile = tuple(nullities)
                        geo_mult = nullity_profile[0]
                        jordan_blocks = _weyr_to_jordan_blocks(nullity_profile)

                        if geo_mult == 1:
                            kind = f"EP_{alg_q}"
                        elif geo_mult == alg_q:
                            kind = f"DP_{alg_q}"
                        else:
                            kind = "mixed_EP"

                        milnor_number = alg_q - geo_mult

                        # Exact Arnold jet transversality derivative dP/dmu(lambda*, mu*) in L
                        dP_dmu_val = zero_L
                        lam_pow = one_L
                        for j in range(n):
                            dc_K = K.elem(dc_dmu_polys[j])
                            dc_L = dc_K if deg_w == 1 else L_ctx.from_base(dc_K)
                            dP_dmu_val = dP_dmu_val + dc_L * lam_pow
                            if j + 1 < n:
                                lam_pow = lam_pow * lam_L
                        arnold_nonzero = bool(dP_dmu_val != zero_L)

                    except _ZeroDivisorSplit as split_exc:
                        f1 = split_exc.factor
                        f2, _ = _pdivmod(w_poly, f1, K.zero)
                        worklist.insert(0, f2)
                        worklist.insert(0, f1)
                        continue

                    # Emit ExactEPPoint for each complex embedding mu_a* of h_poly
                    with localcontext() as ctx:
                        ctx.prec = prec_h
                        for idx_mu, (mur_d, mui_d) in enumerate(mu_roots_dec):
                            # Decide exact reality of mu_a*
                            if not is_complex_base:
                                if deg_h == 1:
                                    mu_is_real = True
                                elif deg_h == 2:
                                    mu_is_real = d_sf > 0
                                else:
                                    mu_is_real = (
                                        abs(mui_d) <= Decimal(10) ** (-(prec_h // 3))
                                        and _is_certified_real_root_q(h_poly, mur_d, prec_h)
                                    )
                            else:
                                mu_is_real = deg_h == 1 and h_poly[0].im == 0

                            mu_num: float | complex = (
                                float(mur_d) if mu_is_real else complex(float(mur_d), float(mui_d))
                            )
                            mu_cdec = (mur_d, Decimal(0) if mu_is_real else mui_d)

                            # Format mu_exact
                            if not is_complex_base and deg_h == 1:
                                mu_exact_str = str(-h_poly[0])
                            elif not is_complex_base and deg_h == 2:
                                q_signed = q_mu_pos if idx_mu == 0 else -q_mu_pos
                                mu_exact_str = _format_qsqrt(p_mu, q_signed, d_sf)
                            elif is_complex_base and deg_h == 1:
                                mu_exact_str = repr(-h_poly[0])
                            else:
                                approx_mu = (
                                    f"{float(mur_d):.12g}"
                                    if mu_is_real
                                    else f"{float(mur_d):.12g}{float(mui_d):+.12g}j"
                                )
                                mu_exact_str = f"root_of({_format_poly_q(h_poly, 'mu')}, {approx_mu})"

                            if deg_w == 1:
                                # lam_L is a _QuotElem in K: polynomial in mu*
                                lam_poly_c = lam_L.c
                                lam_cdec = _eval_poly_cdec(lam_poly_c, mu_cdec)
                                if not is_complex_base:
                                    # Rational constant eigenvalue is always real; real mu* implies real lam*
                                    lam_is_real = (len(lam_poly_c) == 1) or mu_is_real
                                    if not lam_is_real and deg_h == 2:
                                        # b0 + b1*(p + q*sqrt(d)) has imag part b1*q*sqrt(|d|) != 0 since len==2
                                        lam_is_real = False
                                    elif not lam_is_real:
                                        lam_is_real = abs(lam_cdec[1]) <= Decimal(10) ** (-(prec_h // 2))
                                else:
                                    lam_is_real = (
                                        len(lam_poly_c) == 1
                                        and isinstance(lam_poly_c[0], _GaussQ)
                                        and lam_poly_c[0].im == 0
                                    )

                                lam_num: float | complex = (
                                    float(lam_cdec[0])
                                    if lam_is_real
                                    else complex(float(lam_cdec[0]), float(lam_cdec[1]))
                                )

                                if not is_complex_base and len(lam_poly_c) == 1:
                                    lam_exact_str = str(lam_poly_c[0])
                                elif not is_complex_base and deg_h == 2:
                                    b0 = lam_poly_c[0]
                                    b1 = lam_poly_c[1] if len(lam_poly_c) > 1 else Fraction(0)
                                    q_signed = q_mu_pos if idx_mu == 0 else -q_mu_pos
                                    lam_exact_str = _format_qsqrt(b0 + b1 * p_mu, b1 * q_signed, d_sf)
                                elif is_complex_base and len(lam_poly_c) == 1:
                                    lam_exact_str = repr(lam_poly_c[0])
                                else:
                                    lam_exact_str = _format_poly_q(lam_poly_c, "mu")

                                collected_points.append(
                                    ExactEPPoint(
                                        mu=mu_num,
                                        lambda_ep=lam_num,
                                        kind=kind,
                                        order=int(alg_q),
                                        geometric_multiplicity=int(geo_mult),
                                        nullity_profile=nullity_profile,
                                        jordan_blocks=jordan_blocks,
                                        discriminant_multiplicity=int(disc_mult),
                                        field=field_name,
                                        mu_exact=mu_exact_str,
                                        lambda_exact=lam_exact_str,
                                        minimal_polynomial=min_poly_q,
                                        arnold_dP_dmu_nonzero=arnold_nonzero,
                                        milnor_number=int(milnor_number),
                                    )
                                )
                            else:
                                # Evaluate w_poly at mu_cdec and extract all deg_w distinct roots lambda*
                                w_cdec = [_eval_poly_cdec(ce.c, mu_cdec) for ce in w_poly]
                                lam_roots = _aberth_cdec_raw(w_cdec, prec_digits=prec_h)
                                for lr_d, li_d in lam_roots:
                                    lam_is_real = (
                                        mu_is_real
                                        and not is_complex_base
                                        and abs(li_d) <= Decimal(10) ** (-(prec_h // 3))
                                    )
                                    lam_num = (
                                        float(lr_d)
                                        if lam_is_real
                                        else complex(float(lr_d), float(li_d))
                                    )
                                    approx_lam = (
                                        f"{float(lr_d):.12g}"
                                        if lam_is_real
                                        else f"{float(lr_d):.12g}{float(li_d):+.12g}j"
                                    )
                                    if deg_h == 1 and not is_complex_base and deg_w == 2:
                                        w_rat = [ce.c[0] for ce in w_poly]
                                        c0_w, c1_w = w_rat[0], w_rat[1]
                                        d2_w = c1_w * c1_w - 4 * c0_w
                                        sw, d_sf_w = _squarefree_decompose_int(d2_w.numerator * d2_w.denominator)
                                        pw = -c1_w / 2
                                        qw = Fraction(sw, 2 * d2_w.denominator)
                                        if d_sf_w > 0:
                                            sgn_w = 1 if lr_d >= _frac_to_dec(pw) else -1
                                        else:
                                            sgn_w = 1 if li_d >= 0 else -1
                                        lam_exact_str = _format_qsqrt(pw, sgn_w * qw, d_sf_w)
                                    else:
                                        lam_exact_str = f"alg_lambda({approx_lam})"

                                    collected_points.append(
                                        ExactEPPoint(
                                            mu=mu_num,
                                            lambda_ep=lam_num,
                                            kind=kind,
                                            order=int(alg_q),
                                            geometric_multiplicity=int(geo_mult),
                                            nullity_profile=nullity_profile,
                                            jordan_blocks=jordan_blocks,
                                            discriminant_multiplicity=int(disc_mult),
                                            field=field_name,
                                            mu_exact=mu_exact_str,
                                            lambda_exact=lam_exact_str,
                                            minimal_polynomial=min_poly_q,
                                            arnold_dP_dmu_nonzero=arnold_nonzero,
                                            milnor_number=int(milnor_number),
                                        )
                                    )

    # Deterministic ordering: real mu first (sorted ascending), then non-real mu by (Re(mu), Im(mu), Re(lam), Im(lam))
    collected_points.sort(
        key=lambda pt: (
            0 if isinstance(pt.mu, float) else 1,
            round(float(np.real(pt.mu)), 13),
            round(float(np.imag(pt.mu)), 13),
            round(float(np.real(pt.lambda_ep)), 13),
            round(float(np.imag(pt.lambda_ep)), 13),
        )
    )

    cert = ExactEPCertificate(
        accept=bool(check_ok),
        kind="exact_algebraic_arnold_yun_faddeev",
        roundoff_accounted=True,
        error_bound=0.0,
        failure_probability=0.0,
        check_node_verified=bool(check_ok),
    )

    return ExactEPAtlasResult(
        points=tuple(collected_points),
        discriminant_degree=int(reported_disc_degree),
        yun_factors=tuple(yun_factors_export),
        identically_degenerate=bool(identically_degenerate),
        certificate=cert,
    )

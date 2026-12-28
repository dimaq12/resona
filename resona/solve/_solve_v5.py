"""
resona.solve — precision where the defect lives: clustered roots & eigenvalue polish.

Near an order-q root/eigenvalue cluster (an Arnold A_{q-1} stratum) double
precision SILENTLY keeps only ~16/q correct digits (the catastrophe law of
`theory/hardness_exponents.py`: error ~ ε^{1/q}).  This module is the
operational partner of that theory:

• `catastrophe_solve` — auto-detect the cluster order q from the cheap float64
  solve, spend the precision budget the catastrophe predicts (dps = q × target),
  recompute in mpmath.  Fixes ALGORITHM loss on an EXACT problem.

• `rayleigh_polish` — shifted inverse iteration + Rayleigh quotient (cubic):
  polish one eigenvalue from a Ritz seed (`operator.probe`) to machine precision,
  dense or matrix-free.

• `joint_diag` — approximate joint diagonalization of a family of matrices by
  one orthogonal / unitary basis (Cardoso–Souloumiac Jacobi rotations).

• `polar` — the polar factor U Vᴴ of a (batched) matrix, exact at any
  conditioning (Gram eigh when well conditioned, compact SVD otherwise), with
  an optional Marchenko–Pastur-aware denoised variant.

The effort-allocation principle (measured ~1100× in `theory`-side experiments):
detect the q-core cheaply, pay the expensive resource (precision / inverse
iterations) only on the defect's minimal support — never on the whole problem.

Note (catastrophe_solve): it recovers digits the float64 *algorithm*
lost on an *exact* problem.  If the coefficients are themselves only known to
float64, the cluster's conditioning a^{-(q-1)} has already destroyed the
information — no method recovers it; the result is then capped by the data
(returned; compare against `naive`).  It does not beat Abel–Ruffini.
"""
from __future__ import annotations

import math
import numbers
import warnings
from decimal import Decimal
from fractions import Fraction
from typing import Callable, Sequence

import numpy as np

from .._core._backend import _xp, _host, _put, _iscomplex, _dtype_of, _astype, _probe_operator
from .._core._krylov import _rayleigh_run
from .._core.errors import (DomainError, InvalidArgument, NonFiniteInput, OperatorAccessError, PrecisionLoss,
                            ShapeError, UnsupportedType)

__all__ = ["exact_poly", "catastrophe_solve", "rayleigh_polish"]


def _canonical_fraction(val, caller: str = "catastrophe_solve") -> Fraction:
    """Exact Fraction with pure built-in Python ``int`` numerator and denominator.

    Handles built-in ``int``, NumPy narrow/wide integer scalars (``int8``..``uint64``),
    ``Fraction`` instances whose numerator/denominator may hold fixed-width NumPy ints,
    ``Decimal``, 80-bit/128-bit ``np.longdouble`` (preserving all extended mantissa bits
    without float64 truncation), ``float`` / ``np.floating`` (``float16``, ``float32``,
    ``float64``), and ``mpmath.mpf``.
    """
    if isinstance(val, (bool, np.bool_)):
        raise UnsupportedType(f"{caller}: boolean value {val!r} is not a numeric coefficient")
    if isinstance(val, Fraction):
        return Fraction(int(val.numerator), int(val.denominator))
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val), 1)
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise NonFiniteInput(f"{caller}: non-finite value {val!r}")
        num, den = val.as_integer_ratio()
        return Fraction(int(num), int(den))
    if isinstance(val, np.longdouble):
        if not np.isfinite(val):
            raise NonFiniteInput(f"{caller}: non-finite value {val!r}")
        if val == 0:
            return Fraction(0, 1)
        m, e = np.frexp(val)
        nmant = int(np.finfo(np.longdouble).nmant) + 1
        man_int = int(np.ldexp(m, nmant))
        sh = int(e) - nmant
        return Fraction(man_int << sh, 1) if sh >= 0 else Fraction(man_int, 1 << (-sh))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            raise NonFiniteInput(f"{caller}: non-finite value {val!r}")
        num, den = fv.as_integer_ratio()
        return Fraction(int(num), int(den))
    if hasattr(val, "_mpf_"):
        sign, man, exp, _ = val._mpf_
        if man == 0 and exp != 0:
            # mpmath inf / nan sentinel encodings have man == 0 with non-zero special exp
            try:
                fv = float(val)
            except OverflowError:
                fv = 0.0
            if not math.isfinite(fv):
                raise NonFiniteInput(f"{caller}: non-finite value {val!r}")
        man_i = -int(man) if sign else int(man)
        exp_i = int(exp)
        return Fraction(man_i << exp_i, 1) if exp_i >= 0 else Fraction(man_i, 1 << (-exp_i))
    if isinstance(val, numbers.Rational):
        return Fraction(int(val.numerator), int(val.denominator))
    raise UnsupportedType(f"{caller}: unsupported value {val!r}")


def exact_poly(roots: Sequence) -> list[Fraction]:
    """Exact (Fraction) coefficients, highest-first, of ∏(x − root).

    Accepts ints / Fractions (exact in → exact out) or floats (exact in the
    float's binary value).
    """
    c = [Fraction(1, 1)]
    for r in roots:
        rf = _canonical_fraction(r, caller="exact_polynomial")
        new = [Fraction(0, 1)] * (len(c) + 1)
        for i in range(len(c)):
            new[i] += c[i]            # c · x   (raise degree)
            new[i + 1] -= rf * c[i]   # − r · c
        c = new
    return c


# ── exact square-free factorization (Yun) over Q and Q(i) ────────────────────
# Polynomials are highest-first lists; the zero polynomial is [].  Coefficients
# are Fractions, or _GaussQ for Gaussian rationals a + b·i (a, b Fractions).

class _GaussQ:
    """Exact Gaussian rational re + im·i with Fraction parts (field arithmetic)."""
    __slots__ = ("re", "im")

    def __init__(self, re, im=0):
        self.re = re if (type(re) is Fraction and type(re.numerator) is int and type(re.denominator) is int) else _canonical_fraction(re)
        self.im = im if (type(im) is Fraction and type(im.numerator) is int and type(im.denominator) is int) else _canonical_fraction(im)

    @staticmethod
    def _of(x):
        return x if isinstance(x, _GaussQ) else _GaussQ(x)

    def __add__(self, o):
        o = _GaussQ._of(o)
        return _GaussQ(self.re + o.re, self.im + o.im)

    __radd__ = __add__

    def __sub__(self, o):
        o = _GaussQ._of(o)
        return _GaussQ(self.re - o.re, self.im - o.im)

    def __rsub__(self, o):
        return _GaussQ._of(o) - self

    def __neg__(self):
        return _GaussQ(-self.re, -self.im)

    def __mul__(self, o):
        o = _GaussQ._of(o)
        return _GaussQ(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _GaussQ._of(o)
        n = o.re * o.re + o.im * o.im
        return _GaussQ((self.re * o.re + self.im * o.im) / n,
                       (self.im * o.re - self.re * o.im) / n)

    def __rtruediv__(self, o):
        return _GaussQ._of(o) / self

    def __pow__(self, k):
        r = _GaussQ(1)
        for _ in range(int(k)):
            r = r * self
        return r

    def __bool__(self):
        return bool(self.re) or bool(self.im)

    def __eq__(self, o):
        o = _GaussQ._of(o)
        return self.re == o.re and self.im == o.im

    __hash__ = None

    def __complex__(self):
        return complex(float(self.re), float(self.im))

    def __repr__(self):
        return f"_GaussQ({self.re}, {self.im})"


def _real_floating_to_fraction(x) -> Fraction:
    """Exact rational value of any Python float or NumPy floating scalar (including 80-bit np.longdouble)."""
    return _canonical_fraction(x, caller="catastrophe_solve")


def _exact_coeff(c):
    """One coefficient at its EXACT value: Fraction, or _GaussQ if non-real.

    ints / Fractions / Decimals are exact; a float (including wider NumPy floating
    types such as ``np.longdouble``) is taken at its exact binary value; a complex
    number by its real and imaginary parts.  Non-finite values raise NonFiniteInput."""
    if isinstance(c, _GaussQ):
        re_fr = _canonical_fraction(c.re, caller="catastrophe_solve")
        im_fr = _canonical_fraction(c.im, caller="catastrophe_solve")
        return _GaussQ(re_fr, im_fr) if im_fr else re_fr
    if hasattr(c, "re") and hasattr(c, "im") and not isinstance(c, (int, float, complex, Fraction)):
        re_fr = _canonical_fraction(c.re, caller="catastrophe_solve")
        im_fr = _canonical_fraction(c.im, caller="catastrophe_solve")
        return _GaussQ(re_fr, im_fr) if im_fr else re_fr
    if isinstance(c, (bool, np.bool_)):
        raise UnsupportedType(f"catastrophe_solve: unsupported boolean coefficient {c!r}")
    if isinstance(c, (complex, np.complexfloating)):
        re_fr = _canonical_fraction(c.real, caller="catastrophe_solve")
        im_fr = _canonical_fraction(c.imag, caller="catastrophe_solve")
        return _GaussQ(re_fr, im_fr) if im_fr else re_fr
    if hasattr(c, "_mpc_"):
        re_part, im_part = c.real, c.imag
        re_fr = _canonical_fraction(re_part, caller="catastrophe_solve")
        im_fr = _canonical_fraction(im_part, caller="catastrophe_solve")
        return _GaussQ(re_fr, im_fr) if im_fr else re_fr
    return _canonical_fraction(c, caller="catastrophe_solve")


def _p_strip(p):
    i = 0
    while i < len(p) and not p[i]:
        i += 1
    return p[i:]


def _p_deriv(p):
    n = len(p) - 1
    return _p_strip([c * (n - i) for i, c in enumerate(p[:-1])])


def _p_sub(a, b):
    n = max(len(a), len(b))
    a = [Fraction(0)] * (n - len(a)) + list(a)
    b = [Fraction(0)] * (n - len(b)) + list(b)
    return _p_strip([x - y for x, y in zip(a, b)])


def _p_divexact(a, b):
    """Quotient a / b over the field (b ≠ 0 divides a exactly)."""
    r = list(a)
    q = []
    lb = b[0]
    for i in range(len(a) - len(b) + 1):
        t = r[i] / lb
        q.append(t)
        if t:
            for j in range(1, len(b)):
                r[i + j] = r[i + j] - t * b[j]
    return _p_strip(q) if q else []


def _p_prem(a, b):
    """Pseudo-remainder lc(b)^(deg a − deg b + 1)·a mod b, ring operations only."""
    r = list(a)
    lb = b[0]
    db = len(b) - 1
    k = len(a) - len(b) + 1
    while r and len(r) - 1 >= db:
        lr = r[0]
        r = [lb * x for x in r]
        for j in range(len(b)):
            r[j] = r[j] - lr * b[j]
        r = _p_strip(r[1:])
        k -= 1
    if k > 0 and r:
        f = lb ** k
        r = [f * x for x in r]
    return r


def _p_integral(p):
    """p scaled by a nonzero rational to integer (Gaussian-integer) coefficients
    with no common integer factor, leading coefficient real-positive when real."""
    from math import gcd
    den = 1
    for c in p:
        for x in ((c.re, c.im) if isinstance(c, _GaussQ) else (c,)):
            den = den * x.denominator // gcd(den, x.denominator)
    g = 0
    for c in p:
        for x in ((c.re, c.im) if isinstance(c, _GaussQ) else (c,)):
            g = gcd(g, (x * den).numerator)
    if g == 0:
        return []
    f = Fraction(den, g)
    lead = p[0]
    if not isinstance(lead, _GaussQ) and lead < 0:
        f = -f
    return [c * f for c in p]


def _p_gcd(a, b):
    """gcd(a, b) up to a constant factor — subresultant PRS on integral images
    (coefficient growth polynomial in the degree), returned primitive."""
    a, b = _p_integral(a), _p_integral(b)
    if not a:
        return b
    if not b:
        return a
    if len(a) < len(b):
        a, b = b, a
    g = h = Fraction(1)
    while True:
        delta = len(a) - len(b)
        r = _p_prem(a, b)
        if not r:
            return _p_integral(b)
        if len(r) == 1:
            return [Fraction(1)]
        div = g * h ** delta
        a, b = b, [x / div for x in r]           # exact in the coefficient ring
        g = a[0]
        h = g ** delta / h ** (delta - 1) if delta else h
        # (delta = 0 keeps h; delta ≥ 1: h ← g^δ / h^(δ−1))


def _p_mul(a, b):
    """Exact polynomial product a * b over Q or Q(i) (highest-first)."""
    if not a or not b:
        return []
    out = [Fraction(0, 1)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca:
            for j, cb in enumerate(b):
                if cb:
                    out[i + j] = out[i + j] + ca * cb
    return _p_strip(out)


def _p_pow(p, k: int):
    """Exact polynomial power p ** k (k >= 0) by binary exponentiation."""
    res = [Fraction(1, 1)]
    base = list(p)
    e = int(k)
    while e > 0:
        if e & 1:
            res = _p_mul(res, base)
        e >>= 1
        if e:
            base = _p_mul(base, base)
    return res


def _p_monic(p):
    """Monic normalization p / lc(p) over Q or Q(i)."""
    p = _p_strip(p)
    if not p:
        return []
    lc = p[0]
    return [Fraction(1, 1)] + [c / lc for c in p[1:]]


def _verify_yun_factors(exact_coeffs, factors) -> None:
    """Verify in exact Q / Q(i) arithmetic that ∏_j monic(Q_j)^{m_j} == monic(P)."""
    p_mon = _p_monic([_exact_coeff(c) for c in exact_coeffs])
    if len(p_mon) < 2:
        if factors:
            raise PrecisionLoss("square-free factorization produced factors for constant polynomial")
        return
    recon = [Fraction(1, 1)]
    for m, q in factors:
        if m < 1 or len(q) < 2:
            raise PrecisionLoss("square-free factorization produced invalid factor or multiplicity")
        recon = _p_mul(recon, _p_pow(_p_monic(q), int(m)))
    if len(recon) != len(p_mon) or any(x != y for x, y in zip(recon, p_mon)):
        raise PrecisionLoss("square-free factorization failed exact polynomial reconstruction")


def _yun_square_free(coeffs):
    """Exact square-free factorization P = c·∏_m Q_m^m (Yun's algorithm).

    coeffs : highest-first coefficients, any mix of ints, Fractions, floats
        (taken at their exact binary value), complex numbers / Gaussian
        rationals.  Pure Python integer arithmetic, no numerical step.

    Returns a list of (m, Q_m) with Q_m a non-constant, primitive, square-free
    (gcd(Q_m, Q_m') = 1) integral coefficient list, highest-first, the Q_m
    pairwise coprime and Σ m·deg Q_m = deg P.  A constant P gives []."""
    p_exact = _p_strip([_exact_coeff(c) for c in coeffs])
    if len(p_exact) < 2:
        if not p_exact:
            raise DomainError("catastrophe_solve: the zero polynomial has no roots")
        return []
    p = _p_integral(p_exact)
    dp = _p_deriv(p)
    a = _p_gcd(p, dp)
    b = _p_divexact(p, a)
    c = _p_divexact(dp, a)
    d = _p_sub(c, _p_deriv(b))
    out = []
    m = 1
    while len(b) > 1:
        a = _p_gcd(b, d) if d else _p_integral(b)
        b = _p_divexact(b, a)
        c = _p_divexact(d, a) if d else []
        d = _p_sub(c, _p_deriv(b))
        if len(a) > 1:
            out.append((m, _p_integral(a)))
        m += 1
    if sum(k * (len(q) - 1) for k, q in out) != len(p) - 1:   # internal consistency
        raise PrecisionLoss("square-free factorization lost degree")
    _verify_yun_factors(p_exact, out)
    return out


def _mp_coeffs(mp, q):
    out = []
    for c in q:
        if isinstance(c, _GaussQ) or (hasattr(c, "re") and hasattr(c, "im") and not isinstance(c, (int, Fraction))):
            re_f, im_f = Fraction(c.re), Fraction(c.im)
            out.append(mp.mpc(mp.mpf(re_f.numerator) / re_f.denominator,
                              mp.mpf(im_f.numerator) / im_f.denominator))
        else:
            cf = Fraction(c)
            out.append(mp.mpf(cf.numerator) / cf.denominator)
    return out


def _horner2(cs, z):
    """p(z) and p'(z) by one Horner pass."""
    p = cs[0]
    dp = 0 * p
    for c in cs[1:]:
        dp = dp * z + p
        p = p * z + c
    return p, dp


def _aberth(mp, cs, z, maxsteps, target_digits):
    """Aberth–Ehrlich simultaneous iteration (cubic for simple roots) at the
    current mpmath precision, from the start values z.  Stops when every
    correction is below max(10^-(dps-3), 10^-(2·target+5)) relative, or when
    the corrections stall at the rounding floor of the working precision."""
    d = len(cs) - 1
    z = [mp.mpc(x) for x in z]
    tiny = mp.mpf(10) ** (-(mp.mp.dps - 3))
    stop = max(tiny, mp.mpf(10) ** (-(2 * target_digits + 5)))
    best, stall = mp.inf, 0
    for _ in range(maxsteps):
        worst = 0
        for k in range(d):
            p, dp = _horner2(cs, z[k])
            if not p:
                continue
            s = 0
            for j in range(d):
                if j != k:
                    diff = z[k] - z[j]
                    if not diff:
                        diff = tiny * (1 + abs(z[k]))
                    s += 1 / diff
            if not dp:
                w = tiny * (1 + abs(z[k]))                  # off a critical point
            else:
                ratio = p / dp
                den = 1 - ratio * s
                w = ratio / den if den else ratio
            z[k] -= w
            worst = max(worst, abs(w) / max(abs(z[k]), tiny))
        if worst <= stop:
            break
        if worst < best / 2:
            best, stall = worst, 0
        elif best < 1e-3:                                   # converging, then no progress
            stall += 1
            if stall >= 3:
                break
    return z


def _roots_verified(mp, cs, z, target_digits):
    """Accept simple-root approximations z of the square-free cs when every
    Newton correction |p/p'| is below 10^-(target+1) relative (absolute floor
    at the root scale) AND below a quarter of the distance to the nearest other
    approximation (so no two approximations share one root)."""
    if z is None or len(z) != len(cs) - 1 or not all(mp.isfinite(x) for x in z):
        return False
    rmax = max(abs(x) for x in z)
    rel = mp.mpf(10) ** (-(target_digits + 1))
    for k, x in enumerate(z):
        p, dp = _horner2(cs, x)
        if not dp:
            return False
        corr = abs(p / dp)
        if corr > rel * max(abs(x), rel * rmax):
            return False
        sep = min((abs(x - y) for j, y in enumerate(z) if j != k), default=mp.inf)
        if not corr <= sep / 4:
            return False
    return True


def _no_convergence(mp):
    try:
        return mp.libmp.NoConvergence
    except AttributeError:                               # very old mpmath layout
        from mpmath.libmp.libhyper import NoConvergence
        return NoConvergence


def _solve_square_free(mp, q, dps, target_digits):
    """All roots of one exact square-free factor q (integral coefficients).
    Returns (roots as complex, decimal digits used)."""
    deg = len(q) - 1
    if deg == 1:                                         # exact: −q₁/q₀
        r = -q[1] / q[0]
        return [complex(r)], dps
    wp = dps
    z = None
    for attempt in range(8):
        mp.mp.dps = wp
        cs = _mp_coeffs(mp, q)
        if attempt == 0:
            try:                                         # mpmath ≥ 1.4: ascending order
                try:
                    z = mp.polyroots(cs[::-1], maxsteps=max(100, 4 * deg),
                                     extraprec=2 * dps, asc=True)
                except TypeError:                        # older mpmath: descending only
                    z = mp.polyroots(cs, maxsteps=max(100, 4 * deg), extraprec=2 * dps)
            except _no_convergence(mp):
                z = None
        if _roots_verified(mp, cs, z, target_digits):
            return [complex(x) for x in z], wp
        if z is None or len(z) != deg or not all(mp.isfinite(x) for x in z):
            # start values: the float roots of the factor, gently spread so
            # that no two coincide, else a circle at the Cauchy bound
            try:
                with np.errstate(all="ignore"):
                    z0 = np.roots(np.array([complex(c) for c in q]))
                ok = len(z0) == deg and np.all(np.isfinite(z0))
            except (OverflowError, np.linalg.LinAlgError):
                ok = False
            if not ok:
                try:
                    lead = abs(complex(q[0]))
                except OverflowError:
                    lead = 0.0
                try:
                    R = 1 + max(abs(complex(c)) / lead for c in q[1:])
                except (OverflowError, ZeroDivisionError):
                    R = 2.0
                z0 = R * np.exp(2j * np.pi * (np.arange(deg) + 0.25) / deg)
            k = np.arange(deg)
            z0 = z0 + 1e-10 * (1 + np.abs(z0)) * np.exp(1j * (2.39996 * k + 0.3))
            z = [mp.mpc(complex(x)) for x in z0]
        z = _aberth(mp, cs, z, 100 + 20 * deg, target_digits)
        if _roots_verified(mp, cs, z, target_digits):
            return [complex(x) for x in z], wp
        wp *= 2
    warnings.warn(f"catastrophe_solve: a degree-{deg} square-free factor did not "
                  f"verify to {target_digits} digits at {wp // 2} dps; returning "
                  f"the best approximations", RuntimeWarning, stacklevel=3)
    return [complex(x) for x in z], wp // 2


def catastrophe_solve(coeffs_exact: Sequence, target_digits: int = 15,
                      cluster_tol: float = 0.1) -> tuple[np.ndarray, int, int, np.ndarray]:
    """Solve a polynomial with a root CLUSTER to full precision, auto-budgeted.

    coeffs_exact : highest-first EXACT coefficients — ints, fractions.Fraction
        (e.g. from `exact_poly`), Gaussian rationals as complex numbers with
        exact parts; a float is taken at its exact binary value.
    Detects the largest cluster order q from the cheap float64 solve, then
    spends the precision budget the catastrophe predicts — dps = q·target + 15 —
    and recomputes all roots in mpmath.

    Exact multiple roots are split off first: an exact square-free
    factorization P = c·∏ Q_m^m (Yun's algorithm in pure Python integer
    arithmetic, primitive subresultant gcds over ℤ or ℤ[i]) gives factors Q_m
    whose roots are all SIMPLE.  Each Q_m is solved on its own (mpmath
    polyroots, with an Aberth–Ehrlich fallback and doubled precision until
    every root passes a Newton-correction check) and each of its roots is
    returned m times.  A root of exact multiplicity m therefore comes back as m
    identical entries.  Exactness rule: the factorization is exact for the
    coefficients AS GIVEN; float coefficients whose rounding moved a multiple
    root apart are square-free as given and are solved as given (see the
    module note — the result is then capped by the data).

    Returns (roots, q, dps, naive):
        roots : complex ndarray, full-precision roots (cast to complex128),
                each repeated by its exact multiplicity
        q     : detected cluster order (the A_{q-1} stratum) — the largest
                float64 cluster, never below the largest exact multiplicity
        dps   : decimal digits spent (the budget; more if a factor needed it)
        naive : the float64 np.roots solve, for comparison.
    """
    exact = [_exact_coeff(c) for c in coeffs_exact]
    factors = _yun_square_free(exact)                     # exact, before any root finding
    cplx = any(isinstance(c, _GaussQ) for c in exact)
    naive = np.roots([complex(c) if cplx else float(c) for c in exact])  # cheap float64 solve
    if not factors:
        raise DomainError("catastrophe_solve needs a polynomial of degree >= 1")
    q = max(int(np.sum(np.abs(naive - r) < cluster_tol)) for r in naive) if len(naive) else 1
    q = max(q, max(m for m, _ in factors))
    dps = max(q, 1) * target_digits + 15                   # budget = q × digits
    spent = dps
    roots = []
    mp = None
    if any(len(f) > 2 for _, f in factors):
        import mpmath as mp
        old = mp.mp.dps
    try:
        for m, f in factors:
            r, used = _solve_square_free(mp, f, dps, target_digits)
            spent = max(spent, used)
            for x in r:
                roots.extend([x] * m)
    finally:
        if mp is not None:
            mp.mp.dps = old
    return np.array(roots, dtype=complex), q, spent, naive


def _check_hermitian(A, mv, N, dense):
    """Raise ValueError unless the operator is Hermitian to rounding.

    Dense: entrywise against its conjugate transpose at the scale ‖A‖_F.
    Matrix-free: the bilinear identity ⟨Au, w⟩ = ⟨u, Aw⟩ on a fixed generic pair
    (two extra matvecs), the probe vectors made on the operator's device
    (torch / CuPy callables) and the two outputs read back to the host."""
    if dense:
        normA = float(np.linalg.norm(A))
        ok = np.allclose(A, A.conj().T, atol=1e-10 * normA)
    else:
        k = np.arange(N)
        u = np.cos(0.7 * k) + 0.1
        w = np.sin(0.3 * k) - 0.2
        _, xp, ref = _probe_operator(mv, N)          # the operator's device, if any
        if xp is not None:
            ud, wd = _put(u, xp.mod.real(ref)), _put(w, xp.mod.real(ref))
        else:
            ud, wd = u.copy(), w.copy()
        Au = np.asarray(_host(mv(ud)))
        Aw = np.asarray(_host(mv(wd)))
        lhs, rhs = np.vdot(Au, w), np.vdot(u, Aw)
        scale = (np.linalg.norm(Au) * np.linalg.norm(w)
                 + np.linalg.norm(u) * np.linalg.norm(Aw))
        ok = abs(lhs - rhs) <= 1e-9 * scale + 1e-300
    if not ok:
        raise DomainError("rayleigh_polish(symmetric=True) got a non-Hermitian "
                         "operator; pass symmetric=False or use resona.cloud")


def rayleigh_polish(A, sigma: float, N: int | None = None, iters: int = 6,
                    v0=None, seed: int = 0, tol: float = 0.0,
                    symmetric: bool = True) -> float:
    """Polish ONE eigenvalue near the shift `sigma` to machine precision.

    (`sigma` is the SHIFT — a Ritz seed near the target eigenvalue, in the
    classical shifted-inverse-iteration sense; not a standard deviation.)

    Shifted inverse iteration with Rayleigh-quotient updates — cubic convergence
    for symmetric operators.  `A` is a dense/sparse matrix (real symmetric or
    complex Hermitian; λ = Re vᴴAv) OR a matvec callable (then pass N).  Seed `sigma` from `operator.probe(...).nodes` (the Ritz values).

    The target is the eigenvalue NEAREST `sigma`.  `iters` is a strict cap on
    the total number of shifted linear solves.  The first 2 steps (1 step when
    iters <= 3) use the fixed shift `sigma` — plain inverse iteration, which
    favours the eigenvector nearest `sigma`.  For symmetric=False (where no
    certificate below exists) further steps stay at `sigma`, never past
    iters // 2, while the contraction rate seen on two consecutive steps does
    not yet place the iterate inside that eigenvalue's basin (residual below a
    quarter of the gap estimated from the rate).  Then the Rayleigh-quotient
    shift takes over; a Rayleigh step that raises the
    residual more than 2× is rejected and the next step is at `sigma` again.
    For a symmetric operator the span of the iterates certifies
    dist(sigma, spectrum) <= min ‖(A − sigma)w‖ (no extra matvec or solve); a
    result provably farther from `sigma` than that is not the nearest
    eigenvalue and a RuntimeWarning says so.

    `symmetric`: True (default) declares a SYMMETRIC/Hermitian operator — the
    matrix-free inner solve is MINRES.  The
    declaration is verified before the first refinement step (dense: A against
    Aᴴ at the scale 1e-10·‖A‖_F; matrix-free: the bilinear identity
    ⟨Au, w⟩ = ⟨u, Aw⟩ on one fixed pair, two extra matvecs) and a non-Hermitian
    operator raises ValueError — a seed that is already an exact eigenpair
    needs no refinement and is returned untested.  Set False for a
    NON-symmetric operator: the matrix-free inner shifted solve then uses
    GMRES.  When the adjoint is available (a dense matrix, or a callable with
    `.rmatvec` or a callable `.H`) and iters >= 2, the last solve of the
    budget is an adjoint inverse step at the final shift, giving a left vector
    u: the two-sided (Ostrowski) quotient λ = Re(uᴴAv / uᴴv) is returned
    whenever |uᴴv| > 1e-6 (unit u, v).  A final |uᴴv| <= 1e-6 means the
    eigenvalue condition number exceeds 1e6: the returned value is then only a
    pseudo-eigenvalue (an exact eigenvalue of A + E with ‖E‖ at the residual),
    possibly far from every eigenvalue of A, and a RuntimeWarning says so.
    Without an adjoint the one-sided quotient vᴴAv is used and no such check
    is possible.

    After the iterations the relative residual ‖Av − λv‖ / max(1, |λ|, ‖Av‖)
    is checked; above 1e-3 a RuntimeWarning reports that no real eigenpair was
    reached (e.g. a non-symmetric operator whose eigenvalues near `sigma` are
    complex, a poor seed, or too few iterations).  A shift that is an exact
    eigenvalue of a dense matrix (singular shifted matrix) returns that
    eigenvalue with its null vector.

    Returns the polished eigenvalue λ (float).  This is the sft35 pipeline's
    polish step as a primitive: resona supplies the matrix-free seed, this
    spends the refinement only on the targeted eigenvalue.
    """
    return _rayleigh_run(A, sigma, N, iters, v0, seed, tol, symmetric, stacklevel=3)[0]


# ── array helpers over numpy and device (torch / CuPy) arrays.  A numpy argument
# takes the plain numpy call; a device array stays on its device.


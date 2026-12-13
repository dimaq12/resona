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

import warnings
from fractions import Fraction
from typing import Callable, Sequence

import numpy as np

from .._core._backend import _xp, _host, _put, _iscomplex, _dtype_of, _astype, _probe_operator
from .._core.errors import (DomainError, InvalidArgument, NonFiniteInput, OperatorAccessError, PrecisionLoss,
                            ShapeError, UnsupportedType)

__all__ = ["exact_poly", "catastrophe_solve", "rayleigh_polish"]


def exact_poly(roots: Sequence) -> list[Fraction]:
    """Exact (Fraction) coefficients, highest-first, of ∏(x − root).

    Accepts ints / Fractions (exact in → exact out) or floats (exact in the
    float's binary value).
    """
    c = [Fraction(1)]
    for r in roots:
        new = [Fraction(0)] * (len(c) + 1)
        for i in range(len(c)):
            new[i] += c[i]                   # c · x   (raise degree)
            new[i + 1] -= Fraction(r) * c[i]  # − r · c
        c = new
    return c


# ── exact square-free factorization (Yun) over Q and Q(i) ────────────────────
# Polynomials are highest-first lists; the zero polynomial is [].  Coefficients
# are Fractions, or _GaussQ for Gaussian rationals a + b·i (a, b Fractions).

class _GaussQ:
    """Exact Gaussian rational re + im·i with Fraction parts (field arithmetic)."""
    __slots__ = ("re", "im")

    def __init__(self, re, im=0):
        self.re, self.im = Fraction(re), Fraction(im)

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


def _exact_coeff(c):
    """One coefficient at its EXACT value: Fraction, or _GaussQ if non-real.

    ints / Fractions / Decimals are exact; a float is taken at its exact binary
    value (as `exact_poly` does); a complex number by its real and imaginary
    parts.  Non-finite values raise ValueError."""
    if isinstance(c, _GaussQ):
        return c if c.im else c.re
    if isinstance(c, (bool, np.bool_)):
        return Fraction(int(c))
    if isinstance(c, (complex, np.complexfloating)):
        c = complex(c)
        if not (np.isfinite(c.real) and np.isfinite(c.imag)):
            raise NonFiniteInput(f"catastrophe_solve: non-finite coefficient {c!r}")
        return _GaussQ(Fraction(c.real), Fraction(c.imag)) if c.imag else Fraction(c.real)
    if isinstance(c, (float, np.floating)) and not np.isfinite(float(c)):
        raise NonFiniteInput(f"catastrophe_solve: non-finite coefficient {c!r}")
    if isinstance(c, np.integer):
        return Fraction(int(c))
    try:
        return Fraction(c)
    except (TypeError, ValueError):
        pass
    try:                                    # mpmath mpf / mpc and the like
        z = complex(c)
    except (TypeError, ValueError):
        raise UnsupportedType(f"catastrophe_solve: unsupported coefficient {c!r}") from None
    return _exact_coeff(z)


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


def _yun_square_free(coeffs):
    """Exact square-free factorization P = c·∏_m Q_m^m (Yun's algorithm).

    coeffs : highest-first coefficients, any mix of ints, Fractions, floats
        (taken at their exact binary value), complex numbers / Gaussian
        rationals.  Pure Python integer arithmetic, no numerical step.

    Returns a list of (m, Q_m) with Q_m a non-constant, primitive, square-free
    (gcd(Q_m, Q_m') = 1) integral coefficient list, highest-first, the Q_m
    pairwise coprime and Σ m·deg Q_m = deg P.  A constant P gives []."""
    p = _p_strip([_exact_coeff(c) for c in coeffs])
    if len(p) < 2:
        if not p:
            raise DomainError("catastrophe_solve: the zero polynomial has no roots")
        return []
    p = _p_integral(p)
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
    return out


def _mp_coeffs(mp, q):
    return [mp.mpc(mp.mpf(c.re.numerator) / c.re.denominator,
                   mp.mpf(c.im.numerator) / c.im.denominator) if isinstance(c, _GaussQ)
            else mp.mpf(c.numerator) / c.denominator for c in q]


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


def _rayleigh_run(A, sigma, N, iters, v0, seed, tol, symmetric, stacklevel=2, scale_free=False):
    """Body of rayleigh_polish; returns (lam, info) with info = {solves, scale, residual}.

    ``scale_free=True`` measures every threshold against u = max(|σ|, ‖A v₀‖) instead of the
    absolute 1 of the 5.x code, so λ(αA, ασ) = α·λ(A, σ) at any scale α > 0."""
    if int(iters) != iters or iters < 0:
        raise InvalidArgument(f"rayleigh_polish needs an integer iters >= 0, got {iters!r}")
    if not tol >= 0:
        raise InvalidArgument(f"rayleigh_polish needs tol >= 0, got {tol!r}")
    iters = int(iters)
    dense = not callable(A)
    rmv = None
    if dense:
        A = np.asarray(A)
        A = A.astype(complex if np.iscomplexobj(A) else float, copy=False)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ShapeError(f"rayleigh_polish needs a square matrix, got shape {A.shape}")
        N = A.shape[0]
        mv = lambda x: A @ x
        if not symmetric:
            AH = A.conj().T
            rmv = lambda x: AH @ x
    else:
        if N is None:
            raise OperatorAccessError("rayleigh_polish(matvec, ...) needs N")
        mv = A
        if not symmetric:
            rmv = getattr(A, "rmatvec", None)
            if not callable(rmv):
                rmv = getattr(A, "H", None)
                rmv = rmv if callable(rmv) else None
    rng = np.random.default_rng(seed)
    if v0 is not None:
        v0 = np.asarray(v0)
        v = v0.astype(complex if np.iscomplexobj(v0) else float)
    else:
        v = rng.standard_normal(N)
    v = v / np.linalg.norm(v)
    sigma = float(sigma)
    I = np.eye(N) if dense else None
    state = dict(checked=not symmetric)
    stats = dict(solves=0, scale=0.0)

    def shifted_solve(shift, x, adjoint=False):
        """Unit (A − shift)⁻¹x (adjoint: (A − shift)⁻ᴴx), or None if singular."""
        stats["solves"] += 1
        if dense:
            M = (AH if adjoint else A).copy()
            M.flat[::N + 1] -= np.conj(shift) if adjoint else shift
            try:
                y = np.linalg.solve(M, x)
            except np.linalg.LinAlgError:
                return None
        else:
            from .._core._krylov import minres, gmres
            f = rmv if adjoint else mv
            sh = np.conj(shift) if adjoint else shift
            op = lambda z: f(z) - sh * z
            if symmetric:
                y, info = minres(op, x, rtol=1e-12, maxiter=4 * N)
            else:
                # MINRES is symmetric-only; a non-symmetric shifted operator
                # needs a general (non-symmetric) Krylov solver.
                y, info = gmres(op, x, rtol=1e-12, maxiter=4 * N)
            # inverse iteration tolerates a rough solve (only the DIRECTION
            # matters), so info>0 (maxiter) is fine — a breakdown (info<0) is not
            if info < 0:
                return None
        y = np.asarray(y)
        ny = float(np.linalg.norm(y))
        if not (np.isfinite(ny) and ny > 0.0):        # null or non-finite: unusable
            return None
        return y / ny

    def quotient(x, Ax, u):
        lam1 = float(np.real(np.vdot(x, Ax))) if (
            np.iscomplexobj(x) or np.iscomplexobj(Ax)) else float(x @ Ax)
        if u is not None:
            c = np.vdot(u, x)
            if abs(c) > 1e-6:
                return float(np.real(np.vdot(u, Ax) / c))
        return lam1

    def span_bound(Vs, AVs):
        """min ‖(A − σ)w‖ over unit w in the span of the iterates — for a
        Hermitian A an upper bound on dist(σ, spectrum) — and its minimizer w.
        Uses only the stored products A·v (no matvec, no solve) and k×k Gram
        matrices; the bound is re-evaluated on the explicit combination (valid
        for any combination), plus its rounding."""
        Vm, AVm = np.column_stack(Vs), np.column_stack(AVs)
        Rm = AVm - sigma * Vm
        lg, Wg = np.linalg.eigh(Vm.conj().T @ Vm)           # k×k Gram matrices only
        keep = lg > 1e-14 * lg[-1]
        Wk = Wg[:, keep] / np.sqrt(lg[keep])                 # V·Wk is orthonormal
        _, Wb = np.linalg.eigh(Wk.conj().T @ (Rm.conj().T @ Rm) @ Wk)
        coeff = Wk @ Wb[:, 0]
        w = Vm @ coeff
        nw = float(np.linalg.norm(w))
        bound = float(np.linalg.norm(Rm @ coeff)) / nw + 1e-14 * float(
            np.linalg.norm(AVm) * np.linalg.norm(coeff)) / nw
        return bound, w / nw

    def farther_than_certified(lam, bound):
        return abs(lam - sigma) > bound + 1e-3 * bound + 1e-13 * max(unit, abs(lam), abs(sigma))

    def escapes_certificate(lam):
        """True iff the span of the iterates already PROVES that lam is not the
        eigenvalue nearest sigma (k×k Gram matrices only — no matvec, no solve).
        The Rayleigh shift is refused in that case: a shift outside the
        certified circle walks the iteration away from the target."""
        if Vs is None or len(Vs) < 2:
            return False
        bound, _ = span_bound(Vs, AVs)
        return farther_than_certified(lam, bound)

    # ── the single loop.  `iters` caps the TOTAL number of shifted solves.
    n_anchor = 2 if iters >= 4 else 1       # steps held at the fixed shift sigma
    left = rmv is not None and iters >= 2   # one adjoint solve, inside the cap
    left_failed = None
    lam = sigma
    switched = False
    r_last = None
    anchored = 0
    u = None
    r_fixed = rho_prev = None               # last fixed-shift residual / rate
    in_basin = False                        # contraction-rate basin test passed
    Av = np.asarray(mv(v))
    stats["scale"] = max(stats["scale"], float(np.linalg.norm(Av)))
    unit = max(abs(sigma), stats["scale"], 1e-300) if scale_free else 1.0
    Vs, AVs = ([v], [Av]) if symmetric else (None, None)
    for _ in range(iters - 1 if left else iters):
        # the pair is already exact to rounding: the shifted operator is
        # singular, another solve can only fail — stop here
        if np.linalg.norm(Av - lam * v) <= 1e-14 * max(unit, abs(lam)):
            break
        if not state["checked"]:
            _check_hermitian(A, mv, N, dense)
            state["checked"] = True
        if not switched and anchored >= n_anchor and (
                symmetric or anchored >= max(iters // 2, n_anchor) or in_basin):
            switched = not escapes_certificate(lam)
        shift = lam if switched else sigma
        anchored += not switched
        vn = shifted_solve(shift, v)
        if vn is None:
            if dense:                       # exactly singular: shift is an eigenvalue
                Us, _, Vh = np.linalg.svd(A - shift * I)
                v = Vh[-1].conj()
                u = Us[:, -1] if rmv is not None else None
                lam = float(np.real(shift))
                Av = np.asarray(mv(v))
            break                           # matrix-free breakdown: keep the last lam
        Avn = np.asarray(mv(vn))
        stats["scale"] = max(stats["scale"], float(np.linalg.norm(Avn)))
        theta = quotient(vn, Avn, None)
        res = float(np.linalg.norm(Avn - theta * vn))
        if Vs is not None:
            Vs.append(vn)
            AVs.append(Avn)
        if switched and r_last is not None and res > 2.0 * r_last:
            # overshoot: reject the step, take the next one at sigma again
            switched, anchored = False, n_anchor - 1
            continue
        v, Av = vn, Avn
        if tol and abs(theta - lam) <= tol * max(unit, abs(theta)):
            lam = theta
            break
        if not switched:
            # basin test (no extra solve): the fixed-shift contraction rate
            # rho ≈ |λ−σ| / |λ₂−σ| gives the gap estimate |θ−σ|(1/rho − 1)
            # rho ≈ |λ−σ| / |λ₂−σ|, trusted only when two consecutive
            # estimates agree (a start vector poor in the target direction
            # first shows a fast transient)
            rho = res / r_fixed if r_fixed else None
            in_basin = bool(rho is not None and rho_prev is not None and rho < 1.0
                            and rho_prev < 1.0
                            and abs(rho - rho_prev) <= 0.3 * max(rho, rho_prev)
                            and res <= 0.25 * abs(theta - sigma) * (1.0 / rho - 1.0))
            r_fixed, rho_prev = res, rho
        lam, r_last = theta, res
    if left and u is None:
        # left vector: one adjoint inverse step at the final shift; with it the
        # two-sided (Ostrowski) quotient and the conditioning check
        u = shifted_solve(lam, v, adjoint=True)
        if u is not None:
            # trust u only if it IS a left eigenvector to the same tolerance as
            # the right one (one adjoint matvec): a Krylov solve of a shifted
            # adjoint that is singular to rounding can return a vector that is not
            AHu = np.asarray(rmv(u))
            u_rel = float(np.linalg.norm(AHu - lam * u)) / max(
                unit, abs(lam), float(np.linalg.norm(AHu)))
            if not u_rel <= 1e-3:
                left_failed = u_rel
                u = None
            else:
                c = np.vdot(u, v)
                if abs(c) > 1e-6:
                    lam = float(np.real(np.vdot(u, Av) / c))
    if symmetric and Vs is not None and len(Vs) > 1:
        bound, _ = span_bound(Vs, AVs)
        if farther_than_certified(lam, bound):
            warnings.warn(
                f"rayleigh_polish converged to lam = {lam!r}, which is not the "
                f"eigenvalue nearest sigma = {sigma!r} (an eigenvalue lies within "
                f"{bound:.2e} of sigma); pass a closer sigma or more iters",
                RuntimeWarning, stacklevel=stacklevel)
    nAv = float(np.linalg.norm(Av))
    stats["residual"] = float(np.linalg.norm(Av - lam * v))
    stats["scale"] = max(stats["scale"], nAv)
    rel = stats["residual"] / max(unit, abs(lam), nAv)
    if not rel <= 1e-3:
        warnings.warn(
            f"rayleigh_polish did not converge to a real eigenpair: relative "
            f"residual ||Av - lam v|| / max(1, |lam|, ||Av||) = {rel:.2e} > 1e-3 "
            f"(complex eigenvalues near sigma, a poor seed, or too few iterations)",
            RuntimeWarning, stacklevel=stacklevel)
    elif left_failed is not None:
        warnings.warn(
            f"rayleigh_polish(symmetric=False): no left eigenvector was reached at "
            f"lam = {lam!r} (adjoint relative residual {left_failed:.1e} > 1e-3), so the "
            f"eigenvalue's conditioning cannot be checked; lam may be only a "
            f"pseudo-eigenvalue, possibly far from every eigenvalue of A",
            RuntimeWarning, stacklevel=stacklevel)
    elif u is not None:
        c = abs(np.vdot(u, v)) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-300)
        if c <= 1e-6:
            warnings.warn(
                f"rayleigh_polish(symmetric=False): the eigenvalue near sigma is "
                f"ill-conditioned (|u^H v| = {c:.1e} between unit left and right "
                f"vectors, condition number ~{1.0 / max(c, 1e-300):.1e}); lam = {lam!r} "
                f"is only a pseudo-eigenvalue — exact for a perturbation at the "
                f"residual level, possibly far from every eigenvalue of A",
                RuntimeWarning, stacklevel=stacklevel)
    return lam, stats


# ── array helpers over numpy and device (torch / CuPy) arrays.  A numpy argument
# takes the plain numpy call; a device array stays on its device.


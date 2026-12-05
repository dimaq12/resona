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
  polish one eigenvalue from a Ritz seed (`resona.of`) to machine precision,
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

from .spectral import _xp, _host, _put, _iscomplex, _dtype_of, _astype, _probe_operator

__all__ = ["exact_poly", "catastrophe_solve", "rayleigh_polish",
           "joint_diag", "polar"]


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
            raise ValueError(f"catastrophe_solve: non-finite coefficient {c!r}")
        return _GaussQ(Fraction(c.real), Fraction(c.imag)) if c.imag else Fraction(c.real)
    if isinstance(c, (float, np.floating)) and not np.isfinite(float(c)):
        raise ValueError(f"catastrophe_solve: non-finite coefficient {c!r}")
    if isinstance(c, np.integer):
        return Fraction(int(c))
    try:
        return Fraction(c)
    except (TypeError, ValueError):
        pass
    try:                                    # mpmath mpf / mpc and the like
        z = complex(c)
    except (TypeError, ValueError):
        raise TypeError(f"catastrophe_solve: unsupported coefficient {c!r}") from None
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
            raise ValueError("catastrophe_solve: the zero polynomial has no roots")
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
        raise ArithmeticError("square-free factorization lost degree")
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
        raise ValueError("catastrophe_solve needs a polynomial of degree >= 1")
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
        raise ValueError("rayleigh_polish(symmetric=True) got a non-Hermitian "
                         "operator; pass symmetric=False or use resona.cloud")


def rayleigh_polish(A, sigma: float, N: int | None = None, iters: int = 6,
                    v0=None, seed: int = 0, tol: float = 0.0,
                    symmetric: bool = True) -> float:
    """Polish ONE eigenvalue near the shift `sigma` to machine precision.

    (`sigma` is the SHIFT — a Ritz seed near the target eigenvalue, in the
    classical shifted-inverse-iteration sense; not a standard deviation.)

    Shifted inverse iteration with Rayleigh-quotient updates — cubic convergence
    for symmetric operators.  `A` is a dense/sparse matrix (real symmetric or
    complex Hermitian; λ = Re vᴴAv) OR a matvec callable (then pass N).  Seed `sigma` from `resona.of(...).nodes` (the Ritz values).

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
    if int(iters) != iters or iters < 0:
        raise ValueError(f"rayleigh_polish needs an integer iters >= 0, got {iters!r}")
    if not tol >= 0:
        raise ValueError(f"rayleigh_polish needs tol >= 0, got {tol!r}")
    iters = int(iters)
    dense = not callable(A)
    rmv = None
    if dense:
        A = np.asarray(A)
        A = A.astype(complex if np.iscomplexobj(A) else float, copy=False)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"rayleigh_polish needs a square matrix, got shape {A.shape}")
        N = A.shape[0]
        mv = lambda x: A @ x
        if not symmetric:
            AH = A.conj().T
            rmv = lambda x: AH @ x
    else:
        if N is None:
            raise ValueError("rayleigh_polish(matvec, ...) needs N")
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

    def shifted_solve(shift, x, adjoint=False):
        """Unit (A − shift)⁻¹x (adjoint: (A − shift)⁻ᴴx), or None if singular."""
        if dense:
            M = (AH if adjoint else A).copy()
            M.flat[::N + 1] -= np.conj(shift) if adjoint else shift
            try:
                y = np.linalg.solve(M, x)
            except np.linalg.LinAlgError:
                return None
        else:
            from ._krylov import minres, gmres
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
        return abs(lam - sigma) > bound + 1e-3 * bound + 1e-13 * max(1.0, abs(lam), abs(sigma))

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
    Vs, AVs = ([v], [Av]) if symmetric else (None, None)
    for _ in range(iters - 1 if left else iters):
        # the pair is already exact to rounding: the shifted operator is
        # singular, another solve can only fail — stop here
        if np.linalg.norm(Av - lam * v) <= 1e-14 * max(1.0, abs(lam)):
            break
        if not state["checked"]:
            _check_hermitian(A, mv, N, dense)
            state["checked"] = True
        if not switched and anchored >= n_anchor and (
                symmetric or anchored >= max(iters // 2, n_anchor) or in_basin):
            switched = True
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
        if tol and abs(theta - lam) <= tol * max(1.0, abs(theta)):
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
                1.0, abs(lam), float(np.linalg.norm(AHu)))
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
                RuntimeWarning, stacklevel=2)
    nAv = float(np.linalg.norm(Av))
    rel = float(np.linalg.norm(Av - lam * v)) / max(1.0, abs(lam), nAv)
    if not rel <= 1e-3:
        warnings.warn(
            f"rayleigh_polish did not converge to a real eigenpair: relative "
            f"residual ||Av - lam v|| / max(1, |lam|, ||Av||) = {rel:.2e} > 1e-3 "
            f"(complex eigenvalues near sigma, a poor seed, or too few iterations)",
            RuntimeWarning, stacklevel=2)
    elif left_failed is not None:
        warnings.warn(
            f"rayleigh_polish(symmetric=False): no left eigenvector was reached at "
            f"lam = {lam!r} (adjoint relative residual {left_failed:.1e} > 1e-3), so the "
            f"eigenvalue's conditioning cannot be checked; lam may be only a "
            f"pseudo-eigenvalue, possibly far from every eigenvalue of A",
            RuntimeWarning, stacklevel=2)
    elif u is not None:
        c = abs(np.vdot(u, v)) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-300)
        if c <= 1e-6:
            warnings.warn(
                f"rayleigh_polish(symmetric=False): the eigenvalue near sigma is "
                f"ill-conditioned (|u^H v| = {c:.1e} between unit left and right "
                f"vectors, condition number ~{1.0 / max(c, 1e-300):.1e}); lam = {lam!r} "
                f"is only a pseudo-eigenvalue — exact for a perturbation at the "
                f"residual level, possibly far from every eigenvalue of A",
                RuntimeWarning, stacklevel=2)
    return lam


# ── array helpers over numpy and device (torch / CuPy) arrays.  A numpy argument
# takes the plain numpy call; a device array stays on its device.

def _ns(x):
    """The array module of x: numpy for host arrays, else torch / cupy."""
    xp = _xp(x)
    return np if xp is None else xp.mod


def _is_torch(x):
    return _xp(x) is not None and hasattr(x, "clone") and not hasattr(x, "get")


def _mT(x):
    """Transpose of the last two axes."""
    return _ns(x).swapaxes(x, -1, -2)


def _mH(x):
    """Conjugate transpose of the last two axes."""
    x = _mT(x)
    return _ns(x).conj(x) if _iscomplex(x) else x


def _diag(x):
    """Main diagonal of the last two axes (batched)."""
    if _is_torch(x):
        return _ns(x).diagonal(x, dim1=-2, dim2=-1)
    return _ns(x).diagonal(x, axis1=-2, axis2=-1)


def _cat_axis(parts, axis):
    m = _ns(parts[0])
    cat = getattr(m, "concatenate", None) or m.cat
    return cat(parts, axis)


def _cat0(parts):
    return _cat_axis(parts, 0)


def _zeros_like(shape, like):
    """Zeros of the given shape with like's dtype, on like's device."""
    xp = _xp(like)
    if xp is None:
        return np.zeros(shape, dtype=like.dtype)
    return xp._make(xp.mod.zeros, shape, dtype=like.dtype, like=like)


def _eye_like(n, like):
    """Identity (n, n) with like's dtype, on like's device."""
    xp = _xp(like)
    if xp is None:
        return np.eye(n, dtype=like.dtype)
    return xp._make(xp.mod.eye, n, dtype=like.dtype, like=like)


def _index(idx, like):
    """Host integer index array → like's device (fancy indexing operand)."""
    xp = _xp(like)
    if xp is None:
        return idx
    return xp._make(xp.mod.asarray, idx, dtype=xp.mod.int64, like=like)


def _mask(b, like):
    """Host boolean array → like's device."""
    xp = _xp(like)
    if xp is None:
        return b
    return xp._make(xp.mod.asarray, b, dtype=xp.mod.bool, like=like)


def _all_finite(x):
    return bool(_ns(x).isfinite(x).all())


def _float_dtype(x):
    """x promoted to a floating dtype (integers → float64, float16 → float32)."""
    dt = _dtype_of(x)
    if np.issubdtype(dt, np.complexfloating):
        return x if dt in (np.complex64, np.complex128) else _astype(x, np.complex128)
    if dt in (np.float32, np.float64):
        return x
    return _astype(x, np.float32 if dt == np.float16 else np.float64)


def _real_dt(x):
    dt = _dtype_of(x)
    return np.float32 if dt in (np.float32, np.complex64) else np.float64


def _round_robin(n):
    """Circle-method tournament on m = n + (n mod 2) indices (index n is a dummy
    for odd n): max(m−1, 1) rounds, each a permutation [P, Q] of range(m) whose
    pairs (P_i, Q_i) are disjoint; every pair occurs in exactly one round.
    Round r+1 is round r advanced by `_ring_shift` (cyclically)."""
    m = n + (n % 2)
    h = m // 2
    order = np.r_[np.arange(h), np.arange(m - 1, h - 1, -1)].astype(np.int64)
    if h <= 1:
        return [order]
    step = np.r_[0, h, np.arange(1, h - 1), np.arange(h + 1, m), h - 1]
    rounds = []
    for _ in range(m - 1):
        rounds.append(order)
        order = order[step]
    return rounds


def _merge(a, b, axis, h):
    """Concatenate the updated halves P (a) and Q (b) of a [P, Q] frame of 2h
    indices along `axis`, advanced by one circle-method round:
    P' = [P₀, Q₀, P₁ … P_{h−2}], Q' = [Q₁ … Q_{h−1}, P_{h−1}]."""
    if h <= 1:
        return _cat_axis([a, b], axis)
    cut = lambda x, i, j: x[(slice(None),) * axis + (slice(i, j),)]
    return _cat_axis([cut(a, 0, 1), cut(b, 0, 1), cut(a, 1, h - 1),
                      cut(b, 1, h), cut(a, h - 1, h)], axis)


def _stack_ops(ops):
    """(K, n, n) array from a stacked array or a sequence of (n, n) matrices."""
    if isinstance(ops, (list, tuple)):
        if len(ops) == 0:
            raise ValueError("joint_diag needs at least one matrix")
        mats = [o if _xp(o) is not None else np.asarray(o) for o in ops]
        dev = [m for m in mats if _xp(m) is not None]
        if dev:
            if len(dev) != len(mats):
                raise ValueError("joint_diag: mix of host and device matrices")
            return _ns(dev[0]).stack(mats, 0)
        return np.stack(mats, 0)
    return ops if _xp(ops) is not None else np.asarray(ops)


def joint_diag(ops, unitary: bool = False, tol: float = 1e-9, max_iter: int = 100):
    """Approximate joint diagonalization of K matrices by one basis U.

    ops : stacked array (K, n, n) or a sequence of K (n, n) matrices (numpy,
          torch CPU/CUDA or CuPy; computation and results stay on that device).
    unitary : False → real orthogonal U, for real matrices; only the symmetric
          parts S_k = (A_k + A_kᵀ)/2 enter (the skew part has zero diagonal in
          every orthogonal basis).  True → complex unitary U, for general
          (non-symmetric / complex) matrices: each A_k is split into its two
          Hermitian components H = (A_k + A_kᴴ)/2 and (A_k − A_kᴴ)/(2i), so that
          |diag(Uᴴ A_k U)|² is the sum of the two Hermitian diagonals squared.
    tol : stop after the first sweep in which every rotation has |sin θ| ≤ tol,
          or after two consecutive sweeps whose gain in the criterion is at
          most (tol·scale)² (scale = max |entry| of the Hermitian parts) or
          at the rounding level of the criterion — the stagnation stop for
          families that are not exactly jointly diagonalizable.
    max_iter : maximal number of sweeps; exhausting it while rotations and
          the criterion are still moving emits a RuntimeWarning (the result
          is returned as is).

    Maximizes the joint-diagonality criterion Σ_m Σ_i |(Uᴴ H_m U)_ii|² by
    Jacobi rotations (Cardoso & Souloumiac, SIAM J. Matrix Anal. Appl. 17,
    1996).  For the index pair (p, q) the criterion's dependence on the plane
    rotation is the quadratic form vᵀ G v, G = Σ_m g_m g_mᵀ with
    g_m = (h_pp − h_qq, h_pq + h_qp, i(h_qp − h_pq)) real, over unit vectors v;
    the optimal rotation is read off the dominant eigenvector of G (closed form
    for the 2×2 real case, a batched 3×3 eigh in the complex case).  Each sweep
    visits all n(n−1)/2 pairs in the round-robin order of n−1 rounds of n/2
    disjoint pairs; rotations on disjoint pairs commute and change disjoint
    diagonal entries, so one round is applied as a single batched update and
    each rotation is the exact maximizer for its pair — the criterion is
    monotonically non-decreasing.  Rotations whose plane carries no
    information (G at the rounding level, or a degenerate dominant eigenvalue
    already attained) are skipped, so a basis that is not identifiable from the
    family (a common degenerate subspace) is left as is.  Accumulated U is
    re-orthonormalized once at the end in float64 (compact SVD of an n×n
    matrix), giving ‖UᴴU − I‖_F at the rounding level of the input dtype.
    The sweeps start from the eigenbasis of one fixed generic combination
    Σ_m θ_m H_m/‖H_m‖_F (one n×n eigh), which already diagonalizes an exactly
    commuting family; it is adopted only if it does not lower the criterion.

    Cost: O(K n³) per sweep; the number of sweeps is small (quadratic
    convergence for exactly jointly diagonalizable families).

    Returns (U, diags): U (n, n) and diags (K, n), diags[k] = diag(Uᴴ A_k U),
    on the device of `ops`.  For an exactly commuting normal family U is the
    common eigenbasis up to a permutation and phases of its columns, and
    eigenvalue degeneracies of an individual A_k are lifted by the others.
    """
    A = _stack_ops(ops)
    if A.ndim != 3 or A.shape[1] != A.shape[2]:
        raise ValueError(f"joint_diag needs (K, n, n) matrices, got shape {tuple(A.shape)}")
    if A.shape[0] == 0 or A.shape[1] == 0:
        raise ValueError("joint_diag needs K >= 1 matrices of size n >= 1")
    if not (isinstance(tol, (int, float, np.floating, np.integer)) and tol >= 0):
        raise ValueError(f"joint_diag needs tol >= 0, got {tol!r}")
    if int(max_iter) != max_iter or max_iter < 0:
        raise ValueError(f"joint_diag needs an integer max_iter >= 0, got {max_iter!r}")
    A = _float_dtype(A)
    if not _all_finite(A):
        raise ValueError("joint_diag: matrices contain non-finite entries")
    if _iscomplex(A) and not unitary:
        raise ValueError("joint_diag(unitary=False) needs real matrices; "
                         "pass unitary=True for complex input")
    m = _ns(A)
    n = A.shape[1]
    rdt = _real_dt(A)
    if unitary:
        if not _iscomplex(A):
            A = _astype(A, np.complex64 if rdt == np.float32 else np.complex128)
        AH = _mH(A)
        H = _cat0([(A + AH) * 0.5, (A - AH) * (-0.5j)])     # (A + Aᴴ)/2, (A − Aᴴ)/(2i)
    else:
        H = (A + _mT(A)) * 0.5
    M = H.shape[0]
    eps = float(np.finfo(rdt).eps)
    scale = float(m.max(m.abs(H)))
    noise = M * (16.0 * n * eps * max(scale, np.finfo(rdt).tiny)) ** 2
    real = not unitary

    # Warm start: the eigenbasis of a fixed generic combination Σ θ_m H_m /‖H_m‖
    # diagonalizes an exactly commuting family (generic θ splits degeneracies of
    # the individual H_m), leaving the sweeps only the non-commuting remainder.
    # It is kept only if it does not lower the criterion.
    U0 = None
    if n > 1 and max_iter > 0:
        nrm = _host(m.sqrt((m.abs(H) ** 2).reshape(M, -1).sum(-1)))
        theta = np.random.default_rng(20240607).uniform(0.5, 1.5, M) * np.sign(
            np.random.default_rng(7).standard_normal(M))
        theta = theta / np.where(nrm > 0, nrm, 1.0)
        th = _put(theta.astype(rdt), H)
        _, V = m.linalg.eigh((th[:, None, None] * H).sum(0))
        Hw = _mH(V) @ H @ V
        crit = lambda X: float((m.abs(_diag(X)) ** 2).sum())
        if crit(Hw) >= crit(H):
            H, U0 = Hw, V

    # Work in a rotating frame: before round r, H and the columns of U are
    # permuted so that its pairs are (i, h + i), i < h — the 2×2 rotations then
    # act on contiguous half-blocks.  Odd n is padded with one inert index.
    mp = n + (n % 2)
    h = mp // 2
    if mp != n:
        H = _cat_axis([H, _zeros_like((M, n, 1), H)], 2)
        H = _cat_axis([H, _zeros_like((M, 1, mp), H)], 1)
    orders = _round_robin(n)
    order = orders[0]
    oi = _index(order, H)
    H = H[:, oi[:, None], oi]
    U = _eye_like(mp, H)
    if U0 is not None:
        U = U0 if mp == n else _cat_axis(
            [_cat_axis([U0, _zeros_like((n, 1), U0)], 1), U[n:]], 0)
    U = U[:, oi]
    live = [_mask((o[:h] < n) & (o[h:] < n), H) if mp != n else None for o in orders]

    # stagnation: the criterion J = Σ|diag|² gains ΔJ per sweep; two sweeps
    # in a row with ΔJ at or below (tol·scale)² — or within the rounding floor
    # of J itself — end the sweeps even if some rotation is still above tol
    # (a non-commuting family whose maximizer is only approached slowly)
    Jof = lambda X: float((m.abs(_diag(X)) ** 2).sum())
    J = Jof(H)
    still_moving = False
    flat = 0
    for sweep in range(int(max_iter) if n > 1 else 0):
        smax = []
        for r in range(len(orders)):
            hpp, hqq = _diag(H[:, :h, :h]), _diag(H[:, h:, h:])
            hpq, hqp = _diag(H[:, :h, h:]), _diag(H[:, h:, :h])
            if real:
                g1, g2 = hpp - hqq, hpq + hqp                       # (M, h)
                a, b, d = (g1 * g1).sum(0), (g1 * g2).sum(0), (g2 * g2).sum(0)
                gap = m.sqrt((a - d) ** 2 + 4 * b * b)               # λ₁ − λ₂ of G
                phi = 0.5 * _atan2(m, 2 * b, a - d)                  # v = (cos φ, sin φ)
                c, s = m.cos(0.5 * phi), m.sin(0.5 * phi)
                gain = 0.5 * (gap - (a - d))                         # λ₁ − G₁₁
                tr = a + d
                skip = (tr <= noise) | ((gap <= 1e-8 * tr) & (gain <= 1e-8 * tr))
                if live[r] is not None:
                    skip = skip | ~live[r]
                c = m.where(skip, m.ones_like(c), c)
                s = m.where(skip, m.zeros_like(s), s)
                r11, r12, r21, r22 = c, -s, s, c                     # R = [[c, −s], [s, c]]
            else:
                g1 = m.real(hpp - hqq)
                g2 = m.real(hpq + hqp)
                g3 = m.real((hqp - hpq) * 1j)
                g = m.stack([g1, g2, g3], -1)                        # (M, h, 3)
                gt = m.swapaxes(g, 0, 1)                             # (h, M, 3)
                G = _mT(gt) @ gt                                     # (h, 3, 3)
                w, V = m.linalg.eigh(G)
                v = V[..., -1]                                       # dominant (h, 3)
                sgn = m.where(v[:, 0] < 0, -m.ones_like(v[:, 0]), m.ones_like(v[:, 0]))
                v = v * sgn[:, None]
                x, y, z = v[:, 0], v[:, 1], v[:, 2]
                tr = w.sum(-1)
                gain = w[:, -1] - G[:, 0, 0]
                skip = (tr <= noise) | (((w[:, -1] - w[:, -2]) <= 1e-8 * tr) & (gain <= 1e-8 * tr))
                if live[r] is not None:
                    skip = skip | ~live[r]
                c = m.sqrt(0.5 * (1.0 + x))
                c = m.where(skip, m.ones_like(c), c)
                sr = m.where(skip, m.zeros_like(y), 0.5 * y / c)
                si = m.where(skip, m.zeros_like(z), -0.5 * z / c)
                s = sr + 1j * si
                cc = c + 0j * c
                r11, r12, r21, r22 = cc, -m.conj(s), s, cc       # R = [[c, −s̄], [s, c]]
            smax.append(m.max(m.abs(s)))
            # H ← Rᴴ H R on the pairs (i, h+i), U ← U R; the result is laid out
            # directly in the frame of the next round
            top, bot = H[:, :h, :], H[:, h:, :]
            H = _merge(_cj(m, r11)[:, None] * top + _cj(m, r21)[:, None] * bot,
                       _cj(m, r12)[:, None] * top + _cj(m, r22)[:, None] * bot, 1, h)
            lf, rt = H[:, :, :h], H[:, :, h:]
            H = _merge(lf * r11 + rt * r21, lf * r12 + rt * r22, 2, h)
            lf, rt = U[:, :h], U[:, h:]
            U = _merge(lf * r11 + rt * r21, lf * r12 + rt * r22, 1, h)
            order = orders[(r + 1) % len(orders)]
        moved = float(m.max(m.stack(smax)))
        if moved <= tol:
            still_moving = False
            break
        J_new = Jof(H)
        dJ, J = J_new - J, J_new
        floor = 64.0 * eps * max(J, noise)
        if dJ <= max((tol * scale) ** 2, floor) and dJ >= -floor:
            flat += 1
            if flat >= 2:
                still_moving = False
                break
        else:
            flat = 0
        still_moving = True
    if still_moving:
        warnings.warn(
            f"joint_diag stopped at max_iter={int(max_iter)} sweeps while still "
            f"moving (largest rotation |sin| = {moved:.1e} > tol = {tol:g}, last "
            f"criterion gain {dJ:.1e}); the basis is not converged — raise "
            f"max_iter or tol", RuntimeWarning, stacklevel=2)

    inv = np.empty(mp, dtype=np.int64)
    inv[order] = np.arange(mp)
    U = U[:, _index(inv, U)][:n, :n]
    U = _reorthonormalize(U)
    D = _diag(_mH(U) @ A @ U)
    return U, D


def _atan2(m, y, x):
    f = getattr(m, "arctan2", None) or m.atan2
    return f(y, x)


def _cj(m, x):
    return m.conj(x) if _iscomplex(x) else x


def _reorthonormalize(U):
    """Nearest orthogonal / unitary matrix to a nearly orthogonal U, computed
    in float64 / complex128 (compact SVD, n×n) and cast back to U's dtype."""
    dt = _dtype_of(U)
    hi = np.complex128 if np.issubdtype(dt, np.complexfloating) else np.float64
    W = _astype(U, hi)
    L, _, Rh = _ns(W).linalg.svd(W, full_matrices=False)
    return _astype(L @ Rh, dt)


def _gd_weights(s, m, n, rtol):
    """Gavish–Donoho shrinkage ratios w_i = η(y_i)/y_i ∈ [0, 1) for the singular
    values s (host, (B, k), descending) of B noisy m×n matrices.

    The noise level is read from the bulk: σ̂√N = s_med/√μ_β (N = max(m, n),
    β = min/max, μ_β the Marchenko–Pastur median); y = s/(σ̂√N) and η is the
    Frobenius-optimal shrinker η(y) = √((y² − β − 1)² − 4β)/y for
    y > 1 + √β, 0 below the bulk edge (Gavish & Donoho, IEEE Trans. Inf.
    Theory 63, 2017).  A zero median (no noise bulk: fewer than half the
    modes nonzero) falls back to w_i = [s_i > rtol·s_max]."""
    from .cost import _mp_median
    N, k = max(m, n), min(m, n)
    beta = k / N
    unit = np.median(s, axis=-1, keepdims=True) / np.sqrt(_mp_median(beta))
    exact = s > rtol * s[:, :1]                       # noiseless fallback (zero median)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = s / np.where(unit > 0, unit, 1.0)
        q = np.maximum((y * y - beta - 1.0) ** 2 - 4.0 * beta, 0.0)
        w = np.where(y > 1.0 + np.sqrt(beta), np.sqrt(q) / (y * y), 0.0)
    w = np.where(unit > 0, w, exact.astype(float))
    return np.clip(w, 0.0, 1.0)


def _gram_polar(X, w=None, V=None):
    """X V diag(w^{−1/2}) Vᴴ from the eigendecomposition XᴴX = V diag(w) Vᴴ
    (batched, m ≥ n, full column rank) — the exact polar factor up to
    rounding of order ε κ²; passed (w, V) are reused."""
    mod = _ns(X)
    if w is None:
        w, V = mod.linalg.eigh(_mH(X) @ X)
    inv = 1.0 / mod.sqrt(w)
    return X @ ((V * _astype(inv, _dtype_of(V), copy=False)[:, None, :]) @ _mH(V))


def _orth_correct(Q):
    """Remove a small orthogonality defect of a (batched) tall Q with
    QᴴQ = I + E, ‖E‖ ≪ 1: Q ← Q (I − E/2 + 3E²/8), the second-order Taylor
    expansion of Q (QᴴQ)^{−1/2} = polar(Q).  The error contracts cubically,
    ‖E′‖ = O(‖E‖³); it is applied (at most four times) only to matrices whose
    condition number is already 1 + O(‖E‖) — never to the input of `polar`
    itself — and stops once max|E| is at the rounding level."""
    mod = _ns(Q)
    n = Q.shape[-1]
    I = _eye_like(n, Q)
    tol = 16.0 * float(np.finfo(_real_dt(Q)).eps)
    for _ in range(4):
        E = _mH(Q) @ Q - I
        e = float(mod.max(mod.abs(E)))
        if not e > tol or not e < 0.5:
            break
        Q = Q @ (I - 0.5 * E + 0.375 * (E @ E))
    return Q


def _svd_orth(X):
    """Compact SVD (batched, m ≥ n) whose singular-vector bases are
    orthonormal to working precision: U and V each get `_orth_correct`
    (their condition number is 1 + δ, δ the backend's orthogonality loss).
    Some GPU float32 SVD drivers return bases with δ ~ 1e-4 (and their
    eigensolvers converge only slowly on QᴴQ ≈ I, hence the polynomial
    correction); LAPACK's bases are left unchanged at rounding level."""
    mod = _ns(X)
    U, s, Vh = mod.linalg.svd(X, full_matrices=False)
    return _orth_correct(U), s, _mH(_orth_correct(_mH(Vh)))


def polar(X, denoise: bool = False, rtol: float = 1e-12):
    """Polar factor Q = U Vᴴ of X = U Σ Vᴴ, for one (m, n) matrix or a batch
    (..., m, n); real or complex; numpy, torch (CPU/CUDA) or CuPy — computed
    and returned on X's device with X's dtype.

    Q is the semi-orthogonal / semi-unitary factor of X = Q P (m ≥ n: QᴴQ = I_n;
    m < n: QQᴴ = I_m), the nearest such matrix to X in every unitarily
    invariant norm.  No iterative scheme is used.  Per batch member:

    • well conditioned (κ = s_max/s_min ≤ ε^{−1/4}, ε the dtype's machine
      epsilon — about 8e3 in float64, 55 in float32): the smaller Gram
      matrix G = XᴴX (or XXᴴ) is eigendecomposed, G = V diag(s²) Vᴴ, and
      Q₁ = X V diag(1/s) Vᴴ; its orthogonality defect E = Q₁ᴴQ₁ − I of
      order ε κ² is then removed by the cubically convergent correction
      Q = Q₁ (I − E/2 + 3E²/8) (one or two steps on a matrix with
      κ(Q₁) = 1 + O(ε κ²) — never on X itself) — GEMM-rich and cheaper than
      an SVD.
    • otherwise (ill conditioned, rank deficient): the compact SVD
      X = U diag(s) Vᴴ, and Q = U diag(w) Vᴴ with w_i = 1 for s_i > rtol·s_max
      and w_i = 0 otherwise — singular directions at or below rtol·s_max are
      zeroed, the retained modes are orthonormal to working precision at any
      conditioning (in float32 at κ = 1e7, ‖QᴴQ − I‖ on the retained modes is
      ~1e-6; both singular-vector bases get the same small correction,
      which removes the orthogonality loss of GPU float32 SVD drivers).
      The default rtol keeps every mode the arithmetic resolves in
      float64; in float32 singular values below ~1e-7·s_max are rounding
      noise, so pass rtol ≈ max(m, n)·1.2e-7 to drop a numerical null space.

    denoise=True: noise-robust polar factor for data X = S + σZ with σ unknown.
    The singular values are weighted by the Gavish–Donoho optimal shrinkage
    ratios, Q = U diag(w) Vᴴ with w_i = η(y_i)/y_i ∈ [0, 1), where
    y_i = s_i/(σ̂ √max(m, n)), σ̂ read from the median singular value through
    the Marchenko–Pastur median, and η(y) = √((y² − β − 1)² − 4β)/y the
    Frobenius-optimal shrinker (zero at and below the bulk edge 1 + √β,
    β = min/max).  Directions inside the noise bulk are suppressed entirely,
    strong signal directions get w → 1; the result is no longer exactly
    semi-orthogonal (its singular values are the w_i).  Always uses the SVD.

    rtol : relative singular-value cutoff (≥ 0) of the SVD path.
    """
    if not (isinstance(rtol, (int, float, np.floating, np.integer)) and rtol >= 0):
        raise ValueError(f"polar needs rtol >= 0, got {rtol!r}")
    X = X if _xp(X) is not None else np.asarray(X)
    if X.ndim < 2:
        raise ValueError(f"polar needs a matrix (..., m, n), got shape {tuple(X.shape)}")
    X = _float_dtype(X)
    shape = tuple(X.shape)
    m_, n_ = shape[-2], shape[-1]
    if 0 in shape:
        return _zeros_like(shape, X)
    if not _all_finite(X):
        raise ValueError("polar: X contains non-finite entries")
    if m_ < n_:                                       # Q(X) = Q(Xᴴ)ᴴ
        return _mH(polar(_mH(X), denoise=denoise, rtol=rtol))
    mod = _ns(X)
    B = int(np.prod(shape[:-2], dtype=np.int64))
    Xb = X.reshape((B, m_, n_))
    # Q is scale invariant: normalize each slice by its largest entry so the
    # Gram matrix neither overflows nor underflows (zero slices left as is)
    amax = mod.abs(Xb).reshape((B, -1))
    amax = amax.amax(-1) if _is_torch(amax) else amax.max(axis=-1)
    amax = mod.where(amax > 0, amax, mod.ones_like(amax))
    Xb = Xb / amax[:, None, None]
    rdt = _real_dt(X)
    eps = float(np.finfo(rdt).eps)

    if not denoise:
        w, V = mod.linalg.eigh(_mH(Xb) @ Xb)          # ascending, (B, n)
        wh = _host(w)
        good = (wh[:, -1] > 0) & (wh[:, 0] >= wh[:, -1] * eps ** 0.5)   # κ ≤ ε^{−1/4}
        if good.all():
            return _orth_correct(_gram_polar(Xb, w, V)).reshape(shape)
        Q = _zeros_like((B, m_, n_), Xb)
        if good.any():
            gi = _index(np.flatnonzero(good), Xb)
            Q[gi] = _orth_correct(_gram_polar(Xb[gi], w[gi], V[gi]))
        bi = _index(np.flatnonzero(~good), Xb)
        U_, s, Vh = _svd_orth(Xb[bi])
        sh = _host(s)
        keep = ((sh > rtol * sh[:, :1]) & (sh > 0)).astype(rdt)
        Q[bi] = (U_ * _astype(_put(keep, s), _dtype_of(U_), copy=False)[:, None, :]) @ Vh
        return Q.reshape(shape)

    U_, s, Vh = _svd_orth(Xb)
    wk = _gd_weights(_host(s).astype(np.float64), m_, n_, rtol).astype(rdt)
    wk = _put(wk, s)
    Q = (U_ * _astype(wk, _dtype_of(U_), copy=False)[:, None, :]) @ Vh
    return Q.reshape(shape)

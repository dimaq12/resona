"""Chebyshev propagation y = e^{sA}·v for a Hermitian operator A.

On a spectral interval [a, b] ⊇ σ(A) write λ = c + r·x with c = (a + b)/2,
r = (b − a)/2.  The Jacobi–Anger expansion

    e^{sλ} = e^{sc} · e^{w x},   w = s·r,   e^{w x} = Σ_k ε_k I_k(w) T_k(x)   (ε_0 = 1, ε_k = 2)

turns e^{sA}·v into a sum of Chebyshev vectors T_k(X)·v, X = (A − cI)/r, which
obey the three-term recurrence T_{k+1} = 2X·T_k − T_{k−1}.  The loop holds four
vectors and issues matvecs and axpys only: no inner product, no reduction, so
on a device it never synchronises with the host.  ``I_k(−iz) = (−i)^k J_k(z)``
covers the unitary case e^{−itA} = ('exp', −1j·t).

The coefficients come from a Miller backward recurrence (NumPy only), scaled
by e^{−w'} with w' = ±w, Re w' ≥ 0, so that |g_k| ≤ (|w|/2)^k / k!.  The term
count K is the smallest one whose computed tail plus the rigorous factorial
tail beyond the computed range is at most ``rtol``.

The default interval is read from two restarted-Lanczos runs (smallest and
largest eigenpair, ``_core._krylov.eigsh``) widened by their residual norms
and by 10⁻³ of the width.  With ``certify=True`` the norm ‖T_K(X)v‖ is compared
with ‖v‖ after the loop: |T_K| ≤ 1 on [−1, 1], so a growth beyond 1 + √ε means
the spectrum leaves the interval and the call raises ``DomainError``.  With
K = 0 the loop would never apply A, so certify then spends one matvec on X·v.

A spectrum record (``operator.probe``) carries interior Gauss nodes; their hull
is used as is only when its Krylov certificate excludes a hidden edge
eigenvalue, otherwise the edges are bounded by the Lanczos runs above.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from typing import Any, Optional, Tuple

import numpy as np

from ._backend import _as_operator, _check_operator_dtype, _complexified, _safe_host_norm, _xp
from .errors import (DemandViolated, DomainError, InvalidArgument, NonFiniteInput, NotHermitian,
                     PrecisionLoss, ShapeError)

__all__ = ["ChebyshevCert", "chebyshev_propagate", "bessel", "bessel_scaled", "chebyshev_terms",
           "factorial_tail", "airy_terms", "default_spectral_interval"]

EPS = float(np.finfo(float).eps)
LOG_REALMAX = math.log(np.finfo(float).max)
_PI_CACHE: Tuple[int, Any] = (0, None)


def _decimal_pi(prec: int) -> Decimal:
    """Gauss-Legendre AGM pi to ``prec`` decimal digits (pure stdlib, cached)."""
    global _PI_CACHE
    if _PI_CACHE[0] >= prec and _PI_CACHE[1] is not None:
        return _PI_CACHE[1]
    work = prec + 12
    with localcontext() as ctx:
        ctx.prec = work
        a = Decimal(1)
        b = Decimal(1) / Decimal(2).sqrt()
        t = Decimal(1) / Decimal(4)
        p = Decimal(1)
        for _ in range(int(math.ceil(math.log2(work))) + 2):
            an = (a + b) / 2
            b = (a * b).sqrt()
            t -= p * (a - an) ** 2
            a = an
            p *= 2
        pi_val = +(a + b) ** 2 / (4 * t)
    _PI_CACHE = (prec, pi_val)
    return pi_val


def _exact_exp_center_ldexp(s: complex, c: float, shift: complex) -> Tuple[complex, int]:
    """Return ``(phase_mant, k_exp2)`` such that ``exp(s * c + shift) == phase_mant * 2**k_exp2``
    to < 1 ULP without premature overflow or underflow of the scalar exponential factor."""
    if (abs(s.real) + abs(s.imag)) * abs(c) + abs(shift.real) + abs(shift.imag) <= 16.0:
        return complex(np.exp(s * c + shift)), 0
    re_q = Fraction(s.real) * Fraction(c) + Fraction(shift.real)
    im_q = Fraction(s.imag) * Fraction(c) + Fraction(shift.imag)
    re_approx = abs(float(re_q))
    im_abs = abs(float(im_q))
    re_digits = int(math.ceil(math.log10(re_approx))) + 2 if re_approx >= 1.0 else 1
    mag_digits = int(math.ceil(math.log10(im_abs))) + 1 if im_abs >= 1.0 else 1
    prec = max(64, mag_digits + 32, re_digits + 32)
    with localcontext() as ctx:
        ctx.prec = prec
        ln2_dec = Decimal(2).ln()
        re_dec = Decimal(re_q.numerator) / Decimal(re_q.denominator)
        k_exp2 = int((re_dec / ln2_dec).to_integral_value(rounding=ROUND_HALF_EVEN))
        rem_dec = re_dec - k_exp2 * ln2_dec
        mag = float(rem_dec.exp())
        if im_q == 0:
            return complex(mag, 0.0), k_exp2
        pi_dec = _decimal_pi(prec)
        half_pi = pi_dec / 2
        im_dec = Decimal(im_q.numerator) / Decimal(im_q.denominator)
        q_quad = int((im_dec / half_pi).to_integral_value(rounding=ROUND_HALF_EVEN))
        theta = float(im_dec - q_quad * half_pi)
    ct, st = math.cos(theta), math.sin(theta)
    quad = q_quad & 3
    if quad == 0:
        cs, sn = ct, st
    elif quad == 1:
        cs, sn = -st, ct
    elif quad == 2:
        cs, sn = -ct, -st
    else:
        cs, sn = st, -ct
    return complex(mag * cs, mag * sn), k_exp2


def _exact_exp_center(s: complex, c: float, shift: complex) -> complex:
    """Evaluate exp(s * c + shift) accurately to < 1 ULP even when |s * c| >> 1."""
    mant, k_exp2 = _exact_exp_center_ldexp(s, c, shift)
    if k_exp2 == 0:
        return mant
    if k_exp2 > 1024:
        raise PrecisionLoss("e^(s*c + shift) overflows working precision")
    if k_exp2 < -1075:
        return 0.0 + 0.0j
    try:
        return complex(math.ldexp(mant.real, k_exp2), math.ldexp(mant.imag, k_exp2))
    except OverflowError as exc:
        raise PrecisionLoss("e^(s*c + shift) overflows working precision") from exc


def _ldexp_arr(x, exp2: int):
    """Exact power-of-two scaling of a real/complex host or device array."""
    if exp2 == 0:
        return x
    if _xp(x) is None:
        arr = np.asarray(x)
        with np.errstate(over="ignore", under="ignore"):
            if np.iscomplexobj(arr):
                return np.ldexp(arr.real, exp2) + 1j * np.ldexp(arr.imag, exp2)
            return np.ldexp(arr, exp2)
    rem = int(exp2)
    out = x
    while rem != 0:
        step = max(-1000, min(1000, rem))
        out = out * math.ldexp(1.0, step)
        rem -= step
    return out


@dataclass(frozen=True)
class ChebyshevCert:
    """Self-certificate of a Chebyshev propagation (second output of
    ``operator.apply(..., engine='chebyshev')``).

    ``K``                      number of Chebyshev terms used
    ``tail_bound``             Σ_{K<k≤Kmax} 2|g_k| + Σ_{k>Kmax} 2(|w|/2)^k/k!, the truncation
                               error relative to max_{[a,b]}|e^{sλ}|·‖v‖ (recomputable from
                               ``bessel_scaled(w, Kmax)``)
    ``rounding_bound``         2(K+1)·√n·ε·Σ 2|g_k|: the floor no ``rtol`` can go below
    ``error_bound``            tail_bound + rounding_bound (same relative scale); with K = 0 the
                               tail part is at least the measured linear term |s|·r·‖Xv‖/‖v‖
    ``spectral_interval``      the interval (a, b) used
    ``interval_ok``            ‖T_K(X)v‖ ≤ (1 + √ε)‖v‖ after the loop, ‖X·v‖ for K = 0 (None with
                               certify=False)
    ``interval_ratio``         the measured ‖T_K(X)v‖ / ‖v‖ (None with certify=False)
    ``inner_products``         inner products inside the recurrence (always 0)
    ``final_norms``            reductions after the loop: 2 with certify (‖v‖, ‖T_K v‖), else 0
    ``setup_inner_products``   inner products spent before the loop: the self-adjointness
                               probe of a matrix-free operator (2) and, when the interval
                               is computed, the Lanczos runs (counted as 2 per matvec)
    ``matvecs``                operator applications inside the recurrence (= K; 1 for K = 0 with
                               certify, the check of X·v)
    ``setup_matvecs``          operator applications before the loop (probe + interval; a spectrum
                               record without a certified hull adds the Lanczos edge runs)
    ``airy_K``                 Debye–Airy estimate |w| + 2^{-1/3}(1.5 ln(1/rtol))^{2/3}|w|^{1/3}
                               of K (diagnostic)
    ``z``                      |w| = |s|·r, the dimensionless size of the exponent
    ``rtol``                   the truncation target
    ``accept``                 tail_bound ≤ rtol and interval_ok is not False
    """

    K: int
    tail_bound: float
    rounding_bound: float
    error_bound: float
    spectral_interval: Tuple[float, float]
    interval_ok: Optional[bool]
    interval_ratio: Optional[float]
    inner_products: int
    final_norms: int
    setup_inner_products: int
    matvecs: int
    setup_matvecs: int
    airy_K: float
    z: float
    rtol: float
    accept: bool

    def __bool__(self):
        return bool(self.accept)

    @property
    def certified(self) -> bool:
        return bool(self.accept)

    @property
    def tier(self) -> str:
        return "proven_enclosure" if (self.accept and self.interval_ok is True) else "a_posteriori_estimate"

    @property
    def kind(self) -> str:
        return "deterministic_chebyshev_truncation"

    @property
    def assumptions(self) -> Tuple[str, ...]:
        return ("hermitian_operator", "spectrum_contained_in_interval")

    @property
    def failure_probability(self) -> Optional[float]:
        return 0.0 if (self.accept and self.interval_ok is True) else None

    @property
    def roundoff_accounted(self) -> bool:
        return True

    @property
    def scope(self) -> str:
        return "hermitian_exponential_action"


# ── Bessel coefficients (Miller backward recurrence, NumPy only) ──────────────
def bessel_scaled(w, kmax: int):
    """Scaled modified Bessel values of a real or complex argument.

    Returns ``(g, shift)`` with ``e^{w x} = e^{shift} Σ_k ε_k g_k T_k(x)``:
    ``shift = w'`` and ``g_k = e^{−w'} I_k(w') (±1)^k``, where w' = w when
    Re w ≥ 0 and w' = −w otherwise (I_k(−w) = (−1)^k I_k(w)).  The backward
    recurrence I_{k−1} = I_{k+1} + (2k/w') I_k starts well above max(kmax, |w|)
    and is normalised by the generating identity Σ ε_k I_k(w') = e^{w'}.
    A real w keeps the whole computation real."""
    kmax = int(kmax)
    if kmax < 0:
        raise InvalidArgument("kmax must be >= 0")
    w = complex(w)
    real = (w.imag == 0.0)
    flip = w.real < 0
    wp = -w if flip else w
    aw = abs(wp)
    dt = float if real else complex
    if aw == 0.0:
        g = np.zeros(kmax + 1, dt)
        g[0] = 1.0
        return g, (0.0 if real else 0j)
    wv = wp.real if real else wp
    start = int(max(kmax, aw) + 30 + 4 * math.sqrt(max(kmax, aw)))
    start += start % 2
    f = np.zeros(start + 2, dt)
    f[start] = 1e-300
    for k in range(start, 0, -1):
        f[k - 1] = f[k + 1] + (2.0 * k / wv) * f[k]
        if abs(f[k - 1]) > 1e250:
            f[k - 1:] *= 1e-250
    S = f[0] + 2.0 * f[1:].sum()
    g = f[:kmax + 1] / S
    if flip:
        g = g * (-1.0) ** np.arange(kmax + 1)
    return g, wv


def bessel(kmax: int, x, kind: str = "I"):
    """Bessel values of orders 0..kmax at a real or complex x, NumPy only.

    ``kind='I'``: modified I_k(x); ``kind='J'``: J_k(x) = i^k I_k(−i x).
    Computed as e^{shift}·g_k from ``bessel_scaled`` (overflows for huge Re x,
    where only the scaled values are meaningful)."""
    if kind not in ("I", "J"):
        raise InvalidArgument("kind must be 'I' or 'J'")
    x = complex(x)
    arg = x if kind == "I" else -1j * x
    g, sh = bessel_scaled(arg, kmax)           # g_k = e^{-shift} I_k(arg), sign folded in
    out = g * np.exp(sh)
    if kind == "J":
        out = (1j ** np.arange(int(kmax) + 1)) * out
    return out.real if x.imag == 0.0 else out


def factorial_tail(z: float, K: int, terms: int = 400) -> float:
    """Rigorous Σ_{k>K} 2 (z/2)^k / k!, summed in log space."""
    z = float(z)
    if z == 0.0:
        return 0.0
    tot = 0.0
    for k in range(int(K) + 1, int(K) + 1 + terms):
        lt = math.log(2.0) + k * math.log(z / 2.0) - math.lgamma(k + 1)
        if lt < -800:
            break
        if lt > 700:
            return math.inf
        tot += math.exp(lt)
    return tot


def airy_terms(z: float, rtol: float) -> float:
    """Debye–Airy estimate of the term count: z + 2^{-1/3}(1.5 ln(1/rtol))^{2/3} z^{1/3}."""
    return float(z + 2 ** (-1 / 3) * (1.5 * math.log(1 / rtol)) ** (2 / 3) * z ** (1 / 3))


def chebyshev_terms(w, rtol: float):
    """(K, g[:K+1], shift, tail, kmax): the smallest K whose tail is ≤ rtol.

    tail[K] = Σ_{K<k≤kmax} 2|g_k| + Σ_{k>kmax} 2(|w|/2)^k/k!; when no K ≤ kmax
    qualifies, K = kmax and the tail is reported as computed."""
    z = abs(complex(w))
    kmax = int(math.ceil(1.4 * z + 60))
    g, shift = bessel_scaled(w, kmax)
    rig = factorial_tail(z, kmax)
    a = 2.0 * np.abs(g)
    tail = np.concatenate([np.cumsum(a[::-1])[::-1][1:], [0.0]]) + rig
    ok = np.nonzero(tail <= rtol)[0]
    K = int(ok[0]) if len(ok) else kmax
    return K, g[:K + 1], shift, float(tail[K]), kmax


# ── operand handling ─────────────────────────────────────────────────────────
def _resolve_conj(x):
    if hasattr(x, "is_conj") and hasattr(x, "resolve_conj"):
        try:
            if x.is_conj():
                return x.resolve_conj()
        except Exception:                      # pragma: no cover - exotic tensor types
            pass
    return x


def _eps_of(x):
    xp = _xp(x)
    dt = np.asarray(x).dtype if xp is None else xp.npdt(x.dtype)
    if np.issubdtype(dt, np.inexact):
        return float(np.finfo(dt).eps)
    return EPS


def _norm(x):
    xp = _xp(x)
    if xp is None:
        return _safe_host_norm(x)
    return xp.norm(x)


def _colnorms(x):
    """Column norms of a 2-D block (host floats); 1-D → [‖x‖]."""
    if len(x.shape) == 1:
        return np.array([_norm(x)])
    xp = _xp(x)
    if xp is None:
        return np.array([_safe_host_norm(x[:, j]) for j in range(x.shape[1])], dtype=float)
    return xp.colnorms(x)


def _dense_defect(A):
    """‖A − Aᴴ‖_F / ‖A‖_F of a dense numpy matrix, else None."""
    if not isinstance(A, np.ndarray) or A.ndim != 2 or A.shape[0] != A.shape[1]:
        return None
    _check_operator_dtype(A)
    if not np.all(np.isfinite(A)):
        return math.nan
    if A.dtype.kind in "iub" or A.dtype == np.float16:
        A = A.astype(float)
    nA = _safe_host_norm(A)
    if nA == 0.0:
        return 0.0
    return _safe_host_norm(A - A.conj().T) / nA


def _adjoint_probe(mv, N, like=None, seed=20261206, cplx=False):
    """Relative defect |⟨y, Ax⟩ − ⟨Ay, x⟩| / (‖Ax‖‖y‖ + ‖Ay‖‖x‖) with two random
    vectors.  With ``cplx=True`` (a complex operand) the probes are complex
    Gaussians x + iy on C^N, so a map that is only R-linear (z ↦ z̄) is caught;
    real probes are also promoted to complex when the operator refuses them.
    Two matvecs, two inner products."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(N)
    y = rng.standard_normal(N)
    if cplx:
        x = x + 1j * rng.standard_normal(N)
        y = y + 1j * rng.standard_normal(N)
    xp = None if like is None else _xp(like)
    if xp is not None:
        x, y = xp.asarray(x, like=like), xp.asarray(y, like=like)
    try:
        Ax, Ay = mv(x), mv(y)
    except Exception:                          # an operator that refuses real vectors
        if cplx:
            raise
        x = x * (1.0 + 0j) if xp is None else xp.as_complex(x)
        y = y * (1.0 + 0j) if xp is None else xp.as_complex(y)
        Ax, Ay = mv(x), mv(y)
    if xp is None:
        Ax, Ay = np.asarray(Ax), np.asarray(Ay)
        lhs, rhs = complex(np.vdot(y, Ax)), complex(np.vdot(Ay, x))
        den = float(np.linalg.norm(Ax) * np.linalg.norm(y) + np.linalg.norm(Ay) * np.linalg.norm(x))
    else:
        lhs, rhs = xp.vdot(y, Ax), xp.vdot(Ay, x)
        den = xp.norm(Ax) * xp.norm(y) + xp.norm(Ay) * xp.norm(x)
    if not (np.isfinite(lhs) and np.isfinite(rhs)):
        raise NonFiniteInput("operator produced non-finite values")
    return (abs(lhs - rhs) / den) if den > 0 else 0.0


class _Counter:
    def __init__(self, mv):
        self.mv = mv
        self.n = 0

    def __call__(self, x):
        self.n += 1
        return self.mv(x)


def _host_vec(x):
    xp = _xp(x)
    return np.asarray(x) if xp is None else xp.host(x)


def default_spectral_interval(matvec, N: int, like=None, tol: float = 1e-8):
    """(a, b, matvecs): extreme Ritz values of ``_core._krylov.eigsh`` (SA and LA)
    widened by their residual norms ‖Ax − θx‖ and by 10⁻³·(b − a).

    N = 1 reads the single eigenvalue from one matvec; N ≤ 3 reads all of them
    from N matvecs.  A zero spread is widened by 10⁻³·max|λ| (1 for A = 0)."""
    from ._krylov import eigsh
    mv = _Counter(matvec)
    N = int(N)
    if N <= 3:
        cols = []
        for j in range(N):
            e = np.zeros(N)
            e[j] = 1.0
            if like is not None and _xp(like) is not None:
                e = _xp(like).asarray(e, like=like)
            cols.append(_host_vec(mv(e)))
        M = np.column_stack(cols)
        lam = np.linalg.eigvalsh(0.5 * (M + M.conj().T))
        lo, hi, rlo, rhi = float(lam[0]), float(lam[-1]), 0.0, 0.0
    else:
        v0 = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            th_lo, X_lo = eigsh(mv, N, k=1, which="SA", v0=v0, tol=tol)
            th_hi, X_hi = eigsh(mv, N, k=1, which="LA", v0=v0, tol=tol)
        lo, hi = float(np.real(th_lo[0])), float(np.real(th_hi[0]))
        rr = []
        for th, X in ((lo, X_lo), (hi, X_hi)):
            x = X[:, 0]
            r = mv(x) - th * x
            rr.append(_norm(r) / max(_norm(x), 1e-300))
        rlo, rhi = rr
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise NonFiniteInput("operator produced non-finite values")
    lo, hi = lo - rlo, hi + rhi
    spread = hi - lo
    scale = max(abs(lo), abs(hi))
    pad = 1e-3 * spread if spread > 1e-12 * scale else (1e-3 * scale if scale > 0 else 1.0)
    return lo - pad, hi + pad, mv.n


def _record_interval(si):
    """(a, b, enclosing) from a spectrum record carrying ``nodes``.

    The nodes of a Lanczos read are interior Gauss nodes: Cauchy interlacing puts
    their hull INSIDE [λ_min, λ_max], never around it.  The hull is trusted as an
    enclosure only when the record's ``KrylovCert`` is certified without a
    hidden-spike alert (no eigenvalue 1 % of the spread beyond the hull at miss
    probability 10⁻³); it is then widened by the Frobenius–Paige residual and by
    that 1 % resolution.  Otherwise ``enclosing`` is False and the caller must
    bound the edges from the operator itself."""
    nodes = np.asarray(si.nodes)
    if nodes.size == 0 or np.iscomplexobj(nodes) and np.any(nodes.imag != 0):
        raise InvalidArgument("spectral_interval: the spectrum must have real nodes")
    lo, hi = float(np.min(nodes.real)), float(np.max(nodes.real))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise NonFiniteInput("spectral_interval: the spectrum has non-finite nodes")
    scale = max(abs(lo), abs(hi))
    cert = getattr(si, "_krylov_cert", None)
    enclosing = bool(cert is not None and getattr(cert, "certified", False)
                     and not getattr(cert, "hidden_spike_alert", True))
    err = 0.0
    if cert is not None and getattr(cert, "residual_bound", None) is not None:
        err = float(cert.residual_bound) * scale
    spread = hi - lo
    frac = 1e-2 if enclosing else 1e-3
    pad = err + (frac * spread if spread > 1e-12 * scale else (frac * scale if scale > 0 else 1.0))
    return lo - pad, hi + pad, enclosing


def _is_record(si):
    return hasattr(si, "nodes") and not isinstance(si, (tuple, list, np.ndarray))


def _parse_interval(spectral_interval):
    """(a, b) from a pair or from a spectrum record (see ``_record_interval``; the
    record's hull alone, without the operator-side edge bound)."""
    si = spectral_interval
    if _is_record(si):
        a, b, _ = _record_interval(si)
        return a, b
    try:
        a, b = si
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        raise InvalidArgument("spectral_interval must be a pair (a, b), a spectrum record or None")
    if not (math.isfinite(a) and math.isfinite(b)):
        raise NonFiniteInput("spectral_interval must be finite")
    if not a < b:
        raise InvalidArgument(f"spectral_interval needs a < b; got ({a}, {b})")
    return a, b


def _to_complex(x):
    xp = _xp(x)
    if xp is None:
        return np.asarray(x, complex)
    return xp.as_complex(x)


# ── the propagator ───────────────────────────────────────────────────────────
def chebyshev_propagate(A, s, v, *, spectral_interval=None, rtol=None, certify: bool = True,
                        kmax: Optional[int] = None):
    """e^{sA}·v for a Hermitian operator A by Chebyshev propagation.

    ``A``                  dense matrix, LinearOperator, sparse matrix, device matrix or a
                           matvec callable (dimension read from v)
    ``s``                  complex exponent (unit Op⁻¹): e^{−itA} is s = −1j·t, e^{tA} is s = t
    ``v``                  (N,) or (N, p) array; torch / CuPy arrays stay on their device
    ``spectral_interval``  (a, b) ⊇ σ(A), a spectrum record, or None (computed by Lanczos); a
                           record whose hull is not certified is united with the Lanczos edges
    ``rtol``               truncation target relative to max_{[a,b]}|e^{sλ}|·‖v‖ (default 16·ε)
    ``certify``            check ‖T_K(X)v‖ ≤ (1 + √ε)‖v‖ after the loop and, for a matrix-free
                           operator, probe self-adjointness before it
    ``kmax``               force the term count (diagnostics; the tail is then reported as is)

    Returns ``(y, ChebyshevCert)``.  Raises ``NotHermitian`` for a dense non-Hermitian
    matrix, ``DemandViolated`` when the probe of a matrix-free operator fails,
    ``DomainError`` when the spectrum escapes the interval, ``PrecisionLoss`` when
    max_{[a,b]} Re(sλ) exceeds log(realmax).
    """
    if certify not in (True, False):
        raise InvalidArgument(f"certify must be True or False, got {certify!r}")
    rtol_given = rtol is not None
    rtol = 16.0 * EPS if rtol is None else float(rtol)
    if not (0.0 < rtol < 1.0):
        raise InvalidArgument(f"rtol must lie in (0, 1); got {rtol!r}")
    try:
        s = complex(s)
    except (TypeError, ValueError):
        raise InvalidArgument(f"the exponent s must be a number; got {s!r}")
    if not (math.isfinite(s.real) and math.isfinite(s.imag)):
        raise NonFiniteInput("the exponent s must be finite")
    A = _resolve_conj(A)
    v = _resolve_conj(v)
    xv = _xp(v)
    if xv is None:
        v = np.asarray(v)
        if not np.issubdtype(v.dtype, np.number):
            raise InvalidArgument("v must be a numeric array")
        work_dt = np.result_type(v.dtype, np.float64)
        if v.dtype != work_dt:
            v = v.astype(work_dt)
        if not np.all(np.isfinite(v)):
            raise NonFiniteInput("v contains NaN or inf")
    if len(v.shape) not in (1, 2) or v.shape[0] == 0:
        raise ShapeError(f"v must be (N,) or (N, p); got shape {tuple(v.shape)}")
    N = int(v.shape[0])
    dense_defect = _dense_defect(A)
    if dense_defect is not None:
        eps_A = float(np.finfo(A.dtype).eps) if np.issubdtype(A.dtype, np.inexact) else EPS
        if not np.all(np.isfinite(A)):
            raise NonFiniteInput("A contains NaN or inf")
        if dense_defect > 8.0 * eps_A * math.sqrt(N):
            raise NotHermitian(f"A is not Hermitian (‖A − Aᴴ‖_F/‖A‖_F = {dense_defect:.3g}); "
                               "the Chebyshev engine needs a real spectrum")
    if hasattr(A, "shape"):
        mv, n_op = _as_operator(A)
        if n_op != N:
            raise ShapeError(f"operator dimension {n_op} does not match len(v) = {N}")
    elif callable(A):
        mv = A
    else:
        raise InvalidArgument("A must be a matrix, a LinearOperator or a matvec callable")
    if xv is not None and xv.iscomplex(v):
        mv = _complexified(mv, xv)             # torch refuses a real matrix on a complex vector
    counter = _Counter(mv)
    setup_ip = 0
    like = v if xv is not None else None
    if certify and dense_defect is None:
        cplx_v = (xv.iscomplex(v) if xv is not None else np.iscomplexobj(v))
        d = _adjoint_probe(counter, N, like=like, cplx=cplx_v)
        setup_ip += 2
        if d > 64.0 * _eps_of(v) * math.sqrt(N):
            raise DemandViolated(f"the operator is not self-adjoint: the adjoint probe "
                                 f"|⟨y, Ax⟩ − ⟨Ay, x⟩| reads a relative defect {d:.3g}")
    if spectral_interval is None:
        a, b, nmv = default_spectral_interval(counter, N, like=like)
        setup_ip += 2 * nmv
    elif _is_record(spectral_interval):
        a, b, enclosing = _record_interval(spectral_interval)
        if not enclosing:                      # interior Gauss nodes: bound the edges from A
            a2, b2, nmv = default_spectral_interval(counter, N, like=like)
            setup_ip += 2 * nmv
            a, b = min(a, a2), max(b, b2)
    else:
        a, b = _parse_interval(spectral_interval)
    setup_mv = counter.n
    if abs(a + b) > 8.0 * abs(b - a):
        fc_exact = (Fraction(a) + Fraction(b)) / 2
        fr_exact = (Fraction(b) - Fraction(a)) / 2
        c = float(fc_exact)
        c_mid_err = float(abs(fc_exact - Fraction(c)))
        r = float(fr_exact + abs(fc_exact - Fraction(c)))
        if c_mid_err > 0.0:
            r *= (1.0 + 2.0 * EPS)
    else:
        c = 0.5 * (a + b)
        r = 0.5 * (b - a)
    lam_star = b if s.real >= 0 else a
    log_scale = s.real * lam_star
    w = s * r
    if kmax is None:
        K, g, shift, tail, km = chebyshev_terms(w, rtol)
    else:
        K = int(kmax)
        if K < 0:
            raise InvalidArgument("kmax must be >= 0")
        km = max(K + 200, int(math.ceil(1.4 * abs(w) + 60)))
        gfull, shift = bessel_scaled(w, km)
        g = gfull[:K + 1]
        tail = float(2.0 * np.abs(gfull[K + 1:]).sum() + factorial_tail(abs(w), km))

    phase_mant, k_exp2 = _exact_exp_center_ldexp(s, c, complex(shift))
    # Separate v's base-2 exponent whenever the scalar exponential or v's scale is extreme,
    # keeping normal O(1) calls zero-allocation and device calls free of extra syncs.
    v_work = v
    exp2_v = None
    nv_cached = None
    need_v_scale = (k_exp2 != 0)
    if not need_v_scale and xv is None:
        with np.errstate(over="ignore", under="ignore"):
            v_amax = float(np.max(np.abs(v))) if v.size else 0.0
        need_v_scale = (v_amax > 0.0 and not (1e-140 < v_amax < 1e140))
    if need_v_scale:
        nv_cached = _colnorms(v)
        nz_mask = nv_cached > 0.0
        if np.any(nz_mask):
            log2_scale = log_scale / math.log(2.0)
            for nv_j in nv_cached[nz_mask]:
                _, ej = math.frexp(float(nv_j))
                log2_denom = log2_scale + (ej + math.log2(math.ldexp(float(nv_j), -ej)))
                if log2_denom > 1023.9:
                    raise PrecisionLoss(
                        f"e^(sλ*)·‖v‖ overflows float64: log2(scale) = {log2_denom:.1f} > 1024")
                if log2_denom < -1021.0:
                    raise PrecisionLoss(
                        f"e^(sλ*)·‖v‖ underflows normal float64: log2(scale) = {log2_denom:.1f} < -1021")
            if len(v.shape) == 1:
                _, e0 = math.frexp(float(nv_cached[0]))
                exp2_v = int(e0)
                v_work = _ldexp_arr(v, -exp2_v)
            elif xv is None:
                exp2_cols = [math.frexp(float(nv_cached[j]))[1] if nz_mask[j] else 0
                             for j in range(v.shape[1])]
                exp2_v = exp2_cols
                v_work = np.column_stack([_ldexp_arr(v[:, j], -exp2_cols[j])
                                          for j in range(v.shape[1])])
            else:
                _, e0 = math.frexp(float(np.max(nv_cached[nz_mask])))
                exp2_v = int(e0)
                v_work = _ldexp_arr(v, -exp2_v)
        else:
            if log_scale > LOG_REALMAX - 1.0:
                raise PrecisionLoss(f"e^(sλ*) overflows: Re(s)·λ* = {log_scale:.1f} > log(realmax)")
            exp2_v = 0
    elif log_scale > LOG_REALMAX - 1.0:
        raise PrecisionLoss(f"e^(sλ*) overflows: Re(s)·λ* = {log_scale:.1f} > log(realmax)")

    # Diagonal Sterbenz pre-shift when A is an explicit matrix and |c| > 2*r:
    # for any Hermitian A with spectrum in [c - r, c + r], every diagonal entry A_ii
    # lies in [c - r, c + r].  When |c| >= 3*r, c and A_ii lie within a factor of 2,
    # so by Sterbenz's Lemma B = A - c*I is exact to 0 ULP and ||B||_2 <= r, completely
    # eliminating the (|c|/r) catastrophic cancellation in (A x - c x) / r.
    pre_shifted = False
    if r > 0.0 and abs(c) > 2.0 * r and hasattr(A, "shape") and len(A.shape) == 2:
        xa = _xp(A)
        if isinstance(A, np.ndarray):
            B_sh = A.astype(np.result_type(A.dtype, float), copy=True)
            B_sh.flat[::N + 1] -= c
            mv_sh, _ = _as_operator(B_sh)
            if xv is not None and xv.iscomplex(v):
                mv_sh = _complexified(mv_sh, xv)
            pre_shifted = True
        elif xa is not None:
            from ._backend import _eye as _dev_eye
            B_sh = A - c * _dev_eye(N, A)
            mv_sh, _ = _as_operator(B_sh)
            if xv is not None and xv.iscomplex(v):
                mv_sh = _complexified(mv_sh, xv)
            pre_shifted = True
        elif hasattr(A, "setdiag") and hasattr(A, "diagonal") and hasattr(A, "copy"):
            try:
                B_sh = A.astype(np.result_type(A.dtype, float), copy=True)
                B_sh.setdiag(B_sh.diagonal() - c)
                mv_sh, _ = _as_operator(B_sh)
                pre_shifted = True
            except Exception:
                pre_shifted = False

    mv_eps = [0.0]
    if pre_shifted:
        def X(x):
            counter.n += 1
            wx = mv_sh(x)
            if mv_eps[0] == 0.0:
                mv_eps[0] = _eps_of(wx)
            return wx / r
    else:
        def X(x):
            counter.n += 1
            wx = mv(x)
            if mv_eps[0] == 0.0:
                mv_eps[0] = _eps_of(wx)
            return (wx - c * x) / r

    # Python scalars: a numpy scalar times a device tensor would pull it to the host
    coef = [complex(x) for x in g] if np.iscomplexobj(g) else [float(x) for x in g]
    t0 = v_work
    y = coef[0] * t0
    t1 = None
    if K >= 1 or certify:
        # with K = 0 and certify the interval still needs one look at the operator:
        # T_0(X)v = v never touches A, so a false interval would pass unseen
        try:
            t1 = X(t0)
        except Exception:                      # a complex operator that refuses real v
            t0 = _to_complex(v_work)
            y = _to_complex(y)
            t1 = X(t0)
    if K >= 1:
        y = y + (2.0 * coef[1]) * t1
        for k in range(2, K + 1):
            t2 = 2.0 * X(t1) - t0
            y = y + (2.0 * coef[k]) * t2
            t0, t1 = t1, t2
    rec_mv = counter.n - setup_mv
    if phase_mant.imag == 0.0 and s.imag == 0.0 and np.isrealobj(g):
        y = float(phase_mant.real) * y
    else:
        y = complex(phase_mant) * y
    if exp2_v is None:
        if k_exp2 != 0:
            y = _ldexp_arr(y, k_exp2)
    elif isinstance(exp2_v, list):
        y = np.column_stack([_ldexp_arr(y[:, j], k_exp2 + exp2_v[j]) for j in range(y.shape[1])])
    else:
        y = _ldexp_arr(y, k_exp2 + exp2_v)
    if xv is None:
        y = np.asarray(y)
        if not np.all(np.isfinite(y)):
            raise NonFiniteInput("operator produced non-finite values")
    interval_ok, ratio, final_norms = None, None, 0
    if certify:
        last = t1                              # T_K(X)v_work, and X·v_work when K = 0
        nv = _colnorms(v_work)
        nl = _colnorms(last)
        final_norms = 2
        mask = nv > 0
        ratio = float(np.max(nl[mask] / nv[mask])) if np.any(mask) else 0.0
        if not math.isfinite(ratio):
            raise NonFiniteInput("operator produced non-finite values")
        interval_ok = bool(ratio <= 1.0 + math.sqrt(_eps_of(v)))
        if not interval_ok:
            raise DomainError(f"the spectrum escapes spectral_interval ({a:.6g}, {b:.6g}): "
                              f"‖T_K v‖/‖v‖ = {ratio:.3g} > 1 + √ε")
    gsum = float(2.0 * np.abs(g).sum())
    eps_v = max(_eps_of(v), _eps_of(y), mv_eps[0])
    if pre_shifted and abs(c) >= 3.0 * r:
        kappa_shift = 1.0
    elif pre_shifted:
        kappa_shift = max(1.0, min(4.0, (abs(c) + r) / max(r, 1e-300)))
    else:
        kappa_shift = ((abs(c) + r) / r) if r > 0.0 else 1.0
    if kappa_shift <= 4.0:
        rounding = float(2.0 * (K + 1) * math.sqrt(N) * eps_v * gsum * kappa_shift
                         + 2.0 * eps_v * (abs(w) + 1.0))
    else:
        delta_x = eps_v * (math.sqrt(N) * kappa_shift + 2.0)
        rounding = float((2.0 * (K + 1) * gsum + abs(w)) * delta_x + 2.0 * eps_v * (abs(w) + 1.0))
    err_tail = float(tail)
    if K == 0 and ratio is not None:           # the dropped linear term, measured: 2|g_1|‖Xv‖ ≤ |s|·r·‖Xv‖
        err_tail = max(err_tail, abs(w) * ratio)
    total_err = err_tail + rounding
    y_finite = bool(np.all(np.isfinite(y))) if xv is None else (ratio is None or math.isfinite(ratio))
    if rtol_given:
        ok_acc = bool(y_finite and math.isfinite(total_err) and total_err <= rtol and interval_ok is not False)
    else:
        ok_acc = bool(y_finite and math.isfinite(total_err) and tail <= rtol
                      and rounding <= math.sqrt(eps_v) and interval_ok is not False)
    cert = ChebyshevCert(K=int(K), tail_bound=float(tail), rounding_bound=rounding,
                         error_bound=total_err, spectral_interval=(float(a), float(b)),
                         interval_ok=interval_ok, interval_ratio=ratio, inner_products=0,
                         final_norms=final_norms, setup_inner_products=int(setup_ip),
                         matvecs=int(rec_mv), setup_matvecs=int(setup_mv),
                         airy_K=airy_terms(abs(w), rtol), z=float(abs(w)), rtol=float(rtol),
                         accept=ok_acc)
    return y, cert

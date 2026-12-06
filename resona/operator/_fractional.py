"""Fractional powers A^β·v and the resolvent of a time stepper.

fractional_power — Balakrishnan's formula with t = e^y,

    A^β v = (sin πβ / π) ∫_ℝ e^{βy} A (e^y I + A)⁻¹ v dy,     0 < β < 1,

discretised by the trapezoid (sinc) rule y_l = y0 + l·h.  On an eigenvalue λ
the integrand is λ^β·φ(y − ln λ) with φ(u) = e^{βu}/(1 + e^u), analytic in the
strip |Im u| < π, so the step error is ≈ 2e^{−2π²/h}: h = 2π² / ln(4/rtol).
The window [ln λ_max − L/β, ln λ_max + L/(1 − β)], L = ln(1/rtol) + ln(4/(β(1−β))),
cuts both exponential tails below rtol·λ_max^β‖v‖ (a zero or tiny eigenvalue
contributes at most that much, so a semi-definite singular A is admissible).
The self-certificate reruns the rule with h/2 on a window widened by ln 10⁴ on
both sides and returns the finer value; halving h alone would not see a
truncated window.

z_resolvent — the trapezoidal Laplace transform of the stepper S(dt) ≈ e^{dt·L}:

    R_dt = dt·(½ rhs + Σ_{k≥1} e^{−z k dt} S(dt)^k rhs) = (dt/2)·coth(dt(z − L)/2)·rhs
         = (z − L)⁻¹ rhs + dt²(z − L)/12·rhs + …

An exact semigroup leaves the even powers dt², dt⁴, …; a p-th order stepper adds
dt^p, dt^{p+1}, ….  Richardson over dt, dt/2, dt/4, … eliminates the declared
orders, and the observed order of the successive defects certifies the claim.
"""
from __future__ import annotations

import inspect
import math
import numbers
import warnings

import numpy as np

from .._core._backend import _as_operator, _host, _put, _xp
from .._core._chebyshev import _adjoint_probe, _dense_defect
from .._core._krylov import eigsh, gmres, minres
from .._core._richardson import (expansion_orders, observed_orders, orders_consistent,
                                 richardson_extrapolate, successive_defects)
from .._core.errors import DomainError, InvalidArgument, NonFiniteInput, ShapeError
from ._records import FractionalPowerResult, ZResolventResult

__all__ = ["fractional_power", "z_resolvent"]

EPS = float(np.finfo(float).eps)
_WIDEN = math.log(1e4)                 # window growth of the certifying rule (ln units)


# ── fractional power ─────────────────────────────────────────────────────────
def _real_in(name, value, lo, hi):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InvalidArgument(f"{name} must be a real number; got {value!r}")
    x = float(value)
    if not (lo < x < hi):
        raise InvalidArgument(f"{name} must lie in ({lo:g}, {hi:g}); got {value!r}")
    return x


def _cut_tolerance(n, scale):
    return max(1e-14, 4.0 * n * EPS) * scale


def _check_branch(ev, n):
    """DomainError when the spectrum meets (−∞, 0) or leaves the right half-plane."""
    scale = float(np.abs(ev).max()) if ev.size else 0.0
    tol = _cut_tolerance(n, scale)
    on_cut = (np.abs(np.angle(ev + 0j)) > math.pi - 1e-8) & (np.abs(ev) > tol)
    if np.any(on_cut) or np.any(ev.real < -tol):
        raise DomainError("the spectrum of A meets the branch cut (−∞, 0) or is not accretive: "
                          f"min Re λ = {float(ev.real.min()):.3g}; A^β is defined here for "
                          "Re σ(A) ≥ 0 off the negative axis")
    return scale


def _dense_shift_apply(M):
    """(shift, x) ↦ A (shift I + A)⁻¹ x for a dense matrix; spectrum for the checks."""
    n = M.shape[0]
    d = _dense_defect(M)
    eps_M = float(np.finfo(np.result_type(M.dtype, np.float32)).eps)
    if d is not None and d <= 8.0 * eps_M * math.sqrt(n):
        Mh = 0.5 * (M + M.conj().T)
        lam, V = np.linalg.eigh(Mh)
        VH = V.conj().T

        def shift_apply(shift, x):
            c = VH @ x
            r = lam / (shift + lam)
            return V @ (r[:, None] * c if c.ndim == 2 else r * c)
        return shift_apply, lam.astype(complex)
    ev = np.linalg.eigvals(M)
    eye = np.eye(n)

    def shift_apply(shift, x):
        return M @ np.linalg.solve(shift * eye + M, x)
    return shift_apply, ev


def _matrix_free_shift_apply(mv, N, rtol):
    """Shifted solves by MINRES (self-adjoint operator) or GMRES (general);
    the spectral scale and the branch check from Lanczos / Arnoldi Ritz values."""
    hermitian = _adjoint_probe(mv, N) <= 64.0 * EPS * math.sqrt(N)
    tol = max(1e-3 * rtol, 1e-15)
    if N <= 3:
        cols = [np.asarray(mv(np.eye(N)[:, j])) for j in range(N)]
        M = np.column_stack(cols)
        ev = np.linalg.eigvalsh(0.5 * (M + M.conj().T)).astype(complex) if hermitian \
            else np.linalg.eigvals(M)
    elif hermitian:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, Xl = eigsh(mv, N, k=1, which="SA", tol=1e-8)
            hi, Xh = eigsh(mv, N, k=1, which="LA", tol=1e-8)
        rl = float(np.linalg.norm(mv(Xl[:, 0]) - lo[0] * Xl[:, 0]))
        rh = float(np.linalg.norm(mv(Xh[:, 0]) - hi[0] * Xh[:, 0]))
        lo_v = float(lo[0])
        if abs(lo_v) <= rl:                    # a zero mode within the residual
            lo_v = 0.0
        ev = np.array([lo_v, float(hi[0]) + rh], complex)
    else:
        k = min(N, 40)
        rng = np.random.default_rng(20261206)
        q = rng.standard_normal(N)
        Q = np.zeros((N, k + 1), complex)
        H = np.zeros((k + 1, k), complex)
        Q[:, 0] = q / np.linalg.norm(q)
        m = k
        for j in range(k):
            w = np.asarray(mv(Q[:, j]), complex)
            for _ in range(2):
                h = Q[:, :j + 1].conj().T @ w
                w = w - Q[:, :j + 1] @ h
                H[:j + 1, j] += h
            H[j + 1, j] = np.linalg.norm(w)
            if H[j + 1, j] <= 1e-14 * max(np.abs(H[:j + 2, :j + 1]).max(), 1e-300):
                m = j + 1
                break
            Q[:, j + 1] = w / H[j + 1, j]
        ev = np.linalg.eigvals(H[:m, :m])
        ev = np.concatenate([ev, [2.0 * float(np.abs(ev).max())]])   # margin above the Ritz hull

    def shift_apply(shift, x):
        op = lambda u: shift * u + np.asarray(mv(u))          # noqa: E731
        if hermitian:
            sol, _ = minres(op, x, rtol=tol)
        else:
            sol, _ = gmres(op, x, rtol=tol)
        return np.asarray(mv(sol))
    return shift_apply, ev


def _shift_apply_factory(A, N, rtol):
    """(shift_apply, eigenvalue sample) for a dense matrix or a matrix-free operator."""
    if isinstance(A, np.ndarray):
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ShapeError(f"A must be a square matrix; got shape {A.shape}")
        if A.shape[0] != N:
            raise ShapeError(f"A is {A.shape[0]}×{A.shape[0]} but len(v) = {N}")
        if not np.all(np.isfinite(A)):
            raise NonFiniteInput("A contains NaN or inf")
        return _dense_shift_apply(A.astype(complex) if A.dtype.kind == "c" else A.astype(float))
    if hasattr(A, "shape"):
        mv, n_op = _as_operator(A)
        if n_op != N:
            raise ShapeError(f"operator dimension {n_op} does not match len(v) = {N}")
    elif callable(A):
        mv = A
    else:
        raise InvalidArgument("A must be a matrix, a LinearOperator or a matvec callable")
    return _matrix_free_shift_apply(mv, N, rtol)


def _window(lmax, beta, L):
    """(y0, y1): the ln t window of the first rule."""
    return math.log(lmax) - L / beta, math.log(lmax) + L / (1.0 - beta)


def _quadrature(shift_apply, beta, v, y0, y1, h):
    ys = np.arange(y0, y1 + 0.5 * h, h)
    acc = None
    for y in ys:
        term = math.exp(beta * y) * shift_apply(math.exp(y), v)
        acc = term if acc is None else acc + term
    return (math.sin(math.pi * beta) / math.pi) * h * acc, len(ys)


def fractional_power(A, exponent, v, *, n_nodes=None, rtol=None, certify=True):
    """A^β·v for an accretive A and 0 < β < 1 (principal branch), by sinc quadrature
    of the Balakrishnan integral over shifted solves (t + A)⁻¹.

    ``A``         dense matrix, LinearOperator, sparse matrix or matvec callable whose
                  spectrum lies in Re λ ≥ 0 off the negative axis (positive
                  semi-definite singular allowed: zero modes map to 0)
    ``exponent``  β in the open interval (0, 1)
    ``v``         (N,) or (N, p) array
    ``n_nodes``   nodes of the first rule (int ≥ 4); None derives them from rtol
                  (≈ 26 / 52 / 86 / 128 at β = ½ for rtol 1e-4 / 1e-6 / 1e-8 / 1e-10)
    ``rtol``      accuracy target relative to ‖A^β v‖ (default 1e-10)
    ``certify``   True: a second rule with h/2 on a window widened by ln 10⁴ each side;
                  its value is returned and ``estimate`` = relative difference of the rules

    Returns ``FractionalPowerResult``.  Dense operands are reduced once (eigh for a
    Hermitian matrix, LU per node otherwise); matrix-free operands use MINRES or GMRES
    per node.  Errors: ``InvalidArgument`` (β ∉ (0, 1), bad n_nodes / rtol),
    ``DomainError`` (spectrum on the branch cut or not accretive).
    Laws: (cA)^β v = c^β A^β v, (QAQᴴ)^β Qv = Q A^β v, A^β(αv) = α A^β v.
    """
    beta = _real_in("exponent", exponent, 0.0, 1.0)
    rtol = 1e-10 if rtol is None else _real_in("rtol", rtol, 0.0, 1.0)
    if certify not in (True, False):
        raise InvalidArgument(f"certify must be True or False, got {certify!r}")
    if n_nodes is not None:
        if isinstance(n_nodes, bool) or not isinstance(n_nodes, numbers.Integral) or int(n_nodes) < 4:
            raise InvalidArgument(f"n_nodes must be an int >= 4 or None; got {n_nodes!r}")
        n_nodes = int(n_nodes)
    ref = v if _xp(v) is not None else None
    if _xp(A) is not None:
        A = _host(A)
    vh = np.asarray(_host(v))
    if not np.issubdtype(vh.dtype, np.number):
        raise InvalidArgument("v must be a numeric array")
    if vh.ndim not in (1, 2) or vh.shape[0] == 0:
        raise ShapeError(f"v must be (N,) or (N, p); got shape {vh.shape}")
    if not np.all(np.isfinite(vh)):
        raise NonFiniteInput("v contains NaN or inf")
    vh = vh.astype(complex if vh.dtype.kind == "c" else float)
    N = vh.shape[0]
    shift_apply, ev = _shift_apply_factory(A, N, rtol)
    lmax = _check_branch(np.asarray(ev), N)
    L = math.log(1.0 / rtol) + math.log(4.0 / (beta * (1.0 - beta)))
    if lmax == 0.0:                            # A = 0: every mode is a zero mode
        y = np.zeros_like(vh)
        return FractionalPowerResult(y=_put(y, ref), exponent=beta, n_nodes=0, h=0.0,
                                     window=(0.0, 0.0), estimate=0.0 if certify else None,
                                     accept=True if certify else None, shift_solves=0,
                                     n_nodes_fine=0 if certify else None, rtol=rtol,
                                     lambda_max=0.0)
    y0, y1 = _window(lmax, beta, L)
    if n_nodes is None:
        h = 2.0 * math.pi ** 2 / math.log(4.0 / rtol)
    else:
        h = (L / beta + L / (1.0 - beta)) / (n_nodes - 1)
    if vh.ndim == 2 and not isinstance(A, np.ndarray):
        cols = [fractional_power(A, beta, vh[:, j], n_nodes=n_nodes, rtol=rtol, certify=certify)
                for j in range(vh.shape[1])]
        y = np.column_stack([c.y for c in cols])
        est = None if not certify else max(c.estimate for c in cols)
        c0 = cols[0]
        return FractionalPowerResult(y=_put(y, ref), exponent=beta, n_nodes=c0.n_nodes, h=c0.h,
                                     window=c0.window, estimate=est,
                                     accept=None if not certify else bool(est <= rtol),
                                     shift_solves=sum(c.shift_solves for c in cols),
                                     n_nodes_fine=c0.n_nodes_fine, rtol=rtol, lambda_max=c0.lambda_max)
    Q1, m1 = _quadrature(shift_apply, beta, vh, y0, y1, h)
    if not certify:
        y = _realify(Q1, vh, ev)
        return FractionalPowerResult(y=_put(y, ref), exponent=beta, n_nodes=m1, h=h, window=(y0, y1),
                                     estimate=None, accept=None, shift_solves=m1, rtol=rtol,
                                     lambda_max=lmax)
    Q2, m2 = _quadrature(shift_apply, beta, vh, y0 - _WIDEN / beta, y1 + _WIDEN / (1.0 - beta), 0.5 * h)
    n2 = float(np.linalg.norm(Q2))
    diff = float(np.linalg.norm(Q1 - Q2))
    est = diff / n2 if n2 > 0 else (0.0 if diff == 0 else math.inf)
    if not (math.isfinite(est) and np.all(np.isfinite(Q2))):
        raise NonFiniteInput("the quadrature produced non-finite values")
    y = _realify(Q2, vh, ev)
    return FractionalPowerResult(y=_put(y, ref), exponent=beta, n_nodes=m1, h=h, window=(y0, y1),
                                 estimate=est, accept=bool(est <= rtol), shift_solves=m1 + m2,
                                 n_nodes_fine=m2, rtol=rtol, lambda_max=lmax)


def _realify(y, v, ev):
    """Real result for a real operand and real v (the quadrature is real then)."""
    y = np.asarray(y)
    if np.iscomplexobj(y) and not np.iscomplexobj(v) and float(np.abs(y.imag).max(initial=0.0)) == 0.0:
        return y.real
    return y


# ── Z-resolvent ──────────────────────────────────────────────────────────────
def _accepts_dt(step):
    """True iff step can be called as step(u, dt)."""
    try:
        sig = inspect.signature(step)
    except (TypeError, ValueError):
        return True
    pos = 0
    for p in sig.parameters.values():
        if p.kind == p.VAR_POSITIONAL:
            return True
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            pos += 1
    return pos >= 2


def _vnorm(x):
    xp = _xp(x)
    return float(np.linalg.norm(np.ravel(x))) if xp is None else xp.norm(x)


def _laplace_series(step, z, rhs, dt, max_terms, window=50):
    """dt·(½ rhs + Σ_{k≥1} e^{−zk dt} S(dt)^k rhs) until the terms fall below 1e-17 of the sum."""
    acc = 0.5 * rhs
    u = rhs
    q = complex(np.exp(-z * dt))
    q = q.real if q.imag == 0.0 else q
    qk = 1.0
    norms = []
    for k in range(1, max_terms):
        u = step(u, dt)
        qk = qk * q
        term = qk * u
        acc = acc + term
        tn = _vnorm(term)
        norms.append(tn)
        if not math.isfinite(tn):
            raise DomainError("the Laplace series produced non-finite terms: Re z is not to the "
                              "right of the growth bound of the stepper")
        if k > 5 and tn <= 1e-17 * _vnorm(acc):
            return dt * acc, k
        if k > 2 * window and norms[-1] > norms[-1 - window] and norms[-1] > norms[0]:
            raise DomainError("the Laplace series e^{−zk dt}S(dt)^k rhs does not decay: "
                              "Re z ≤ ω, the growth bound of the stepper")
    raise DomainError(f"the Laplace series did not converge within {max_terms} terms "
                      "(Re z too close to the growth bound)")


def z_resolvent(step, z, rhs, dt, *, nominal_order=None, richardson_levels=3, growth_bound=None,
                rtol=None):
    """(zI − L)⁻¹·rhs from a stepper step(u, dt) ≈ e^{dt·L}u, without forming L.

    ``step``               callable (u, dt, *params) -> u; it must honour dt, since the
                           Richardson table runs dt, dt/2, dt/4, …
    ``z``                  complex spectral parameter (unit Time⁻¹) right of the growth
                           bound ω of the stepper: Re z > ω
    ``rhs``                the right-hand side vector
    ``dt``                 coarsest step (unit Time), > 0
    ``nominal_order``      None: exact semigroup (error orders 2, 4, …); p: a p-th order
                           stepper (orders from {2, 4, …} ∪ {p, p+1, …})
    ``richardson_levels``  number of step sizes (int ≥ 1)
    ``growth_bound``       ω if known: Re z ≤ ω raises at once and the series length is
                           bounded by ln(10¹⁷)/((Re z − ω)·dt_min); None detects non-decay
                           over a 50-term window
    ``rtol``               acceptance target for the relative last-level defect (1e-10)

    Returns ``ZResolventResult``; ``accept`` requires the first observed order within
    0.5 of the leading assumed order (or defects at the rounding floor) and
    estimate ≤ rtol.  Errors: ``InvalidArgument`` (step without dt, bad parameters),
    ``DomainError`` (Re z ≤ ω: the series does not decay).
    Laws: R(αz, αL, dt/α) = R(z, L, dt)/α; R is linear in rhs.
    """
    if not callable(step):
        raise InvalidArgument("step must be a callable step(u, dt)")
    if not _accepts_dt(step):
        raise InvalidArgument("step must accept (u, dt): a fixed-step closure u ↦ S(dt)u "
                              "cannot run the dt, dt/2, dt/4 Richardson table")
    try:
        z = complex(z)
    except (TypeError, ValueError):
        raise InvalidArgument(f"z must be a number; got {z!r}")
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise NonFiniteInput("z must be finite")
    if isinstance(dt, bool) or not isinstance(dt, numbers.Real) or not (math.isfinite(dt) and dt > 0):
        raise InvalidArgument(f"dt must be a positive finite number; got {dt!r}")
    dt = float(dt)
    if isinstance(richardson_levels, bool) or not isinstance(richardson_levels, numbers.Integral) \
            or int(richardson_levels) < 1:
        raise InvalidArgument(f"richardson_levels must be an int >= 1; got {richardson_levels!r}")
    levels = int(richardson_levels)
    if nominal_order is not None:
        if isinstance(nominal_order, bool) or not isinstance(nominal_order, numbers.Integral) \
                or int(nominal_order) < 1:
            raise InvalidArgument(f"nominal_order must be an int >= 1 or None; got {nominal_order!r}")
        nominal_order = int(nominal_order)
    rtol = 1e-10 if rtol is None else _real_in("rtol", rtol, 0.0, 1.0)
    ref = rhs if _xp(rhs) is not None else None
    if not hasattr(rhs, "shape") and ref is None:
        rhs = np.asarray(rhs)
    if len(getattr(rhs, "shape", ())) not in (1, 2):
        raise ShapeError(f"rhs must be (N,) or (N, p); got shape {tuple(np.shape(rhs))} "
                         "(one stepper per call)")
    if ref is None:
        rhs = np.asarray(rhs)
        if not np.issubdtype(rhs.dtype, np.number):
            raise InvalidArgument("rhs must be a numeric array")
        if rhs.dtype.kind in "iub":
            rhs = rhs.astype(float)
        if not np.all(np.isfinite(rhs)):
            raise NonFiniteInput("rhs contains NaN or inf")
    max_terms = 2_000_000
    if growth_bound is not None:
        if isinstance(growth_bound, bool) or not isinstance(growth_bound, numbers.Real) \
                or not math.isfinite(growth_bound):
            raise InvalidArgument(f"growth_bound must be a finite real number or None; got {growth_bound!r}")
        if z.real <= float(growth_bound):
            raise DomainError(f"Re z = {z.real:g} ≤ growth_bound ω = {float(growth_bound):g}: "
                              "the Laplace series of the stepper does not converge")
        dt_min = dt / 2 ** (levels - 1)
        max_terms = int(math.ceil(math.log(1e17) / ((z.real - float(growth_bound)) * dt_min))) + 50
    zz = z.real if z.imag == 0.0 else z
    vals, terms = [], []
    for j in range(levels):
        R, k = _laplace_series(step, zz, rhs, dt / 2 ** j, max_terms)
        vals.append(np.asarray(_host(R)))
        terms.append(k)
    orders = expansion_orders(nominal_order, count=levels - 1, even_base=nominal_order is not None)
    d = successive_defects(vals) if levels > 1 else []
    obs = observed_orders(vals) if levels > 2 else []
    if levels > 1:
        rich = richardson_extrapolate(vals, orders)
        y, est = np.asarray(rich.value), float(rich.relative)
    else:
        y, est = vals[0], None
    nominal = orders[0] if orders else None
    consistent = bool(obs) and orders_consistent(obs, nominal)
    scale = float(np.linalg.norm(y))
    roundoff = bool(d) and max(d) <= 1e3 * EPS * scale
    accept = bool((consistent or roundoff) and est is not None and est <= max(rtol, 1e3 * EPS))
    if np.iscomplexobj(y) and float(np.abs(y.imag).max(initial=0.0)) == 0.0 \
            and not np.iscomplexobj(_host(rhs)) and z.imag == 0.0:
        y = y.real
    return ZResolventResult(y=_put(y, ref), orders_assumed=tuple(int(p) for p in orders),
                            defects=tuple(float(x) for x in d),
                            orders_observed=tuple(float(x) for x in obs), estimate=est,
                            accept=accept, terms=tuple(terms), dt=dt, nominal_order=nominal_order,
                            richardson_levels=levels, rtol=rtol)

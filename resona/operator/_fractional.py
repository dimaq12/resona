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

The two rules share the operator, so their difference cannot see the error of
the operator itself: in floating point the shifted solves act on A + E with
‖E‖ ≈ τ = √n·ε·λ_max (eigh, LU or the matvecs of a Krylov solve).  A mode λ
then moves by up to τ, and λ ↦ λ^β moves its component by
g(λ) = (λ + τ)^β − max(λ − τ, 0)^β: β·λ^(β−1)·τ for λ ≫ τ, but (2τ)^β for a
zero mode, which for β < 1 dwarfs ε (the Hölder floor of a singular A).  The
estimate adds ‖g(Λ)·Vᴴv‖ when the eigenvectors are at hand (Hermitian dense)
and g(min|λ|)·‖v‖ otherwise.  Eigenvalues that eigh returns in [−τ_cut, 0)
are rounded zero modes and enter the quadrature as 0: a negative λ would put
the pole of λ/(t + λ) inside the window.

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

from .._core._backend import (_as_operator, _astype, _colstack, _complexified, _dtype_of, _eye,
                              _host, _iscomplex, _norm, _put, _safe_host_norm, _to, _unit_and_norm,
                              _xp, _zeros)
from .._core._chebyshev import _adjoint_probe, _dense_defect, _resolve_conj
from .._core._krylov import eigsh, gmres, minres
from .._core._richardson import (expansion_orders, observed_orders, orders_consistent,
                                 richardson_extrapolate, richardson_tableau, successive_defects)
from .._core.errors import DomainError, InvalidArgument, NonFiniteInput, PrecisionLoss, ShapeError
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
    """(shift, x) ↦ A (shift I + A)⁻¹ x for a dense numpy matrix; spectrum for the checks."""
    n = M.shape[0]
    d = _dense_defect(M)
    eps_M = float(np.finfo(np.result_type(M.dtype, np.float32)).eps)
    if d is not None and d <= 8.0 * eps_M * math.sqrt(n):
        Mh = 0.5 * (M + M.conj().T)
        lam, V = np.linalg.eigh(Mh)
        VH = V.conj().T
        lam0 = np.maximum(lam, 0.0)            # rounded zero modes (the branch check bounds them)

        def shift_apply(shift, x):
            c = VH @ x
            r = lam0 / (shift + lam0)
            return V @ (r[:, None] * c if c.ndim == 2 else r * c)
        shift_apply.modes = (lam0, lambda x: VH @ x)
        return shift_apply, lam.astype(complex)
    ev = np.linalg.eigvals(M)
    eye = np.eye(n)

    def shift_apply(shift, x):
        return M @ np.linalg.solve(shift * eye + M, x)
    return shift_apply, ev


def _device_dense_shift_apply(M, xp):
    """The dense reduction on M's own device (eigh for a Hermitian matrix, a
    solve per node otherwise); only the n eigenvalues visit the host.  None when
    the namespace has no general eigenvalue routine (the caller then goes
    matrix-free)."""
    n = M.shape[0]
    nM = _norm(M.reshape(-1))
    if not math.isfinite(nM):
        raise NonFiniteInput("A contains NaN or inf")
    MH = xp.conj(M).T
    d = _norm((M - MH).reshape(-1)) / nM if nM > 0 else 0.0
    eps_M = float(np.finfo(np.result_type(_dtype_of(M), np.float32)).eps)
    if d <= 8.0 * eps_M * math.sqrt(n):
        lam, V = xp.mod.linalg.eigh(0.5 * (M + MH))
        VH = xp.conj(V).T
        lam_h = np.asarray(xp.host(lam))
        lam0 = _put(np.maximum(lam_h, 0.0).astype(lam_h.dtype), lam)   # rounded zero modes

        def shift_apply(shift, x):
            c = VH @ x
            r = lam0 / (shift + lam0)
            return V @ (r[:, None] * c if len(c.shape) == 2 else r * c)
        shift_apply.modes = (np.maximum(lam_h.astype(float), 0.0), lambda x: np.asarray(_host(VH @ x)))
        return shift_apply, lam_h.astype(complex)
    eigvals = getattr(xp.mod.linalg, "eigvals", None)
    solve = getattr(xp.mod.linalg, "solve", None)
    if eigvals is None or solve is None:
        return None
    ev = np.asarray(xp.host(eigvals(M))).astype(complex)
    eye = _eye(n, M)

    def shift_apply(shift, x):
        return M @ solve(shift * eye + M, x)
    return shift_apply, ev


def _gmres_device(op, b, rtol, restart=32, maxiter=None):
    """Restarted GMRES(m) whose basis lives on b's device; only the small
    Hessenberg least-squares problem visits the host.  Returns (x, info):
    info = 0 converged (true residual), 1 maxiter reached."""
    n = b.shape[0]
    maxiter = maxiter or 10 * n
    w0 = op(b)
    cplx = _iscomplex(b) or _iscomplex(w0)
    dt = np.result_type(_dtype_of(b), _dtype_of(w0), np.float32)
    if cplx:
        dt = np.result_type(dt, np.complex64)
    b = _astype(b, dt, copy=False)
    x = _zeros(b.shape, dt, b)
    bnorm = _norm(b)
    if bnorm == 0:
        return x, 0
    hdt = complex if cplx else float
    it = 0
    while it < maxiter:
        r = b - _astype(op(x), dt, copy=False)
        beta = _norm(r)
        if beta <= rtol * bnorm:
            return x, 0
        m = min(restart, n)
        V = _zeros((n, m + 1), dt, b)
        H = np.zeros((m + 1, m), hdt)
        V[:, 0] = r / beta
        j_done = 0
        for j in range(m):
            it += 1
            w = _astype(op(V[:, j]), dt, copy=False)
            Vj = V[:, :j + 1]
            for _ in range(2):                                   # classical Gram–Schmidt twice
                hh = np.asarray(_host(_xp(b).conj(Vj).T @ w))
                hh = hh if cplx else hh.real
                w = w - Vj @ _to(hh, b)
                H[:j + 1, j] += hh
            H[j + 1, j] = _norm(w)
            j_done = j + 1
            if H[j + 1, j] <= 1e-14 * max(float(np.abs(H[:j + 2, :j + 1]).max()), 1e-300):
                break                                            # invariant subspace
            V[:, j + 1] = w / float(H[j + 1, j])
            e1 = np.zeros(j + 2, hdt)
            e1[0] = beta
            yy = np.linalg.lstsq(H[:j + 2, :j + 1], e1, rcond=None)[0]
            if np.linalg.norm(e1 - H[:j + 2, :j + 1] @ yy) <= rtol * bnorm or it >= maxiter:
                break
        e1 = np.zeros(j_done + 1, hdt)
        e1[0] = beta
        yy = np.linalg.lstsq(H[:j_done + 1, :j_done], e1, rcond=None)[0]
        if not np.all(np.isfinite(yy)):
            return x, 1
        x = x + V[:, :j_done] @ _to(yy, b)
    r = b - _astype(op(x), dt, copy=False)
    return x, (0 if _norm(r) <= rtol * bnorm else 1)


def _matrix_free_shift_apply(mv, N, rtol, like=None):
    """Shifted solves by MINRES (self-adjoint operator) or GMRES (general);
    the spectral scale and the branch check from Lanczos / Arnoldi Ritz values.
    With a device ``like`` every vector the operator sees lives on its device.

    The solver's convergence flag is read: a solve that stopped short
    (info ≠ 0) leaves its true residual r = x − (shift + A)·sol, mapped by
    ‖A (shift + A)⁻¹‖ ≤ |λ|_max / √(shift² + |λ|²_max) (accretive normal A), in
    ``shift_apply.residual[0]`` (0.0 otherwise); the quadrature folds it into its
    error estimate."""
    xp = None if like is None else _xp(like)
    cplx = bool(xp.iscomplex(like)) if xp is not None else False
    if xp is not None:
        user_mv = _complexified(mv, xp) if cplx else mv   # torch refuses a real matrix on a complex vector

        def mv(u):                             # a host probe vector of a solver joins the device
            return user_mv(u if _xp(u) is not None else _put(np.asarray(u), like))
    eps_w = EPS if xp is None else float(np.finfo(np.result_type(_dtype_of(like), np.float32)).eps)
    hermitian = _adjoint_probe(mv, N, like=like, cplx=cplx) <= 64.0 * eps_w * math.sqrt(N)
    tol = max(1e-3 * rtol, 1e-15)
    put = (lambda a: a) if xp is None else (lambda a: _put(a, like))
    if N <= 3:
        cols = [np.asarray(_host(mv(put(np.eye(N)[:, j])))) for j in range(N)]
        M = np.column_stack(cols)
        ev = np.linalg.eigvalsh(0.5 * (M + M.conj().T)).astype(complex) if hermitian \
            else np.linalg.eigvals(M)
    elif hermitian:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, Xl = eigsh(mv, N, k=1, which="SA", tol=1e-8)
            hi, Xh = eigsh(mv, N, k=1, which="LA", tol=1e-8)
        lo0, hi0 = float(np.real(lo[0])), float(np.real(hi[0]))
        rl = _norm(mv(Xl[:, 0]) - lo0 * Xl[:, 0])
        rh = _norm(mv(Xh[:, 0]) - hi0 * Xh[:, 0])
        lo_v = lo0
        if abs(lo_v) <= rl:                    # a zero mode within the residual
            lo_v = 0.0
        ev = np.array([lo_v, hi0 + rh], complex)
    elif xp is None:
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
    else:                                      # the same Arnoldi with its basis on the device
        k = min(N, 40)
        rng = np.random.default_rng(20261206)
        cmv = _complexified(mv, xp)
        q = xp.as_complex(put(rng.standard_normal(N)))
        Q = xp.as_complex(_zeros((N, k + 1), _dtype_of(q), q))
        H = np.zeros((k + 1, k), complex)
        Q[:, 0] = q / _norm(q)
        m = k
        for j in range(k):
            w = xp.as_complex(cmv(Q[:, j]))
            Qj = Q[:, :j + 1]
            for _ in range(2):
                h = np.asarray(_host(xp.conj(Qj).T @ w)).astype(complex)
                w = w - Qj @ _to(h, q)
                H[:j + 1, j] += h
            H[j + 1, j] = _norm(w)
            if abs(H[j + 1, j]) <= 1e-14 * max(np.abs(H[:j + 2, :j + 1]).max(), 1e-300):
                m = j + 1
                break
            Q[:, j + 1] = w / float(H[j + 1, j].real)
        ev = np.linalg.eigvals(H[:m, :m])
        ev = np.concatenate([ev, [2.0 * float(np.abs(ev).max())]])

    amax = float(np.abs(ev).max()) if len(ev) else 0.0

    def shift_apply(shift, x):
        op = lambda u: shift * u + mv(u)       # noqa: E731
        if hermitian:
            sol, info = minres(op, x, rtol=tol)
        elif xp is None:
            sol, info = gmres(lambda u: shift * u + np.asarray(mv(u)), x, rtol=tol)
        else:
            sol, info = _gmres_device(op, x, rtol=tol)
        res = 0.0
        if info != 0:                          # stopped short: carry the true residual
            res = _norm(x - op(sol))
            if not math.isfinite(res):
                raise NonFiniteInput(f"the shifted solve at t = {shift:.3g} produced non-finite values")
            if amax > 0.0:
                res *= min(1.0, amax / math.hypot(shift, amax))
        shift_apply.residual[0] = res
        out = mv(sol)
        return np.asarray(out) if xp is None else out
    shift_apply.residual = [0.0]
    return shift_apply, ev


def _pow2_scale(x, exp2: int):
    """Exact 0-ULP multiplication by 2**exp2 across host, sparse, and device arrays."""
    if exp2 == 0:
        return x
    rem = int(exp2)
    out = x
    while rem != 0:
        step = max(-1000, min(1000, rem))
        out = out * math.ldexp(1.0, step)
        rem -= step
    return out


def _estimate_operator_scale(A, N: int, vh, xa, like):
    """Estimate operator norm scale without O(N^2) allocation so extreme scales (1e+-300)
    can be power-of-two normalized into O(1) before quadrature."""
    if isinstance(A, np.ndarray):
        if A.size == 0:
            return 0.0
        if np.iscomplexobj(A):
            return max(float(np.max(np.abs(A.real))), float(np.max(np.abs(A.imag))))
        return float(np.max(np.abs(A)))
    if xa is not None and len(getattr(A, "shape", ())) == 2 and not hasattr(A, "matvec"):
        return _norm(A.reshape(-1))
    if hasattr(A, "data") and hasattr(A, "shape") and not hasattr(A, "matvec"):
        data = np.asarray(A.data)
        return float(np.max(np.abs(data))) if data.size else 0.0
    mv, _ = _as_operator(A, N) if hasattr(A, "shape") else (A, N)
    xp = None if like is None else _xp(like)
    if xp is not None:
        if xp.iscomplex(vh):
            mv = _complexified(mv, xp)
        v0 = vh[:, 0] if len(vh.shape) == 2 else vh
        nv0 = _norm(v0)
        if nv0 > 0.0:
            q0 = v0 / nv0
            return _norm(mv(q0))
        e0 = _put(np.eye(N, 1).ravel(), vh)
        return _norm(mv(e0))
    v0 = vh[:, 0] if vh.ndim == 2 else vh
    q0, nv0 = _unit_and_norm(v0)
    if nv0 > 0.0 and np.all(np.isfinite(q0)):
        w0 = np.asarray(mv(q0))
        sc = _safe_host_norm(w0)
        if sc > 0.0:
            return sc
    pvec = np.cos(np.arange(N, dtype=float) * 0.7) + 0.1
    qp, _ = _unit_and_norm(pvec)
    return _safe_host_norm(np.asarray(mv(qp)))


def _operator_matvec(A, N, like=None):
    """Unified operator action callable for dense, sparse, LinearOperator, device, and callable A."""
    if isinstance(A, np.ndarray):
        M_work = A.astype(complex) if A.dtype.kind == "c" else A.astype(float)
        return lambda x, M_work=M_work: M_work @ x
    xa = _xp(A)
    if xa is not None and len(A.shape) == 2 and not hasattr(A, "matvec"):
        return lambda x, A=A: A @ x
    mv, _ = _as_operator(A, N) if hasattr(A, "shape") else (A, N)
    xp_l = None if like is None else _xp(like)
    return _complexified(mv, xp_l) if (xp_l is not None and xp_l.iscomplex(like)) else mv


def _shift_apply_factory(A, N, rtol, like=None):
    """(shift_apply, eigenvalue sample) for a dense matrix or a matrix-free operator."""
    if isinstance(A, np.ndarray):
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ShapeError(f"A must be a square matrix; got shape {A.shape}")
        if A.shape[0] != N:
            raise ShapeError(f"A is {A.shape[0]}×{A.shape[0]} but len(v) = {N}")
        if not np.all(np.isfinite(A)):
            raise NonFiniteInput("A contains NaN or inf")
        return _dense_shift_apply(A.astype(complex) if A.dtype.kind == "c" else A.astype(float))
    xa = _xp(A)
    if xa is not None and len(A.shape) == 2 and not hasattr(A, "matvec"):
        if A.shape[0] != A.shape[1]:
            raise ShapeError(f"A must be a square matrix; got shape {tuple(A.shape)}")
        if A.shape[0] != N:
            raise ShapeError(f"A is {A.shape[0]}×{A.shape[0]} but len(v) = {N}")
        out = _device_dense_shift_apply(A, xa)
        if out is not None:
            return out
    if hasattr(A, "shape"):
        mv, n_op = _as_operator(A)
        if n_op != N:
            raise ShapeError(f"operator dimension {n_op} does not match len(v) = {N}")
    elif callable(A):
        mv = A
    else:
        raise InvalidArgument("A must be a matrix, a LinearOperator or a matvec callable")
    return _matrix_free_shift_apply(mv, N, rtol, like=like)


def _window(lmax, beta, L):
    """(y0, y1): the ln t window of the first rule."""
    return math.log(lmax) - L / beta, math.log(lmax) + L / (1.0 - beta)


_Y_SAFE = 650.0


def _quadrature(shift_apply, beta, v, y0, y1, h, *, Av_lazy=None):
    """(value, nodes, solve defect): the sinc rule and the weighted sum of the true
    residuals of shifted solves that stopped short.  For an accretive normal A,
    ‖A (t + A)⁻¹‖ ≤ 1, so the defect bounds the error those solves add.

    When β approaches 1 or 0 so that y1 > 650 or y0 < −650 would overflow / underflow
    ``exp(y)`` in IEEE-754 float64, the lattice nodes past ±650 are summed in closed
    form as finite geometric series on the exact sinc grid (where e^{−y}‖A‖ ≪ ε gives
    e^{βy} A(e^y I + A)⁻¹v = e^{−(1−β)y} Av on the upper tail, and t = e^{−650} pins
    A(t I + A)⁻¹v on the lower tail), keeping O(1) solves and avoiding overflow.
    """
    n_total = max(1, int(math.floor((y1 + 0.5 * h - y0) / h)) + 1)
    acc = None
    defect = 0.0
    box = getattr(shift_apply, "residual", None)

    # Lower underflow tail: y_k = y0 + k*h < -_Y_SAFE
    k_lo = 0
    if y0 < -_Y_SAFE:
        k_lo = min(n_total, int(math.floor((-_Y_SAFE - y0) / h)) + 1)
        if k_lo > 0:
            y_last_lo = y0 + (k_lo - 1) * h
            # Sum_{j=0}^{k_lo-1} exp(beta * (y_last_lo - j*h))
            denom_lo = -math.expm1(-beta * h)
            g_lo = (math.exp(beta * y_last_lo) * (-math.expm1(-beta * k_lo * h)) / denom_lo
                    if denom_lo > 0.0 else float(k_lo) * math.exp(beta * y_last_lo))
            v_lo = shift_apply(math.exp(-_Y_SAFE), v)
            if box is not None:
                defect += g_lo * box[0]
                box[0] = 0.0
            acc = g_lo * v_lo

    # Upper overflow tail: y_k = y0 + k*h > _Y_SAFE
    k_hi = n_total
    if y0 + (n_total - 1) * h > _Y_SAFE:
        k_hi = max(k_lo, int(math.floor((_Y_SAFE - y0) / h)) + 1)

    # Interior sinc nodes: exact original loop when [y0, y1] lies inside [-650, 650]
    if k_lo == 0 and k_hi == n_total:
        ys = np.arange(y0, y1 + 0.5 * h, h)
        for y in ys:
            wy = math.exp(beta * float(y))
            term = wy * shift_apply(math.exp(float(y)), v)
            if box is not None:
                defect += wy * box[0]
                box[0] = 0.0
            acc = term if acc is None else acc + term
        n_eval = len(ys)
    else:
        for k in range(k_lo, k_hi):
            yf = y0 + k * h
            wy = math.exp(beta * yf)
            term = wy * shift_apply(math.exp(yf), v)
            if box is not None:
                defect += wy * box[0]
                box[0] = 0.0
            acc = term if acc is None else acc + term
        if k_hi < n_total:
            n_up = n_total - k_hi
            y_first_hi = y0 + k_hi * h
            om = 1.0 - beta
            denom_hi = -math.expm1(-om * h)
            g_hi = (math.exp(-om * y_first_hi) * (-math.expm1(-om * n_up * h)) / denom_hi
                    if denom_hi > 0.0 else float(n_up) * math.exp(-om * y_first_hi))
            Av = Av_lazy()
            term_hi = g_hi * Av
            acc = term_hi if acc is None else acc + term_hi
        n_eval = (k_hi - k_lo) + (1 if k_lo > 0 else 0)

    c = (math.sin(math.pi * beta) / math.pi) * h
    return c * acc, n_eval, c * defect


def _mode_shift(lam, beta, tau):
    """g(λ) = (λ + τ)^β − max(λ − τ, 0)^β: how far λ^β moves when λ moves by τ."""
    lam = np.abs(np.asarray(lam, dtype=complex)) if np.iscomplexobj(lam) else np.maximum(np.asarray(lam, float), 0.0)
    return (lam + tau) ** beta - np.maximum(lam - tau, 0.0) ** beta


def _rounding_floor(shift_apply, ev, v, beta, tau):
    """The part of the error the two rules share: the operator perturbed by τ."""
    modes = getattr(shift_apply, "modes", None)
    if modes is not None:
        lam, coef = modes
        c = np.asarray(coef(v))
        g = _mode_shift(lam, beta, tau)
        return float(np.linalg.norm(g[:, None] * c if c.ndim == 2 else g * c))
    ev = np.asarray(ev)
    if ev.size == 0:
        return 0.0
    return float(_mode_shift(np.abs(ev).min(), beta, tau)) * _norm(v)


def _out(y, ref):
    """The result in the caller's array type: a device result stays where it is
    (a host caller gets it back on the host), a host result goes to ref."""
    if _xp(y) is not None:
        return y if ref is not None else np.asarray(_host(y))
    return _put(y, ref)


def fractional_power(A, exponent, v, *, n_nodes=None, rtol=None, certify=True):
    """A^β·v for an accretive A and 0 < β < 1 (principal branch), by sinc quadrature
    of the Balakrishnan integral over shifted solves (t + A)⁻¹.

    ``A``         dense matrix, LinearOperator, sparse matrix, device matrix or matvec
                  callable whose spectrum lies in Re λ ≥ 0 off the negative axis
                  (positive semi-definite singular allowed: zero modes map to 0)
    ``exponent``  β in the open interval (0, 1)
    ``v``         (N,) or (N, p) array; torch / CuPy arrays stay on their device
    ``n_nodes``   nodes of the first rule (int ≥ 4); None derives them from rtol
                  (≈ 26 / 52 / 86 / 128 at β = ½ for rtol 1e-4 / 1e-6 / 1e-8 / 1e-10)
    ``rtol``      accuracy target relative to ‖A^β v‖ (default 1e-10)
    ``certify``   True: a second rule with h/2 on a window widened by ln 10⁴ each side;
                  its value is returned and ``estimate`` = relative difference of the rules
                  plus the weighted residual of any shifted solve that stopped short

    Returns ``FractionalPowerResult``.  Dense operands are reduced once (eigh for a
    Hermitian matrix, LU per node otherwise), a device matrix on its own device;
    matrix-free operands use MINRES or GMRES per node, with vectors on the device of
    v.  Errors: ``InvalidArgument`` (β ∉ (0, 1), bad n_nodes / rtol),
    ``DomainError`` (spectrum on the branch cut or not accretive), ``PrecisionLoss``
    (certify=False and shifted solves that stopped short by more than rtol).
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
    A = _resolve_conj(A)
    v = _resolve_conj(v)
    xv, xa = _xp(v), _xp(A)
    ref = v if xv is not None else None
    if xv is None:
        vh = np.asarray(v)
        if not np.issubdtype(vh.dtype, np.number):
            raise InvalidArgument("v must be a numeric array")
        if vh.ndim not in (1, 2) or vh.shape[0] == 0:
            raise ShapeError(f"v must be (N,) or (N, p); got shape {vh.shape}")
        if not np.all(np.isfinite(vh)):
            raise NonFiniteInput("v contains NaN or inf")
        vh = vh.astype(complex if vh.dtype.kind == "c" else float)
    else:
        dv = _dtype_of(v)
        if not np.issubdtype(dv, np.number):
            raise InvalidArgument("v must be a numeric array")
        if len(v.shape) not in (1, 2) or v.shape[0] == 0:
            raise ShapeError(f"v must be (N,) or (N, p); got shape {tuple(v.shape)}")
        vh = v if dv.kind in "fc" else _astype(v, float)
        if not math.isfinite(_norm(vh.reshape(-1))):
            raise NonFiniteInput("v contains NaN or inf")
    if xa is not None and len(getattr(A, "shape", ())) == 2 and not hasattr(A, "matvec"):
        # a device matrix: v joins it on its device in a common dtype (no host copy of A)
        if xv is None:
            vh = _put(vh, A)
        wdt = np.result_type(_dtype_of(A), _dtype_of(vh), np.float32)
        A = _astype(A, wdt, copy=False)
        vh = _astype(vh, wdt, copy=False)
    N = vh.shape[0]
    like = vh if _xp(vh) is not None else None
    dense = isinstance(A, np.ndarray) or (xa is not None and not hasattr(A, "matvec")
                                          and len(getattr(A, "shape", ())) == 2)
    if len(vh.shape) == 2 and not dense:
        # Validate operator dimensions/type once even before splitting columns
        if hasattr(A, "shape"):
            _, n_op = _as_operator(A)
            if n_op != N:
                raise ShapeError(f"operator dimension {n_op} does not match len(v) = {N}")
        elif not callable(A):
            raise InvalidArgument("A must be a matrix, a LinearOperator or a matvec callable")
        cols = [fractional_power(A, beta, vh[:, j], n_nodes=n_nodes, rtol=rtol, certify=certify)
                for j in range(vh.shape[1])]
        y = _colstack([c.y for c in cols])
        est = None if not certify else max(c.estimate for c in cols)
        c0 = cols[0]
        return FractionalPowerResult(y=_out(y, ref), exponent=beta, n_nodes=c0.n_nodes, h=c0.h,
                                     window=c0.window, estimate=est,
                                     accept=None if not certify else bool(est <= rtol),
                                     shift_solves=sum(c.shift_solves for c in cols),
                                     n_nodes_fine=c0.n_nodes_fine, rtol=rtol, lambda_max=c0.lambda_max)

    # Validate shape/finiteness before scale probing
    if isinstance(A, np.ndarray):
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ShapeError(f"A must be a square matrix; got shape {A.shape}")
        if A.shape[0] != N:
            raise ShapeError(f"A is {A.shape[0]}×{A.shape[0]} but len(v) = {N}")
        if not np.all(np.isfinite(A)):
            raise NonFiniteInput("A contains NaN or inf")
    elif xa is not None and len(getattr(A, "shape", ())) == 2 and not hasattr(A, "matvec"):
        if A.shape[0] != A.shape[1]:
            raise ShapeError(f"A must be a square matrix; got shape {tuple(A.shape)}")
        if A.shape[0] != N:
            raise ShapeError(f"A is {A.shape[0]}×{A.shape[0]} but len(v) = {N}")
    elif hasattr(A, "shape"):
        _, n_op = _as_operator(A)
        if n_op != N:
            raise ShapeError(f"operator dimension {n_op} does not match len(v) = {N}")
    elif not callable(A):
        raise InvalidArgument("A must be a matrix, a LinearOperator or a matvec callable")

    # Power-of-two operator & vector rescaling when outside safe logarithmic window scales
    exp2_A = 0
    op_sc = _estimate_operator_scale(A, N, vh, xa, like)
    if not math.isfinite(op_sc):
        raise NonFiniteInput("A produced non-finite values")
    if op_sc > 0.0 and (op_sc < 1e-40 or op_sc > 1e40):
        _, exp2_A = math.frexp(op_sc)
        if isinstance(A, np.ndarray) or (xa is not None and len(getattr(A, "shape", ())) == 2
                                         and not hasattr(A, "matvec")):
            A_work = _pow2_scale(A, -exp2_A)
        else:
            mv_base, _ = _as_operator(A, N) if hasattr(A, "shape") else (A, N)
            A_work = lambda u, mv_base=mv_base, eA=exp2_A: _pow2_scale(mv_base(u), -eA)
    else:
        A_work = A

    exp2_v = 0
    nv_in = _norm(vh.reshape(-1)) if _xp(vh) is not None else _safe_host_norm(vh)
    if nv_in > 0.0 and (nv_in < 1e-100 or nv_in > 1e100):
        _, exp2_v = math.frexp(nv_in)
        vh_work = _pow2_scale(vh, -exp2_v)
    else:
        vh_work = vh

    shift_apply, ev = (_shift_apply_factory(A_work, N, rtol) if like is None
                       else _shift_apply_factory(A_work, N, rtol, like=like))
    mv_op = _operator_matvec(A_work, N, like=like)
    lmax = _check_branch(np.asarray(ev), N)
    L = math.log(1.0 / rtol) + math.log(4.0 / (beta * (1.0 - beta)))
    if lmax == 0.0:                            # A = 0: every mode is a zero mode
        y = _zeros(tuple(vh.shape), _dtype_of(vh), like)
        return FractionalPowerResult(y=_out(y, ref), exponent=beta, n_nodes=0, h=0.0,
                                     window=(0.0, 0.0), estimate=0.0 if certify else None,
                                     accept=True if certify else None, shift_solves=0,
                                     n_nodes_fine=0 if certify else None, rtol=rtol,
                                     lambda_max=0.0)
    y0, y1 = _window(lmax, beta, L)
    if n_nodes is None:
        h = 2.0 * math.pi ** 2 / math.log(4.0 / rtol)
    else:
        h = (L / beta + L / (1.0 - beta)) / (n_nodes - 1)
    av_cache = []

    def _get_av():
        if not av_cache:
            av_cache.append(mv_op(vh_work))
        return av_cache[0]

    def _unscale_output(Q_val):
        if exp2_A == 0 and exp2_v == 0:
            return Q_val
        tot_exp2 = exp2_A * beta + float(exp2_v)
        k2 = int(math.floor(tot_exp2))
        frac2 = tot_exp2 - k2
        scaled = Q_val * (2.0 ** frac2) if frac2 != 0.0 else Q_val
        if k2 > 2098:
            raise PrecisionLoss("A^exponent @ v overflows working float64 range")
        scaled = _pow2_scale(scaled, k2)
        if _xp(scaled) is None:
            if not np.all(np.isfinite(scaled)):
                raise PrecisionLoss("A^exponent @ v overflows working float64 range")
        else:
            if not math.isfinite(_norm(scaled.reshape(-1))):
                raise PrecisionLoss("A^exponent @ v overflows working precision")
        return scaled

    lmax_out = float(_pow2_scale(lmax, exp2_A))
    win_shift = exp2_A * math.log(2.0)
    win_out = (y0 + win_shift, y1 + win_shift)

    Q1, m1, d1 = _quadrature(shift_apply, beta, vh_work, y0, y1, h, Av_lazy=_get_av)
    if not certify:
        n1 = _norm(Q1)
        if d1 > rtol * n1:
            raise PrecisionLoss(f"shifted solves stopped short: their weighted residual "
                                f"{d1 / max(n1, 1e-300):.3g} of ‖A^β v‖ exceeds rtol = {rtol:g}")
        y = _realify(_unscale_output(Q1), vh)
        return FractionalPowerResult(y=_out(y, ref), exponent=beta, n_nodes=m1, h=h, window=win_out,
                                     estimate=None, accept=None, shift_solves=m1, rtol=rtol,
                                     lambda_max=lmax_out)
    Q2, m2, d2 = _quadrature(shift_apply, beta, vh_work, y0 - _WIDEN / beta, y1 + _WIDEN / (1.0 - beta),
                             0.5 * h, Av_lazy=_get_av)
    n2 = _norm(Q2)
    eps_w = float(np.finfo(np.result_type(_dtype_of(vh), np.float32)).eps)
    if dense and xa is None:
        eps_w = EPS                            # a host matrix is reduced in float64 / complex128
    tau = math.sqrt(N) * eps_w * lmax
    diff = _norm(Q1 - Q2) + d1 + d2 + _rounding_floor(shift_apply, ev, vh_work, beta, tau)
    est = diff / n2 if n2 > 0 else (0.0 if diff == 0 else math.inf)
    if not (math.isfinite(est) and math.isfinite(n2)):
        raise NonFiniteInput("the quadrature produced non-finite values")
    y = _realify(_unscale_output(Q2), vh)
    return FractionalPowerResult(y=_out(y, ref), exponent=beta, n_nodes=m1, h=h, window=win_out,
                                 estimate=est, accept=bool(est <= rtol), shift_solves=m1 + m2,
                                 n_nodes_fine=m2, rtol=rtol, lambda_max=lmax_out)


def _realify(y, v):
    """Real result for a real operand and real v (the quadrature is real then)."""
    if _xp(y) is None:
        y = np.asarray(y)
        if np.iscomplexobj(y) and not _iscomplex(v) and float(np.abs(y.imag).max(initial=0.0)) == 0.0:
            return y.real
        return y
    xp = _xp(y)
    if xp.iscomplex(y) and not _iscomplex(v) and _norm(xp.mod.imag(y).reshape(-1)) == 0.0:
        return xp.mod.real(y)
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
    """dt·(½ rhs + Σ_{k≥1} e^{−zk dt} S(dt)^k rhs) until the terms fall below 1e-17 of the sum.

    After 2·window terms the per-term decay rate ρ is read off the last 2·window
    norms; when ρ ≥ 1 (a constant term on ker(L − ωI) at Re z = ω, or growth) or
    the terms ρ^j still needed to reach 1e-17 of the sum exceed the remaining
    budget, the series cannot converge and ``DomainError`` is raised at once,
    instead of after max_terms steps."""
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
        an = _vnorm(acc)
        if k > 5 and tn <= 1e-17 * an:
            return dt * acc, k
        if k > 2 * window and norms[-1] > norms[-1 - window] and norms[-1] > norms[0]:
            raise DomainError("the Laplace series e^{−zk dt}S(dt)^k rhs does not decay: "
                              "Re z ≤ ω, the growth bound of the stepper")
        if k > 2 * window and norms[-1 - 2 * window] > 0.0 and tn > 0.0:
            rho = (tn / norms[-1 - 2 * window]) ** (1.0 / (2 * window))
            need = math.inf if rho >= 1.0 else math.log(1e-17 * an / tn) / math.log(rho)
            if need > max_terms - k:
                raise DomainError(f"the Laplace series e^(−zk dt)S(dt)^k rhs does not decay "
                                  f"geometrically (term ratio {rho:.6g} per step after {k} terms, "
                                  f"{need:.3g} more terms needed, {max_terms - k} left): Re z ≤ ω, "
                                  "the growth bound of the stepper, or too close to it")
    raise DomainError(f"the Laplace series did not converge within {max_terms} terms "
                      "(Re z too close to the growth bound)")


def z_resolvent(step, z, rhs, dt, *, nominal_order=None, richardson_levels=3, growth_bound=None,
                rtol=None):
    """(zI − L)⁻¹·rhs from a stepper step(u, dt) ≈ e^{dt·L}u, without forming L.

    ``step``               callable (u, dt, *params) -> u; it must honour dt, since the
                           Richardson table runs dt, dt/2, dt/4, …
    ``z``                  complex spectral parameter (unit Time⁻¹) right of the growth
                           bound ω of the stepper: Re z > ω
    ``rhs``                the right-hand side vector; torch / CuPy arrays stay on their device
    ``dt``                 coarsest step (unit Time), > 0
    ``nominal_order``      None: exact semigroup (error orders 2, 4, …); p: a p-th order
                           stepper (orders from {2, 4, …} ∪ {p, p+1, …})
    ``richardson_levels``  number of step sizes (int ≥ 1)
    ``growth_bound``       ω if known: Re z ≤ ω raises at once and the series length is
                           bounded by ln(10¹⁷)/((Re z − ω)·dt_min); either way the decay
                           rate measured over 100 terms must reach 1e-17 within the budget
                           (2·10⁶ terms without ω), else ``DomainError`` at once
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
    rhs = _resolve_conj(rhs)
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
    else:
        dr = _dtype_of(rhs)
        if not np.issubdtype(dr, np.number):
            raise InvalidArgument("rhs must be a numeric array")
        if dr.kind in "iub":
            rhs = _astype(rhs, float)
        if not math.isfinite(_vnorm(rhs)):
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
        vals.append(R if ref is not None else np.asarray(R))   # a device R stays on its device
        terms.append(k)
    orders = expansion_orders(nominal_order, count=levels - 1, even_base=nominal_order is not None)
    d = successive_defects(vals) if levels > 1 else []
    obs = observed_orders(vals) if levels > 2 else []
    if levels > 1:
        if ref is None:
            rich = richardson_extrapolate(vals, orders)
            y, est = np.asarray(rich.value), float(rich.relative)
        else:                                  # the same tableau, reduced on the device
            T = richardson_tableau(vals, orders)
            m = len(T) - 1
            y = T[m][-1]
            below = T[m - 1][-1] if m >= 1 else vals[-2]
            e_abs, ny = _vnorm(y - below), _vnorm(y)
            if not (math.isfinite(e_abs) and math.isfinite(ny)):
                raise NonFiniteInput("richardson: the tableau produced non-finite values")
            est = e_abs / ny if ny > 0 else (0.0 if e_abs == 0 else math.inf)
    else:
        y, est = vals[0], None
    nominal = orders[0] if orders else None
    consistent = bool(obs) and orders_consistent(obs, nominal)
    scale = _vnorm(y)
    roundoff = bool(d) and max(d) <= 1e3 * EPS * scale
    dt_min = dt / 2 ** (levels - 1)
    # Nyquist / Euler-Maclaurin convergence gate: |Im(z)| * dt >= pi aliases frequency across dyadic steps
    aliased = bool(abs(z.imag) * dt >= math.pi or abs(z.imag) * dt_min >= 0.5 * math.pi)
    accept = bool((not aliased) and (consistent or roundoff)
                  and est is not None and est <= max(rtol, 1e3 * EPS))
    if accept:
        # Incommensurate golden-ratio 1-step check catches generator frequency wrapping on dyadic grids
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        d_dyad = _vnorm(step(rhs, dt_min) - rhs)
        d_phi = _vnorm(step(rhs, phi * dt_min) - rhs)
        nrhs = _vnorm(rhs)
        if d_phi > 1e3 * EPS * nrhs and d_dyad < 0.05 * d_phi:
            accept = False
    if z.imag == 0.0 and not _iscomplex(rhs):
        y = _realify(y, rhs)
    return ZResolventResult(y=_out(y, ref), orders_assumed=tuple(int(p) for p in orders),
                            defects=tuple(float(x) for x in d),
                            orders_observed=tuple(float(x) for x in obs), estimate=est,
                            accept=accept, terms=tuple(terms), dt=dt, nominal_order=nominal_order,
                            richardson_levels=levels, rtol=rtol)

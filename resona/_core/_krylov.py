"""Small numpy-only solvers that replace the few scipy entry points resona used.

Every routine takes plain callables (x ↦ A·x) and numpy arrays; nothing here imports
scipy.  The test suite checks each one against dense numpy, closed forms or optimality
certificates.

    brentq                 bracketed scalar root (Brent 1973)
    linear_sum_assignment  minimum-cost assignment (shortest augmenting path, O(n³))
    minres                 Hermitian, possibly indefinite A·x = b (Paige–Saunders)
    gmres                  general A·x = b, restarted GMRES(m) with Givens rotations
    block_cg               Hermitian positive A·X = B for a block of right-hand sides
    eigsh                  a few extreme eigenpairs of a Hermitian operator
                           (restarted Lanczos / Rayleigh–Ritz on a kept subspace)
    eigs_shift_invert      eigenpairs nearest σ of a general operator, given (A − σI)⁻¹
    hessenberg             unitary reduction to upper-Hessenberg form (Householder)
"""
from __future__ import annotations

import math
import numpy as np

from .errors import DomainError, InvalidArgument, NonFiniteInput, OperatorAccessError, ShapeError, UnsupportedType

__all__ = ["brentq", "linear_sum_assignment", "minres", "gmres", "block_cg",
           "eigsh", "eigs_shift_invert", "hessenberg", "_rayleigh_run"]


def brentq(f, a: float, b: float, xtol: float = 2e-12, rtol: float = 4 * np.finfo(float).eps,
           maxiter: int = 200) -> float:
    """Root of f in [a, b] (f(a)·f(b) ≤ 0): inverse quadratic interpolation, secant,
    bisection fallback — Brent's method, scale-invariant across subnormal and near-realmax ranges."""
    a, b = float(a), float(b)
    fa, fb = float(f(a)), float(f(b))
    if math.isnan(fa) or math.isnan(fb):
        raise NonFiniteInput("brentq: f(a) and f(b) must not be NaN")
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if (fa > 0.0) == (fb > 0.0):
        raise DomainError("brentq: f(a) and f(b) must have different signs")
    c, fc = a, fa
    d = e = b - a
    for _ in range(maxiter):
        if fb == 0.0:
            return b
        if (fb > 0.0) == (fc > 0.0):
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, fa, b, fb, c, fc = b, fb, c, fc, b, fb
        tol = 2.0 * rtol * abs(b) + 0.5 * xtol
        m = (0.5 * c - 0.5 * b) if (abs(c) > 1e300 or abs(b) > 1e300) else 0.5 * (c - b)
        if abs(m) <= tol or fb == 0.0:
            return b
        if abs(e) >= tol and abs(fa) > abs(fb) and math.isfinite(fa) and math.isfinite(fc):
            f_max = max(abs(fa), abs(fc))
            if 1e-140 < f_max < 1e140:
                fa_s, fb_s, fc_s = fa, fb, fc
            else:
                _, ef = math.frexp(f_max)
                fa_s = math.ldexp(fa, -ef)
                fb_s = math.ldexp(fb, -ef)
                fc_s = math.ldexp(fc, -ef)
            s = fb_s / fa_s
            if a == c:                                  # secant
                p, q = 2.0 * m * s, 1.0 - s
            else:                                       # inverse quadratic
                q_, r = fa_s / fc_s, fb_s / fc_s
                p = s * (2.0 * m * q_ * (q_ - r) - (b - a) * (r - 1.0))
                q = (q_ - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            if math.isfinite(p) and math.isfinite(q) and q != 0.0 and 2.0 * p < min(3.0 * m * q - abs(tol * q), abs(e * q)):
                e, d = d, p / q
            else:
                d = e = m
        else:
            d = e = m
        a, fa = b, fb
        b += d if abs(d) > tol else (tol if m > 0.0 else -tol)
        fb = float(f(b))
        if math.isnan(fb):
            raise NonFiniteInput("brentq: f returned NaN")
    return b


def linear_sum_assignment(cost):
    """Minimum-cost assignment of rows to columns (n_rows ≤ n_cols; a tall matrix is
    transposed).  Shortest augmenting paths with potentials (Kuhn–Munkres /
    Jonker–Volgenant), O(n²m).  Returns (row_ind, col_ind) like scipy."""
    C = np.asarray(cost, float)
    transposed = C.shape[0] > C.shape[1]
    if transposed:
        C = C.T
    n, m = C.shape
    INF = np.inf
    u = np.zeros(n + 1); v = np.zeros(m + 1)
    p = np.zeros(m + 1, int); way = np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0
        minv = np.full(m + 1, INF); used = np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = C[i0 - 1, :] - u[i0] - v[1:]
            free = ~used[1:]
            upd = free & (cur < minv[1:])
            minv[1:][upd] = cur[upd]; way[1:][upd] = j0
            cand = np.where(free, minv[1:], INF)
            j1 = int(np.argmin(cand)) + 1; delta = cand[j1 - 1]
            u[p[used]] += delta; v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0:
                break
    rows, cols = [], []
    for j in range(1, m + 1):
        if p[j]:
            rows.append(p[j] - 1); cols.append(j - 1)
    rows, cols = np.array(rows, int), np.array(cols, int)
    if transposed:
        rows, cols = cols, rows
    o = np.argsort(rows)
    return rows[o], cols[o]


def _tol_floor(dt):
    """10·eps of the working precision: a tolerance below it cannot be met
    (float64: 2.2e-15, below every tolerance resona asks for; float32: 1.2e-6)."""
    return 10.0 * float(np.finfo(np.result_type(dt, np.float32)).eps)


def _check_tol(val, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.floating, np.integer)):
        raise InvalidArgument(f"{name} must be a finite non-negative real number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0:
        raise InvalidArgument(f"{name} must be a finite non-negative real number, got {val!r}")
    return fv


def _check_pos_int(val, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)) or int(val) < 1:
        raise InvalidArgument(f"{name} must be an integer >= 1, got {val!r}")
    return int(val)


def _safe_colnorms_any(X):
    from ._backend import _colnorms, _safe_host_norm, _xp
    if _xp(X) is not None:
        return _colnorms(X)
    arr = np.asarray(X)
    with np.errstate(over="ignore", under="ignore"):
        cn = np.linalg.norm(arr, axis=0)
    if arr.size == 0:
        return cn
    bad = (cn == 0.0) | (~np.isfinite(cn))
    if not np.any(bad):
        return cn
    cn = np.array(cn, dtype=float, copy=True)
    for idx in np.nonzero(bad)[0]:
        cn[idx] = _safe_host_norm(arr[:, idx])
    return cn


def minres(op, b, rtol: float = 1e-12, maxiter: int | None = None, atol: float = 0.0):
    """MINRES (Paige–Saunders) for Hermitian, possibly indefinite op with CONJUGATED
    inner products (complex right-hand sides are exact).  Returns (x, info):
    info = 0 converged, 1 maxiter reached, 2 stagnated — the true residual
    could not be brought to the tolerance (an unattainable rtol on a stiff
    operator, or a numerically singular shift); x is then the best iterate.

    info = 0 is VERIFIED: the recurrence's residual estimate drifts from the
    true residual on stiff operators (κ ≳ 1e8), so on its convergence one
    honest product checks ‖b − A x‖ ≤ max(rtol·‖b‖, atol).  A miss is refined
    by MINRES on the true residual (at most 3 rounds, within the maxiter
    budget) while the residual keeps falling; a residual already at the
    rounding floor ~ ε·‖A‖·‖x‖ is reported as info = 2 without refinement.
    A device b (CuPy) keeps every vector on the device."""
    from ._backend import _asarray, _dtype_of, _norm, _zeros, _xp
    rtol = _check_tol(rtol, "minres: rtol")
    atol = _check_tol(atol, "minres: atol")
    if maxiter is not None:
        maxiter = _check_pos_int(maxiter, "minres: maxiter")
    b = _asarray(b)
    xp = _xp(b)
    if xp is None:
        if b.dtype == object or not (np.issubdtype(b.dtype, np.number) or b.dtype == np.bool_):
            raise UnsupportedType(f"minres: right-hand side b must be numeric, got dtype {b.dtype}")
        if not np.all(np.isfinite(b)):
            raise NonFiniteInput("minres: right-hand side b contains non-finite values")
    n = b.shape[0]; maxiter = maxiter if maxiter is not None else max(1, 5 * n)
    dt = (complex if np.iscomplexobj(np.zeros(0, _dtype_of(b))) else float) if xp is None \
        else np.result_type(_dtype_of(b), np.float32)            # a device b keeps its precision
    rdot = (lambda a, c: float(np.real(np.vdot(a, c)))) if xp is None else xp.rdot
    rtol_user = float(rtol)
    rtol_work = max(rtol_user, _tol_floor(dt))
    beta1 = _norm(b)
    if not math.isfinite(beta1):
        raise NonFiniteInput("minres: right-hand side b contains non-finite values")
    if beta1 == 0:
        return _zeros(b.shape, dt, b), 0
    user_target = max(rtol_user * beta1, float(atol))
    target = max(rtol_work * beta1, float(atol))
    eps = float(np.finfo(np.result_type(dt, np.float32)).eps)
    x, info, used, anorm = _minres_run(op, b, beta1, target, maxiter, dt, rdot, eps)
    if info == 1:
        return x, 1
    # whatever the recurrence's own estimate said — tolerance met (info = 0) or
    # backward-error floor reached (info = 2) — the TRUE residual decides against
    # the user's UNCLAMPED tolerance user_target: info = 0 is returned ONLY when
    # ‖b − M x‖ ≤ max(rtol·‖b‖, atol) actually holds; hitting the rounding floor
    # above an unattainable sub-epsilon rtol returns info = 2.
    prev = np.inf
    for _ in range(3):
        r = b - _asarray(op(x)); rn = _norm(r)
        if rn <= user_target:
            return x, 0
        floor = 10.0 * eps * (anorm * _norm(x) + beta1)            # backward-stable limit
        left = maxiter - used
        if rn <= floor or not rn < 0.5 * prev or left <= 0:
            return x, 2
        prev = rn
        dx, info, k, an = _minres_run(op, r, rn, target, left, dt, rdot, eps)
        used += k; anorm = max(anorm, an)
        x = x + dx
    r = b - _asarray(op(x))
    return x, (0 if _norm(r) <= user_target else 2)


def _minres_run(op, b, beta1, target, maxiter, dt, rdot, eps):
    """The Paige–Saunders recurrence from x = 0 until its residual estimate
    reaches the absolute ``target``, or the BACKWARD-ERROR FLOOR of the system.
    Returns (x, info, steps, ‖T‖ estimate); info = 2 marks the floor.

    No iterate can push ‖b − M x‖ below Rigal–Gaches' limit
    10·ε·(‖M‖‖x‖ + ‖b‖) (Rigal & Gaches 1967; Paige & Saunders 1975;
    Higham, Thm 7.1): past it the residual is pure rounding.  On a shift that
    sits ON an eigenvalue, ‖x‖ grows like 1/dist and that floor is reached
    while the direction of x is still the eigenvector sought — every further
    step only feeds the loss of Lanczos orthogonality, which rebuilds the rest
    of the spectrum as ghosts of amplitude ‖x‖ and destroys the answer already
    found.  So the floor is tested here, inside the recurrence, and not only by
    the caller: the cost is one ‖x‖ every eighth step after the 15th, plus one
    whenever a single step moves x by more than 1e7·‖b‖/‖M‖ (the signature of
    that amplification), so a well-conditioned solve pays nothing and keeps its
    old iterates bit for bit."""
    from ._backend import _asarray, _norm, _zeros
    x = _zeros(b.shape, dt, b)
    v_old = _zeros(b.shape, dt, b); v = b / beta1; beta = beta1
    w_old = _zeros(b.shape, dt, b); w = _zeros(b.shape, dt, b)
    c_old = c = 1.0; s_old = s = 0.0; eta = beta1
    anorm = 0.0
    for it in range(maxiter):
        Av = _asarray(op(v)); alpha = float(rdot(v, Av))
        u = Av - alpha * v - beta * v_old
        beta_new = float(_norm(u))
        anorm = max(anorm, abs(alpha) + beta + beta_new)
        d0 = c * alpha - c_old * s * beta
        d1 = math.hypot(d0, beta_new)
        d2 = s * alpha + c_old * c * beta
        d3 = s_old * beta
        if d1 == 0.0:
            return x, 0, it + 1, anorm
        c_new, s_new = d0 / d1, beta_new / d1
        w_new = (v - d3 * w_old - d2 * w) / d1
        step = abs(c_new * eta)
        x = x + (c_new * eta) * w_new
        eta = -s_new * eta
        if abs(eta) <= target or beta_new == 0.0:
            return x, 0, it + 1, anorm
        if step > 1e7 * d1 * beta1 or (it >= 15 and it % 8 == 0):
            if abs(eta) <= 10.0 * eps * (anorm * float(_norm(x)) + beta1):
                return x, 2, it + 1, anorm            # the backward-error floor
        v_old, v = v, u / beta_new
        beta = beta_new; w_old, w = w, w_new
        c_old, c = c, c_new; s_old, s = s, s_new
    return x, 1, maxiter, anorm


def _ldexp_arr(arr, exp2: int):
    if exp2 == 0:
        return arr
    if np.iscomplexobj(arr):
        return np.ldexp(arr.real, exp2) + 1j * np.ldexp(arr.imag, exp2)
    return np.ldexp(arr, exp2)


def _reshape_any(x, shape):
    if x.shape == shape:
        return x
    from ._backend import _xp
    xp = _xp(x)
    return np.reshape(x, shape) if xp is None else xp.mod.reshape(x, shape)


def _gmres_xp(op, b_in, xp, restart: int, rtol: float, maxiter: int | None):
    """Device / Array-API GMRES(m) keeping all Krylov vectors in ``xp`` and the tiny Hessenberg on host."""
    from ._backend import _asarray, _astype, _copy, _dtype_of, _zeros
    n = b_in.shape[0]
    dt_b = _dtype_of(b_in)
    if n == 0:
        return _zeros((0,), dt_b, b_in), 0
    maxiter = maxiter if maxiter is not None else 10 * n
    z_probe = _asarray(op(_zeros(b_in.shape, dt_b, b_in)))
    dt = np.result_type(dt_b, _dtype_of(z_probe), np.float32)
    b_w = _astype(b_in, dt, copy=False)
    is_cplx = bool(np.issubdtype(dt, np.complexfloating))
    host_dt = complex if is_cplx else float
    bnorm = float(xp.norm(b_w))
    if not math.isfinite(bnorm):
        raise NonFiniteInput("gmres: right-hand side b contains non-finite values")
    if bnorm == 0.0:
        return _zeros((n,), dt, b_w), 0
    eps = float(np.finfo(np.result_type(dt, np.float32)).eps)
    rtol_user = float(rtol)
    user_target = rtol_user * bnorm
    rtol_eff = max(rtol_user, _tol_floor(dt))
    target = rtol_eff * bnorm
    x = _zeros((n,), dt, b_w)
    best_x = x
    best_rn = bnorm
    prev_true_rn = math.inf
    anorm = 0.0
    r = _copy(b_w)
    beta = bnorm
    have_r = True
    it = 0

    while it < maxiter:
        if not have_r:
            r = b_w - _astype(_asarray(op(x)), dt, copy=False)
            beta = float(xp.norm(r))
            if not math.isfinite(beta):
                raise NonFiniteInput("operator produced non-finite values")
        have_r = False
        if beta < best_rn:
            best_rn = beta
            best_x = _copy(x)
        if beta <= target:
            return x, (0 if beta <= user_target else 2)
        m = min(restart, n)
        H = np.zeros((m + 1, m), host_dt)
        cs = np.zeros(m, host_dt)
        sn = np.zeros(m, host_dt)
        g = np.zeros(m + 1, host_dt)
        g[0] = beta
        V = [r / float(beta)]
        j_done = 0
        broke_down = False
        it_before = it
        for j in range(m):
            it += 1
            w = _astype(_asarray(op(V[j])), dt, copy=True)
            for _ in range(2):
                for i in range(j + 1):
                    hij = complex(xp.vdot(V[i], w)) if is_cplx else float(xp.rdot(V[i], w))
                    w = w - hij * V[i]
                    H[i, j] += hij
            wn = float(xp.norm(w))
            if not math.isfinite(wn):
                raise NonFiniteInput("operator produced non-finite values")
            H[j + 1, j] = wn
            anorm = max(anorm, float(np.abs(H[0, j])) + wn)
            V.append(w / float(wn) if wn != 0.0 else _zeros((n,), dt, b_w))
            for i in range(j):
                t = cs[i].conjugate() * H[i, j] + sn[i].conjugate() * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t
            den = math.hypot(abs(H[j, j]), abs(H[j + 1, j]))
            if den <= 1e-14 * max(float(np.abs(H[:j + 1, :j + 1]).max()), 1e-300):
                broke_down = True
                break
            cs[j] = H[j, j] / den
            sn[j] = H[j + 1, j] / den
            H[j, j] = den
            H[j + 1, j] = 0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j].conjugate() * g[j]
            j_done = j + 1
            if abs(g[j + 1]) <= target or it >= maxiter:
                break
        if it <= it_before:
            break
        if j_done:
            try:
                y = np.linalg.solve(np.triu(H[:j_done, :j_done]), g[:j_done])
            except np.linalg.LinAlgError:
                y = np.linalg.lstsq(np.triu(H[:j_done, :j_done]), g[:j_done], rcond=None)[0]
            if np.all(np.isfinite(y)):
                x_cand = x
                for i in range(j_done):
                    yi = complex(y[i]) if is_cplx else float(y[i])
                    x_cand = x_cand + yi * V[i]
                r_cand = b_w - _astype(_asarray(op(x_cand)), dt, copy=False)
                rn_cand = float(xp.norm(r_cand))
                if not math.isfinite(rn_cand):
                    raise NonFiniteInput("operator produced non-finite values")
                if rn_cand <= beta or not broke_down:
                    x, r, beta = x_cand, r_cand, rn_cand
                    have_r = True
                    if beta < best_rn:
                        best_rn = beta
                        best_x = _copy(x)
        if broke_down:
            return best_x, (0 if best_rn <= user_target else (2 if best_rn <= target else -1))
        if not have_r:
            r = b_w - _astype(_asarray(op(x)), dt, copy=False)
            beta = float(xp.norm(r))
            if not math.isfinite(beta):
                raise NonFiniteInput("operator produced non-finite values")
            have_r = True
        if beta <= target:
            return x, (0 if beta <= user_target else 2)
        if abs(g[j_done]) <= target:
            floor = 10.0 * eps * (anorm * float(xp.norm(x)) + bnorm)
            if beta <= floor or not (beta < 0.8 * prev_true_rn) or it >= maxiter:
                return best_x, 2
            prev_true_rn = beta
    return best_x, (0 if best_rn <= user_target else (2 if best_rn <= target else 1))


def gmres(op, b, restart: int = 32, rtol: float = 1e-12, maxiter: int | None = None):
    """Restarted GMRES(m) with Givens rotations for a general operator.
    Returns (x, info): info = 0 converged (verified on true residual ‖b − Ax‖),
    1 maxiter (outer restarts × m) reached, 2 stagnated at backward-error floor,
    -1 breakdown on a (numerically) singular operator — x is then the best iterate
    from the non-singular part of the Krylov space, never inf/nan."""
    from ._backend import _promote_vec, _safe_host_norm, _unit_and_norm, _xp
    rtol = _check_tol(rtol, "gmres: rtol")
    restart = _check_pos_int(restart, "gmres: restart")
    if maxiter is not None:
        maxiter = _check_pos_int(maxiter, "gmres: maxiter")
    b_in = _promote_vec(b)
    xp = _xp(b_in)
    if xp is not None:
        return _gmres_xp(op, b_in, xp, restart, rtol, maxiter)
    n = b_in.shape[0]
    if n == 0:
        return np.zeros(0, b_in.dtype), 0
    maxiter = maxiter if maxiter is not None else 10 * n
    z_probe = np.asarray(op(np.zeros_like(b_in)))
    dt = np.result_type(b_in.dtype, z_probe.dtype, float)
    b_in = b_in.astype(dt, copy=False)
    bnorm_raw = _safe_host_norm(b_in)
    if bnorm_raw == 0.0:
        return np.zeros(n, dt), 0
    if 1e-140 < bnorm_raw < 1e140:
        e2 = 0
        b_s = b_in
        bnorm = bnorm_raw
    else:
        _, e2 = math.frexp(bnorm_raw)
        b_s = _ldexp_arr(b_in, -e2)
        bnorm = math.ldexp(bnorm_raw, -e2)
    eps = float(np.finfo(np.result_type(dt, np.float32)).eps)
    rtol_user = float(rtol)
    user_target = rtol_user * bnorm
    rtol_eff = max(rtol_user, _tol_floor(dt))
    target = rtol_eff * bnorm
    x = np.zeros(n, dt)
    best_x = x
    best_rn = bnorm
    prev_true_rn = math.inf
    anorm = 0.0
    r = b_s.copy()
    beta = bnorm
    have_r = True
    it = 0

    def _finish(x_s, code: int, rn_s: float | None = None):
        if e2 == 0:
            if not np.all(np.isfinite(x_s)):
                x_safe = best_x if np.all(np.isfinite(best_x)) else np.zeros(n, dt)
                return x_safe, (2 if code == 0 else code)
            if code == 0:
                rn_chk = _safe_host_norm(b_in - np.asarray(op(x_s), dt)) if rn_s is None else rn_s
                if not math.isfinite(rn_chk):
                    raise NonFiniteInput("operator produced non-finite values")
                if rn_chk > rtol_user * bnorm_raw:
                    return x_s, 2
            return x_s, code
        with np.errstate(over="ignore", under="ignore"):
            x_out = _ldexp_arr(x_s, e2)
        if not np.all(np.isfinite(x_out)):
            with np.errstate(over="ignore", under="ignore"):
                fb = _ldexp_arr(best_x, e2)
            x_safe = fb if np.all(np.isfinite(fb)) else np.zeros(n, dt)
            return x_safe, (2 if code == 0 else code)
        if code == 0:
            r_true = b_in - np.asarray(op(x_out), dt)
            rn_true = _safe_host_norm(r_true)
            if not math.isfinite(rn_true):
                raise NonFiniteInput("operator produced non-finite values")
            if rn_true > rtol_user * bnorm_raw:
                return x_out, 2
        return x_out, code

    while it < maxiter:
        if not have_r:
            r = b_s - np.asarray(op(x), dt)
            beta = _safe_host_norm(r)
            if not math.isfinite(beta):
                raise NonFiniteInput("operator produced non-finite values")
        have_r = False
        if beta < best_rn:
            best_rn = beta
            best_x = x.copy()
        if beta <= target:
            return _finish(x, 0 if beta <= user_target else 2, beta)
        m = min(restart, n)
        V = np.zeros((n, m + 1), dt); H = np.zeros((m + 1, m), dt)
        cs = np.zeros(m, dt); sn = np.zeros(m, dt); g = np.zeros(m + 1, dt); g[0] = beta
        q0, _ = _unit_and_norm(r)
        V[:, 0] = q0
        j_done = 0
        broke_down = False
        it_before = it
        for j in range(m):
            it += 1
            w_raw = np.asarray(op(V[:, j]), dt)
            w = w_raw.copy() if np.shares_memory(w_raw, V) else w_raw
            for _ in range(2):                                   # classical Gram–Schmidt twice
                h = V[:, :j + 1].conj().T @ w; w = w - V[:, :j + 1] @ h; H[:j + 1, j] += h
            qw, wn = _unit_and_norm(w)
            if not math.isfinite(wn):
                raise NonFiniteInput("operator produced non-finite values")
            H[j + 1, j] = wn
            anorm = max(anorm, float(np.abs(H[0, j])) + wn)
            if wn != 0.0:
                V[:, j + 1] = qw
            for i in range(j):                                   # apply previous rotations
                t = cs[i].conj() * H[i, j] + sn[i].conj() * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]; H[i, j] = t
            den = np.hypot(abs(H[j, j]), abs(H[j + 1, j]))
            if den <= 1e-14 * max(float(np.abs(H[:j + 1, :j + 1]).max()), 1e-300):
                broke_down = True
                break
            cs[j] = H[j, j] / den; sn[j] = H[j + 1, j] / den
            H[j, j] = den; H[j + 1, j] = 0
            g[j + 1] = -sn[j] * g[j]; g[j] = cs[j].conj() * g[j]
            j_done = j + 1
            if abs(g[j + 1]) <= target or it >= maxiter:
                break
        if it <= it_before:
            break
        if j_done:
            try:
                y = np.linalg.solve(np.triu(H[:j_done, :j_done]), g[:j_done])
            except np.linalg.LinAlgError:
                y = np.linalg.lstsq(np.triu(H[:j_done, :j_done]), g[:j_done], rcond=None)[0]
            if np.all(np.isfinite(y)):
                x_cand = x + V[:, :j_done] @ y
                r_cand = b_s - np.asarray(op(x_cand), dt)
                rn_cand = _safe_host_norm(r_cand)
                if not math.isfinite(rn_cand):
                    raise NonFiniteInput("operator produced non-finite values")
                if rn_cand <= beta or not broke_down:
                    x, r, beta = x_cand, r_cand, rn_cand
                    have_r = True
                    if beta < best_rn:
                        best_rn = beta
                        best_x = x.copy()
        if broke_down:
            if not have_r:
                r = b_s - np.asarray(op(x), dt)
                beta = _safe_host_norm(r)
            return _finish(best_x, 0 if best_rn <= user_target else (2 if best_rn <= target else -1), best_rn)
        if not have_r:
            r = b_s - np.asarray(op(x), dt)
            beta = _safe_host_norm(r)
            if not math.isfinite(beta):
                raise NonFiniteInput("operator produced non-finite values")
            have_r = True
        if beta <= target:
            return _finish(x, 0 if beta <= user_target else 2, beta)
        if abs(g[j_done]) <= target:
            floor = 10.0 * eps * (anorm * _safe_host_norm(x) + bnorm)
            if beta <= floor or not (beta < 0.8 * prev_true_rn) or it >= maxiter:
                return _finish(best_x, 2, best_rn)
            prev_true_rn = beta
    return _finish(best_x, 0 if best_rn <= user_target else (2 if best_rn <= target else 1), best_rn)


def block_cg(op, B, X0=None, rtol: float = 1e-7, maxiter: int = 2000):
    """Conjugate gradients on every column of B at once (one block op per step);
    converged columns leave the block.  op must accept (N, p) blocks.
    Returns (X, n_unconverged).  A device B (CuPy) keeps the block on the device."""
    from ._backend import _asarray, _astype, _cdots, _copy, _dtype_of, _host, _put, _xp, _zeros
    rtol = _check_tol(rtol, "block_cg: rtol")
    maxiter = _check_pos_int(maxiter, "block_cg: maxiter")
    B = _asarray(B); vec = len(B.shape) == 1
    if vec:
        B = B[:, None]
    xp = _xp(B)
    raw_dt = _dtype_of(B)
    if raw_dt == object or not (np.issubdtype(raw_dt, np.number) or raw_dt == np.bool_):
        raise UnsupportedType(f"block_cg: right-hand side B must be numeric, got dtype {raw_dt}")
    dt = np.result_type(raw_dt, float if xp is None else np.float32)   # device: keeps fp32
    B_w = _astype(B, dt, copy=True)
    Bh = np.asarray(_host(B_w))
    if not np.all(np.isfinite(Bh)):
        raise NonFiniteInput("right-hand side B contains non-finite values")
    p_cols = B_w.shape[1]
    cmax = np.max(np.abs(Bh), axis=0) if Bh.size else np.zeros(p_cols)
    exps = np.zeros(p_cols, dtype=int)
    need_scale = False
    for j in range(p_cols):
        cm = float(cmax[j])
        if cm > 0.0 and not (1e-100 < cm < 1e100):
            _, exps[j] = math.frexp(cm)
            need_scale = True
    if need_scale:
        if xp is None:
            for j in range(p_cols):
                if exps[j] != 0:
                    B_w[:, j] = _ldexp_arr(B_w[:, j], -int(exps[j]))
        else:
            scales_inv = np.array([2.0 ** (-int(e)) for e in exps], dtype=np.float64)
            B_w = B_w * _astype(_put(scales_inv, B_w), _dtype_of(B_w), copy=False)[None, :]
    rtol = max(float(rtol), _tol_floor(dt))
    if X0 is None:
        X = _zeros(B_w.shape, dt, B_w)
    else:
        X = _reshape_any(_astype(_asarray(X0), dt, copy=True), B_w.shape)
        if not np.all(np.isfinite(np.asarray(_host(X)))):
            raise NonFiniteInput("initial guess X0 contains non-finite values")
        if need_scale:
            if xp is None:
                for j in range(p_cols):
                    if exps[j] != 0:
                        X[:, j] = _ldexp_arr(X[:, j], -int(exps[j]))
            else:
                scales_inv = np.array([2.0 ** (-int(e)) for e in exps], dtype=np.float64)
                X = X * _astype(_put(scales_inv, B_w), _dtype_of(B_w), copy=False)[None, :]
    AX0 = _reshape_any(_asarray(op(X)), B_w.shape)
    ax_dt = _dtype_of(AX0)
    if ax_dt == object or not np.issubdtype(ax_dt, np.number):
        raise UnsupportedType(f"block_cg: operator returned unsupported dtype {ax_dt}")
    work_dt = np.result_type(dt, ax_dt)
    if work_dt != dt:
        dt = work_dt
        B_w = _astype(B_w, dt, copy=False)
        X = _astype(X, dt, copy=False)
        AX0 = _astype(AX0, dt, copy=False)
        rtol = max(float(rtol), _tol_floor(dt))
    R = B_w - AX0
    P = _copy(R)
    put = lambda a: _put(a, X)                                   # per-column scalars → X's device
    rr = _cdots(R, R).real
    if not np.all(np.isfinite(rr)):
        raise NonFiniteInput("operator produced non-finite values")
    tol = rtol * _safe_colnorms_any(B_w)
    failed = np.zeros(p_cols, dtype=bool)
    act = np.nonzero(np.sqrt(rr) > tol)[0]
    it_used = 0

    def _get_cols(M, cols):
        if cols.size == p_cols:
            return M
        if xp is None:
            return M[:, cols]
        return xp.mod.stack([M[:, int(j)] for j in cols], axis=1)

    def _scatter_set(M, cols, U):
        if cols.size == p_cols:
            if xp is None:
                M[:] = U
                return M
            return U
        if xp is None:
            M[:, cols] = U
            return M
        pos = {int(c): i for i, c in enumerate(cols)}
        return xp.mod.stack([U[:, pos[j]] if j in pos else M[:, j] for j in range(p_cols)], axis=1)

    def _scatter_add(M, cols, U, sign=1):
        if cols.size == p_cols:
            if xp is None:
                if sign > 0:
                    M += U
                else:
                    M -= U
                return M
            return (M + U) if sign > 0 else (M - U)
        if xp is None:
            if sign > 0:
                M[:, cols] += U
            else:
                M[:, cols] -= U
            return M
        pos = {int(c): i for i, c in enumerate(cols)}
        return xp.mod.stack(
            [(M[:, j] + U[:, pos[j]] if sign > 0 else M[:, j] - U[:, pos[j]]) if j in pos else M[:, j]
             for j in range(p_cols)],
            axis=1,
        )

    for _ in range(maxiter):
        if act.size == 0:
            break
        it_used += 1
        Pa = _get_cols(P, act); AP = _reshape_any(_asarray(op(Pa)), Pa.shape)
        ap_dt = _dtype_of(AP)
        if not np.issubdtype(dt, np.complexfloating) and np.issubdtype(ap_dt, np.complexfloating):
            dt = np.result_type(dt, ap_dt)
            B_w = _astype(B_w, dt, copy=False)
            X = _astype(X, dt, copy=False)
            R = _astype(R, dt, copy=False)
            P = _astype(P, dt, copy=False)
            Pa = _get_cols(P, act)
            AP = _astype(AP, dt, copy=False)
        pap = _cdots(Pa, AP).real
        if not np.all(np.isfinite(pap)):
            raise NonFiniteInput("operator produced non-finite values")
        bad = pap <= 0.0
        if np.any(bad):
            failed[act[bad]] = True
            keep = ~bad
            act = act[keep]
            if act.size == 0:
                break
            Pa = _get_cols(P, act)
            AP = AP[:, keep] if xp is None else xp.mod.stack([AP[:, i] for i, kp in enumerate(keep) if kp], axis=1)
            pap = pap[keep]
        alpha = rr[act] / pap
        X = _scatter_add(X, act, put(alpha) * Pa, sign=1)
        R = _scatter_add(R, act, put(alpha) * AP, sign=-1)
        R_act = _get_cols(R, act)
        rr_new = _cdots(R_act, R_act).real
        if not np.all(np.isfinite(rr_new)):
            raise NonFiniteInput("operator produced non-finite values")
        P = _scatter_set(P, act, R_act + put(rr_new / np.maximum(rr[act], 1e-300)) * Pa)
        rr[act] = rr_new
        act = act[np.sqrt(rr_new) > tol[act]]
    # Verify true residual before reporting convergence (0 unconverged requires true residual <= tol)
    AX_end = _reshape_any(_asarray(op(X)), B_w.shape)
    if not np.issubdtype(dt, np.complexfloating) and np.issubdtype(_dtype_of(AX_end), np.complexfloating):
        dt = np.result_type(dt, _dtype_of(AX_end))
        B_w = _astype(B_w, dt, copy=False)
        X = _astype(X, dt, copy=False)
        R = _astype(R, dt, copy=False)
        P = _astype(P, dt, copy=False)
    R_true = B_w - AX_end
    rn_true = _safe_colnorms_any(R_true)
    if not np.all(np.isfinite(rn_true)):
        raise NonFiniteInput("operator produced non-finite values")
    missed = np.nonzero((~failed) & (rn_true > tol))[0]
    if missed.size > 0 and it_used < maxiter:
        Rm = _get_cols(R_true, missed)
        R = _scatter_set(R, missed, Rm)
        P = _scatter_set(P, missed, _copy(Rm))
        rr[missed] = _cdots(Rm, Rm).real
        act2 = missed
        for _ in range(maxiter - it_used):
            if act2.size == 0:
                break
            Pa = _get_cols(P, act2); AP = _reshape_any(_asarray(op(Pa)), Pa.shape)
            ap_dt = _dtype_of(AP)
            if not np.issubdtype(dt, np.complexfloating) and np.issubdtype(ap_dt, np.complexfloating):
                dt = np.result_type(dt, ap_dt)
                B_w = _astype(B_w, dt, copy=False)
                X = _astype(X, dt, copy=False)
                R = _astype(R, dt, copy=False)
                P = _astype(P, dt, copy=False)
                Pa = _get_cols(P, act2)
                AP = _astype(AP, dt, copy=False)
            pap = _cdots(Pa, AP).real
            if not np.all(np.isfinite(pap)):
                raise NonFiniteInput("operator produced non-finite values")
            bad = pap <= 0.0
            if np.any(bad):
                failed[act2[bad]] = True
                keep = ~bad
                act2 = act2[keep]
                if act2.size == 0:
                    break
                Pa = _get_cols(P, act2)
                AP = AP[:, keep] if xp is None else xp.mod.stack([AP[:, i] for i, kp in enumerate(keep) if kp], axis=1)
                pap = pap[keep]
            alpha = rr[act2] / pap
            X = _scatter_add(X, act2, put(alpha) * Pa, sign=1)
            R = _scatter_add(R, act2, put(alpha) * AP, sign=-1)
            R_act2 = _get_cols(R, act2)
            rr_new = _cdots(R_act2, R_act2).real
            if not np.all(np.isfinite(rr_new)):
                raise NonFiniteInput("operator produced non-finite values")
            P = _scatter_set(P, act2, R_act2 + put(rr_new / np.maximum(rr[act2], 1e-300)) * Pa)
            rr[act2] = rr_new
            act2 = act2[np.sqrt(rr_new) > tol[act2]]
        R_true = B_w - _reshape_any(_asarray(op(X)), B_w.shape)
        rn_true = _safe_colnorms_any(R_true)
        if not np.all(np.isfinite(rn_true)):
            raise NonFiniteInput("operator produced non-finite values")
    unconv_mask = failed | (rn_true > tol)
    if need_scale:
        with np.errstate(over="ignore", under="ignore"):
            if xp is None:
                for j in range(p_cols):
                    if exps[j] != 0:
                        X[:, j] = _ldexp_arr(X[:, j], int(exps[j]))
            else:
                scales_fwd = np.array([2.0 ** int(e) if -1022 <= int(e) <= 1023 else math.inf for e in exps],
                                      dtype=np.float64)
                X = X * _astype(_put(scales_fwd, B_w), _dtype_of(X), copy=False)[None, :]
        Xh = np.asarray(_host(X))
        nonfin_cols = ~np.all(np.isfinite(Xh), axis=0) if Xh.size else np.zeros(p_cols, dtype=bool)
        if np.any(nonfin_cols):
            unconv_mask |= nonfin_cols
            if xp is None:
                for j in np.nonzero(nonfin_cols)[0]:
                    X[:, j] = 0
            else:
                zcol = _zeros((X.shape[0],), dt, X)
                X = xp.mod.stack([zcol if nonfin_cols[j] else X[:, j] for j in range(p_cols)], axis=1)
        need_recheck = (exps != 0) & (~unconv_mask)
        if np.any(need_recheck):
            B_orig = _astype(B, dt, copy=False)
            R_orig = B_orig - _reshape_any(_asarray(op(X)), B_orig.shape)
            rn_orig = _safe_colnorms_any(R_orig)
            if not np.all(np.isfinite(rn_orig)):
                raise NonFiniteInput("operator produced non-finite values")
            tol_orig = rtol * _safe_colnorms_any(B_orig)
            unconv_mask |= need_recheck & (rn_orig > tol_orig)
    n_unconv = int(np.sum(unconv_mask))
    return (X[:, 0] if vec else X), n_unconv


def eigsh(op, N: int, k: int = 1, which: str = "SA", v0=None, tol: float = 1e-10,
          maxiter: int = 300, ncv: int | None = None):
    """k extreme eigenpairs of a Hermitian operator (which = 'SA' smallest / 'LA' largest).

    Restarted Lanczos with an explicit Rayleigh–Ritz on the kept subspace: the
    basis V and its image AV are stored, T = Vᴴ(AV) is formed exactly, and at a
    restart the k + 4 wanted Ritz vectors (and their images) are kept and the
    Krylov expansion continues from the last residual — thick restart in the
    Wu–Simon sense, deterministic, no ARPACK.  Returns (vals, vecs), ascending.
    A device operator or v0 (CuPy) keeps V and AV on the device; only the m×m
    Rayleigh quotient visits the host.

    Multiplicity: a single start vector sees ONE direction of each eigenspace
    (exactly so when v0 is orthogonal to some copies).  For k > 1 the converged
    pairs are therefore completed by deflated continuation — restarted Lanczos
    on (I − ZZᴴ) A (I − ZZᴴ) from fresh random probes orthogonal to the pairs
    found so far — until the deflated operator holds nothing beyond the k-th
    returned eigenvalue; each round that finds a further copy merges it by an
    exact Rayleigh–Ritz (no extra matvecs) and at most k rounds run."""
    from ._backend import _dtype_of, _norm, _promote_vec, _xp
    N = _check_pos_int(N, "eigsh: N")
    k = _check_pos_int(k, "eigsh: k")
    if k >= N:
        raise InvalidArgument("eigsh needs k < N")
    if not (isinstance(which, str) and which in ("SA", "LA")):
        raise InvalidArgument(f"eigsh: which must be 'SA' or 'LA', got {which!r}")
    tol = _check_tol(tol, "eigsh: tol")
    maxiter = _check_pos_int(maxiter, "eigsh: maxiter")
    if ncv is not None:
        ncv = _check_pos_int(ncv, "eigsh: ncv")
    v0_narrow = False
    if v0 is not None:
        raw_v0_dt = _dtype_of(v0)
        v0_narrow = (not np.issubdtype(raw_v0_dt, np.inexact)) or raw_v0_dt in (np.float16, np.float32, np.complex64)
        v0 = _promote_vec(v0)
        if tuple(v0.shape) != (N,):
            raise ShapeError(f"eigsh: v0 has shape {tuple(v0.shape)}, expected ({N},)")
        if _norm(v0) == 0.0:
            raise InvalidArgument("eigsh: v0 must be non-zero")
    m = min(N, int(ncv)) if ncv is not None else min(N, max(2 * k + 16, 36))
    m = max(m, min(N, k + 2))
    info = {}
    th, X, AX, status, scale, tol = _eigsh_run(op, N, k, which, v0, tol, maxiter, m, info=info)
    if status != "converged":
        import warnings
        warnings.warn(f"eigsh: {k} Ritz pairs not converged to tol={tol:g} after {maxiter} restarts "
                      "(max residual returned as-is); raise maxiter or ncv", RuntimeWarning, stacklevel=2)
    elif (k > 1 or v0 is not None) and m < N:
        th, X, AX = _complete_multiplicity(op, N, k, which, th, X, AX, tol, scale, maxiter,
                                           T0=info.get("T0"))
    if (v0_narrow or info.get("narrow_op", False)) and _xp(X) is None and X.shape[1] > 0:
        kc = min(k, X.shape[1])
        Xk = X[:, :kc].astype(np.complex128 if np.iscomplexobj(X) else np.float64, copy=False)
        AX_chk = np.column_stack([np.asarray(op(Xk[:, i])) for i in range(kc)])
        w_dt = np.result_type(Xk.dtype, AX_chk.dtype, np.float64)
        Xk = Xk.astype(w_dt, copy=False)
        AX_chk = AX_chk.astype(w_dt, copy=False)
        if not np.all(np.isfinite(AX_chk)):
            raise NonFiniteInput("operator produced non-finite values")
        if not np.allclose(AX_chk, AX[:, :kc], rtol=1e-12, atol=1e-12 * max(scale, 1.0)):
            T_chk = Xk.conj().T @ AX_chk
            T_chk = 0.5 * (T_chk + T_chk.conj().T)
            w_c, Y_c = np.linalg.eigh(T_chk)
            sign_c = 1.0 if which == "SA" else -1.0
            oc = np.argsort(sign_c * w_c)[:kc]
            th = w_c[oc]
            X = Xk @ Y_c[:, oc]
    o2 = np.argsort(th[:k])
    return th[:k][o2], X[:, o2]


def _eigsh_random_start(op, N, which, v0, tol: float = 1e-10, maxiter: int = 300, ncv=None):
    """`eigsh` with k = 1 for a v0 that is itself a fresh Gaussian draw.

    The deflated continuation of `eigsh` guards a CALLER's v0 that may be
    orthogonal to the extreme eigenvector; a Gaussian start meets that blind
    zone with probability zero and the extreme VALUE does not depend on the
    multiplicity, so the run returns as soon as its pair converges.
    Returns (vals, vecs) like `eigsh`."""
    m = min(N, int(ncv)) if ncv is not None else min(N, 36)
    m = max(m, min(N, 3))
    th, X, _, status, _, tol = _eigsh_run(op, N, 1, which, v0, tol, maxiter, m)
    if status != "converged":
        import warnings
        warnings.warn(f"eigsh: 1 Ritz pairs not converged to tol={tol:g} after {maxiter} restarts "
                      "(max residual returned as-is); raise maxiter or ncv", RuntimeWarning, stacklevel=3)
    return th[:1], X[:, :1]


def _eigsh_run(op, N, k, which, v0, tol, maxiter, m, ceiling=None, margin=0.0, seed=0, s_op=None,
               m0=None, proj=None, strict=False, info=None):
    """The restarted-Lanczos engine behind `eigsh`.  Returns (th, X, AX,
    status, scale, tol): the k wanted Ritz values in wanted order, their
    vectors and images, status 'converged' / 'unconverged' (/ 'below', see
    next), the operator scale (largest |Ritz value|) and the effective tol.

    ``ceiling`` (k = 1, used by the deflated continuation): the run stops
    early with status 'below' once its best Ritz value θ with residual r
    satisfies b(θ) + r ≤ b(ceiling) + margin (b = the 'better' direction of
    `which`) — nothing beats the ceiling; a θ beyond b(ceiling) + margin is a
    found eigenvalue (Ritz values are inner bounds) and the run converges it.
    ``m0`` (with ``ceiling``): a short first window; the Krylov sequence is
    extended to the full m only when its best Ritz value comes close to the
    ceiling (within 0.35 of its residual), otherwise status 'below'.
    ``proj`` maps a fresh random direction into the deflated range.
    ``strict`` (degeneracy already seen): no early exit at all — the run
    converges its best pair, or stops 'below' after three restarts in which
    the best Ritz value moved by less than the margin.
    ``info`` (a dict) receives 'T0', the Rayleigh quotient of the first pure
    Krylov window (its leading j×j blocks are the j-step Lanczos matrices).
    With ``s_op`` given, v0 is a ready start vector (the basis' device and
    dtype) and s_op the known operator scale: no probe matvec is spent."""
    from ._backend import _asarray, _astype, _device_ref, _dtype_of, _host, _norm, _promote_vec, _put, _to, _xp, _zeros
    if not (isinstance(which, str) and which in ("SA", "LA")):
        raise InvalidArgument(f"eigsh: which must be 'SA' or 'LA', got {which!r}")
    maxiter = _check_pos_int(maxiter, "eigsh: maxiter")
    tol = _check_tol(tol, "eigsh: tol")
    rng = np.random.default_rng(seed)
    if s_op is None:
        if v0 is not None:
            v0 = _promote_vec(v0)
            if tuple(v0.shape) != (N,):
                raise ShapeError(f"eigsh: v0 has shape {tuple(v0.shape)}, expected ({N},)")
            if _norm(v0) == 0.0:
                raise InvalidArgument("eigsh: v0 must be non-zero")
        q = probe = None
        if v0 is None or _xp(v0) is None:            # host start: a host image settles the path
            q = np.asarray(rng.standard_normal(N) if v0 is None else _host(v0))
            try:
                probe = op(q)
            except Exception:
                probe = None
            if probe is None or _xp(probe) is not None:
                q = probe = None                     # device operator: the probe decides below
            else:
                probe = np.asarray(probe)
        if q is None:
            rng = np.random.default_rng(seed)
            ref = _device_ref(op, N, v0)
            q = _put(np.asarray(rng.standard_normal(N) if v0 is None else _host(v0)), ref)
            probe = _asarray(op(q))
        if info is not None and not np.issubdtype(_dtype_of(probe), np.inexact):
            info["narrow_op"] = True
        dt = np.result_type(_dtype_of(q), _dtype_of(probe), float if _xp(q) is None else np.float32)
        nq0 = _norm(q)
        s_op = _norm(probe) / nq0 if nq0 > 0 else 0.0           # ‖A q0‖: the first operator scale
        pending = probe                              # A·q0: reused as the first step's image
    else:
        q, dt = v0, _dtype_of(v0)
        nq0 = _norm(q)
        pending = None
    tol = max(tol, _tol_floor(dt))
    q = _astype(q, dt) / nq0
    qscale = 1.0                                     # the size q had before orthogonalization
    xq = _xp(q)
    exp2 = 0
    if xq is None and math.isfinite(s_op) and s_op > 0.0 and not (1e-100 <= s_op <= 1e100):
        _, exp2 = math.frexp(s_op)
        op_orig = op
        op = lambda x, _op=op_orig, _e=-exp2: _ldexp_arr(np.asarray(_op(x)), _e)
        s_op = math.ldexp(s_op, -exp2)
        if pending is not None:
            pending = _ldexp_arr(pending, -exp2)
        if ceiling is not None:
            ceiling = math.ldexp(ceiling, -exp2)
            margin = math.ldexp(margin, -exp2)

    def _ret(th_r, X_r, AX_r, st_r, sc_r, tl_r):
        if exp2 != 0:
            th_r = _ldexp_arr(th_r, exp2)
            AX_r = _ldexp_arr(AX_r, exp2)
            sc_r = math.ldexp(sc_r, exp2) if sc_r != 0.0 else 0.0
            if info is not None and "T0" in info:
                info["T0"] = _ldexp_arr(info["T0"], exp2)
        return th_r, X_r, AX_r, st_r, sc_r, tl_r

    put = (lambda a: a) if xq is None else (lambda a: _to(a, q))   # host → the basis' device AND dtype
    H = (lambda X: X.conj().T) if xq is None else (lambda X: xq.conj(X).T)   # conjugate transpose
    V = _zeros((N, m), dt, q); AV = _zeros((N, m), dt, q); j = 0
    sign = 1.0 if which == "SA" else -1.0
    keep = max(k, min(k + 4, max(m - 2, k)))
    th = None
    found = False
    first = m0 is not None and ceiling is not None and m0 < m and not strict
    th0_prev, still = None, 0
    for outer in range(maxiter):
        exhausted = False
        while j < (m0 if first else m):
            for _ in range(1 if first else 2):                   # full reorthogonalization (one
                # pass in the short detection window: its Ritz value only has to place the ceiling)
                q = q - V[:, :j] @ (H(V[:, :j]) @ q)
            nq = _norm(q)
            if nq <= 1e-13 * qscale:                             # invariant subspace (relative to q's
                for _ in range(8):                               # own size): fresh random direction
                    q = put(rng.standard_normal(N))
                    if proj is not None:
                        q = proj(q)
                    for _ in range(2):
                        q = q - V[:, :j] @ (H(V[:, :j]) @ q)
                    nq = _norm(q)
                    if not np.isfinite(nq) or nq > 1e-13:
                        break
                if np.isfinite(nq) and nq <= 1e-13:
                    exhausted = True
                    break
            if not np.isfinite(nq):
                raise NonFiniteInput("operator produced non-finite values")
            q = q / nq
            if pending is not None:                              # linearity: A(q0/‖q0‖) from the probe
                Aq = _astype(pending, dt) / (nq0 * nq)
                pending = None
            else:
                Aq = _astype(_asarray(op(q)), dt, copy=False)
            V[:, j] = q; AV[:, j] = Aq; j += 1
            q = Aq; qscale = s_op
        if j == 0:
            return _ret(np.zeros(0), V[:, :0], AV[:, :0], ("below" if ceiling is not None else "converged"), 0.0, tol)
        Vj, AVj = (V, AV) if j == m else (V[:, :j], AV[:, :j])
        T = _host(H(Vj) @ AVj); T = 0.5 * (T + T.conj().T)
        if not np.all(np.isfinite(T)):
            raise NonFiniteInput("operator produced non-finite values")
        if info is not None and outer == 0:
            info["T0"] = T
        th, Y = np.linalg.eigh(T)
        o = np.argsort(sign * th); th, Y = th[o], Y[:, o]
        kc = min(k, j)
        Yk = put(Y[:, :kc]); X = Vj @ Yk; AX = AVj @ Yk
        res = _safe_colnorms_any(AX - X * put(th[:kc]))
        scale = float(np.abs(th).max())                          # relative: A → cA covariant
        s_op = max(s_op, scale)
        if ceiling is not None:
            better, cb = -sign * th[0], -sign * ceiling
            found = found or better > cb + margin
            if strict:
                still = still + 1 if th0_prev is not None and abs(th[0] - th0_prev) < margin else 0
                th0_prev = th[0]
                if not found and (still >= 3 or exhausted):
                    return _ret(th[:kc], X, AX, "below", scale, tol)   # stalled at or under the ceiling
            elif not found and (better + res[0] <= cb + margin or m >= N or exhausted):
                return _ret(th[:kc], X, AX, "below", scale, tol)
            if first:                                            # short window done
                first = False
                if not found and cb - better > 0.35 * res[0]:
                    return _ret(th[:kc], X, AX, "below", scale, tol)   # nowhere near the ceiling
                continue                                         # close: extend the same sequence
        if np.all(res <= tol * scale) or m >= N or exhausted:       # m = N or subspace exhausted: exact
            return _ret(th[:kc], X, AX, "converged", scale, tol)
        Yk = put(Y[:, :keep])                                      # thick restart: keep wanted Ritz pairs
        V[:, :keep] = V @ Yk; AV[:, :keep] = AV @ Yk; j = keep
        r_all = AV[:, :k] - V[:, :k] * put(th[:k])                 # continue from the worst wanted residual
        rn = _safe_colnorms_any(r_all); i = int(np.argmax(rn))
        q = r_all[:, i]; qscale = float(rn[i])
    return _ret(th[:k], V[:, :k], AV[:, :k], "unconverged", float(np.abs(th).max()), tol)


def _crossing_step(T0, ceiling, which, margin):
    """The first Lanczos step j at which the extreme Ritz value of the j-step
    matrix T0[:j, :j] beats `ceiling` by `margin` (Ritz extremes move
    monotonically, so bisection), or None if the window never gets there."""
    if T0 is None:
        return None
    sgn = -1.0 if which == "SA" else 1.0
    beats = lambda j: sgn * (np.linalg.eigvalsh(T0[:j, :j])[0 if which == "SA" else -1]
                             - ceiling) > margin
    n = T0.shape[0]
    if n == 0 or not beats(n):
        return None
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        if beats(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _complete_multiplicity(op, N, k, which, th, X, AX, tol, scale, maxiter=300, ncv=None, T0=None):
    """Complete k converged pairs (th in wanted order, orthonormal X, AX = A·X)
    with the copies of multiple eigenvalues one start vector cannot see.

    Each round runs the restarted Lanczos on P A P, P = I − ZZᴴ (Z: every
    vector found so far), from a fresh random probe orthogonalized against Z;
    if its best eigenvalue beats the k-th returned one, the new vector joins Z
    and an exact Rayleigh–Ritz on span Z (images known: A z = PAPz + Z(AZ)ᴴz,
    no extra matvec) picks the new top k.  Stops when the deflated operator
    holds nothing better, after k rounds, or when Z leaves no room.

    How long a round looks before it may declare 'nothing better': a copy of
    the best returned eigenvalue starts from a fresh random weight exactly as
    the primary run did, so it needs about as many steps to pass the k-th
    value as the primary's own best Ritz value did (read off T0, the
    primary's first Krylov window).  The detection window is that crossing
    step plus a safety margin (at least max(14, 2k + 6)); when the primary
    never crossed within its first window, the round runs a full window.  Once
    a degeneracy has been seen (a copy found, or two returned values equal),
    every further round runs strictly — no early exit until converged or
    stalled.
    Returns (th, X, AX), th in wanted order."""
    from ._backend import _dtype_of, _host, _norm, _to, _xp, _zeros
    xq = _xp(X)
    put = (lambda a: a) if xq is None else (lambda a: _to(a, X))
    H = (lambda M: M.conj().T) if xq is None else (lambda M: xq.conj(M).T)
    sign = 1.0 if which == "SA" else -1.0
    dt = _dtype_of(X)
    Z = _zeros((N, 2 * k), dt, X); AZ = _zeros((N, 2 * k), dt, X)
    Z[:, :k] = X; AZ[:, :k] = AX; nz = k
    margin = 2.0 * tol * scale                    # Ritz values with residual ≤ tol·scale are that accurate
    m_in = min(N - nz, int(ncv)) if ncv is not None else min(N - nz, 36)
    m_probe = max(14, 2 * k + 6)
    gap = abs(th[0] - th[k - 1]) > margin
    cross = _crossing_step(T0, th[k - 1], which, margin) if gap else 0
    m0 = None if cross is None else max(m_probe, cross + cross // 4 + 4)
    rng = np.random.default_rng(104729)
    for _ in range(k):
        if N - nz < 1:
            break
        Zc, AZc = Z[:, :nz], AZ[:, :nz]
        P = (lambda x, Zc=Zc: x - Zc @ (H(Zc) @ x))
        opd = (lambda x, P=P: P(op(x)))          # the basis stays in range(P): one projection
        v = put(rng.standard_normal(N))
        v = P(P(v))                                                 # fresh probe, orthogonal to Z
        strict = nz > k or bool(np.any(np.abs(np.diff(th)) <= margin))
        mr = max(1, min(m_in, N - nz))
        thd, xd, axd, status, _, _ = _eigsh_run(opd, N, 1, which, v, tol, maxiter, mr,
                                                ceiling=th[k - 1], margin=margin, seed=nz, s_op=scale,
                                                m0=None if m0 is None else min(N - nz, m0),
                                                proj=P, strict=strict)
        if status != "converged" or not sign * thd[0] < sign * th[k - 1] - margin:
            break
        x = xd[:, 0]; ax = axd[:, 0]
        x = P(x); nx = _norm(x)
        if not nx > 0.5:
            break
        x = x / nx; ax = ax / nx
        ax = ax + Zc @ (H(AZc) @ x)                                  # A x = PAPx + Z (AZ)ᴴ x
        Z[:, nz] = x; AZ[:, nz] = ax; nz += 1
        Zc, AZc = Z[:, :nz], AZ[:, :nz]
        T = _host(H(Zc) @ AZc); T = 0.5 * (T + T.conj().T)
        if xq is None and math.isfinite(scale) and scale > 0.0 and not (1e-100 <= scale <= 1e100):
            _, e2_cm = math.frexp(scale)
            w_s, Y = np.linalg.eigh(_ldexp_arr(T, -e2_cm))
            w = _ldexp_arr(w_s, e2_cm)
        else:
            w, Y = np.linalg.eigh(T)
        o = np.argsort(sign * w)[:k]
        th, Yk = w[o], put(Y[:, o])
        X = Zc @ Yk; AX = AZc @ Yk
    return th, X, AX


def eigs_shift_invert(solve, matvec, N: int, sigma: complex, nev: int, tol: float = 1e-12,
                      maxiter: int = 100, ncv: int | None = None, v0=None, nconv: int | None = None):
    """nev eigenpairs of a general A nearest σ.  `solve(x)` applies (A − σI)⁻¹,
    `matvec(x)` applies A (for residuals).  Arnoldi on the shift-invert operator
    with explicit Rayleigh–Ritz restarts on a kept subspace.  Convergence is required of
    the `nconv` (default nev) pairs nearest σ; the rest ride along: residual
    ‖A x − λ x‖ ≤ tol · max(‖A u‖, max|λ|) with u a fixed random unit vector
    (one extra matvec) — every threshold is relative, so (A, σ) → (cA, cσ)
    returns (cλ, x) at any scale c.  Returns (vals, vecs)."""
    from ._backend import _safe_host_norm, _unit_and_norm
    if not callable(solve) or not callable(matvec):
        raise InvalidArgument("shift_invert_eigs: solve and matvec must be callable")
    N = _check_pos_int(N, "shift_invert_eigs: N")
    nev = _check_pos_int(nev, "shift_invert_eigs: nev")
    if nev >= N:
        raise InvalidArgument(f"shift_invert_eigs needs 1 <= nev < N, got nev={nev}, N={N}")
    tol = _check_tol(tol, "shift_invert_eigs: tol")
    maxiter = _check_pos_int(maxiter, "shift_invert_eigs: maxiter")
    if ncv is not None:
        ncv = _check_pos_int(ncv, "shift_invert_eigs: ncv")
    if nconv is not None:
        nconv = _check_pos_int(nconv, "shift_invert_eigs: nconv")
    if isinstance(sigma, (bool, np.bool_)):
        raise InvalidArgument(f"shift_invert_eigs: sigma must be numeric, got {sigma!r}")
    sigma_c = complex(sigma)
    if not (math.isfinite(sigma_c.real) and math.isfinite(sigma_c.imag)):
        raise NonFiniteInput(f"shift_invert_eigs: sigma must be finite, got {sigma!r}")

    m = min(N, int(ncv)) if ncv is not None else min(N, max(2 * nev + 20, 40))
    m = max(m, min(N, nev + 2))
    rng = np.random.default_rng(0)
    if v0 is not None:
        v0_arr = np.asarray(v0)
        if v0_arr.dtype == object or not (np.issubdtype(v0_arr.dtype, np.number) or v0_arr.dtype == np.bool_):
            raise UnsupportedType(f"shift_invert_eigs: v0 must be numeric, got dtype {v0_arr.dtype}")
        if v0_arr.shape != (N,):
            raise ShapeError(f"shift_invert_eigs: v0 has shape {v0_arr.shape}, expected ({N},)")
        if not np.all(np.isfinite(v0_arr)):
            raise NonFiniteInput("shift_invert_eigs: v0 contains non-finite values")
        q, nq0_init = _unit_and_norm(v0_arr.astype(complex))
        if nq0_init == 0.0:
            raise InvalidArgument("shift_invert_eigs: v0 must be non-zero")
    else:
        q, _ = _unit_and_norm(rng.standard_normal(N) + 0j)

    V = np.zeros((N, m), complex); SV = np.zeros((N, m), complex); j0 = 0
    keep = max(nev, min(nev + 6, m - 2))
    # the operator's RMS size ‖A u‖ (u a fixed random unit vector): residuals are
    # judged against it, so the test is homogeneous under (A, σ) → (cA, cσ)
    u, _ = _unit_and_norm(np.random.default_rng(1).standard_normal(N))
    Au_probe = np.asarray(matvec(u + 0j), complex)
    if not np.all(np.isfinite(Au_probe)):
        raise NonFiniteInput("operator produced non-finite values")
    anorm = _safe_host_norm(Au_probe)
    if not (math.isfinite(anorm) and anorm > 0.0):
        anorm = abs(sigma_c)
    lam = X = None
    for _ in range(maxiter):
        for j in range(j0, m):
            q_u, nq0 = _unit_and_norm(q)
            if not math.isfinite(nq0):
                raise NonFiniteInput("operator produced non-finite values")
            if nq0 > 0.0:
                for _ in range(2):
                    q_u = q_u - V[:, :j] @ (V[:, :j].conj().T @ q_u)
                q_u, nq_rel = _unit_and_norm(q_u)
            else:
                nq_rel = 0.0
            if nq_rel < 1e-13:                         # relative: (A, σ) → (cA, cσ) reads the same
                for _ in range(8):
                    q_u, _ = _unit_and_norm(rng.standard_normal(N) + 0j)
                    for _ in range(2):
                        q_u = q_u - V[:, :j] @ (V[:, :j].conj().T @ q_u)
                    q_u, nq_rel = _unit_and_norm(q_u)
                    if nq_rel > 1e-13:
                        break
            V[:, j] = q_u
            sv_j = np.asarray(solve(q_u), complex)
            if not np.all(np.isfinite(sv_j)):
                raise NonFiniteInput("operator produced non-finite values")
            SV[:, j] = sv_j
            q = sv_j
        sv_norm = _safe_host_norm(SV)
        e2_sv = 0
        if sv_norm > 0.0 and not (1e-100 <= sv_norm <= 1e100):
            _, e2_sv = math.frexp(sv_norm)
            SV_s = _ldexp_arr(SV, -e2_sv)
        else:
            SV_s = SV
        Hm = V.conj().T @ SV_s
        mu_s, Y = np.linalg.eig(Hm)
        o = np.argsort(-np.abs(mu_s)); mu_s, Y = mu_s[o], Y[:, o]
        X = V @ Y[:, :nev]
        for i in range(nev):
            qi, ni = _unit_and_norm(X[:, i])
            if ni > 0.0:
                X[:, i] = qi
        mu_top = mu_s[:nev]
        mu_safe = np.where(np.abs(mu_top) > 1e-300, mu_top, 1e-300)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            inv_mu = _ldexp_arr(1.0 / mu_safe, -e2_sv)
            lam = sigma_c + inv_mu
        AX = np.column_stack([np.asarray(matvec(X[:, i]), complex) for i in range(nev)])
        # If 1/mu overflowed or matched Rayleigh quotient is cleaner, refine any non-finite lam via Rayleigh quotient
        for i in range(nev):
            if not (math.isfinite(lam[i].real) and math.isfinite(lam[i].imag)):
                lam[i] = np.vdot(X[:, i], AX[:, i])
        res = _safe_colnorms_any(AX - X * lam)
        need = nev if nconv is None else min(int(nconv), nev)
        lam_max = float(np.max(np.abs(lam[:need]))) if need > 0 else 0.0
        scale_ref = max(anorm, lam_max)
        if scale_ref > 0.0 and not (1e-140 <= scale_ref <= 1e140):
            _, e2_sc = math.frexp(scale_ref)
            conv_ok = bool(np.all(_ldexp_arr(res[:need], -e2_sc) <= tol * math.ldexp(scale_ref, -e2_sc)))
        else:
            conv_ok = bool(np.all(res[:need] <= tol * scale_ref))
        if conv_ok or m >= N:
            return lam, X
        # restart on the wanted Ritz block: V Y_keep = Q R  ⇒  S Q = (S V Y_keep) R⁻¹ — no new solves
        Qk, Rk = np.linalg.qr(V @ Y[:, :keep])
        SQ_s = np.linalg.solve(Rk.T, (SV_s @ Y[:, :keep]).T).T
        SQ = _ldexp_arr(SQ_s, e2_sv)
        V[:, :keep] = Qk; SV[:, :keep] = SQ; V[:, keep:] = 0; SV[:, keep:] = 0; j0 = keep
        sq0_u, n_sq0 = _unit_and_norm(SQ[:, 0])
        if n_sq0 == 0.0:
            q = rng.standard_normal(N) + 0j
        else:
            q_rem = sq0_u - Qk @ (Qk.conj().T @ sq0_u)
            if _safe_host_norm(q_rem) < 1e-14:
                q = rng.standard_normal(N) + 0j
            else:
                q = _ldexp_arr(q_rem, e2_sv) if e2_sv else (q_rem * n_sq0)
    import warnings
    warnings.warn(f"eigs_shift_invert: not converged to tol={tol:g} after {maxiter} restarts", RuntimeWarning, stacklevel=2)
    return lam, X


def hessenberg(M):
    """Q*MQ upper-Hessenberg by Householder reflections (numpy only).  Returns H;
    the singular values and |det(M − z)| of M are preserved exactly."""
    H = np.array(M, dtype=complex if np.iscomplexobj(M) else float)
    n = H.shape[0]
    for j in range(n - 2):
        x = H[j + 1:, j]
        alpha = np.linalg.norm(x)
        if alpha == 0:
            continue
        ph = x[0] / abs(x[0]) if x[0] != 0 else 1.0
        v = x.copy(); v[0] += ph * alpha
        v = v / np.linalg.norm(v)
        H[j + 1:, j:] -= 2.0 * np.outer(v, v.conj() @ H[j + 1:, j:])
        H[:, j + 1:] -= 2.0 * np.outer(H[:, j + 1:] @ v, v.conj())
        H[j + 2:, j] = 0
    return H


def _check_hermitian_polish(A, mv, N, dense):
    """Verify the symmetric=True declaration of Rayleigh polishing."""
    from ._backend import _host, _probe_operator, _put, _safe_host_norm
    if dense:
        normA = _safe_host_norm(A)
        if normA > 0.0 and not (1e-100 <= normA <= 1e100):
            _, e2 = math.frexp(normA)
            As = _ldexp_arr(A, -e2)
            ok = np.allclose(As, As.conj().T, atol=1e-10 * math.ldexp(normA, -e2))
        else:
            ok = np.allclose(A, A.conj().T, atol=1e-10 * normA)
    else:
        k = np.arange(N)
        u = np.cos(0.7 * k) + 0.1
        w = np.sin(0.3 * k) - 0.2
        _, xp, ref = _probe_operator(mv, N)
        if xp is not None:
            ud, wd = _put(u, xp.mod.real(ref)), _put(w, xp.mod.real(ref))
        else:
            ud, wd = u.copy(), w.copy()
        Au = np.asarray(_host(mv(ud)))
        Aw = np.asarray(_host(mv(wd)))
        lhs, rhs = np.vdot(Au, w), np.vdot(u, Aw)
        scale = (_safe_host_norm(Au) * float(np.linalg.norm(w))
                 + float(np.linalg.norm(u)) * _safe_host_norm(Aw))
        ok = abs(lhs - rhs) <= 1e-9 * scale + 1e-300
    if not ok:
        raise DomainError("rayleigh_polish(symmetric=True) got a non-Hermitian "
                          "operator; pass symmetric=False or use resona.operator.probe(..., hermitian=False)")


def _rayleigh_run(A, sigma, N, iters, v0, seed, tol, symmetric, stacklevel=2, scale_free=False):
    """Shared Rayleigh-quotient / shifted-inverse-iteration kernel (solve & operator.condition)."""
    import warnings
    from ._backend import _safe_host_norm, _unit_and_norm
    if isinstance(iters, (bool, np.bool_)) or int(iters) != iters or iters < 0:
        raise InvalidArgument(f"rayleigh_polish needs an integer iters >= 0, got {iters!r}")
    tol = _check_tol(tol, "rayleigh_polish: tol")
    iters = int(iters)
    sigma = float(sigma)
    if not math.isfinite(sigma):
        raise NonFiniteInput(f"rayleigh_polish: sigma must be finite, got {sigma!r}")
    dense = not callable(A)
    rmv = None
    if dense:
        A = np.asarray(A)
        A = A.astype(complex if np.iscomplexobj(A) else float, copy=False)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ShapeError(f"rayleigh_polish needs a square matrix, got shape {A.shape}")
        if not np.all(np.isfinite(A)):
            raise NonFiniteInput("rayleigh_polish: matrix A contains non-finite entries")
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
        if not np.all(np.isfinite(v)):
            raise NonFiniteInput("rayleigh_polish: v0 contains non-finite entries")
    else:
        v = rng.standard_normal(N)
    v, nv0 = _unit_and_norm(v)
    if nv0 == 0.0:
        raise InvalidArgument("rayleigh_polish: v0 must be non-zero")
    I = np.eye(N) if dense else None
    state = dict(checked=not symmetric)
    stats = dict(solves=0, scale=0.0)

    Av = np.array(mv(v), copy=True)
    nAv0 = _safe_host_norm(Av)
    if not math.isfinite(nAv0):
        raise NonFiniteInput("operator produced non-finite values")
    s0 = max(abs(sigma), nAv0)
    exp2 = 0
    if s0 > 0.0 and not (1e-100 <= s0 <= 1e100):
        _, exp2 = math.frexp(s0)
        if dense:
            A = _ldexp_arr(A, -exp2)
            mv = lambda x, _A=A: _A @ x
            if not symmetric:
                AH = A.conj().T
                rmv = lambda x, _AH=AH: _AH @ x
        else:
            mv_orig = mv
            mv = lambda x, _mv=mv_orig, _e=-exp2: _ldexp_arr(np.asarray(_mv(x)), _e)
            if rmv is not None:
                rmv_orig = rmv
                rmv = lambda x, _rmv=rmv_orig, _e=-exp2: _ldexp_arr(np.asarray(_rmv(x)), _e)
        sigma = math.ldexp(sigma, -exp2)
        Av = _ldexp_arr(Av, -exp2)
        nAv0 = math.ldexp(nAv0, -exp2)

    def shifted_solve(shift, x, adjoint=False):
        stats["solves"] += 1
        if dense:
            M = (AH if adjoint else A).copy()
            M.flat[::N + 1] -= np.conj(shift) if adjoint else shift
            try:
                y = np.linalg.solve(M, x)
            except np.linalg.LinAlgError:
                return None
        else:
            f = rmv if adjoint else mv
            sh = np.conj(shift) if adjoint else shift
            op = lambda z: f(z) - sh * z
            if symmetric:
                y, info = minres(op, x, rtol=1e-12, maxiter=4 * N)
            else:
                y, info = gmres(op, x, rtol=1e-12, maxiter=4 * N)
            if info < 0:
                return None
        y = np.asarray(y)
        qy, ny = _unit_and_norm(y)
        if not (np.isfinite(ny) and ny > 0.0):
            return None
        return qy

    def quotient(x, Ax, u):
        lam1 = float(np.real(np.vdot(x, Ax))) if (
            np.iscomplexobj(x) or np.iscomplexobj(Ax)) else float(x @ Ax)
        if u is not None:
            c = np.vdot(u, x)
            if abs(c) > 1e-6:
                return float(np.real(np.vdot(u, Ax) / c))
        return lam1

    def span_bound(Vs, AVs):
        Vm, AVm = np.column_stack(Vs), np.column_stack(AVs)
        Rm = AVm - sigma * Vm
        lg, Wg = np.linalg.eigh(Vm.conj().T @ Vm)
        keep = lg > 1e-14 * lg[-1]
        Wk = Wg[:, keep] / np.sqrt(lg[keep])
        _, Wb = np.linalg.eigh(Wk.conj().T @ (Rm.conj().T @ Rm) @ Wk)
        coeff = Wk @ Wb[:, 0]
        w = Vm @ coeff
        nw = _safe_host_norm(w)
        bound = _safe_host_norm(Rm @ coeff) / nw + 1e-14 * (
            _safe_host_norm(AVm) * _safe_host_norm(coeff)) / nw
        return bound, w / nw

    def farther_than_certified(lam, bound):
        return abs(lam - sigma) > bound + 1e-3 * bound + 1e-13 * max(unit, abs(lam), abs(sigma))

    def escapes_certificate(lam):
        if Vs is None or len(Vs) < 2:
            return False
        bound, _ = span_bound(Vs, AVs)
        return farther_than_certified(lam, bound)

    n_anchor = 2 if iters >= 4 else 1
    left = rmv is not None and iters >= 2
    left_failed = None
    lam = sigma
    switched = False
    r_last = None
    anchored = 0
    u = None
    r_fixed = rho_prev = None
    in_basin = False
    stats["scale"] = max(stats["scale"], nAv0)
    unit = max(abs(sigma), stats["scale"], 1e-300) if scale_free else math.ldexp(1.0, max(-1022, min(1023, -exp2)))
    Vs, AVs = ([v], [Av]) if symmetric else (None, None)
    for _ in range(iters - 1 if left else iters):
        if _safe_host_norm(Av - lam * v) <= 1e-14 * max(unit, abs(lam)):
            break
        if not state["checked"]:
            _check_hermitian_polish(A, mv, N, dense)
            state["checked"] = True
        if not switched and anchored >= n_anchor and (
                symmetric or anchored >= max(iters // 2, n_anchor) or in_basin):
            switched = not escapes_certificate(lam)
        shift = lam if switched else sigma
        anchored += not switched
        vn = shifted_solve(shift, v)
        if vn is None:
            if dense:
                Us, _, Vh = np.linalg.svd(A - shift * I)
                v = Vh[-1].conj()
                u = Us[:, -1] if rmv is not None else None
                lam = float(np.real(shift))
                Av = np.array(mv(v), copy=True)
            break
        Avn = np.array(mv(vn), copy=True)
        stats["scale"] = max(stats["scale"], _safe_host_norm(Avn))
        theta = quotient(vn, Avn, None)
        res = _safe_host_norm(Avn - theta * vn)
        if Vs is not None:
            Vs.append(vn)
            AVs.append(Avn)
        if switched and r_last is not None and res > 2.0 * r_last:
            switched, anchored = False, n_anchor - 1
            continue
        v, Av = vn, Avn
        if tol and abs(theta - lam) <= tol * max(unit, abs(theta)):
            lam = theta
            break
        if not switched:
            rho = res / r_fixed if r_fixed else None
            in_basin = bool(rho is not None and rho_prev is not None and rho < 1.0
                            and rho_prev < 1.0
                            and abs(rho - rho_prev) <= 0.3 * max(rho, rho_prev)
                            and res <= 0.25 * abs(theta - sigma) * (1.0 / rho - 1.0))
            r_fixed, rho_prev = res, rho
        lam, r_last = theta, res
    if left and u is None:
        u = shifted_solve(lam, v, adjoint=True)
        if u is None and dense:
            Us, s_svd, _ = np.linalg.svd(A - lam * I)
            if s_svd[-1] <= 1e-3 * max(unit, abs(lam), float(s_svd[0])):
                u = Us[:, -1]
        if u is None:
            left_failed = 1.0
        else:
            AHu = np.array(rmv(u), copy=True)
            nAHu = _safe_host_norm(AHu)
            u_rel = _safe_host_norm(AHu - lam * u) / max(unit, abs(lam), nAHu)
            if not u_rel <= 1e-3:
                left_failed = u_rel
                u = None
            else:
                c = np.vdot(u, v)
                if abs(c) > 1e-6:
                    lam = float(np.real(np.vdot(u, Av) / c))
    far_bound = None
    if symmetric and Vs is not None and len(Vs) > 1:
        bound, _ = span_bound(Vs, AVs)
        if farther_than_certified(lam, bound):
            far_bound = math.ldexp(bound, exp2) if exp2 else bound
    nAv = _safe_host_norm(Av)
    res_scaled = _safe_host_norm(Av - lam * v)
    scale_scaled = max(stats["scale"], nAv)
    rel = res_scaled / max(unit, abs(lam), nAv)
    if exp2 != 0:
        lam = math.ldexp(lam, exp2)
        sigma = math.ldexp(sigma, exp2)
        stats["residual"] = math.ldexp(res_scaled, exp2)
        stats["scale"] = math.ldexp(scale_scaled, exp2)
    else:
        stats["residual"] = res_scaled
        stats["scale"] = scale_scaled
    if far_bound is not None:
        warnings.warn(
            f"rayleigh_polish converged to lam = {lam!r}, which is not the "
            f"eigenvalue nearest sigma = {sigma!r} (an eigenvalue lies within "
            f"{far_bound:.2e} of sigma); pass a closer sigma or more iters",
            RuntimeWarning, stacklevel=stacklevel)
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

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

import numpy as np

from .errors import DomainError, InvalidArgument, NonFiniteInput

__all__ = ["brentq", "linear_sum_assignment", "minres", "gmres", "block_cg",
           "eigsh", "eigs_shift_invert", "hessenberg"]


def brentq(f, a: float, b: float, xtol: float = 2e-12, rtol: float = 4 * np.finfo(float).eps,
           maxiter: int = 200) -> float:
    """Root of f in [a, b] (f(a)·f(b) ≤ 0): inverse quadratic interpolation, secant,
    bisection fallback — Brent's method."""
    fa, fb = f(a), f(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    if fa * fb > 0:
        raise DomainError("brentq: f(a) and f(b) must have different signs")
    c, fc = a, fa
    d = e = b - a
    for _ in range(maxiter):
        if fb * fc > 0:
            c, fc = a, fa; d = e = b - a
        if abs(fc) < abs(fb):
            a, fa, b, fb, c, fc = b, fb, c, fc, b, fb
        tol = 2 * rtol * abs(b) + 0.5 * xtol
        m = 0.5 * (c - b)
        if abs(m) <= tol or fb == 0:
            return b
        if abs(e) >= tol and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:                                  # secant
                p, q = 2 * m * s, 1 - s
            else:                                       # inverse quadratic
                q_, r = fa / fc, fb / fc
                p = s * (2 * m * q_ * (q_ - r) - (b - a) * (r - 1))
                q = (q_ - 1) * (r - 1) * (s - 1)
            if p > 0:
                q = -q
            p = abs(p)
            if 2 * p < min(3 * m * q - abs(tol * q), abs(e * q)):
                e, d = d, p / q
            else:
                d = e = m
        else:
            d = e = m
        a, fa = b, fb
        b += d if abs(d) > tol else (tol if m > 0 else -tol)
        fb = f(b)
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
    b = _asarray(b)
    n = b.shape[0]; maxiter = maxiter or 5 * n
    xp = _xp(b)
    dt = (complex if np.iscomplexobj(np.zeros(0, _dtype_of(b))) else float) if xp is None \
        else np.result_type(_dtype_of(b), np.float32)            # a device b keeps its precision
    rdot = (lambda a, c: float(np.real(np.vdot(a, c)))) if xp is None else xp.rdot
    rtol = max(rtol, _tol_floor(dt))
    beta1 = _norm(b)
    if beta1 == 0:
        return _zeros(b.shape, dt, b), 0
    target = max(rtol * beta1, float(atol))
    eps = float(np.finfo(np.result_type(dt, np.float32)).eps)
    x, info, used, anorm = _minres_run(op, b, beta1, target, maxiter, dt, rdot, eps)
    if info == 1:
        return x, 1
    # whatever the recurrence's own estimate said — tolerance met (info = 0) or
    # backward-error floor reached (info = 2) — the TRUE residual decides: the
    # three-term estimate can run ahead of it on a stiff operator, and the floor
    # must be a fact about ‖b − M x‖, not about eta.
    prev = np.inf
    for _ in range(3):
        r = b - _asarray(op(x)); rn = _norm(r)
        if rn <= target:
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
    return x, (0 if _norm(r) <= target else 2)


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
        Av = _asarray(op(v)); alpha = rdot(v, Av)
        u = Av - alpha * v - beta * v_old
        beta_new = _norm(u)
        anorm = max(anorm, abs(alpha) + beta + beta_new)
        d0 = c * alpha - c_old * s * beta
        d1 = np.hypot(d0, beta_new)
        d2 = s * alpha + c_old * c * beta
        d3 = s_old * beta
        if d1 == 0:
            return x, 0, it + 1, anorm
        c_new, s_new = d0 / d1, beta_new / d1
        w_new = (v - d3 * w_old - d2 * w) / d1
        step = abs(c_new * eta)
        x = x + c_new * eta * w_new
        eta = -s_new * eta
        if abs(eta) <= target or beta_new == 0:
            return x, 0, it + 1, anorm
        if step > 1e7 * d1 * beta1 or (it >= 15 and it % 8 == 0):
            if abs(eta) <= 10.0 * eps * (anorm * _norm(x) + beta1):
                return x, 2, it + 1, anorm            # the backward-error floor
        v_old, v = v, u / beta_new
        beta = beta_new; w_old, w = w, w_new
        c_old, c = c, c_new; s_old, s = s, s_new
    return x, 1, maxiter, anorm


def gmres(op, b, restart: int = 32, rtol: float = 1e-12, maxiter: int | None = None):
    """Restarted GMRES(m) with Givens rotations for a general operator.
    Returns (x, info): info = 0 converged, 1 maxiter (outer restarts × m) reached,
    -1 breakdown on a (numerically) singular operator — x is then the best iterate
    from the non-singular part of the Krylov space, never inf/nan."""
    b = np.asarray(b)
    n = b.shape[0]; maxiter = maxiter or 10 * n
    dt = np.result_type(b.dtype, np.asarray(op(np.zeros_like(b))).dtype, float)
    x = np.zeros(n, dt)
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0:
        return x, 0
    it = 0
    while it < maxiter:
        r = b - np.asarray(op(x)); beta = float(np.linalg.norm(r))
        if beta <= rtol * bnorm:
            return x, 0
        m = min(restart, n)
        V = np.zeros((n, m + 1), dt); H = np.zeros((m + 1, m), dt)
        cs = np.zeros(m, dt); sn = np.zeros(m, dt); g = np.zeros(m + 1, dt); g[0] = beta
        V[:, 0] = r / beta
        j_done = 0
        for j in range(m):
            it += 1
            w = np.asarray(op(V[:, j]), dt)
            for _ in range(2):                                   # classical Gram–Schmidt twice
                h = V[:, :j + 1].conj().T @ w; w = w - V[:, :j + 1] @ h; H[:j + 1, j] += h
            H[j + 1, j] = np.linalg.norm(w)
            if H[j + 1, j] != 0:
                V[:, j + 1] = w / H[j + 1, j]
            for i in range(j):                                   # apply previous rotations
                t = cs[i].conj() * H[i, j] + sn[i].conj() * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]; H[i, j] = t
            den = np.hypot(abs(H[j, j]), abs(H[j + 1, j]))
            if den <= 1e-14 * max(float(np.abs(H[:j + 1, :j + 1]).max()), 1e-300):
                # the new column adds no rank: the operator is singular on this Krylov
                # space — keep the non-singular prefix, report a breakdown
                if j_done:
                    y = np.linalg.solve(np.triu(H[:j_done, :j_done]), g[:j_done])
                    if np.all(np.isfinite(y)):
                        x = x + V[:, :j_done] @ y
                return x, -1
            cs[j] = H[j, j] / den; sn[j] = H[j + 1, j] / den
            H[j, j] = den; H[j + 1, j] = 0
            g[j + 1] = -sn[j] * g[j]; g[j] = cs[j].conj() * g[j]
            j_done = j + 1
            if abs(g[j + 1]) <= rtol * bnorm or it >= maxiter:
                break
        y = np.linalg.solve(np.triu(H[:j_done, :j_done]), g[:j_done])
        x = x + V[:, :j_done] @ y
        if abs(g[j_done]) <= rtol * bnorm:
            return x, 0
    return x, 1


def block_cg(op, B, X0=None, rtol: float = 1e-7, maxiter: int = 2000):
    """Conjugate gradients on every column of B at once (one block op per step);
    converged columns leave the block.  op must accept (N, p) blocks.
    Returns (X, n_unconverged).  A device B (CuPy) keeps the block on the device."""
    from ._backend import _asarray, _astype, _cdots, _colnorms, _copy, _dtype_of, _put, _xp, _zeros
    B = _asarray(B); vec = len(B.shape) == 1
    if vec:
        B = B[:, None]
    dt = np.result_type(_dtype_of(B), float if _xp(B) is None else np.float32)   # device: keeps fp32
    rtol = max(rtol, _tol_floor(dt))
    X = _zeros(B.shape, dt, B) if X0 is None else _astype(_asarray(X0), dt).reshape(B.shape)
    R = B - _asarray(op(X)).reshape(B.shape); P = _copy(R)
    put = lambda a: _put(a, X)                                   # per-column scalars → X's device
    rr = _cdots(R, R).real
    tol = rtol * _colnorms(B)
    act = np.nonzero(np.sqrt(rr) > tol)[0]
    for _ in range(maxiter):
        if act.size == 0:
            break
        Pa = P[:, act]; AP = _asarray(op(Pa)).reshape(Pa.shape)
        alpha = rr[act] / _cdots(Pa, AP).real
        X[:, act] += put(alpha) * Pa; R[:, act] -= put(alpha) * AP
        rr_new = _cdots(R[:, act], R[:, act]).real
        P[:, act] = R[:, act] + put(rr_new / rr[act]) * Pa
        rr[act] = rr_new
        act = act[np.sqrt(rr_new) > tol[act]]
    return (X[:, 0] if vec else X), int(act.size)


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
    k = int(k)
    if k >= N:
        raise InvalidArgument("eigsh needs k < N")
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
    from ._backend import _asarray, _astype, _colnorms, _device_ref, _dtype_of, _host, _norm, _put, _to, _xp, _zeros
    rng = np.random.default_rng(seed)
    if s_op is None:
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
    put = (lambda a: a) if xq is None else (lambda a: _to(a, q))   # host → the basis' device AND dtype
    H = (lambda X: X.conj().T) if xq is None else (lambda X: xq.conj(X).T)   # conjugate transpose
    V = _zeros((N, m), dt, q); AV = _zeros((N, m), dt, q); j = 0
    sign = 1.0 if which == "SA" else -1.0
    keep = max(k, min(k + 4, m - 2))
    th = None
    found = False
    first = m0 is not None and ceiling is not None and m0 < m and not strict
    th0_prev, still = None, 0
    for outer in range(maxiter):
        while j < (m0 if first else m):
            for _ in range(1 if first else 2):                   # full reorthogonalization (one
                # pass in the short detection window: its Ritz value only has to place the ceiling)
                q = q - V[:, :j] @ (H(V[:, :j]) @ q)
            nq = _norm(q)
            if nq <= 1e-13 * qscale:                             # invariant subspace (relative to q's
                q = put(rng.standard_normal(N))                  # own size): random direction
                if proj is not None:
                    q = proj(q)
                for _ in range(2):
                    q = q - V[:, :j] @ (H(V[:, :j]) @ q)
                nq = _norm(q)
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
        Vj, AVj = (V, AV) if j == m else (V[:, :j], AV[:, :j])
        T = _host(H(Vj) @ AVj); T = 0.5 * (T + T.conj().T)
        if not np.all(np.isfinite(T)):
            raise NonFiniteInput("operator produced non-finite values")
        if info is not None and outer == 0:
            info["T0"] = T
        th, Y = np.linalg.eigh(T)
        o = np.argsort(sign * th); th, Y = th[o], Y[:, o]
        Yk = put(Y[:, :k]); X = Vj @ Yk; AX = AVj @ Yk
        res = _colnorms(AX - X * put(th[:k]))
        scale = float(np.abs(th).max())                          # relative: A → cA covariant
        s_op = max(s_op, scale)
        if ceiling is not None:
            better, cb = -sign * th[0], -sign * ceiling
            found = found or better > cb + margin
            if strict:
                still = still + 1 if th0_prev is not None and abs(th[0] - th0_prev) < margin else 0
                th0_prev = th[0]
                if not found and still >= 3:
                    return th[:k], X, AX, "below", scale, tol    # stalled at or under the ceiling
            elif not found and (better + res[0] <= cb + margin or m >= N):
                return th[:k], X, AX, "below", scale, tol
            if first:                                            # short window done
                first = False
                if not found and cb - better > 0.35 * res[0]:
                    return th[:k], X, AX, "below", scale, tol    # nowhere near the ceiling
                continue                                         # close: extend the same sequence
        if np.all(res <= tol * scale) or m >= N:                    # m = N: the projection is exact
            return th[:k], X, AX, "converged", scale, tol
        Yk = put(Y[:, :keep])                                      # thick restart: keep wanted Ritz pairs
        V[:, :keep] = V @ Yk; AV[:, :keep] = AV @ Yk; j = keep
        r_all = AV[:, :k] - V[:, :k] * put(th[:k])                 # continue from the worst wanted residual
        rn = _colnorms(r_all); i = int(np.argmax(rn))
        q = r_all[:, i]; qscale = float(rn[i])
    return th[:k], V[:, :k], AV[:, :k], "unconverged", float(np.abs(th).max()), tol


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
        if N - nz < 4:
            break
        Zc, AZc = Z[:, :nz], AZ[:, :nz]
        P = (lambda x, Zc=Zc: x - Zc @ (H(Zc) @ x))
        opd = (lambda x, P=P: P(op(x)))          # the basis stays in range(P): one projection
        v = put(rng.standard_normal(N))
        v = P(P(v))                                                 # fresh probe, orthogonal to Z
        strict = nz > k or bool(np.any(np.abs(np.diff(th)) <= margin))
        mr = max(3, min(m_in, N - nz))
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
    m = min(N, int(ncv)) if ncv is not None else min(N, max(2 * nev + 20, 40))
    m = max(m, min(N, nev + 2))
    rng = np.random.default_rng(0)
    q = (np.asarray(v0, complex) if v0 is not None else rng.standard_normal(N) + 0j)
    q = q / np.linalg.norm(q)
    V = np.zeros((N, m), complex); SV = np.zeros((N, m), complex); j0 = 0
    keep = max(nev, min(nev + 6, m - 2))
    # the operator's RMS size ‖A u‖ (u a fixed random unit vector): residuals are
    # judged against it, so the test is homogeneous under (A, σ) → (cA, cσ)
    u = np.random.default_rng(1).standard_normal(N); u /= np.linalg.norm(u)
    anorm = float(np.linalg.norm(np.asarray(matvec(u + 0j))))
    if not (np.isfinite(anorm) and anorm > 0.0):
        anorm = abs(complex(sigma))
    lam = X = None
    for _ in range(maxiter):
        for j in range(j0, m):
            nq0 = np.linalg.norm(q)
            for _ in range(2):
                q = q - V[:, :j] @ (V[:, :j].conj().T @ q)
            nq = np.linalg.norm(q)
            if nq < 1e-13 * nq0:                      # relative: (A, σ) → (cA, cσ) reads the same
                q = rng.standard_normal(N) + 0j
                for _ in range(2):
                    q = q - V[:, :j] @ (V[:, :j].conj().T @ q)
                nq = np.linalg.norm(q)
            q = q / nq
            V[:, j] = q; SV[:, j] = np.asarray(solve(q), complex)
            q = SV[:, j]
        Hm = V.conj().T @ SV
        mu, Y = np.linalg.eig(Hm)
        o = np.argsort(-np.abs(mu)); mu, Y = mu[o], Y[:, o]
        mu_safe = np.where(np.abs(mu) > 1e-300, mu, 1e-300)
        X = V @ Y[:, :nev]; X = X / np.linalg.norm(X, axis=0)
        lam = sigma + 1.0 / mu_safe[:nev]
        AX = np.column_stack([np.asarray(matvec(X[:, i])) for i in range(nev)])
        res = np.linalg.norm(AX - X * lam, axis=0)
        need = nev if nconv is None else min(int(nconv), nev)
        if np.all(res[:need] <= tol * max(anorm, float(np.abs(lam[:need]).max()))) or m >= N:
            return lam, X
        # restart on the wanted Ritz block: V Y_keep = Q R  ⇒  S Q = (S V Y_keep) R⁻¹ — no new solves
        Qk, Rk = np.linalg.qr(V @ Y[:, :keep])
        SQ = np.linalg.solve(Rk.T, (SV @ Y[:, :keep]).T).T
        V[:, :keep] = Qk; SV[:, :keep] = SQ; V[:, keep:] = 0; SV[:, keep:] = 0; j0 = keep
        q = SQ[:, 0] - Qk @ (Qk.conj().T @ SQ[:, 0])
        if np.linalg.norm(q) < 1e-14 * np.linalg.norm(SQ[:, 0]):
            q = rng.standard_normal(N) + 0j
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

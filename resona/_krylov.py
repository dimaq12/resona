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
        raise ValueError("brentq: f(a) and f(b) must have different signs")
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


def minres(op, b, rtol: float = 1e-12, maxiter: int | None = None):
    """MINRES (Paige–Saunders) for Hermitian, possibly indefinite op with CONJUGATED
    inner products (complex right-hand sides are exact).  Returns (x, info):
    info = 0 converged, 1 maxiter reached.  A device b (CuPy) keeps every vector
    on the device."""
    from .spectral import _asarray, _dtype_of, _norm, _zeros, _xp
    b = _asarray(b)
    n = b.shape[0]; maxiter = maxiter or 5 * n
    xp = _xp(b)
    dt = (complex if np.iscomplexobj(np.zeros(0, _dtype_of(b))) else float) if xp is None \
        else np.result_type(_dtype_of(b), np.float32)            # a device b keeps its precision
    rdot = (lambda a, c: float(np.real(np.vdot(a, c)))) if xp is None else xp.rdot
    rtol = max(rtol, _tol_floor(dt))
    x = _zeros(b.shape, dt, b)
    beta1 = _norm(b)
    if beta1 == 0:
        return x, 0
    v_old = _zeros(b.shape, dt, b); v = b / beta1; beta = beta1
    w_old = _zeros(b.shape, dt, b); w = _zeros(b.shape, dt, b)
    c_old = c = 1.0; s_old = s = 0.0; eta = beta1
    for _ in range(maxiter):
        Av = _asarray(op(v)); alpha = rdot(v, Av)
        u = Av - alpha * v - beta * v_old
        beta_new = _norm(u)
        d0 = c * alpha - c_old * s * beta
        d1 = np.hypot(d0, beta_new)
        d2 = s * alpha + c_old * c * beta
        d3 = s_old * beta
        if d1 == 0:
            return x, 0
        c_new, s_new = d0 / d1, beta_new / d1
        w_new = (v - d3 * w_old - d2 * w) / d1
        x = x + c_new * eta * w_new
        eta = -s_new * eta
        if abs(eta) <= rtol * beta1 or beta_new == 0:
            return x, 0
        v_old, v = v, u / beta_new
        beta = beta_new; w_old, w = w, w_new
        c_old, c = c, c_new; s_old, s = s, s_new
    return x, 1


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
    from .spectral import _asarray, _astype, _cdots, _colnorms, _copy, _dtype_of, _put, _xp, _zeros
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
    Rayleigh quotient visits the host."""
    from .spectral import _asarray, _astype, _colnorms, _device_ref, _dtype_of, _host, _norm, _put, _to, _xp, _zeros
    k = int(k)
    if k >= N:
        raise ValueError("eigsh needs k < N")
    m = min(N, int(ncv)) if ncv is not None else min(N, max(2 * k + 16, 36))
    m = max(m, min(N, k + 2))
    rng = np.random.default_rng(0)
    ref = _device_ref(op, N, v0)
    q = _put(np.asarray(rng.standard_normal(N) if v0 is None else _host(v0)), ref)
    probe = _asarray(op(q))
    dt = np.result_type(_dtype_of(q), _dtype_of(probe), float if _xp(q) is None else np.float32)
    tol = max(tol, _tol_floor(dt))
    q = _astype(q, dt) / _norm(q)
    xq = _xp(q)
    put = (lambda a: a) if xq is None else (lambda a: _to(a, q))   # host → the basis' device AND dtype
    H = (lambda X: X.conj().T) if xq is None else (lambda X: xq.conj(X).T)   # conjugate transpose
    V = _zeros((N, m), dt, q); AV = _zeros((N, m), dt, q); j = 0
    sign = 1.0 if which == "SA" else -1.0
    keep = max(k, min(k + 4, m - 2))
    th = None
    for outer in range(maxiter):
        while j < m:
            for _ in range(2):                                   # full reorthogonalization
                q = q - V[:, :j] @ (H(V[:, :j]) @ q)
            nq = _norm(q)
            if nq < 1e-13:                                       # invariant subspace: random direction
                q = put(rng.standard_normal(N))
                for _ in range(2):
                    q = q - V[:, :j] @ (H(V[:, :j]) @ q)
                nq = _norm(q)
            q = q / nq
            Aq = _astype(_asarray(op(q)), dt, copy=False)
            V[:, j] = q; AV[:, j] = Aq; j += 1
            q = Aq
        T = _host(H(V) @ AV); T = 0.5 * (T + T.conj().T)
        th, Y = np.linalg.eigh(T)
        o = np.argsort(sign * th); th, Y = th[o], Y[:, o]
        Yk = put(Y[:, :k]); X = V @ Yk; AX = AV @ Yk
        res = _colnorms(AX - X * put(th[:k]))
        scale = max(1.0, float(np.abs(th).max()))
        if np.all(res <= tol * scale) or m >= N:                    # m = N: the projection is exact
            o2 = np.argsort(th[:k])
            return th[:k][o2], X[:, o2]
        Yk = put(Y[:, :keep])                                      # thick restart: keep wanted Ritz pairs
        V[:, :keep] = V @ Yk; AV[:, :keep] = AV @ Yk; j = keep
        r_all = AV[:, :k] - V[:, :k] * put(th[:k])                 # continue from the worst wanted residual
        q = r_all[:, int(np.argmax(_colnorms(r_all)))]
    import warnings
    warnings.warn(f"eigsh: {k} Ritz pairs not converged to tol={tol:g} after {maxiter} restarts "
                  "(max residual returned as-is); raise maxiter or ncv", RuntimeWarning, stacklevel=2)
    o2 = np.argsort(th[:k])
    return th[:k][o2], V[:, :k][:, o2]


def eigs_shift_invert(solve, matvec, N: int, sigma: complex, nev: int, tol: float = 1e-12,
                      maxiter: int = 100, ncv: int | None = None, v0=None, nconv: int | None = None):
    """nev eigenpairs of a general A nearest σ.  `solve(x)` applies (A − σI)⁻¹,
    `matvec(x)` applies A (for residuals).  Arnoldi on the shift-invert operator
    with explicit Rayleigh–Ritz restarts on a kept subspace.  Convergence is required of
    the `nconv` (default nev) pairs nearest σ; the rest ride along.  Returns (vals, vecs)."""
    m = min(N, int(ncv)) if ncv is not None else min(N, max(2 * nev + 20, 40))
    m = max(m, min(N, nev + 2))
    rng = np.random.default_rng(0)
    q = (np.asarray(v0, complex) if v0 is not None else rng.standard_normal(N) + 0j)
    q = q / np.linalg.norm(q)
    V = np.zeros((N, m), complex); SV = np.zeros((N, m), complex); j0 = 0
    keep = max(nev, min(nev + 6, m - 2))
    lam = X = None
    for _ in range(maxiter):
        for j in range(j0, m):
            for _ in range(2):
                q = q - V[:, :j] @ (V[:, :j].conj().T @ q)
            nq = np.linalg.norm(q)
            if nq < 1e-13:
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
        if np.all(res[:need] <= tol * max(1.0, float(np.abs(lam[:need]).max()))) or m >= N:
            return lam, X
        # restart on the wanted Ritz block: V Y_keep = Q R  ⇒  S Q = (S V Y_keep) R⁻¹ — no new solves
        Qk, Rk = np.linalg.qr(V @ Y[:, :keep])
        SQ = np.linalg.solve(Rk.T, (SV @ Y[:, :keep]).T).T
        V[:, :keep] = Qk; SV[:, :keep] = SQ; V[:, keep:] = 0; SV[:, keep:] = 0; j0 = keep
        q = SQ[:, 0] - Qk @ (Qk.conj().T @ SQ[:, 0])
        if np.linalg.norm(q) < 1e-14:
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

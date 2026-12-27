"""Matrix functions f(H) e_1 on small projected Hessenberg matrices (NumPy only).

Provides three paths for evaluating f(H_m) e_1 on the m x m Arnoldi projection H_m:
  1. Higham [13/13] Pade scaling-and-squaring for matrix exponentials (np.exp, math.exp,
     and ('exp', s)), exact to machine precision on arbitrary defective / Jordan blocks.
  2. Fast eigendecomposition when the eigenvector basis W of H_m is well-conditioned.
  3. Unitary complex Hessenberg QR reduction to complex Schur form H_m = U T U^H,
     greedy cluster ordering by unitary 2x2 Givens swaps, Cauchy-FFT Taylor jets on
     each quasi-nilpotent cluster block T_cc, and the block Parlett Sylvester recurrence
     on the off-diagonal blocks.
"""
from __future__ import annotations

import math
import numpy as np

from .errors import DomainError, NonFiniteInput, PrecisionLoss

_PADE13 = tuple(
    float(math.factorial(26 - k) // (math.factorial(k) * math.factorial(13 - k)))
    for k in range(14)
)
_THETA13 = 5.371920351148152


def expm_pade13(A: np.ndarray) -> np.ndarray:
    """Matrix exponential exp(A) by shifted [13/13] Pade scaling and squaring."""
    A = np.asarray(A, dtype=complex)
    n = A.shape[0]
    if n == 0:
        return A.copy()
    if n == 1:
        return np.exp(A)
    mu = np.trace(A) / n
    B = A.copy()
    B.flat[::n + 1] -= mu
    norm1 = float(np.max(np.sum(np.abs(B), axis=0)))
    if not math.isfinite(norm1):
        raise NonFiniteInput("matrix exponential received non-finite projection")
    s = max(0, int(math.ceil(math.log2(norm1 / _THETA13)))) if norm1 > _THETA13 else 0
    if s:
        B *= 2.0 ** (-s)
    I = np.eye(n, dtype=complex)
    B2 = B @ B
    B4 = B2 @ B2
    B6 = B2 @ B4
    b = _PADE13
    U = B @ (B6 @ (b[13] * B6 + b[11] * B4 + b[9] * B2)
             + b[7] * B6 + b[5] * B4 + b[3] * B2 + b[1] * I)
    V = (B6 @ (b[12] * B6 + b[10] * B4 + b[8] * B2)
         + b[6] * B6 + b[4] * B4 + b[2] * B2 + b[0] * I)
    R = np.linalg.solve(V - U, V + U)
    for _ in range(s):
        R = R @ R
    scale = np.exp(mu)
    if not np.isfinite(scale):
        raise NonFiniteInput("matrix exponential overflowed working precision")
    return scale * R


def _givens(a: complex, b: complex):
    """Complex Givens rotation [c, s; -conj(s), c] zeroing the second entry of [a; b]."""
    if b == 0:
        return 1.0, 0.0 + 0.0j
    if a == 0:
        return 0.0, (b.conjugate() / abs(b))
    hypot = math.hypot(abs(a), abs(b))
    c = abs(a) / hypot
    sign_a = a / abs(a)
    s = sign_a * b.conjugate() / hypot
    return c, s


def _wilkinson_shift(a: complex, b: complex, c: complex, d: complex) -> complex:
    """Eigenvalue of [[a, b], [c, d]] closer to d."""
    tr = a + d
    det = a * d - b * c
    disc = np.sqrt(tr * tr - 4.0 * det + 0.0j)
    l1 = 0.5 * (tr + disc)
    l2 = 0.5 * (tr - disc)
    return l1 if abs(l1 - d) <= abs(l2 - d) else l2


def complex_schur_hessenberg(H: np.ndarray):
    """Unitary complex Schur decomposition H = U T U^H of an upper-Hessenberg H."""
    T = np.array(H, dtype=complex, copy=True)
    n = T.shape[0]
    U = np.eye(n, dtype=complex)
    if n <= 1:
        return T, U
    eps = float(np.finfo(float).eps)
    hnorm = max(float(np.linalg.norm(T, "fro")), 1e-300)
    hi = n - 1
    it = 0
    stall = 0
    max_it = 120 * n
    while hi > 0 and it < max_it:
        for i in range(hi, 0, -1):
            loc = abs(T[i - 1, i - 1]) + abs(T[i, i])
            if loc == 0.0:
                loc = hnorm
            if abs(T[i, i - 1]) <= eps * loc:
                T[i, i - 1] = 0.0
        while hi > 0 and T[hi, hi - 1] == 0.0:
            hi -= 1
            stall = 0
        if hi <= 0:
            break
        lo = hi
        while lo > 0 and T[lo, lo - 1] != 0.0:
            lo -= 1
        stall += 1
        it += 1
        if stall % 12 == 0:
            sub = abs(T[hi, hi - 1]) + (abs(T[hi - 1, hi - 2]) if hi - lo >= 2 else 0.0)
            shift = T[hi, hi] + sub * np.exp(1j * (0.71 * stall))
        else:
            shift = _wilkinson_shift(T[hi - 1, hi - 1], T[hi - 1, hi], T[hi, hi - 1], T[hi, hi])
        # Single-shift complex QR sweep on T[lo:hi+1, lo:hi+1] via Givens rotations
        R = T[lo:hi + 1, lo:hi + 1].copy()
        m = hi - lo + 1
        R.flat[::m + 1] -= shift
        cs_list = []
        for k in range(m - 1):
            c, s = _givens(R[k, k], R[k + 1, k])
            cs_list.append((c, s))
            r0 = c * R[k, k:] + s * R[k + 1, k:]
            r1 = -s.conjugate() * R[k, k:] + c * R[k + 1, k:]
            R[k, k:] = r0
            R[k + 1, k:] = r1
        for k, (c, s) in enumerate(cs_list):
            i = lo + k
            # G^H from the left on T[i:i+2, lo:]
            r0 = c * T[i, lo:] + s * T[i + 1, lo:]
            r1 = -s.conjugate() * T[i, lo:] + c * T[i + 1, lo:]
            T[i, lo:] = r0
            T[i + 1, lo:] = r1
            # G from the right on T[:hi+1, i:i+2] and U[:, i:i+2]
            c0 = c * T[:hi + 1, i] + s.conjugate() * T[:hi + 1, i + 1]
            c1 = -s * T[:hi + 1, i] + c * T[:hi + 1, i + 1]
            T[:hi + 1, i] = c0
            T[:hi + 1, i + 1] = c1
            u0 = c * U[:, i] + s.conjugate() * U[:, i + 1]
            u1 = -s * U[:, i] + c * U[:, i + 1]
            U[:, i] = u0
            U[:, i + 1] = u1
            if i + 1 > lo:
                T[i + 1, :i] = 0.0
    for i in range(1, n):
        T[i, :i] = 0.0
    return T, U


def _swap_schur_1x1(T: np.ndarray, U: np.ndarray, i: int):
    """Unitary swap of T[i, i] and T[i+1, i+1] in upper-triangular Schur form."""
    t11, t12, t22 = T[i, i], T[i, i + 1], T[i + 1, i + 1]
    if t11 == t22 and t12 == 0:
        return
    # Choose unit rotation Q so first column of Q spans eigenvector of [[t11, t12], [0, t22]] for t22:
    # (t11 - t22) q1 + t12 q2 = 0  =>  [q1, q2] proportional to [t12, t22 - t11].
    c, s = _givens(t12, t22 - t11)
    # G = [[c, -conj(s)], [s, c]] maps [1, 0]^T to [c, s]^T? Check:
    # _givens(a, b) satisfies c*a + s*b = hypot, -conj(s)*a + c*b = 0!
    # So vector u = [-conj(s), c]^T satisfies a*u[0] + b*u[1] = -conj(s)*t12 + c*(t22 - t11) = 0!
    # Wait: if b = t22 - t11 is conjugated in _givens: let's compute u directly with QR!
    v = np.array([t12, t22 - t11], dtype=complex)
    nv = float(np.linalg.norm(v))
    if nv == 0.0:
        return
    v /= nv
    Q = np.array([[v[0], -v[1].conjugate()], [v[1], v[0].conjugate()]], dtype=complex)
    T[i:i + 2, i:] = Q.conj().T @ T[i:i + 2, i:]
    T[:i + 2, i:i + 2] = T[:i + 2, i:i + 2] @ Q
    T[i + 1, i] = 0.0
    U[:, i:i + 2] = U[:, i:i + 2] @ Q


def _cluster_and_order_schur(T: np.ndarray, U: np.ndarray, gap: float):
    """Group eigenvalues of upper-triangular T into well-separated clusters by single-linkage
    with threshold `gap`, then move each cluster into a contiguous diagonal block."""
    n = T.shape[0]
    diag = np.diag(T).copy()
    labels = list(range(n))

    def find(x):
        while labels[x] != x:
            labels[x] = labels[labels[x]]
            x = labels[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if abs(diag[i] - diag[j]) <= gap:
                ri, rj = find(i), find(j)
                if ri != rj:
                    labels[rj] = ri

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    # Desired cluster order: order clusters by their first appearance
    cluster_order = list(groups.keys())
    cur_cluster = [find(i) for i in range(n)]
    pos = 0
    for cid in cluster_order:
        for k in range(pos, n):
            if cur_cluster[k] == cid:
                for s in range(k - 1, pos - 1, -1):
                    _swap_schur_1x1(T, U, s)
                    cur_cluster[s], cur_cluster[s + 1] = cur_cluster[s + 1], cur_cluster[s]
                pos += 1
    blocks = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and cur_cluster[j] == cur_cluster[i]:
            j += 1
        blocks.append((i, j))
        i = j
    return blocks


def _eval_callable_array(f, z: np.ndarray) -> np.ndarray:
    """Evaluate user callable f on 1-D complex array z, falling back to elementwise if needed."""
    try:
        out = np.asarray(f(z), dtype=complex)
        if out.shape == z.shape:
            return out
        if out.ndim == 0:
            return np.full(z.shape, complex(out), dtype=complex)
    except Exception:
        pass
    return np.array([complex(f(zi)) for zi in z], dtype=complex)


def _funm_cluster_block(T_cc: np.ndarray, f) -> np.ndarray:
    """Evaluate f(T_cc) on a single clustered upper-triangular Schur block T_cc."""
    q = T_cc.shape[0]
    diag_vals = np.diag(T_cc)
    try:
        f_diag = _eval_callable_array(f, np.asarray(diag_vals, dtype=complex))
    except Exception as exc:
        raise NonFiniteInput("f failed to evaluate on Ritz eigenvalue") from exc
    if not np.all(np.isfinite(f_diag)):
        raise NonFiniteInput("f evaluated to non-finite value on Ritz eigenvalue")
    if q == 1:
        return np.array([[f_diag[0]]], dtype=complex)

    mu = complex(np.trace(T_cc) / q)
    Nc = T_cc - mu * np.eye(q, dtype=complex)
    eps = float(np.finfo(float).eps)
    tnorm = max(float(np.linalg.norm(T_cc, 1)), 1e-300)

    # Precompute non-negligible powers Nc^r
    max_deg = min(max(3 * q + 8, 20), 64)
    powers = [np.eye(q, dtype=complex)]
    cur = np.eye(q, dtype=complex)
    for _ in range(1, max_deg + 1):
        cur = cur @ Nc
        if float(np.linalg.norm(cur, 1)) <= 1e-2 * eps * tnorm:
            break
        powers.append(cur)
    deg = len(powers) - 1
    if deg == 0:
        return f_diag[0] * np.eye(q, dtype=complex)

    try:
        f_mu = complex(_eval_callable_array(f, np.array([mu], dtype=complex))[0])
        has_f_mu = bool(np.isfinite(f_mu.real) and np.isfinite(f_mu.imag))
    except Exception:
        f_mu = 0.0j
        has_f_mu = False

    # Choose circle radius rho > max|diag(Nc)| and safely inside f's domain of analyticity
    spread = float(np.max(np.abs(diag_vals - mu)))
    mu_scale = abs(mu) if abs(mu) > 0.0 else max(tnorm, 1.0)
    rho = max(4.0 * spread, 0.125 * mu_scale)
    rho_min = max(1.25 * spread, 1e-13 * mu_scale)
    M = max(64, 1 << int(math.ceil(math.log2(max(2 * deg + 16, 64)))))
    ang = 2.0 * math.pi * np.arange(M) / M
    unit_circle = np.exp(1j * ang)

    def _probe_circle(rad: float):
        z = mu + rad * unit_circle
        try:
            fz = _eval_callable_array(f, z)
        except Exception:
            return None
        if not np.all(np.isfinite(fz)):
            return None
        hat = np.fft.fft(fz) / M
        fmax = max(float(np.max(np.abs(fz))), 1e-300)
        # Check BOTH Nyquist modes AND all negative Laurent harmonics hat[M//2 - 2:]:
        # any pole or branch cut inside |z - mu| < rad excites negative harmonics c_{-k}.
        upper = float(np.max(np.abs(hat[M // 2 - 2:])))
        if upper > 1e-10 * fmax:
            return None
        if has_f_mu and abs(hat[0] - f_mu) > 1e-9 * max(abs(f_mu), fmax):
            return None
        c = hat[:deg + 1] / (rad ** np.arange(deg + 1))
        F_cand = np.zeros((q, q), dtype=complex)
        for r_idx in range(deg + 1):
            F_cand += c[r_idx] * powers[r_idx]
        if not np.all(np.isfinite(F_cand)):
            return None
        return F_cand, fmax

    F_best = None
    for _ in range(44):
        if rho <= rho_min:
            break
        res1 = _probe_circle(rho)
        if res1 is not None:
            F1, fmax1 = res1
            # Verify radial stability on a smaller circle so poles inside the contour cannot alias
            rho2 = max(0.5 * rho, 1.5 * spread)
            if rho2 > rho_min and rho2 < 0.85 * rho:
                res2 = _probe_circle(rho2)
                if res2 is not None:
                    F2, fmax2 = res2
                    fnorm = max(float(np.linalg.norm(F1, 1)), float(np.linalg.norm(F2, 1)),
                                1e-12 * min(fmax1, fmax2), 1e-300)
                    if float(np.linalg.norm(F1 - F2, 1)) <= 1e-7 * fnorm:
                        F_best = F2 if rho2 >= 1e-4 * mu_scale else F1
                        break
            elif spread > 0.0 and rho <= 2.5 * spread:
                F_best = F1
                break
        rho *= 0.5

    if F_best is None and spread > 0.0:
        # Sub-split cluster if a singularity lay between distinct clustered eigenvalues
        T_sub = T_cc.copy()
        U_sub = np.eye(q, dtype=complex)
        sub_blocks = _cluster_and_order_schur(T_sub, U_sub, 0.1 * spread)
        if len(sub_blocks) > 1:
            F_sub = _eval_ordered_schur_blocks(T_sub, sub_blocks, f)
            out_sub = U_sub @ F_sub @ U_sub.conj().T
            if not np.all(np.isfinite(out_sub)):
                raise NonFiniteInput("f(H_m) produced non-finite values on cluster block")
            return out_sub

    if F_best is None:
        raise PrecisionLoss("callable f is not analytic or cannot be certified around defective eigenvalue cluster")

    return F_best


def _eval_ordered_schur_blocks(T: np.ndarray, blocks, f) -> np.ndarray:
    """Evaluate f(T) on upper-triangular T given ordered disjoint diagonal blocks."""
    m = T.shape[0]
    nb = len(blocks)
    F = np.zeros((m, m), dtype=complex)
    for a0, a1 in blocks:
        F[a0:a1, a0:a1] = _funm_cluster_block(T[a0:a1, a0:a1], f)
    for d in range(1, nb):
        for bi in range(nb - d):
            bj = bi + d
            r0, r1 = blocks[bi]
            c0, c1 = blocks[bj]
            T_ij = T[r0:r1, c0:c1]
            rhs = F[r0:r1, r0:r1] @ T_ij - T_ij @ F[c0:c1, c0:c1]
            for bk in range(bi + 1, bj):
                k0, k1 = blocks[bk]
                rhs += F[r0:r1, k0:k1] @ T[k0:k1, c0:c1] - T[r0:r1, k0:k1] @ F[k0:k1, c0:c1]
            F[r0:r1, c0:c1] = _solve_sylvester_tri(T[r0:r1, r0:r1], T[c0:c1, c0:c1], rhs)
    return F


def _solve_sylvester_tri(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Solve A X - X B = C for upper-triangular A (p x p) and B (q x q) with disjoint spectra."""
    p, q = A.shape[0], B.shape[0]
    X = np.zeros((p, q), dtype=complex)
    I_p = np.eye(p, dtype=complex)
    for j in range(q):
        rhs = C[:, j].copy()
        if j > 0:
            rhs += X[:, :j] @ B[:j, j]
        X[:, j] = np.linalg.solve(A - B[j, j] * I_p, rhs)
    return X


def funm_hessenberg_e1(Hm: np.ndarray, f, *, exp_scale: complex | float | None = None) -> np.ndarray:
    """Compute f(Hm) @ e_1 accurately even when Hm is non-normal or defective (Jordan blocks)."""
    Hm = np.asarray(Hm, dtype=complex)
    m = Hm.shape[0]
    if m == 0:
        return np.zeros(0, dtype=complex)
    if not np.all(np.isfinite(Hm)):
        raise NonFiniteInput("Arnoldi Hessenberg projection contains non-finite entries")
    if exp_scale is not None:
        return expm_pade13(complex(exp_scale) * Hm)[:, 0]
    if f is np.exp or f is math.exp:
        return expm_pade13(Hm)[:, 0]
    if m == 1:
        val = _eval_callable_array(f, np.array([Hm[0, 0]], dtype=complex))[0]
        if not np.isfinite(val):
            raise NonFiniteInput("f evaluated to non-finite value")
        return np.array([val], dtype=complex)

    # Fast path when eigenvectors of Hm are well-conditioned
    vals, W = np.linalg.eig(Hm)
    sv = np.linalg.svd(W, compute_uv=False)
    if sv.size == m and sv[0] > 0.0 and sv[-1] > 1e-3 * sv[0]:
        e1 = np.zeros(m, dtype=complex)
        e1[0] = 1.0
        c = np.linalg.solve(W, e1)
        fv = _eval_callable_array(f, vals)
        if not np.all(np.isfinite(fv)):
            raise NonFiniteInput("f evaluated to non-finite values on Ritz eigenvalues")
        return W @ (fv * c)

    # Defective / near-defective path: Complex Schur + Cluster Ordering + Block Parlett
    T, U = complex_schur_hessenberg(Hm)
    scale = float(np.linalg.norm(T, "fro"))
    gap = 0.05 * (scale if scale > 0.0 else 1.0)
    blocks = _cluster_and_order_schur(T, U, gap)
    F = _eval_ordered_schur_blocks(T, blocks, f)
    # f(Hm) e_1 = U F U^H e_1 = U (F @ conj(U[0, :]))
    out = U @ (F @ U[0, :].conj())
    if not np.all(np.isfinite(out)):
        raise NonFiniteInput("f(Hm) produced non-finite values")
    return out

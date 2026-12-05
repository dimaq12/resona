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


def catastrophe_solve(coeffs_exact: Sequence, target_digits: int = 15,
                      cluster_tol: float = 0.1) -> tuple[np.ndarray, int, int, np.ndarray]:
    """Solve a polynomial with a root CLUSTER to full precision, auto-budgeted.

    coeffs_exact : highest-first EXACT coefficients (fractions.Fraction / int).
    Detects the largest cluster order q from the cheap float64 solve, then
    spends the precision budget the catastrophe predicts — dps = q·target + 15 —
    and recomputes all roots in mpmath.

    Returns (roots, q, dps, naive):
        roots : complex ndarray, full-precision roots (cast to complex128)
        q     : detected cluster order (the A_{q-1} stratum)
        dps   : decimal digits spent (the budget)
        naive : the float64 np.roots solve, for comparison.
    """
    import mpmath as mp
    coeffs_exact = [Fraction(c) for c in coeffs_exact]
    naive = np.roots([float(c) for c in coeffs_exact])     # the cheap float64 solve
    q = max(int(np.sum(np.abs(naive - r) < cluster_tol)) for r in naive)
    dps = max(q, 1) * target_digits + 15                   # budget = q × digits
    old = mp.mp.dps
    try:
        mp.mp.dps = dps
        cs = [mp.mpf(c.numerator) / mp.mpf(c.denominator) for c in coeffs_exact]
        try:                                                # mpmath ≥ 1.4: ascending order
            roots = mp.polyroots(cs[::-1], maxsteps=500, extraprec=2 * dps, asc=True)
        except TypeError:                                   # older mpmath: descending only
            roots = mp.polyroots(cs, maxsteps=500, extraprec=2 * dps)
        return np.array([complex(r) for r in roots]), q, dps, naive
    finally:
        mp.mp.dps = old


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

    `symmetric`: True (default) declares a SYMMETRIC/Hermitian operator — the
    matrix-free inner solve is MINRES, its byte-identical legacy behavior.  The
    declaration is verified before the first refinement step (dense: A against
    Aᴴ at the scale 1e-10·‖A‖_F; matrix-free: the bilinear identity
    ⟨Au, w⟩ = ⟨u, Aw⟩ on one fixed pair, two extra matvecs) and a non-Hermitian
    operator raises ValueError — a seed that is already an exact eigenpair
    needs no refinement and is returned untested.  Set False for a
    NON-symmetric operator: the matrix-free inner shifted solve then uses
    LGMRES.  Note the one-sided Rayleigh quotient λ = v·A·v is symmetric-only by
    design; for the non-symmetric case it returns a (still useful) one-sided
    quotient that lands near a true eigenvalue but is not the two-sided
    Rayleigh quotient.

    After the iterations the relative residual ‖Av − λv‖ / max(1, |λ|, ‖Av‖)
    is checked; above 1e-3 a RuntimeWarning reports that no real eigenpair was
    reached (e.g. a non-symmetric operator whose eigenvalues near `sigma` are
    complex, a poor seed, or too few iterations).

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
    if dense:
        A = np.asarray(A)
        A = A.astype(complex if np.iscomplexobj(A) else float, copy=False)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"rayleigh_polish needs a square matrix, got shape {A.shape}")
        N = A.shape[0]
        mv = lambda x: A @ x
    else:
        if N is None:
            raise ValueError("rayleigh_polish(matvec, ...) needs N")
        mv = A
    rng = np.random.default_rng(seed)
    if v0 is not None:
        v0 = np.asarray(v0)
        v = v0.astype(complex if np.iscomplexobj(v0) else float)
    else:
        v = rng.standard_normal(N)
    v = v / np.linalg.norm(v)
    lam = float(sigma)
    I = np.eye(N) if dense else None
    checked = not symmetric
    for _ in range(iters):
        # the pair is already exact to rounding: the shifted operator is singular,
        # another solve can only fail — stop here
        if np.linalg.norm(mv(v) - lam * v) <= 1e-14 * max(1.0, abs(lam)):
            break
        if not checked:
            _check_hermitian(A, mv, N, dense)
            checked = True
        if dense:
            try:
                v = np.linalg.solve(A - lam * I, v)
            except np.linalg.LinAlgError:
                break                                       # exactly singular: converged
        else:
            from ._krylov import minres, gmres
            op = lambda x: mv(x) - lam * x
            if symmetric:
                v_new, solve_info = minres(op, v, rtol=1e-12, maxiter=4 * N)
            else:
                # MINRES is symmetric-only; a non-symmetric shifted operator
                # needs a general (non-symmetric) Krylov solver.
                v_new, solve_info = gmres(op, v, rtol=1e-12, maxiter=4 * N)
            # inverse iteration tolerates a rough solve (only the DIRECTION matters),
            # so solve_info>0 (maxiter) is fine — but a breakdown (solve_info<0) or a
            # null / non-finite vector is garbage: stop and keep the last good lam.
            if solve_info < 0 or not np.any(v_new) or not np.all(np.isfinite(v_new)):
                break
            v = v_new
        v = v / np.linalg.norm(v)
        Av_ = mv(v)
        lam_new = float(np.real(np.vdot(v, Av_))) if (
            np.iscomplexobj(v) or np.iscomplexobj(Av_)) else float(v @ Av_)
        if tol and abs(lam_new - lam) <= tol * max(1.0, abs(lam_new)):
            lam = lam_new
            break
        lam = lam_new
    Av = np.asarray(mv(v))
    nAv = float(np.linalg.norm(Av))
    rel = float(np.linalg.norm(Av - lam * v)) / max(1.0, abs(lam), nAv)
    if not rel <= 1e-3:
        warnings.warn(
            f"rayleigh_polish did not converge to a real eigenpair: relative "
            f"residual ||Av - lam v|| / max(1, |lam|, ||Av||) = {rel:.2e} > 1e-3 "
            f"(complex eigenvalues near sigma, a poor seed, or too few iterations)",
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
    tol : stop after the first sweep in which every rotation has |sin θ| ≤ tol.
    max_iter : maximal number of sweeps.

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
        if float(m.max(m.stack(smax))) <= tol:
            break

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

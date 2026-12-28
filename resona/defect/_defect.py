"""
resona.defect — the defect calculus: error-as-information.

The root idea of the whole program.  Run a solver / discretization at resolution
n and get P_n; the DEFECT

        D_n = P_n − P_{2n}

is not waste — it is the dominant error mode, and it CARRIES the operator's
spectrum.  Two consequences are exposed here:

• RICHARDSON annihilation: if the error scales as n^{-p}, the combination
  (2^p P_{2n} − P_n)/(2^p − 1) cancels the leading defect → a higher-order answer
  for free.  Iterated, it is a convergence-acceleration tower.

• The DEFECT-JUMP law: for a linear stationary iteration x ← J x + c (gradient
  descent, power iteration, Gauss–Seidel, PageRank), the defect of a doubling is
  EXACTLY D_{2n} = J^n (I + J^n) D_n — so one cheap defect predicts the next
  doubling defect with no extra state evaluations.

• The PSEUDOSPECTRUM — the geometric half of the defect calculus.  For a NORMAL
  operator the spectrum is the whole story; for a defective one (a Jordan block)
  the spectrum LIES: an order-q defect blooms the point eigenvalue into a disk
  of radius ε^{1/q} — the same catastrophe exponent as the hardness law
  (`theory/hardness_exponents.py`).  GMRES/Arnoldi convergence follows the
  pseudospectrum, not the spectrum.
"""
from __future__ import annotations

from .._core.errors import DomainError, InvalidArgument, OperatorAccessError, ShapeError

from typing import Callable, Sequence

import numpy as np

from .._core._backend import _cdt
from .._core._richardson import neville_limit as _neville_limit, richardson_step as _richardson_step

__all__ = ["defect", "richardson", "richardson_limit", "sigma_min", "normality", "hard_points",
           "pseudospectrum_radius", "pseudospectrum", "defect_jump", "generator_read",
           "defect_phase", "generator_read_converged", "defect_barycentres"]


def defect(P_n, P_2n) -> np.ndarray:
    """The defect D_n = P_n − P_{2n} — the module's OWNED OBJECT.

    Yes, it is a subtraction.  It exists as a named function because the
    whole module is a calculus on this quantity (richardson, defect_jump,
    generator_read, spectroscopy all consume it): naming the boundary is
    the point, the arithmetic is incidental."""
    a = np.asarray(P_n)
    b = np.asarray(P_2n)
    if a.shape != b.shape:
        raise InvalidArgument("P_n and P_2n must have the same shape")
    if a.dtype == np.bool_ or b.dtype == np.bool_:
        a = a.astype(np.int64) if a.dtype == np.bool_ else a
        b = b.astype(np.int64) if b.dtype == np.bool_ else b
    if np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.integer):
        if a.dtype.itemsize <= 4 and b.dtype.itemsize <= 4:
            return a.astype(np.int64) - b.astype(np.int64)
        if a.size == 0:
            return np.empty(a.shape, dtype=np.int64)
        amin, amax = int(np.min(a)), int(np.max(a))
        bmin, bmax = int(np.min(b)), int(np.max(b))
        if (
            -4611686018427387904 <= amin
            and amax <= 4611686018427387903
            and -4611686018427387904 <= bmin
            and bmax <= 4611686018427387903
        ):
            return a.astype(np.int64) - b.astype(np.int64)
        diff_obj = a.astype(object) - b.astype(object)
        dmin, dmax = int(np.min(diff_obj)), int(np.max(diff_obj))
        if -9223372036854775808 <= dmin and dmax <= 9223372036854775807:
            return diff_obj.astype(np.int64)
        return diff_obj
    if np.issubdtype(a.dtype, np.unsignedinteger) and a.dtype.itemsize <= 4:
        a = a.astype(np.int64)
    if np.issubdtype(b.dtype, np.unsignedinteger) and b.dtype.itemsize <= 4:
        b = b.astype(np.int64)
    return a - b


def richardson(P_n, P_2n, p: float = 1) -> np.ndarray:
    """One Richardson step for error ~ n^{-p}: (2^p P_{2n} − P_n)/(2^p − 1)."""
    return _richardson_step(P_n, P_2n, p)


def richardson_limit(values: Sequence, ns: Sequence, p0: float = 1.0):
    """Extrapolate a sequence values[k] sampled at resolutions ns[k] (assumed a
    geometric doubling) to n→∞ via a Neville/Richardson tableau on error ~ n^{-p}.

    Returns the top-of-tableau estimate of the limit.
    """
    return _neville_limit(values, ns, p0)


def _adjoint(A, N, rmatvec, seed=0):
    """The adjoint action x ↦ A*·x for a matrix-free operator.

    An explicit ``rmatvec`` wins; otherwise an operator object carrying its
    own adjoint (``A.rmatvec``, e.g. a scipy ``LinearOperator``, or ``A.H``)
    supplies it.  A bare callable is taken as its own adjoint only after a
    two-vector self-adjointness test,
        |⟨Au, v⟩ − ⟨u, Av⟩| ≤ τ (‖Au‖‖v‖ + ‖u‖‖Av‖),
    τ = max(1e-9, 100·ε) with ε the operator's working precision (purely
    relative: the test reads the same for A and c·A at any scale c); a clearly
    non-Hermitian matvec is refused instead of being used as its own adjoint
    (which silently returns the σ_min / ‖[A, A*]‖ of a different operator)."""
    from .._core._backend import _host, _probe_operator, _put
    if rmatvec is not None:
        return rmatvec
    _, xp, ref = _probe_operator(A, N)
    rng = np.random.default_rng(seed + 7919)
    u, v = rng.standard_normal(N), rng.standard_normal(N)
    if xp is not None:
        u, v = _put(u, xp.mod.real(ref)), _put(v, xp.mod.real(ref))
    for name in ("rmatvec", "H"):
        cand = getattr(A, name, None)
        if cand is None or cand is A:
            continue
        cand = getattr(cand, "matvec", cand) if name == "H" else cand
        if not callable(cand):
            continue
        try:
            cand(u)                                       # a LinearOperator without an adjoint raises
        except Exception:
            continue
        return cand
    from .._core._backend import _safe_host_norm
    Au, Av = _host(A(u)), _host(A(v))
    uh, vh = _host(u), _host(v)
    nu, nv = _safe_host_norm(uh), _safe_host_norm(vh)
    nAu, nAv = _safe_host_norm(Au), _safe_host_norm(Av)
    scale_a = max(nAu, nAv)
    if scale_a > 0.0 and (scale_a < 1e-100 or scale_a > 1e100):
        import math
        e_a = max(-1022, min(1022, math.frexp(scale_a)[1]))
        inv_sc_a = math.ldexp(1.0, -e_a)
        lhs = np.vdot(np.asarray(Au).ravel() * inv_sc_a, np.asarray(vh).ravel())
        rhs = np.vdot(np.asarray(uh).ravel(), np.asarray(Av).ravel() * inv_sc_a)
        bound_scale = (nAu * inv_sc_a) * nv + nu * (nAv * inv_sc_a)
    else:
        lhs = np.vdot(np.asarray(Au).ravel(), np.asarray(vh).ravel())
        rhs = np.vdot(np.asarray(uh).ravel(), np.asarray(Av).ravel())
        bound_scale = nAu * nv + nu * nAv
    dt = np.result_type(np.asarray(Au).dtype, np.asarray(Av).dtype)
    eps = float(np.finfo(dt).eps) if np.issubdtype(dt, np.inexact) else float(np.finfo(float).eps)
    tol = max(1e-9, 100.0 * eps)
    if abs(lhs - rhs) > tol * bound_scale:
        raise DomainError("non-Hermitian matvec requires rmatvec=A*·x")
    return A


def _put_rect_eye(m, n, like):
    """The m×n identity I_{m×n} on like's device and dtype."""
    from .._core._backend import _put, _xp
    E = np.eye(m, n)
    return E if _xp(like) is None else _put(E, like)


def _output_dim(A, N):
    """Length of A(x) for a host matvec (None for a device operator: square only)."""
    from .._core._backend import _probe_operator
    _, xp, _ = _probe_operator(A, N)
    if xp is not None:
        return None
    return int(np.asarray(A(np.zeros(N))).shape[0])


def _polish_smin_host(B_mv, BH_mv, vec_real, d: int, fallback_lam: float) -> float:
    """Direct unsquared singular value ‖B v‖₂ / ‖v‖₂ from a realified Ritz vector,
    polished by normalized projected CGLS on min_{δ ⊥ v} ‖B(v + δ)‖₂ so small singular
    values below √ε_mach ‖B‖ are never lost in the squared operator BᴴB."""
    import math
    from .._core._backend import _safe_host_norm
    vh = np.asarray(vec_real, dtype=float).ravel()
    v = vh[:d] + 1j * vh[d:]
    nv = _safe_host_norm(v)
    if not (nv > 0.0 and math.isfinite(nv)):
        return float(np.sqrt(max(float(fallback_lam), 0.0)))
    v = v / nv
    bv = np.asarray(B_mv(v), dtype=complex).ravel()
    best_sig = _safe_host_norm(bv)
    if not math.isfinite(best_sig) or best_sig == 0.0:
        return best_sig
    if best_sig <= 0.1:
        rho0 = best_sig
        r_hat = -(bv / rho0)
        s_hat = np.asarray(BH_mv(r_hat), dtype=complex).ravel()
        s_hat = s_hat - np.vdot(v, s_hat) * v
        p_hat = s_hat.copy()
        gamma_s = _safe_host_norm(s_hat)
        d_hat = np.zeros(d, dtype=complex)
        best_v = v
        for _ in range(min(2 * d, 16)):
            if not (gamma_s > 0.0 and math.isfinite(gamma_s)):
                break
            q_hat = np.asarray(B_mv(p_hat), dtype=complex).ravel()
            nq = _safe_host_norm(q_hat)
            if not (nq > 1e-140 * gamma_s and nq > 0.0 and math.isfinite(nq)):
                break
            ratio_gn = gamma_s / nq
            alpha = ratio_gn * ratio_gn
            if not math.isfinite(alpha):
                break
            d_hat = d_hat + alpha * p_hat
            r_hat = r_hat - alpha * q_hat
            cand_v = v + rho0 * d_hat
            ncand = _safe_host_norm(cand_v)
            if ncand > 0.0 and math.isfinite(ncand):
                cand_est = (rho0 * _safe_host_norm(r_hat)) / ncand
                if cand_est < best_sig:
                    best_v = cand_v / ncand
            s_next = np.asarray(BH_mv(r_hat), dtype=complex).ravel()
            s_next = s_next - np.vdot(v, s_next) * v
            gamma_next_s = _safe_host_norm(s_next)
            if not (gamma_next_s > 0.0 and math.isfinite(gamma_next_s)):
                break
            beta_ratio = gamma_next_s / gamma_s
            beta_cgls = beta_ratio * beta_ratio
            if not math.isfinite(beta_cgls):
                break
            p_hat = s_next + beta_cgls * p_hat
            p_hat = p_hat - np.vdot(v, p_hat) * v
            gamma_s = gamma_next_s
        if best_v is not v:
            sig_exact = _safe_host_norm(np.asarray(B_mv(best_v), dtype=complex).ravel())
            if math.isfinite(sig_exact) and sig_exact < best_sig:
                best_sig = sig_exact
    return float(best_sig)


def _rect_sigma_min(A, z, n, m, rmatvec, k, seed):
    """σ_min(A − z·I_{m×n}) of a host matrix-free A: Cⁿ → Cᵐ, m ≠ n, through the
    smaller Gram operator (BᴴB on Cⁿ for m > n, BBᴴ on Cᵐ for m < n), realified."""
    import math
    from .._core._krylov import _eigsh_random_start
    rmv = rmatvec
    if rmv is None:
        cand = getattr(A, "rmatvec", None)
        if cand is None and getattr(A, "H", None) is not None:
            cand = getattr(A.H, "matvec", None)
        rmv = cand if callable(cand) else None
    if rmv is None:
        raise OperatorAccessError(f"sigma_min of a rectangular ({m}×{n}) matrix-free operator needs its "
                                  "adjoint: pass rmatvec")
    zc = complex(z)
    p = min(m, n)

    def B(w):                                    # Cⁿ → Cᵐ:  (A − z·I_{m×n}) w
        out = np.array(A(w), dtype=complex)
        out[:p] -= zc * w[:p]
        return out

    def BH(u):                                   # Cᵐ → Cⁿ:  (A − z·I_{m×n})ᴴ u
        out = np.array(rmv(u), dtype=complex)
        out[:p] -= zc.conjugate() * u[:p]
        return out

    first, second, d = (B, BH, n) if m > n else (BH, B, m)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(2 * d)
    y_probe = first(v0[:d] + 1j * v0[d:])
    s0 = float(np.max(np.abs(y_probe))) if y_probe.size else 0.0
    if s0 == 0.0 and float(np.max(np.abs(v0))) > 0.0:
        return 0.0
    if s0 > 0.0 and (s0 < 1e-100 or s0 > 1e100):
        e_s = max(-1022, min(1022, math.frexp(s0)[1]))
        sc = math.ldexp(1.0, e_s)
        inv_sc = math.ldexp(1.0, -e_s)
    else:
        sc = 1.0
        inv_sc = 1.0

    def op(x):
        if x.ndim == 2:
            return np.column_stack([op(c) for c in x.T])
        y1 = first(x[:d] + 1j * x[d:]) * inv_sc
        y2 = second(y1) * inv_sc
        return np.concatenate([y2.real, y2.imag])

    lam, vec = _eigsh_random_start(op, 2 * d, "SA", v0, tol=1e-12, ncv=min(max(k, 36), 2 * d), maxiter=60)
    return sc * _polish_smin_host(lambda w: first(w) * inv_sc, lambda u: second(u) * inv_sc, vec[:, 0], d, float(lam[0]))


def sigma_min(A, z, N: int | None = None, rmatvec: Callable | None = None,
              k: int = 96, seed: int = 0) -> float:
    """Smallest singular value of (A − zI).

    A : 2-D ndarray (exact, via SVD; for an m×n matrix the shift is z·I_{m×n}
    and the value is the min(m, n)-th singular value) OR a matvec callable
    (a rectangular matvec Cᴺ → Cᵐ needs ``rmatvec``) (then pass N and,
    for a NON-symmetric operator, `rmatvec` for A*x — σ_min needs both actions).
    An operator object with its own adjoint (``A.rmatvec`` / ``A.H``, e.g. a
    scipy ``LinearOperator``) supplies it automatically; a bare callable
    without ``rmatvec`` must pass a self-adjointness test, otherwise
    ValueError (it is never silently used as its own adjoint).
    Matrix-free path: the smallest eigenvalue of the realified PSD operator
    (A−zI)^*(A−zI) on R^{2N} (shared with `brown`; correct for complex A and z),
    by thick-restart Lanczos (`k` = basis size per restart) to tol 1e-12; a
    RuntimeWarning is raised if it stops short.
    """
    from .._core._backend import _asarray, _astype, _eye, _host, _put, _probe_operator, _svdvals
    if not callable(A):
        M = _astype(_asarray(A), _cdt(A))                    # a device matrix: SVD on its device
        if len(M.shape) != 2:
            raise ShapeError(f"sigma_min needs one 2-D matrix (no batch axes), got shape {tuple(M.shape)}")
        m, n = M.shape
        if m == n:
            M = M - z * _eye(n, M)
        else:                                               # rectangular: A − z·I_{m×n}
            M = M - z * _put_rect_eye(m, n, M)
        mh = np.asarray(_host(M))
        mmax = float(np.max(np.abs(mh))) if mh.size else 0.0
        if mmax > 0.0 and (mmax < 1e-100 or mmax > 1e100):
            import math
            e_m = max(-1022, min(1022, math.frexp(mmax)[1]))
            sc = math.ldexp(1.0, e_m)
            inv_sc = math.ldexp(1.0, -e_m)
            return sc * float(_svdvals(M * inv_sc)[-1])
        return float(_svdvals(M)[-1])
    if N is None:
        raise OperatorAccessError("sigma_min(matvec, ...) needs N")
    N = int(N)
    if N <= 0:
        raise InvalidArgument(f"N must be a positive integer; got {N}")
    if int(k) <= 0:
        raise InvalidArgument(f"k (Lanczos basis size) must be positive; got {k}")
    from .._core._backend import _complexified, _realified_AHA
    from .._core._krylov import _eigsh_random_start
    m_out = _output_dim(A, N)
    if m_out is not None and m_out != N:
        return _rect_sigma_min(A, z, N, m_out, rmatvec, int(k), seed)
    rmatvec = _adjoint(A, N, rmatvec, seed)
    rng = np.random.default_rng(seed)
    _, xp, ref = _probe_operator(A, N)                   # device operator → real device start
    v0 = rng.standard_normal(2 * N)
    zc = complex(z)
    if xp is None:
        w_p = v0[:N] + 1j * v0[N:]
        bw_p = np.asarray(A(w_p), dtype=complex) - zc * w_p
        s0 = float(np.max(np.abs(bw_p))) if bw_p.size else 0.0
    else:
        v0_dev = _put(v0, xp.mod.real(ref))
        mv_dev = _complexified(A, xp)
        w_p = v0_dev[:N] + 1j * v0_dev[N:]
        bw_p = np.asarray(_host(mv_dev(w_p) - zc * w_p))
        s0 = float(np.max(np.abs(bw_p))) if bw_p.size else 0.0
    if s0 == 0.0 and float(np.max(np.abs(v0))) > 0.0:
        return 0.0
    if s0 > 0.0 and (s0 < 1e-100 or s0 > 1e100):
        import math
        e_s = max(-1022, min(1022, math.frexp(s0)[1]))
        sc = math.ldexp(1.0, e_s)
        inv_sc = math.ldexp(1.0, -e_s)
        B_op = lambda w: (A(w) - zc * w) * inv_sc
        BH_op = lambda u: (rmatvec(u) - zc.conjugate() * u) * inv_sc
        AHA = _realified_AHA(B_op, BH_op, N, 0.0)
    else:
        sc = 1.0
        inv_sc = 1.0
        AHA = _realified_AHA(A, rmatvec, N, z)          # one complex A and one A* call per step (C-linear)
    # v0 is a fresh Gaussian draw: no multiplicity completion is needed for the value
    lam, vec = _eigsh_random_start(AHA, 2 * N, "SA", v0 if xp is None else _put(v0, xp.mod.real(ref)),
                                   tol=1e-12, ncv=min(max(int(k), 36), 2 * N), maxiter=60)   # warns if not converged
    if xp is None:
        B_h = lambda w: (np.asarray(A(w), dtype=complex) - zc * w) * inv_sc
        BH_h = lambda u: (np.asarray(rmatvec(u), dtype=complex) - zc.conjugate() * u) * inv_sc
        return sc * _polish_smin_host(B_h, BH_h, vec[:, 0], N, float(lam[0]))
    from .._core._backend import _safe_host_norm
    v_dev = vec[:N, 0] + 1j * vec[N:, 0]
    nv_d = _safe_host_norm(_host(v_dev))
    if nv_d > 0.0 and np.isfinite(nv_d):
        mv_dev = _complexified(A, xp)
        bv_dev = (mv_dev(v_dev) - zc * v_dev) * inv_sc
        return sc * float(_safe_host_norm(_host(bv_dev)) / nv_d)
    return sc * float(np.sqrt(max(float(lam[0]), 0.0)))


def normality(A, N: int | None = None, rmatvec: Callable | None = None,
              probes: int = 48, groups: int = 6, seed: int = 0) -> tuple[float, float]:
    """Departure-from-normality ENERGY  ‖[A, A*]‖²_F = ‖A A* − A* A‖²_F.

    Zero ⇔ A is NORMAL (commutes with its adjoint — Hermitian / skew / unitary).
    The cheap GLOBAL non-normality scalar — the companion to the per-point
    `sigma_min` / `pseudospectrum` (which are LOCAL).  When this is large the
    spectrum lies (defective / pseudospectrum-driven); when ≈0 it is the whole story.

    MATRIX-FREE via Hutchinson:  ‖[A,A*]‖²_F = 𝔼_z‖A(A*z) − A*(Az)‖²  — each probe
    is one matvec A and one adjoint A* (`rmatvec`), O(probes · matvec), no matrix.

    Variance control (what makes it robust):
      • RADEMACHER probes (z_i = ±1) — the diagonal of G = [A,A*]ᵀ[A,A*] is then
        captured with ZERO variance (only off-diagonal contributes), and G is
        diagonally heavy here → far tighter than Gaussian probes (measured: a
        Gaussian seed that read 49.8% off drops to 0.1% with this estimator);
      • MEDIAN-OF-MEANS over `groups` blocks — robust to a bad probe block.

    A : square ndarray (exact, two matmuls) OR a matvec callable (then pass N and
        `rmatvec`=A*·x; an operator object with ``A.rmatvec`` / ``A.H`` supplies
        it; a bare callable without `rmatvec` is accepted only if it passes a
        self-adjointness test — then the value is 0 — and is refused with a
        ValueError otherwise).
    Returns (value, stderr) — the energy and the spread of the group means / √groups.
    A STOCHASTIC estimate; never labelled exact.  The =0-iff-normal property is exact.
    """
    from .._core._backend import _asarray, _astype, _norm, _supports_block, _supports_block_xp, _probe_operator
    if int(probes) <= 0:
        raise InvalidArgument(f"probes must be positive; got {probes}")
    if int(groups) <= 0:
        raise InvalidArgument(f"groups must be positive; got {groups}")
    if not callable(A):
        import math
        from .._core._backend import _host
        M = _astype(_asarray(A), _cdt(A))                     # device matrix: two matmuls there
        mh = np.asarray(_host(M))
        mmax = float(np.max(np.abs(mh))) if mh.size else 0.0
        if mmax == 0.0:
            return 0.0, 0.0
        if mmax > 0.0 and (mmax < 1e-70 or mmax > 1e70):
            e_m = max(-1022, min(1022, math.frexp(mmax)[1]))
            inv_sc = math.ldexp(1.0, -e_m)
            Ms = M * inv_sc
            Cs = Ms @ Ms.conj().T - Ms.conj().T @ Ms
            nrm_s = float(_norm(Cs))
            if nrm_s == 0.0:
                return 0.0, 0.0
            try:
                return math.ldexp(nrm_s * nrm_s, 4 * e_m), 0.0
            except OverflowError:
                return math.inf, 0.0
        C = M @ M.conj().T - M.conj().T @ M
        return float(_norm(C)) ** 2, 0.0
    if N is None:
        raise OperatorAccessError("normality(matvec, ...) needs N (and rmatvec=A*·x)")
    N = int(N)
    if N <= 0:
        raise InvalidArgument(f"N must be a positive integer; got {N}")
    rmv = _adjoint(A, N, rmatvec, seed)                   # self-adjoint default → 0
    g = max(1, int(groups)); probes = max(probes, g) - (max(probes, g) % g)
    rng = np.random.default_rng(seed)
    Z = rng.integers(0, 2, (probes, N)).astype(float) * 2.0 - 1.0   # Rademacher ±1 (same draws)
    _, xp, ref = _probe_operator(A, N)
    if xp is not None:                                    # device operator: probes moved once
        Zd = xp.asarray(Z.T, like=ref)
        if probes > 1 and _supports_block_xp(A, N, xp, ref) and _supports_block_xp(rmv, N, xp, ref):
            vals = xp.colnorms(A(rmv(Zd)) - rmv(A(Zd))) ** 2
        else:
            vals = np.array([xp.norm(A(rmv(Zd[:, p])) - rmv(A(Zd[:, p]))) ** 2 for p in range(probes)])
    elif probes > 1 and _supports_block(A, N) and _supports_block(rmv, N):
        C = np.asarray(A(rmv(Z.T))) - np.asarray(rmv(A(Z.T)))        # [A, A*] Z, one block
        vals = np.einsum('np,np->p', C.conj(), C).real
    else:
        vals = np.empty(probes)
        for p, z in enumerate(Z):
            c = np.asarray(A(rmv(z))) - np.asarray(rmv(A(z)))       # [A, A*] z
            vals[p] = float(np.vdot(c, c).real)
    means = vals.reshape(g, -1).mean(axis=1)                    # block means
    est = float(np.median(means))                              # median-of-means
    se = float(means.std(ddof=1) / np.sqrt(g)) if g > 1 else float("nan")
    return est, se


def _omega2_curvature(family, ks, N, probes, seed):
    """E=None branch of `hard_points`: |d²Ω₂/dk²| from one block matvec and
    the two spectral edges per k — no resolvent, no CG, no energy."""
    from .._core._krylov import eigsh
    from .._core._backend import _asarray, _colstack, _device_ref, _put
    if len(ks) < 11:
        raise ShapeError("hard_points(E=None) needs ≥ 11 scan points (curvature + smoothing)")
    Z = None
    om = np.empty(len(ks))
    v0 = None
    for i, k in enumerate(ks):
        Hk = family(float(k))
        n = N if callable(Hk) else Hk.shape[0]
        if n is None:
            raise OperatorAccessError("hard_points(family→matvec, ...) needs N")
        if Z is None:
            Z = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n, probes))
            Z = _put(Z, _device_ref(Hk if callable(Hk) else (lambda x, M=Hk: M @ x), n,
                                    None if callable(Hk) else Hk))
        op = Hk if callable(Hk) else (lambda x, M=Hk: M @ x)
        if n <= 64:
            ev = np.linalg.eigvalsh(np.column_stack([_asarray(Hk(c)) for c in _put(np.eye(n), Z)]) if callable(Hk)
                                    else (Hk.toarray() if hasattr(Hk, 'toarray') else Hk))
            e0, em = float(ev[0]), float(ev[-1])
        else:
            e0, w0 = eigsh(op, n, k=1, which="SA", tol=1e-8, v0=v0)
            em, wm = eigsh(op, n, k=1, which="LA", tol=1e-8)          # eigsh warns if not converged
            e0, em, v0 = float(e0[0]), float(em[0]), w0[:, 0]
        HZ = (_colstack([_asarray(Hk(Z[:, j])) for j in range(probes)])
              if callable(Hk) else _asarray(Hk @ Z))
        W = (HZ - e0 * Z) / max(em - e0, 1e-300)
        m1 = float((Z * W).sum()) / (n * probes)
        m2 = float((W * W).sum()) / (n * probes)
        r = max(m2 / m1 ** 2, 1.0001)
        om[i] = 0.5 - 2.0 ** (-((r - 1) + np.sqrt(r * (r - 1))))
    d2 = np.gradient(np.gradient(om, ks), ks)
    prof = np.abs(np.convolve(d2, np.ones(5) / 5, "same"))
    prof[:5] = 0.0; prof[-5:] = 0.0                 # finite-difference / window edges
    return float(ks[int(np.argmax(prof))]), prof


def hard_points(family: Callable, ks, B, N: int | None = None, E: float | str | None = 0.0,
                eta: float = 0.08, probes: int = 8, seed: int = 0,
                cg_tol: float = 1e-7) -> tuple[float, np.ndarray]:
    """Locate the HARD points of a parametric family — avoided crossings /
    exceptional points / transitions — MATRIX-FREE, with NO eigendecomposition.

    The defect as a divining rod: the response susceptibility
        Φ_η(k) = (η/π)² · Tr[ B R B R ],   R = ((H(k) − E)² + η²)⁻¹
    SPIKES exactly where two eigenvalues collide (the gap → 0), so
    argmax_k Φ_η  coincides with  argmin_k gap(k).  Computed by Hutchinson + CG
    (matvecs of H(k) and B only) — it finds the hard point of the family WITHOUT
    ever diagonalizing it.

    family : callable k → H(k), each an ndarray OR a matvec callable (then pass N).
    ks     : 1-D array of parameter values to scan.
    B      : the observable / perturbation, ndarray or matvec callable.
    E      : energy window centre (where the crossing is sought); eta: resolvent
             smoothing (smaller → sharper peak, more CG work).
    Returns (k_star, profile): the peak parameter and the Φ_η profile over ks.

    E=None — the BLIND detector (no energy, no CG, B unused): per k one block
    matvec H(k)·Z on fixed Rademacher probes and the two edges E₀(k), E_max(k)
    give the edge-normalized moment ratio r = m₂/m₁² of (H − E₀)/(E_max − E₀),
    Ω₂ = ½ − 2^{−a}, a = (r−1) + √(r(r−1)); the profile is the smoothed
    |d²Ω₂/dk²| (5-point window, 5 points dropped at each end; ≥ 11 points).
    Invariant to H → H + μ·I (the edges move with μ).  Measured on the
    periodic TFIM (g_c = 1), L = 8/10/12: peak at g = 0.90/0.92/0.94, and a
    no-transition control (longitudinal field h_z = 1.5) has a ~4× lower
    peak.  A SCALE parameter (Kramers–Wannier g ↔ 1/g) is better scanned in
    its log: ``family=lambda s: H(np.exp(s))`` over ``ks=np.log(g)`` puts the
    peak at g = 1.00 for L = 8, 10, 12 — at the price of a lower control
    contrast (~2.5–3×).  Note: the read is a global-moment one — it sees
    many-body reshaping of the whole spectrum; a single gap closing inside
    one band barely moves it (use E="auto" or a known E there).  An open
    chain (L−1 bonds, L fields) drifts further: g ≈ 0.72–0.80.

    E="auto" — the resolvent scan at the spectral BARYCENTRE
    Ê = Tr H(k_mid)/N, read by Hutchinson (Rademacher probes) at the middle
    of the scan: for a family whose gap closes at the band centre under an
    unknown shift (chiral / particle-hole-symmetric bands + μ·I) this finds
    the energy without being told.  Note: it assumes the closing happens
    at the barycentre — a ground-state gap at the spectral EDGE is not found
    this way.  Ê is exact for an explicit matrix (mean of the diagonal);
    for a matvec it is a Hutchinson estimate with noise ~‖H‖_F/(N√probes),
    which shifts k* (measured on SSH, 8 probes: k* = −0.04 vs 0.00).
    """
    if not (np.isfinite(eta) and eta > 0.0):
        raise InvalidArgument(f"eta (resolvent width) must be positive; got {eta}")
    if int(probes) <= 0:
        raise InvalidArgument(f"probes must be positive; got {probes}")
    if not cg_tol >= 0.0:
        raise InvalidArgument(f"cg_tol must be non-negative; got {cg_tol}")
    if E is None:
        return _omega2_curvature(family, np.atleast_1d(np.asarray(ks, float)), N,
                                 max(int(probes), 1), seed)
    from .._core._backend import _asarray, _colstack, _device_ref, _host, _put
    if isinstance(E, str):
        if E != "auto":
            raise InvalidArgument(f"E must be a float, None or 'auto'; got {E!r}")
        ks_ = np.atleast_1d(np.asarray(ks, float))
        Hm = family(float(ks_[len(ks_) // 2]))
        n = N if callable(Hm) else Hm.shape[0]
        if n is None:
            raise OperatorAccessError("hard_points(family→matvec, ...) needs N")
        if hasattr(Hm, "diagonal"):                 # explicit matrix: exact trace
            E = float(np.mean(_host(_asarray(Hm.diagonal()))))
        else:                                       # matvec: Hutchinson estimate
            Zr = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n, max(int(probes), 1)))
            Zr = _put(Zr, _device_ref(Hm, n))
            HZ = _colstack([_asarray(Hm(Zr[:, j])) for j in range(Zr.shape[1])])
            E = float((Zr * HZ).sum()) / Zr.size
    import warnings
    from .._core._krylov import block_cg
    rng = np.random.default_rng(seed)
    ks = np.atleast_1d(np.asarray(ks, float))
    Bmv = B if callable(B) else (lambda v: B @ v)
    unconverged = [0]
    # ONE probe set for the whole scan (common random numbers: the profile is
    # smooth in k, no probe-to-probe jitter) and warm-started CG continuation —
    # the solves at k_prev seed the solves at k (the resolvent varies smoothly).
    X = None
    warm = {}
    iters = [0]

    def phi(Hk):
        Hmv = Hk if callable(Hk) else (lambda v: Hk @ v)
        n = N if callable(Hk) else Hk.shape[0]
        if n is None:
            raise OperatorAccessError("hard_points(family→matvec, ...) needs N")

        def AzA(v):                                     # ((H−E)² + η²) v
            w = _asarray(Hmv(v)) - E * v
            return _asarray(Hmv(w)) - E * w + eta ** 2 * v


        def R(z, key):
            x0 = warm.get(key)
            if x0 is not None and len(x0) != n:
                x0 = None
            y, info = block_cg(AzA, z, X0=x0, rtol=cg_tol, maxiter=2000)
            if info != 0:                               # capture & check the CG flag
                unconverged[0] += 1
            else:
                warm[key] = y
            return y

        nonlocal X
        if X is None or X.shape[1] != n:
            X = rng.choice([-1.0, 1.0], size=(probes, n))   # Rademacher probes
            X = _put(X, _device_ref(Hmv, n, None if callable(Hk) else Hk))   # device family → device probes
        acc = 0.0
        for p in range(probes):
            x = X[p]
            acc += float(x @ Bmv(R(Bmv(R(x, (p, 1))), (p, 2))))   # xᵀ B R B R x
        return (eta / np.pi) ** 2 * acc / probes

    profile = np.array([phi(family(float(k))) for k in ks])
    if unconverged[0]:
        warnings.warn(f"hard_points: {unconverged[0]} CG solve(s) hit maxiter without "
                      "converging — Φ_η may be unreliable; raise eta or cg_tol/maxiter.")
    return float(ks[int(np.argmax(profile))]), profile


def _box_unit(A, N, z0, eps) -> float:
    """The power of two nearest the RMS size of A (‖A‖_F/√N for a matrix,
    ‖Av‖ for one random unit v with a matvec; |z0|, then eps, when A is
    zero).  A power of two keeps the bisection bit-exact under A → 2^j·A and
    equals 1 for an O(1) operator."""
    from .._core._backend import _host, _norm, _probe_operator, _put
    if not callable(A):
        from .._core._backend import _asarray
        M = _asarray(A)
        n = int(M.shape[0])
        size = float(_norm(M)) / np.sqrt(max(n, 1))
    else:
        if N is None:
            raise OperatorAccessError("pseudospectrum_radius(matvec, ...) needs N")
        n = int(N)
        if n <= 0:
            raise InvalidArgument(f"N must be a positive integer; got {N}")
        _, xp, ref = _probe_operator(A, n)
        v = np.random.default_rng(1).standard_normal(n)
        v /= np.linalg.norm(v)
        size = float(np.linalg.norm(np.asarray(_host(A(v if xp is None else _put(v, xp.mod.real(ref)))))))
    for cand in (size, abs(complex(z0)), float(eps)):
        if np.isfinite(cand) and cand > 0.0:
            import math
            e_b = max(-1022, min(1022, int(np.round(np.log2(cand)))))
            return math.ldexp(1.0, e_b)
    return 1.0


def pseudospectrum_radius(A, eps: float, z0: complex = 0.0, N: int | None = None,
                          rmatvec: Callable | None = None, direction: complex = 1.0,
                          r_max: float | None = None, k: int = 96,
                          iters: int = 60) -> float:
    """The local ε-pseudospectrum component radius at z0 along `direction`:

        r_ε(A; z0, u) = inf { r ≥ 0 : σ_min(A − (z0 + r·u)I) ≥ eps }

    (0.0 when z0 itself lies outside Λ_ε(A), and capped at `r_max` when the
    connected component containing z0 extends beyond `r_max`).  Because it
    measures the connected component around z0 rather than assuming global
    monotonicity across disconnected spectral islands, the result is invariant
    with respect to arbitrary enlargements of `r_max`.

    THE LAW (verified exactly on Jordan blocks): an order-q defect blooms the
    point spectrum into a disk of radius ε^{1/q}.  So:
        radius ≈ eps        → benign (normal-like): the eigenvalue is trustworthy;
        radius ≈ eps^{1/q}  → an order-q defect: the eigenvalue is uncertain to
                              that radius, and iterative solvers converge slowly.
    Read q ≈ ln eps / ln radius.

    For explicit matrices (N ≤ 256), level-set crossings σ_min(B − rI) = eps
    are found algebraically via Byers' 2N × 2N pencil [[Bᴴ, −eps·I], [−eps·I, B]]
    and polished locally; for matrix-free operators, Weyl's 1-Lipschitz bound
    |σ_min(r₂) − σ_min(r₁)| ≤ |r₂ − r₁| steps outward from r = 0 to bracket the
    first exit without jumping over spectral gaps.
    """
    from .._core._backend import _host, _xp
    if not eps > 0.0:
        raise InvalidArgument(f"eps must be positive; got {eps}")
    if int(iters) < 0:
        raise InvalidArgument(f"iters must be non-negative; got {iters}")
    if r_max is not None and not r_max > 0.0:
        raise InvalidArgument(f"r_max must be positive; got {r_max}")
    direction = complex(direction)
    if direction == 0:
        raise DomainError("direction must be a non-zero complex number")
    direction /= abs(direction)
    eps_f = float(eps)

    # Exact algebraic Byers level-set solver for explicit matrices (N <= 256)
    if not callable(A):
        M_raw = np.asarray(_host(A) if _xp(A) is not None else A)
        if M_raw.ndim == 2 and M_raw.shape[0] == M_raw.shape[1] and 0 < M_raw.shape[0] <= 256:
            n_m = int(M_raw.shape[0])
            # Scale by a power of two so extreme scales (1e+-200) never overflow/underflow eigvals
            import math
            s_unit = _box_unit(M_raw, n_m, z0, eps_f)
            _, e2 = np.frexp(s_unit)
            e2 = max(-1022, min(1022, int(e2)))
            sc_inv = math.ldexp(1.0, -e2)
            sc_fwd = math.ldexp(1.0, e2)
            eps_s = eps_f * sc_inv
            z0_s = complex(z0) * sc_inv
            rmax_s = (float(r_max) * sc_inv) if r_max is not None else None
            B = np.conj(direction) * (M_raw.astype(complex) * sc_inv - z0_s * np.eye(n_m, dtype=complex))
            I_n = np.eye(n_m, dtype=complex)
            sm_b = lambda r_val: float(np.linalg.svd(B - r_val * I_n, compute_uv=False)[-1])
            s0 = sm_b(0.0)
            if s0 >= eps_s:
                return 0.0
            H_byers = np.block([[B.conj().T, -eps_s * I_n], [-eps_s * I_n, B]])
            ev = np.linalg.eigvals(H_byers)
            scale_ev = max(float(np.max(np.abs(ev))) if ev.size else 1.0, eps_s)
            real_pos = np.sort(ev.real[(np.abs(ev.imag) <= 1e-6 * scale_ev) & (ev.real > 0.0)])
            if real_pos.size > 0:
                # Merge duplicate / clustered eigenvalues and inspect consecutive intervals from 0 upward
                pts = [0.0]
                for rp in real_pos:
                    if rmax_s is not None and rp > rmax_s:
                        break
                    if rp - pts[-1] > 1e-12 * max(1.0, rp):
                        pts.append(float(rp))
                if rmax_s is not None:
                    pts.append(rmax_s)
                else:
                    pts.append(float(real_pos[-1]) * 1.25 + eps_s)
                exit_cross = None
                for idx in range(len(pts) - 1):
                    a_p, b_p = pts[idx], pts[idx + 1]
                    mid_p = 0.5 * (a_p + b_p)
                    if sm_b(mid_p) >= eps_s:
                        # pts[idx] is the exact Byers eigenvalue where sigma_min(B - r*I) crosses eps_s!
                        exit_cross = a_p
                        hi_s = mid_p
                        break
                if exit_cross is None:
                    return float(r_max) if r_max is not None else float(pts[-1] * sc_fwd)
                # exit_cross is already an algebraic eigenvalue of H_byers (exact to ~1e-13);
                # only polish if multiple defect roots cluster tightly around exit_cross.
                lo_s = max(0.0, exit_cross * (1.0 - 1e-7) - 1e-14 * eps_s)
                hi_p = min(hi_s, exit_cross * (1.0 + 1e-7) + 1e-14 * eps_s)
                if lo_s < hi_p:
                    s_lo = sm_b(lo_s)
                    s_hi = sm_b(hi_p)
                    if s_lo < eps_s <= s_hi:
                        # Bracket width is 2e-7 around the algebraic Byers root: two secant/bisect
                        # refinements reach ~1e-14 in 2 SVDs instead of 60.
                        hi_s = hi_p
                        for _ in range(2):
                            r_sec = lo_s + (hi_s - lo_s) * (eps_s - s_lo) / max(s_hi - s_lo, 1e-300)
                            if not (lo_s < r_sec < hi_s):
                                r_sec = 0.5 * (lo_s + hi_s)
                            s_sec = sm_b(r_sec)
                            if abs(s_sec - eps_s) <= 1e-13 * eps_s:
                                lo_s = hi_s = r_sec
                                break
                            if s_sec < eps_s:
                                lo_s, s_lo = r_sec, s_sec
                            else:
                                hi_s, s_hi = r_sec, s_sec
                        ans = float(0.5 * (lo_s + hi_s) * sc_fwd)
                        return min(ans, float(r_max)) if r_max is not None else ans
                while lo_s > 0.0 and sm_b(lo_s) >= eps_s:
                    lo_s *= 0.5
                    if lo_s < 1e-15 * eps_s:
                        lo_s = 0.0
                for _ in range(max(int(iters), 40)):
                    mid_s = 0.5 * (lo_s + hi_s)
                    if sm_b(mid_s) < eps_s:
                        lo_s = mid_s
                    else:
                        hi_s = mid_s
                ans = float(0.5 * (lo_s + hi_s) * sc_fwd)
                return min(ans, float(r_max)) if r_max is not None else ans

    # Matrix-free / large-N path: Weyl 1-Lipschitz outward bracketing from r = 0
    sm = lambda r: sigma_min(A, z0 + r * direction, N=N, rmatvec=rmatvec, k=k)
    s0 = sm(0.0)
    if s0 >= eps_f:
        return 0.0
    if r_max is None:
        s = _box_unit(A, N, z0, eps_f)
        cap = 1e6 * s
    else:
        cap = float(r_max)
    # By Weyl's singular-value inequality, sm(r) <= s0 + r, so sm(r) < eps for all r < eps - s0
    lo = min(cap, max(0.5 * (eps_f - s0), 1e-300))
    if lo >= cap and sm(cap) < eps_f:
        return float(cap)
    hi = None
    probe_r = min(cap, max(eps_f - s0, 1e-300))
    while True:
        val = sm(probe_r)
        if val >= eps_f:
            hi = probe_r
            break
        # Safe Weyl advance plus modest geometric growth (1.25x) so narrow gaps are not vaulted
        lo = probe_r
        if probe_r >= cap:
            return float(cap)
        step_weyl = max(eps_f - val, 0.25 * probe_r)
        probe_r = min(cap, probe_r + step_weyl)
    for _ in range(int(iters)):
        mid = 0.5 * (lo + hi) if lo == 0.0 else float(np.sqrt(lo * hi))
        if sm(mid) < eps_f:
            lo = mid
        else:
            hi = mid
    return float(lo)


def pseudospectrum(A, zs, eps: float, N: int | None = None,
                   rmatvec: Callable | None = None, k: int = 96) -> np.ndarray:
    """Boolean mask of the ε-pseudospectrum  Λ_ε = { z : σ_min(A − zI) < eps }
    over an array of complex grid points zs."""
    from .._core._backend import _astype, _eye, _svdvals, _to, _xp
    if not eps > 0.0:
        raise InvalidArgument(f"eps must be positive; got {eps}")
    zs = np.asarray(zs)
    if not callable(A) and _xp(A) is not None:   # device matrix: batched SVD on its device
        M = _astype(A, _cdt(A)); n = M.shape[0]; I = _eye(n, M)
        zf = zs.ravel().astype(complex); out = np.empty(len(zf), bool)
        batch = max(1, min(len(zf), (1 << 28) // max(1, 16 * n * n)))
        for s0 in range(0, len(zf), batch):
            zb = _to(zf[s0:s0 + batch], M)
            out[s0:s0 + batch] = _svdvals(M[None] - zb[:, None, None] * I[None])[:, -1] < eps
        return out.reshape(zs.shape)
    if not callable(A):                 # dense: batched LAPACK over the grid
        M = np.asarray(A, complex); n = len(M); I = np.eye(n)
        zf = zs.ravel().astype(complex); out = np.empty(len(zf), bool)
        batch = max(1, min(len(zf), (1 << 28) // max(1, 16 * n * n)))
        for s0 in range(0, len(zf), batch):
            zb = zf[s0:s0 + batch]
            sig = np.linalg.svd(M[None] - zb[:, None, None] * I[None],
                                compute_uv=False)
            out[s0:s0 + batch] = sig[:, -1] < eps
        return out.reshape(zs.shape)
    return np.array([sigma_min(A, z, N=N, rmatvec=rmatvec, k=k) < eps
                     for z in zs.ravel()]).reshape(zs.shape)


def defect_jump(D_n, J, n: int) -> np.ndarray:
    """The exact defect-jump  D_{2n} = x_{2n} − x_{4n} = J^n (I + J^n) D_n
    for a linear stationary iteration x_{k+1} = J x_k + b (matrix J or matvec).
    Predicts the next-doubling defect without re-running the iteration.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or int(n) < 0:
        raise InvalidArgument(f"defect_jump: n must be a non-negative integer, got {n!r}")
    steps = int(n)
    mv = J if callable(J) else (lambda x, J=J: J @ x)
    y = np.asarray(D_n)
    for _ in range(steps):
        y = mv(y)
    z = y
    for _ in range(steps):
        z = mv(z)
    return y + z


def generator_read(P_n, P_2n, t: float, n: int, solver: str = "be") -> np.ndarray:
    """Read the GENERATOR term a one-step solver already computed and threw
    away: for backward Euler,  D_n = P_n − P_2n = (t²/4n)·A²e^{−tA}u₀ + O(n⁻²),
    so  G_n = (4n/t²)·D_n  is a first-order (O(n⁻¹)) estimate of the
    Koopman-generator observable A²e^{−tA}u₀ from two runs of an UNMODIFIED
    solver, treated as a black box.

    Family: defect.py owns D_n = P_n − P_2n; this is D_n's leading
    coefficient under the solver's defect expansion.

    Verified: defect D_n matches (t²/4n)·A²e^{−tA}u₀ to O(n⁻²) (hence G_n
    converges at O(n⁻¹), and one Richardson step 2·G_2n − G_n reaches O(n⁻²))
    on graph Laplacians, complex Hermitian, stiff κ=1e6, defective Jordan bands.

    Notes: the constant is SOLVER-SPECIFIC — this formula is for
    backward Euler ("be"); Crank–Nicolson deviates O(1) (measured rel. dev.
    ≈ 1.0) and is refused rather than approximated.  float32 snapshots sit
    at the noise floor (slope ≈ 0): use float64 runs.  The order check
    (does YOUR data follow n⁻²?) is one Richardson line away — see the
    stand examples/defect_spectroscopy.py.
    """
    if solver != "be":
        raise InvalidArgument(
            f"solver={solver!r}: the defect constant is solver-specific; this "
            "read is verified for backward Euler only (Crank–Nicolson deviates "
            "O(1), measured rel. dev. ~1.0)")
    if t == 0:
        raise InvalidArgument("generator_read needs t>0")
    D = np.asarray(P_n) - np.asarray(P_2n)
    return (4.0 * n / t ** 2) * D


def defect_phase(P_n, P_2n, t: float, n: int, P_4n=None, P_0=None) -> np.ndarray:
    """The COMPLEX mode eigenvalue λ(k) = λ_R(k) + i·λ_I(k) — damping AND
    dispersive frequency — from backward-Euler mode amplitudes in the caller's
    diagonalizing basis (e.g. FFT modes).

    The magnitude reads see |D_n| only; dividing the generator read by the
    fine state keeps the phase:
        (P̂_n − P̂_2n)/P̂_2n = (t²/4n)·λ² + O(n⁻²)   ⇒   λ = √((4n/t²)·D̂_n/P̂_2n).
    P_4n given → one Richardson step on λ² (2·G_2n − G_n), error O(n⁻²).

    The square root fixes λ only up to sign.  Default branch: Re λ ≥ 0 (a
    decaying e^{−tA}).  P_0 (the initial amplitudes û₀) given → the sign is
    taken from the propagated phase arg(P̂_2n/P̂_0) ≈ −t·λ_I instead, which
    also resolves PURELY dispersive modes (Re λ = 0, where the default branch
    cannot tell ±ω apart; valid while |t·λ_I| < π).
    Modes with |P̂_2n| below 1e-300 return 0.
    """
    if not t > 0:
        raise InvalidArgument("defect_phase needs t > 0")
    p1 = np.asarray(P_n, complex); p2 = np.asarray(P_2n, complex)
    ok = np.abs(p2) > 1e-300
    s2 = np.where(ok, p2, 1.0)
    lam2 = (4.0 * n / t ** 2) * (p1 - p2) / s2
    if P_4n is not None:
        p4 = np.asarray(P_4n, complex)
        s4 = np.where(np.abs(p4) > 1e-300, p4, 1.0)
        lam2 = 2.0 * (8.0 * n / t ** 2) * (p2 - p4) / s4 - lam2
    lam = np.sqrt(lam2)
    if P_0 is None:
        lam = np.where(lam.real < 0, -lam, lam)
    else:
        p0 = np.asarray(P_0, complex)
        ph = np.angle(p2 / np.where(np.abs(p0) > 1e-300, p0, 1.0))   # ≈ −t·λ_I
        wrap = lambda a: np.angle(np.exp(1j * a))
        flip = np.abs(wrap(ph + t * (-lam).imag)) < np.abs(wrap(ph + t * lam.imag))
        lam = np.where(flip, -lam, lam)
    return np.where(ok, lam, 0.0)


def generator_read_converged(P_n, P_2n, P_4n, t: float, n: int,
                             solver: str = "be") -> tuple[np.ndarray, float]:
    """`generator_read` with its own CONVERGENCE CHECK — the Richardson line
    the plain read tells you to write, written.

    Three resolutions give two independent generator reads:
        G_n  from (P_n,  P_2n)  at n,
        G_2n from (P_2n, P_4n)  at 2n,
    and their disagreement IS the truncation estimate.  Returns
    (G, rel_dev):
        G       — the finer read G_2n, Richardson-extrapolated one order
                  using the defect law's own O(1/n) leading correction:
                  G = 2·G_2n − G_n;
        rel_dev — ‖G_2n − G_n‖ / ‖G_2n‖, the convergence certificate: if
                  this is not small, the law's regime (smooth u₀, resolved
                  dynamics) does not hold yet and NO budget of algebra fixes
                  it — refine the solver instead.

    Same verified domain as `generator_read` (backward Euler; CN refused).
    """
    G_n = generator_read(P_n, P_2n, t, n, solver=solver)
    G_2n = generator_read(P_2n, P_4n, t, 2 * n, solver=solver)
    num = float(np.linalg.norm(np.asarray(G_2n) - np.asarray(G_n)))
    den = float(np.linalg.norm(np.asarray(G_2n)))
    rel_dev = num / den if den > 0 else np.inf
    return 2.0 * np.asarray(G_2n) - np.asarray(G_n), rel_dev


def defect_barycentres(power, bands, coords=None) -> tuple[np.ndarray, np.ndarray]:
    """COMPRESS each band of a defect power distribution to ONE coordinate —
    its energy barycentre (the BDS read).  One (location, amplitude) pair per
    band — that compression is exactly what survives noise where ratio
    estimators die.

    (Named `spectroscopy` before 2.0 — that name promised a spectrum it
    does not deliver; see CHANGELOG.md, 2.0.0.)

    `power`  : |D̂|² — the defect's energy in the caller's diagonalizing
               basis (resona does NOT choose your basis: you transform).
    `bands`  : list of index masks/arrays (the shells).
    `coords` : the mode coordinate per index (default: the index itself).
    Returns (kbar, signal): per band, the energy barycentre ⟨k⟩ and the
    band's total amplitude √Σpower.  The caller's one-liner
    ``lam = symbol[round(kbar)]`` recovers eigenvalues where a symbol
    lookup exists.

    Family: the defect's power spectrum is a measure; this is its per-band
    barycentre — a read on D_n.

    Verified: 35/35 PDE suite; the
    barycentre stays stable under 5% snapshot noise where the norm-RATIO
    estimator collapses at 1e-5.  Notes: integer rounding of ⟨k⟩
    costs ±1 bin when a band's energy splits between modes (λ error
    ~2Δk/k); ~5× the matvec cost of the ratio method; verified on
    band-decomposable (e.g. Fourier-diagonal) discretizations.
    """
    power = np.asarray(power, float)
    coords = np.arange(len(power), dtype=float) if coords is None \
        else np.asarray(coords, float)
    kbar, signal = [], []
    for b in bands:
        w = power[b]
        tot = float(w.sum())
        if tot <= 0.0:
            kbar.append(np.nan); signal.append(0.0); continue
        kbar.append(float((coords[b] * w).sum() / tot))
        signal.append(float(np.sqrt(tot)))
    return np.array(kbar), np.array(signal)

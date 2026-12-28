"""Block (operator-valued) subordination and the gap closing of the block free heat flow.

Model.  H = A + X, A = diag(A_1, …, A_b) block-diagonal Hermitian (block k of
size n_k, N = Σ n_k, w_k = n_k/N), X Hermitian Wigner-type with
Var(X_ij) = S_kl/N for i in block k, j in block l.  The block Stieltjes
transforms g_k(z) = (1/n_k) tr_k (z − H)⁻¹ solve the vector Dyson equation

    g_k = G_k(z − S[g]_k),   S[g]_k = Σ_l S_kl w_l g_l.

A uniform profile S ≡ σ² gives S[g] = σ²ḡ, ḡ = Σ_k w_k g_k = G_A(z − σ²ḡ):
the scalar Pastur equation of the whole spectrum, for any block sizes.

block_subordination.  The averaged map g ← ½(g + G(z − S[g])) started in the
lower half-plane is a strict contraction of the hyperbolic metric (Earle–
Hamilton), so it converges to the unique physical solution from any start.
The observed contraction factor, a Shiryaev–Roberts stall flag and the
recomputed residual max|g − G(z − S[g])|/|g| are returned per point.

block_caustic.  The flow adds the profile (t/σ̄²)·S, σ̄² = Σ_kl w_k S_kl w_l,
so t is the flow variance in the unit of ``free.caustic_time`` (Op²).  In
the subordinated coordinates u = x·1 − τ·W G(u), W = S·diag(w), τ = t/σ̄²,
the edges of the flowed spectrum are the folds of the real solution branch:

    u + τ W G(u) = x·1,   (I − τ W D(u)) ψ = 0,   ψᵀψ = 1,   D = diag(−G′_k(u_k)),

with ψ the Perron vector (the top eigenvalue of τWD reaches 1).  Each gap of
the spectrum is bounded by one smooth fold curve that rises from its two end
atoms at t = 0 and closes at the top, the cusp, where additionally
Σ_k w_k ψ_k³ G″_k(u_k) = 0.  A gap edge need not move monotonically: a point
of the gap can enter the spectrum and leave it again before the gap closes,
so the closing time is the top of the edge curve, not the latest first-entry
time of a point.  The curve is reached from the best fold of a coarse scan
(the real branch continued in t from 0 at fixed x), traced upward by
pseudo-arclength continuation, and its top polished by Newton's method on the
cusp system.  Gaps are pruned exactly: a gap is examined only when a lower
bound of its closing time (one stable read of the real branch) beats the best
closing found so far.  For a uniform profile the problem is the scalar one
and t_c is the exact Biane value of ``free.caustic_time``.
"""
from __future__ import annotations

import math

import numpy as np

from .._core._backend import _xp
from .._core._block_stieltjes import block_stieltjes, dyson_residual, variance_operator
from .._core._sr import SRStall
from .._core.errors import (BackendMismatch, DomainError, InvalidArgument, NonFiniteInput, NotHermitian,
                            ShapeError, UnsupportedType)
from . import _caustic
from ._records import BlockCausticResult, BlockCert, BlockSubordinationResult

__all__ = ["block_subordination", "block_caustic"]

_EPS = np.finfo(float).eps
_CHECK = 25                   # stall detector samples the residual every _CHECK iterations
_RING = 20                    # contraction factor = median of the last _RING step ratios


# ============================================================================ input parsing
def _host_array(x, what):
    if _xp(x) is not None:
        raise BackendMismatch(f"{what} must be host (numpy) data; move device tensors to numpy first")
    a = np.asarray(x)
    if a.dtype == object or a.dtype.kind not in "biufc":
        raise UnsupportedType(f"{what} must be numeric, got dtype {a.dtype}")
    return a


def _parse_blocks(A_blocks, raw=False):
    """Per-block atoms (real, ascending), unit-mass weights and block sizes n_k
    (and, with ``raw``, the weights as given: one per eigenvalue of a matrix block)."""
    if _xp(A_blocks) is not None:
        raise BackendMismatch("A_blocks must be host (numpy) data; move device tensors to numpy first")
    if isinstance(A_blocks, np.ndarray):
        raise ShapeError(f"A_blocks must be a list of blocks; an array of shape {A_blocks.shape} is "
                         "ambiguous (pass list(stack) for a stack of equal blocks)")
    if not isinstance(A_blocks, (list, tuple)):
        raise InvalidArgument("A_blocks must be a list of Hermitian matrices, eigenvalue arrays or Spectra")
    if len(A_blocks) == 0:
        raise ShapeError("A_blocks is empty")
    nodes, weights, sizes, raws = [], [], [], []
    for k, B in enumerate(A_blocks):
        if hasattr(B, "nodes") and hasattr(B, "weights"):
            lam = _host_array(B.nodes, f"block {k} nodes")
            p = _host_array(B.weights, f"block {k} weights")
            if np.iscomplexobj(lam):
                if np.any(np.imag(lam) != 0):
                    raise DomainError(f"block {k}: a Hermitian block has real spectral nodes")
                lam = lam.real
            lam, p = np.asarray(lam, float).ravel(), np.asarray(p, float).ravel()
            if lam.shape != p.shape or lam.size == 0:
                raise ShapeError(f"block {k}: nodes and weights must be non-empty and of equal length")
            if not (np.all(np.isfinite(lam)) and np.all(np.isfinite(p))):
                raise NonFiniteInput(f"block {k}: nodes and weights must be finite")
            if np.any(p < 0) or not (float(np.max(p)) > 0):
                raise InvalidArgument(f"block {k}: weights must be non-negative with positive mass")
            n_k = getattr(B, "n", None) or getattr(B, "N", None) or lam.size
        else:
            a = _host_array(B, f"block {k}")
            if a.ndim > 2:
                raise ShapeError(f"block {k} has shape {a.shape}: one block is a matrix or an eigenvalue "
                                 "array (a batched stack is not a block)")
            if a.size == 0:
                raise ShapeError(f"block {k} is empty")
            a = a.astype(np.complex128 if np.iscomplexobj(a) else np.float64, copy=False)
            if not np.all(np.isfinite(a)):
                raise NonFiniteInput(f"block {k} contains NaN or inf")
            if a.ndim == 2:
                if a.shape[0] != a.shape[1]:
                    raise ShapeError(f"block {k} must be square, got shape {a.shape}")
                b_max = float(np.max(np.abs(a)))
                if b_max > 0.0:
                    _, e2 = math.frexp(b_max)
                    a_s = (np.ldexp(a.real, -e2) + 1j * np.ldexp(a.imag, -e2)) if np.iscomplexobj(a) else np.ldexp(a, -e2)
                    nrm_s = float(np.linalg.norm(a_s))
                    defect = float(np.linalg.norm(a_s - a_s.conj().T)) / nrm_s
                    if defect > 8.0 * _EPS * math.sqrt(a.shape[0]):
                        raise NotHermitian(f"block {k} is not Hermitian (‖B − Bᴴ‖_F/‖B‖_F = {defect:.3g})")
                    if a.shape[0] > 1:
                        if 1e-140 <= b_max <= 1e140:
                            lam = np.linalg.eigvalsh(0.5 * a + 0.5 * a.conj().T)
                        else:
                            lam = np.ldexp(np.linalg.eigvalsh(0.5 * (a_s + a_s.conj().T)), e2)
                    else:
                        lam = np.real(a).ravel()
                else:
                    lam = np.zeros(a.shape[0], dtype=np.float64)
            else:
                if np.iscomplexobj(a) and np.any(np.imag(a) != 0):
                    raise DomainError(f"block {k}: eigenvalues of a Hermitian block are real")
                lam = np.real(a).ravel()
            lam = np.asarray(lam, float)
            p = np.ones(lam.size)
            n_k = lam.size
        o = np.argsort(lam, kind="stable")
        lam, p = lam[o], p[o]
        keep = p > 0
        nodes.append(lam[keep])
        pk = p[keep]
        pk_s = pk / float(np.max(pk))
        weights.append(pk_s / float(np.sum(pk_s)))
        raws.append(p[keep])
        sizes.append(float(n_k))
    if raw:
        return nodes, weights, np.asarray(sizes), raws
    return nodes, weights, np.asarray(sizes)


def _opt_positive(name, v):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise InvalidArgument(f"{name} must be a number > 0 or None, got {v!r}") from None
    if not (v > 0 and math.isfinite(v)):
        raise InvalidArgument(f"{name} must be a finite number > 0 or None, got {v}")
    return v


def _unit_interval(name, v, default):
    if v is None:
        return default
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise InvalidArgument(f"{name} must be a number in (0, 1) or None, got {v!r}") from None
    if not 0.0 < v < 1.0:
        raise InvalidArgument(f"{name} must lie in (0, 1), got {v}")
    return v


# ============================================================================ block subordination
def block_subordination(A_blocks, zs, *, variance_profile, rtol=None, iters=2000) -> BlockSubordinationResult:
    """Block Stieltjes transforms of A + X with a block variance profile.

    block_subordination(A_blocks, zs, *, variance_profile, rtol=None, iters=2000)
        -> BlockSubordinationResult

    ``A_blocks``: list of b Hermitian matrices, eigenvalue arrays or Spectra
    (block k of size n_k; a Spectrum's ``n`` is its size, else its node
    count).  ``variance_profile``: real symmetric b×b, entries ≥ 0,
    S_kl = N·Var(X_ij) for i in block k, j in block l (unit Op²).  ``zs``:
    complex points with Im z > 0.  Solves g_k = G_k(z − S[g]_k),
    S[g]_k = Σ_l S_kl (n_l/N) g_l, by the averaged iteration
    g ← ½(g + G(z − S[g])), a contraction of the hyperbolic metric of the
    lower half-plane; stops when the relative step drops below ``rtol``
    (default 1e-12), after ``iters`` iterations, or when the Shiryaev–Roberts
    detector sees no 1 % progress of the residual (sampled every 25 steps).

    Returns G (b × len(zs)), the density −Im Σ_k w_k g_k/π and a ``BlockCert``
    per point (recomputed residual, contraction factor, stall flag,
    iterations).  A uniform profile S ≡ σ² reproduces the scalar
    ``pastur_subordination`` of the whole spectrum for any block sizes.

    Laws: A → αA, S → α²S, z → αz gives g → g/α; permuting the blocks (and S
    accordingly) permutes G.
    Errors: a non-Hermitian block → NotHermitian; a negative or asymmetric
    profile → DomainError; Im z ≤ 0, rtol ∉ (0, 1) or iters < 1 →
    InvalidArgument; device tensors → BackendMismatch; a stacked array of
    blocks or a mis-shaped profile → ShapeError."""
    rtol = _unit_interval("rtol", rtol, 1e-12)
    if isinstance(iters, bool) or int(iters) != iters or iters < 1:
        raise InvalidArgument(f"iters must be an integer >= 1, got {iters!r}")
    iters = int(iters)
    nodes, weights, sizes = _parse_blocks(A_blocks)
    W = variance_operator(_host_array(variance_profile, "variance_profile"), sizes)
    z = _host_array(zs, "zs")
    if z.ndim > 1:
        raise ShapeError(f"zs must be a scalar or a 1-D array, got shape {z.shape}")
    z = np.atleast_1d(z).astype(complex)
    if not np.all(np.isfinite(z)):
        raise NonFiniteInput("zs must be finite")
    if np.any(z.imag <= 0):
        raise InvalidArgument("every z must lie in the upper half-plane (Im z > 0)")
    G, its, stalled, conv, contr = _solve_block(nodes, weights, W, z, rtol, iters)
    resid = dyson_residual(nodes, weights, W, z, G) if z.size else np.zeros(0)
    wts = sizes / sizes.sum()
    density = -(wts @ G).imag / math.pi
    cert = BlockCert(residual=resid, contraction=contr, stalled=stalled, iterations=its, converged=conv,
                     herglotz=np.all(G.imag <= 0, axis=0), rtol=rtol)
    return BlockSubordinationResult(G=G, density=density, zs=z, block_weights=wts, cert=cert)


def _solve_block(nodes, weights, W, z, rtol, iters):
    """Averaged Dyson iteration on all points at once (converged points freeze)."""
    b, m = len(nodes), z.size
    G = np.empty((b, m), complex)
    its = np.full(m, iters, int)
    stalled = np.zeros(m, bool)
    conv = np.zeros(m, bool)
    contr = np.full(m, np.nan)
    idx = np.arange(m)
    za = z.copy()
    ga = np.broadcast_to(1.0 / z, (b, m)).copy()
    ring = np.full((_RING, m), np.nan)
    prev_d = np.full(m, np.nan)
    det = SRStall(shape=(m,))

    def freeze(sel, it):
        G[:, idx[sel]] = ga[:, sel]
        its[idx[sel]] = it
        with np.errstate(all="ignore"):
            r = ring[:, sel]
            ok = np.isfinite(r)
            contr[idx[sel]] = [float(np.median(r[ok[:, j], j])) if ok[:, j].any() else np.nan
                               for j in range(r.shape[1])]

    for it in range(1, iters + 1):
        if idx.size == 0:
            break
        F = block_stieltjes(nodes, weights, za[None, :] - W @ ga)
        gn = 0.5 * (ga + F)
        step = np.abs(gn - ga)
        with np.errstate(divide="ignore", invalid="ignore"):
            hyp = np.max(step / np.sqrt(np.abs(gn.imag * ga.imag)), axis=0)
            hyp = np.where((gn.imag < 0).all(axis=0) & (ga.imag < 0).all(axis=0), hyp, np.nan)
            ring[it % _RING] = np.where(prev_d > 0, hyp / prev_d, np.nan)
        prev_d = hyp
        res = np.max(step, axis=0) / np.maximum(np.max(np.abs(gn), axis=0), np.finfo(float).tiny)
        ga = gn
        done = res <= rtol
        stop = done.copy()
        if it % _CHECK == 0:
            alarm = det.observe(res)
            stall = alarm & ~done
            stalled[idx[stall]] = True
            stop |= stall
        if stop.any():
            conv[idx[done]] = True
            freeze(stop, it)
            keep = ~stop
            idx, za, ga, ring, prev_d = idx[keep], za[keep], ga[:, keep], ring[:, keep], prev_d[keep]
            det.select(keep)
    if idx.size:
        freeze(np.ones(idx.size, bool), iters)
    return G, its, stalled, conv, contr


# ============================================================================ block caustic: local problem
class _Local:
    """The flow equation of one gap in local coordinates.

    Atoms are shifted by the gap centre c and divided by the gap width δ, the
    profile is divided by σ̄²: û + τ Ŵ Ĝ(û) = x̂, τ = t/δ².  Every quantity
    of the gap is then of order one."""

    def __init__(self, nodes, weights, wts, S_unit, c, delta):
        self.c, self.delta = c, delta
        self.lam = [(x - c) / delta for x in nodes]
        self.p = weights
        self.w = wts
        self.S = S_unit
        self.W = S_unit * wts[None, :]
        self.b = len(nodes)
        self.allam = np.concatenate(self.lam)
        self.allp = np.concatenate(self.p)
        self.blk = np.repeat(np.arange(self.b), [x.size for x in self.lam])
        self.starts = np.concatenate([[0], np.cumsum([x.size for x in self.lam])[:-1]])
        self.coef = [(-1.0) ** k * math.factorial(k) for k in range(5)]
        # per-block bracket (nearest block atoms on each side of the gap)
        lo, hi = [], []
        for x in self.lam:
            left = x[x <= -0.5 + 1e-9]
            right = x[x >= 0.5 - 1e-9]
            lo.append(left.max() if left.size else -np.inf)
            hi.append(right.min() if right.size else np.inf)
        self.lo, self.hi = np.array(lo), np.array(hi)

    def derivs(self, u, n=3):
        """[G, G′, …, G^(n)] of every block at u (shape (b,) or (b, m)), one pass over the atoms."""
        u = np.asarray(u)
        lam = self.allam if u.ndim == 1 else self.allam[:, None]
        p = self.allp if u.ndim == 1 else self.allp[:, None]
        inv = 1.0 / (u[self.blk] - lam)
        term = p * inv
        out = []
        for k in range(n + 1):
            out.append(self.coef[k] * np.add.reduceat(term, self.starts, axis=0))
            if k < n:
                term = term * inv
        return out

    def inside(self, u):
        return bool(np.all(np.isfinite(u)) and np.all(u > self.lo) and np.all(u < self.hi))

    def rho(self, tau, u):
        D = -self.derivs(u, 1)[1]
        q = np.sqrt(np.maximum(self.w * D, 0.0))
        K = q[:, None] * self.S * q[None, :]
        return tau * float(np.linalg.eigvalsh(K)[-1])

    def perron(self, u):
        D = -self.derivs(u, 1)[1]
        q = np.sqrt(np.maximum(self.w * D, 0.0))
        K = q[:, None] * self.S * q[None, :]
        ev, V = np.linalg.eigh(K)
        v = np.abs(V[:, -1])
        psi = v / np.where(q > 0, q, 1.0)
        return psi / np.linalg.norm(psi), float(ev[-1])

    # fold system F(y), y = (u, ψ, τ, x) ∈ R^{2b+2}; F ∈ R^{2b+1}; cusp adds one equation
    def system(self, y, cusp=False):
        b = self.b
        u, psi, tau, x = y[:b], y[b:2 * b], y[2 * b], y[2 * b + 1]
        G0, G1, G2, G3 = self.derivs(u)
        D, Dp = -G1, -G2
        W = self.W
        I = np.eye(b)
        A = I - tau * W * D[None, :]
        R = np.concatenate([u + tau * (W @ G0) - x, psi - tau * (W @ (D * psi)), [psi @ psi - 1.0]])
        J = np.zeros((2 * b + 1 + int(cusp), 2 * b + 2))
        J[:b, :b] = A
        J[:b, 2 * b] = W @ G0
        J[:b, 2 * b + 1] = -1.0
        J[b:2 * b, :b] = -tau * W * (Dp * psi)[None, :]
        J[b:2 * b, b:2 * b] = A
        J[b:2 * b, 2 * b] = -(W @ (D * psi))
        J[2 * b, b:2 * b] = 2.0 * psi
        if cusp:
            R = np.concatenate([R, [np.sum(self.w * psi ** 3 * G2)]])
            J[2 * b + 1, :b] = self.w * psi ** 3 * G3
            J[2 * b + 1, b:2 * b] = 3.0 * self.w * psi ** 2 * G2
        return R, J


def _settled(step, prev, ref):
    """Newton has converged: the step is at rounding level, or small and no longer shrinking."""
    tol = 1.0 + ref
    return step <= 1e-13 * tol or (step <= 1e-9 * tol and step >= 0.5 * prev)


def _newton_branch(L, x, tau, u, iters=40):
    """Real branch u of u + τ W G(u) = x·1 near u (None when Newton fails or leaves the brackets)."""
    I = np.eye(L.b)
    prev = math.inf
    for _ in range(iters):
        G0, G1 = L.derivs(u, 1)
        F = u + tau * (L.W @ G0) - x
        try:
            du = np.linalg.solve(I + tau * L.W * G1[None, :], -F)
        except np.linalg.LinAlgError:
            return None
        u = u + du
        if not L.inside(u):
            return None
        st = float(np.max(np.abs(du)))
        if _settled(st, prev, float(np.max(np.abs(u)))):
            return u
        prev = st
    return None


def _fold_at(L, x, rho_stop=0.995, tau_inf=1e14):
    """t*(x) in local units: continue the real branch from τ = 0 until ρ(τ W D) reaches
    ``rho_stop``, then converge onto the fold with Newton's method on the extended system
    (u, ψ, τ) at fixed x.  Returns (τ*, y) with y the fold point (u, ψ, τ*, x), or (inf, None)."""
    b = L.b
    if not (np.all(x > L.lo) and np.all(x < L.hi)):
        return math.inf, None
    u = np.full(b, float(x))
    dmin = float(np.min(np.minimum(x - L.lo, L.hi - x)))
    tau, step, hi = 0.0, 1e-3 * dmin * dmin, math.inf
    for _ in range(600):
        tn = tau + step
        # predictor along du/dτ = −(I − τWD)⁻¹ W G(u)
        G0, G1 = L.derivs(u, 1)
        try:
            du = -np.linalg.solve(np.eye(b) + tau * L.W * G1[None, :], L.W @ G0)
            up = u + step * du
        except np.linalg.LinAlgError:
            up = u
        if not L.inside(up):
            up = u
        un = _newton_branch(L, x, tn, up)
        if un is not None and L.rho(tn, un) < rho_stop:
            tau, u = tn, un
            if tau > tau_inf:
                return math.inf, None
            step = step * 2.0 if hi == math.inf else 0.5 * (hi - tau)
        else:
            hi = tn
            step = 0.5 * (hi - tau)
        if hi < math.inf and hi - tau <= 1e-4 * tau:
            break
    if tau == 0.0:
        return math.inf, None
    psi, _ = L.perron(u)
    y = np.concatenate([u, psi, [tau, x]])
    y_ok = None
    prev = math.inf
    for _ in range(50):
        R, J = L.system(y)
        Js = np.delete(J, 2 * b + 1, axis=1)            # x fixed
        try:
            dy = np.linalg.solve(Js, -R)
        except np.linalg.LinAlgError:
            break
        y[:2 * b + 1] += dy
        if not L.inside(y[:b]) or not np.isfinite(y).all():
            break
        st = float(np.max(np.abs(dy)))
        if _settled(st, prev, float(np.max(np.abs(y)))):
            y_ok = y
            break
        prev = st
    if y_ok is not None:
        R, _ = L.system(y_ok)
        t_f = float(y_ok[2 * b])
        if np.max(np.abs(R)) <= 1e-10 and tau * (1 - 1e-12) <= t_f <= tau * 1.05:
            if y_ok[b:2 * b].sum() < 0:
                y_ok[b:2 * b] *= -1
            return t_f, y_ok
    # the extended Newton left the bracket: keep the safe lower value
    return tau, np.concatenate([u, psi, [tau, x]])


def _null(J):
    v = np.linalg.svd(J)[2][-1]
    return v / np.linalg.norm(v)


def _correct(L, y_pred, tan, cusp=False, fix=None, iters=15):
    """Newton on the fold (or cusp) system; the extra row is the arclength plane
    tanᵀ(y − y_pred) = 0, or the pinned coordinate ``fix = (index, value)``."""
    y = y_pred.copy()
    b = L.b
    prev = math.inf
    for _ in range(iters):
        R, J = L.system(y, cusp=cusp)
        if fix is not None:
            i, v = fix
            R = np.concatenate([R, [y[i] - v]])
            row = np.zeros(2 * b + 2)
            row[i] = 1.0
            J = np.vstack([J, row])
        elif not cusp:
            R = np.concatenate([R, [tan @ (y - y_pred)]])
            J = np.vstack([J, tan])
        try:
            dy = np.linalg.solve(J, -R)
        except np.linalg.LinAlgError:
            return None
        y = y + dy
        if not np.isfinite(y).all() or not L.inside(y[:b]):
            return None
        st = float(np.max(np.abs(dy)))
        if _settled(st, prev, float(np.max(np.abs(y)))):
            R, _ = L.system(y, cusp=cusp)
            return y if np.max(np.abs(R)) <= 1e-10 else None
        prev = st
    R, _ = L.system(y, cusp=cusp)
    return y if np.max(np.abs(R)) <= 1e-11 else None


def _trace(L, y, tan, stop, h=0.02, h_max=0.25, max_steps=4000):
    """Pseudo-arclength continuation of the fold curve from y along ``tan``.

    ``stop(y_old, y_new, t_old, t_new)`` returns a result to end the trace or None.
    Returns that result, or None when the curve is lost."""
    b = L.b
    for _ in range(max_steps):
        yn = _correct(L, y + h * tan, tan)
        if yn is None or yn[b:2 * b] @ y[b:2 * b] <= 0:
            h *= 0.5
            if h < 1e-12:
                return None
            continue
        _, J = L.system(yn)
        tn = _null(J)
        if tn @ tan < 0:
            tn = -tn
        out = stop(y, yn, tan, tn)
        if out is not None:
            return out
        y, tan = yn, tn
        h = min(h * 1.5, h_max)
    return None


def _cusp_from(L, y_fold):
    """Trace the fold curve upward in τ from a fold point and polish the cusp
    (the maximum of τ along the curve).  Returns the cusp point or None."""
    b = L.b
    _, J = L.system(y_fold)
    tan = _null(J)
    if tan[2 * b] < 0:
        tan = -tan

    def stop(y0, y1, t0, t1):
        if t1[2 * b] > 0:
            return None
        # τ peaked between y0 and y1: secant on the τ-component of the tangent
        f = t0[2 * b] / (t0[2 * b] - t1[2 * b])
        return y0 + f * (y1 - y0)

    yg = y_fold if abs(tan[2 * b]) < 1e-12 else _trace(L, y_fold, tan, stop)
    if yg is None:
        return None
    return _correct(L, yg, None, cusp=True, iters=30)


def _edge_from_cusp(L, y_c, tau_q):
    """Gap edges at τ_q: trace the fold curve down from the cusp on both sides and
    pin τ = τ_q.  Returns (x_left, x_right) in local units, or None."""
    b = L.b
    _, J = L.system(y_c)
    tan0 = _null(J)
    xs = []
    for sgn in (1.0, -1.0):
        def stop(y0, y1, t0, t1):
            if y1[2 * b] > tau_q:
                return None
            f = (y0[2 * b] - tau_q) / (y0[2 * b] - y1[2 * b])
            return _correct(L, y0 + f * (y1 - y0), None, fix=(2 * b, tau_q))
        if y_c[2 * b] <= tau_q:
            xs.append(float(y_c[2 * b + 1]))
            continue
        y_e = _trace(L, y_c, sgn * tan0, stop, h=1e-3)
        if y_e is None:
            return None
        xs.append(float(y_e[2 * b + 1]))
    return min(xs), max(xs)


def _golden_fold(L, a, c, tol=1e-9):
    """Golden-section maximum of t*(x) on [a, c] (fallback when the trace is lost)."""
    gr = (math.sqrt(5) - 1) / 2
    f = lambda x: _fold_at(L, x)                         # noqa: E731
    x1, x2 = c - gr * (c - a), a + gr * (c - a)
    f1, f2 = f(x1), f(x2)
    while c - a > tol:
        if f1[0] > f2[0]:
            c, x2, f2 = x2, x1, f1
            x1 = c - gr * (c - a)
            f1 = f(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + gr * (c - a)
            f2 = f(x2)
    return f1 if f1[0] > f2[0] else f2


def _proxy(L):
    """Starting abscissa: the minimiser of Σ_k w_k Σ_i p_ki/(x − λ_ki)² in the gap."""
    lo, hi = -0.5, 0.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s = sum(wk * np.sum(p / (mid - lam) ** 3) for wk, p, lam in zip(L.w, L.p, L.lam))
        if s > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _physical(L, y, tau_floor):
    """A cusp point is accepted when it solves the cusp system inside the gap, its null
    vector is the Perron vector (top eigenvalue of τWD equal to 1, ψ ≥ 0) and τ is not
    below a fold already read in the gap."""
    if y is None:
        return False
    b = L.b
    u, psi, tau, x = y[:b], y[b:2 * b], y[2 * b], y[2 * b + 1]
    if not (-0.5 < x < 0.5 and tau >= tau_floor * (1 - 1e-9) and L.inside(u)):
        return False
    if np.any(psi < -1e-9 * np.max(np.abs(psi))):
        return False
    return abs(L.rho(tau, u) - 1.0) <= 1e-8


def _gap_max(L, grid=6):
    """Closing time τ_c of one gap (local units) and its cusp point."""
    xs = np.unique(np.concatenate([np.linspace(-0.5, 0.5, grid + 2)[1:-1], [_proxy(L)]]))
    folds = [_fold_at(L, x) for x in xs]
    taus = np.array([f[0] for f in folds])
    if not np.isfinite(taus).any():
        return math.inf, None
    j = int(np.argmax(np.where(np.isfinite(taus), taus, -np.inf)))
    if np.isinf(taus).any():
        return math.inf, None                             # part of the gap never closes
    y_c = _cusp_from(L, folds[j][1]) if folds[j][1] is not None else None
    ok = _physical(L, y_c, taus[j])
    if not ok:
        a = xs[max(j - 1, 0)] if j > 0 else -0.5 + 1e-6
        c = xs[j + 1] if j + 1 < len(xs) else 0.5 - 1e-6
        tg, yg = _golden_fold(L, a, c)
        y_c = _cusp_from(L, yg) if yg is not None else None
        ok = _physical(L, y_c, tg * (1 - 1e-6))
        if not ok:
            return tg, yg
    return float(y_c[2 * L.b]), y_c


def _density_real(L, xs, tau, eta_final=1e-13):
    """ρ(x) of the flowed spectrum at real points x (local units): Newton's method on
    the complex vector equation g = G(z − τWg), continued in η = Im z from 1 down to
    ``eta_final``, all points at once."""
    b = L.b
    xs = np.asarray(xs, float)
    g = np.broadcast_to(1.0 / (xs + 1j), (b, xs.size)).astype(complex)
    I = np.eye(b)
    for eta in np.geomspace(1.0, eta_final, 40):
        z = xs + 1j * eta
        for _ in range(60):
            u = z[None, :] - tau * (L.W @ g)
            G0, G1 = L.derivs(u, 1)
            F = g - G0
            J = I[None, :, :] + tau * (G1.T[:, :, None] * L.W[None, :, :])
            dg = np.linalg.solve(J, -F.T[:, :, None])[:, :, 0].T
            g = g + dg
            g = np.where(g.imag > 0, g.real - 1j * np.abs(g.imag), g)
            if np.max(np.abs(dg)) < 1e-15 * np.max(np.abs(g)):
                break
    return -(L.w @ g).imag / math.pi


def _edge_exponent(L, x_edge, tau, side, width):
    deltas = width * np.geomspace(1e-7, 1e-4, 8)
    rho = _density_real(L, x_edge + side * deltas, tau)
    ok = rho > 0
    if ok.sum() < 3:
        return None
    return float(np.polyfit(np.log(deltas[ok]), np.log(rho[ok]), 1)[0])


# ============================================================================ block caustic: driver
def _union_gaps(nodes, weights, wts, raws=None, sizes=None):
    """Merged atoms and genuine gaps of the whole spectrum Σ_k w_k μ_k.  With the raw
    block weights, an atom of a matrix block weighs exactly 1/N (as in the spectral
    measure of the full matrix)."""
    lam = np.concatenate(nodes)
    if raws is not None:
        w = np.concatenate([r * (n / r.sum()) for r, n in zip(raws, sizes)]) / sizes.sum()
    else:
        w = np.concatenate([wk * p for wk, p in zip(wts, weights)])
    return _caustic.genuine_gaps(None, lam, w)


def _scalar_cusp(lam, w, cand):
    """Gap index and Biane point u* of the first closing gap of the merged measure."""
    s = _caustic._roots_chunked(lam, w, cand)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        d = (lam[cand, None] - lam[None, :]) + s[:, None]
        t = w.sum() / (w / (d * d)).sum(axis=1)
    j = int(np.argmin(t))
    return j, float(lam[cand[j]] + s[j])


def block_caustic(A_blocks, variance_profile, *, t=None, t_max=None, cusp_rtol=None) -> BlockCausticResult:
    """First gap closing of the block free heat flow and the type of the closing edge.

    block_caustic(A_blocks, variance_profile, *, t=None, t_max=None, cusp_rtol=None)
        -> BlockCausticResult

    The flow adds to A = diag(A_1, …, A_b) a Wigner-type matrix with profile
    (t/σ̄²)·S, σ̄² = Σ_kl w_k S_kl w_l, w_k = n_k/N; t is the flow variance
    (unit Op², the unit of ``free.caustic_time``).  ``t_c`` is the earliest
    time a gap of the spectrum closes: the top of the gap's edge curve (the
    folds of the real branch of u = x·1 − (t/σ̄²)·W G(u)), reached by tracing
    the curve upward from the best fold of a coarse scan and polished by
    Newton's method on the cusp system u + τWG(u) = x·1, (I − τWD)ψ = 0,
    |ψ| = 1, Σ_k w_k ψ_k³ G″_k(u_k) = 0.  For a uniform profile S ≡ σ² the
    result is exactly ``free.caustic_time`` of the whole spectrum.

    ``t`` (Op², default t_c) is the flow variance at which the closing edge is
    classified: 'gapless' when the gap has already closed (t > t_c(1 +
    cusp_rtol)) or the spectrum has no gap, 'cusp' when t ≥ t_c(1 − cusp_rtol)
    or the gap at t(1 − cusp_rtol) is below √cusp_rtol of the spectral scale,
    'fold' otherwise.  ``t_max`` (Op²) is the horizon: a first closing beyond
    it gives t_c = inf and kind 'beyond_horizon' (as does a gap that never
    closes).  ``cusp_rtol`` defaults to 1e-6.  The local density exponent at
    the classified edge (≈ 1/2 fold, ≈ 1/3 cusp) is reported as a diagnostic.

    A block with a zero row of S (a frozen block: it gets no noise and, S being
    symmetric, passes none on) keeps its atoms fixed.  The other blocks flow on
    their own, and a gap also closes when an edge of their spectrum first
    reaches a frozen atom a: then x_star = a, ``residual`` is that of the fold
    system u + τWG(u) = x·1, (I − τWD)ψ = 0, |ψ| = 1 at x = a, and the kind up
    to t_c is 'fold' (a square-root edge meets the atom).  When the cusp of
    the flowing blocks falls on a frozen atom the kind is 'cusp' as usual.

    Laws: A → αA, S → α²S gives t_c → α²t_c; A → A + cI leaves t_c unchanged.
    Errors: a non-Hermitian block → NotHermitian; a negative or asymmetric
    profile → DomainError; bad t, t_max or cusp_rtol → InvalidArgument;
    device tensors → BackendMismatch."""
    t = _opt_positive("t", t)
    t_max = _opt_positive("t_max", t_max)
    cusp_rtol = _unit_interval("cusp_rtol", cusp_rtol, 1e-6)
    nodes, weights, sizes, raws = _parse_blocks(A_blocks, raw=True)
    S_raw = _host_array(variance_profile, "variance_profile")
    W = variance_operator(S_raw, sizes)
    S = np.asarray(np.real(S_raw), float)
    wts = sizes / sizes.sum()
    sbar2 = float(wts @ S @ wts)
    lam_u, w_u, cand = _union_gaps(nodes, weights, wts, raws, sizes)
    scale = float(lam_u.max() - lam_u.min()) if lam_u.size else 0.0
    base = dict(sigma_bar2=sbar2, scale=scale)
    if cand.size == 0:
        return BlockCausticResult(math.inf, "gapless", t=t, **base)
    if not sbar2 > 0:
        return BlockCausticResult(math.inf, "beyond_horizon", t=t, **base)
    S_unit = S / sbar2
    uniform = bool(np.all(S == S.flat[0]))
    frozen = _frozen_blocks(S)
    atom = None
    if uniform:
        tc = float(_caustic.caustic_time_exact(lam_u, w_u, cand))
        j, u_star = _scalar_cusp(lam_u, w_u, cand)
        r = int(cand[j])
        L = _Local([lam_u], [w_u / w_u.sum()], np.ones(1), np.ones((1, 1)), 0.5 * (lam_u[r] + lam_u[r + 1]),
                   float(lam_u[r + 1] - lam_u[r]))
        uh = (u_star - L.c) / L.delta
        tau_c = tc / L.delta ** 2
        G0 = float(L.derivs(np.array([uh]), 0)[0][0])
        y_c = np.array([uh, 1.0, tau_c, uh + tau_c * G0])
        resid = float(np.max(np.abs(L.system(y_c, cusp=True)[0])))
    elif frozen.any():
        tc, L, y_c, resid, atom = _caustic_with_frozen(nodes, weights, wts, S_unit, frozen, t_max)
    else:
        tc, L, y_c, resid = _general_caustic(nodes, weights, wts, S_unit, lam_u, cand, t_max)
    if not math.isfinite(tc):
        return BlockCausticResult(math.inf, "beyond_horizon", t=t, **base)
    if t_max is not None and tc > t_max:
        return BlockCausticResult(math.inf, "beyond_horizon", t=t, **base)
    tq = tc if t is None else t
    b = L.b
    x_star = float(L.c + L.delta * y_c[2 * b + 1]) if y_c is not None else None
    if atom is not None:
        x_star = atom[0]
    base.update(residual=resid, x_star=x_star)
    if tq > tc * (1 + cusp_rtol):
        return BlockCausticResult(tc, "gapless", t=tq, gap_width=0.0, **base)
    tq2 = min(tq, tc * (1 - cusp_rtol))
    if atom is not None and atom[1] == "collision":
        return _collision_result(L, y_c, atom[0], tc, tq, tq2, scale, base)
    edges_loc = _edge_from_cusp(L, y_c, tq2 / L.delta ** 2) if y_c is not None else None
    if edges_loc is None:
        gw, edges = None, None
    else:
        gw = (edges_loc[1] - edges_loc[0]) * L.delta / scale
        edges = (float(L.c + L.delta * edges_loc[0]), float(L.c + L.delta * edges_loc[1]))
    cusp = tq >= tc * (1 - cusp_rtol) or (gw is not None and gw <= math.sqrt(cusp_rtol))
    kind = "cusp" if cusp else "fold"
    expo = None
    if y_c is not None:
        if kind == "cusp":
            expo = _edge_exponent(L, y_c[2 * b + 1], y_c[2 * b], +1, 1.0)
        elif edges_loc is not None:
            expo = _edge_exponent(L, edges_loc[1], tq2 / L.delta ** 2, +1, edges_loc[1] - edges_loc[0])
    return BlockCausticResult(tc, kind, t=tq, gap_width=gw, edges=edges, edge_exponent=expo, **base)


def _lower_bounds(nodes, weights, wts, S_unit, lam_u, cand, chunk=256):
    """A lower bound of the closing time of every gap (Op² over σ̄²-normalised S): the
    real branch at the gap's proxy abscissa continued in τ, all gaps at once, stopped
    on the stable side of the fold (ρ < 0.995).  Any such τ keeps x outside the
    support, so τ·δ² ≤ the gap's closing time."""
    out = np.empty(cand.size)
    for i in range(0, cand.size, chunk):
        out[i:i + chunk] = _lower_bounds_chunk(nodes, weights, wts, S_unit, lam_u, cand[i:i + chunk])
    return out


def _lower_bounds_chunk(nodes, weights, wts, S_unit, lam_u, cand, rho_stop=0.995, tau_inf=1e14):
    b = len(nodes)
    allam, allp = np.concatenate(nodes), np.concatenate(weights)
    blk = np.repeat(np.arange(b), [x.size for x in nodes])
    starts = np.concatenate([[0], np.cumsum([x.size for x in nodes])[:-1]])
    c = 0.5 * (lam_u[cand] + lam_u[cand + 1])
    delta = lam_u[cand + 1] - lam_u[cand]
    Lam = (allam[None, :] - c[:, None]) / delta[:, None]                # (g, M) local atoms
    ng = cand.size
    lo = np.full((ng, b), -np.inf)
    hi_b = np.full((ng, b), np.inf)
    for k in range(b):
        Lk = Lam[:, blk == k]
        lo[:, k] = np.where(Lk <= -0.5 + 1e-9, Lk, -np.inf).max(axis=1)
        hi_b[:, k] = np.where(Lk >= 0.5 - 1e-9, Lk, np.inf).min(axis=1)
    W = S_unit * wts[None, :]
    P = (allp * wts[blk])[None, :]

    def derivs(u, Lsub, n):                                             # u (g, b) → list of (g, b)
        inv = 1.0 / (u[:, blk] - Lsub)
        term = allp[None, :] * inv
        res = []
        for k in range(n + 1):
            res.append((-1.0) ** k * math.factorial(k) * np.add.reduceat(term, starts, axis=1))
            term = term * inv
        return res

    # proxy abscissa: minimiser of Σ_k w_k Σ_i p_ki/(x − λ)² in each gap (bisection, all gaps)
    a, z = np.full(ng, -0.5), np.full(ng, 0.5)
    for _ in range(60):
        m = 0.5 * (a + z)
        sgn = (P / (m[:, None] - Lam) ** 3).sum(axis=1) > 0
        a, z = np.where(sgn, m, a), np.where(sgn, z, m)
    x = 0.5 * (a + z)
    u = np.repeat(x[:, None], b, axis=1)
    dmin = np.minimum(x[:, None] - lo, hi_b - x[:, None]).min(axis=1)
    tau = np.zeros(ng)
    step = 1e-3 * dmin * dmin
    hi = np.full(ng, np.inf)
    active = np.ones(ng, bool)
    I = np.eye(b)
    for _ in range(300):
        ia = np.nonzero(active)[0]
        if ia.size == 0:
            break
        Lam_a = Lam[ia]
        tn = tau[ia] + step[ia]
        ua = u[ia].copy()
        ok = np.ones(ia.size, bool)
        conv = np.zeros(ia.size, bool)
        prev = np.full(ia.size, np.inf)
        for _ in range(30):
            G0, G1 = derivs(ua, Lam_a, 1)
            F = ua + tn[:, None] * (G0 @ W.T) - x[ia, None]
            J = I[None] + tn[:, None, None] * W[None] * G1[:, None, :]
            with np.errstate(all="ignore"):
                try:
                    du = np.linalg.solve(J, -F[:, :, None])[:, :, 0]
                except np.linalg.LinAlgError:
                    du = np.full_like(ua, np.nan)
            du[conv] = 0.0
            ua = ua + du
            bad = ~np.isfinite(ua).all(axis=1) | (ua <= lo[ia]).any(axis=1) | (ua >= hi_b[ia]).any(axis=1)
            ok &= ~bad
            ua[bad] = u[ia][bad]
            st = np.abs(du).max(axis=1)
            ref = 1.0 + np.abs(ua).max(axis=1)
            conv |= ok & ((st <= 1e-13 * ref) | ((st <= 1e-9 * ref) & (st >= 0.5 * prev)))
            prev = np.where(conv, prev, st)
            if np.all(conv | ~ok):
                break
        ok &= conv
        G1 = derivs(ua, Lam_a, 1)[1]
        q = np.sqrt(np.maximum(wts[None, :] * -G1, 0.0))
        K = q[:, :, None] * S_unit[None] * q[:, None, :]
        rho = tn * np.linalg.eigvalsh(K)[:, -1]
        acc = ok & (rho < rho_stop)
        ja, jr = ia[acc], ia[~acc]
        tau[ja], u[ja] = tn[acc], ua[acc]
        hi[jr] = tn[~acc]
        grow = np.isinf(hi[ia])
        step[ia] = np.where(grow, 2.0 * step[ia], 0.5 * (hi[ia] - tau[ia]))
        fin = (np.isfinite(hi[ia]) & (hi[ia] - tau[ia] <= 1e-2 * tau[ia]) & (tau[ia] > 0)) | (tau[ia] > tau_inf)
        active[ia[fin]] = False
    tau = np.where(tau > tau_inf, np.inf, tau)
    return tau * delta * delta


def _general_caustic(nodes, weights, wts, S_unit, lam_u, cand, t_max):
    """min over gaps of the gap closing time, with exact pruning: a gap is refined
    only if a lower bound of its closing time beats the best value found so far."""
    lbs = _lower_bounds(nodes, weights, wts, S_unit, lam_u, cand)
    order = np.argsort(lbs, kind="stable")
    best = (math.inf, None, None, float("nan"))
    for j in order:
        if lbs[j] >= best[0]:
            break
        r = cand[j]
        L = _Local(nodes, weights, wts, S_unit, 0.5 * (lam_u[r] + lam_u[r + 1]), float(lam_u[r + 1] - lam_u[r]))
        tau, y = _gap_max(L)
        tc = tau * L.delta ** 2
        if tc < best[0]:
            resid = float(np.max(np.abs(L.system(y, cusp=True)[0]))) if y is not None else float("nan")
            best = (tc, L, y, resid)
    return best


def _frozen_blocks(S):
    """Blocks with a zero row of the (symmetric) profile: they receive no noise and,
    by symmetry, pass none on, so their atoms stay fixed for all t."""
    return np.array([not np.any(S[k] != 0) for k in range(S.shape[0])], bool)


def _obstacles(nodes, frozen, lam_a):
    """Distinct atoms of the frozen blocks that do not coincide with an active atom."""
    fz = np.concatenate([nodes[k] for k in range(len(nodes)) if frozen[k]])
    allx = np.concatenate([fz, lam_a])
    tol = 1e-12 * (float(np.abs(allx).max()) or 1.0)
    fz = np.unique(fz)
    keep = np.concatenate([[True], np.diff(fz) > tol]) if fz.size else np.zeros(0, bool)
    fz = fz[keep]
    if lam_a.size:
        near = np.min(np.abs(fz[:, None] - lam_a[None, :]), axis=1) <= tol
        fz = fz[~near]
    return fz


def _atom_frame(lam_a, a):
    """Local frame (c, δ, x̂) of the active problem in which the fixed atom a sits at x̂:
    the active gap around a, or the interval from the nearest active atom to a."""
    if lam_a[0] < a < lam_a[-1]:
        r = int(np.searchsorted(lam_a, a))
        lo, hi = float(lam_a[r - 1]), float(lam_a[r])
        c, d = 0.5 * (lo + hi), hi - lo
        return c, d, (a - c) / d
    end = float(lam_a[-1]) if a > lam_a[-1] else float(lam_a[0])
    c, d = 0.5 * (end + a), abs(a - end)
    return c, d, (a - c) / d


def _caustic_with_frozen(nodes, weights, wts, S_unit, frozen, t_max):
    """First closing when some blocks are frozen (zero rows of S).

    The frozen blocks decouple: the active blocks flow on their own (u_k + τ Σ_l W_kl
    G_l(u_l) = x over active k, l only, with the global weights w_l) and the frozen atoms
    stay where they are.  A gap of the whole spectrum then closes either at the top of
    an active gap's edge curve, or when an edge of the active spectrum first reaches a
    frozen atom a: the first-entry time t*(a) of the real branch at x = a (a fold of the
    active problem).  Returns (t_c, L, y, residual, atom) with atom = None (active cusp
    away from the frozen atoms), (a, 'cusp') (the active cusp sits on a) or
    (a, 'collision') (a fold edge reaches a first; y is that fold point and residual
    the residual of the fold system)."""
    act = ~frozen
    na = [nodes[k] for k in range(len(nodes)) if act[k]]
    wa = [weights[k] for k in range(len(nodes)) if act[k]]
    wtsa = wts[act]
    Sa = S_unit[np.ix_(act, act)]
    lam_a, _, cand_a = _union_gaps(na, wa, wtsa)
    best = (math.inf, None, None, float("nan"))
    if cand_a.size:
        best = _general_caustic(na, wa, wtsa, Sa, lam_a, cand_a, t_max)
    tc, L, y, resid = best
    atom = None
    x_c = float(L.c + L.delta * y[2 * L.b + 1]) if y is not None else None
    for a in _obstacles(nodes, frozen, lam_a):
        a = float(a)
        c, d, xa = _atom_frame(lam_a, a)
        if x_c is not None and abs(x_c - a) <= 1e-9 * d:
            if math.isfinite(tc) and (atom is None or atom[1] == "cusp"):
                atom = (a, "cusp")                     # the active cusp sits on the frozen atom
            continue
        La = _Local(na, wa, wtsa, Sa, c, d)
        tau, ya = _fold_at(La, xa)
        if ya is None or not math.isfinite(tau):
            continue
        ta = tau * d * d
        if ta < tc:
            R, _ = La.system(ya)
            tc, L, y, resid = ta, La, ya, float(np.max(np.abs(R)))
            atom = (a, "collision")
    return tc, L, y, resid, atom


def _edge_from_fold(L, y_f, tau_q):
    """The edge of the active spectrum at τ_q < τ(y_f): trace the fold curve from the
    fold point y_f downward in τ and pin τ = τ_q.  Returns x̂ of the edge or None."""
    b = L.b
    _, J = L.system(y_f)
    tan = _null(J)
    if abs(tan[2 * b]) < 1e-14:
        return None
    if tan[2 * b] > 0:
        tan = -tan

    def stop(y0, y1, t0, t1):
        if y1[2 * b] > tau_q:
            return None
        f = (y0[2 * b] - tau_q) / (y0[2 * b] - y1[2 * b])
        return _correct(L, y0 + f * (y1 - y0), None, fix=(2 * b, tau_q))

    y_e = _trace(L, y_f, tan, stop, h=1e-3)
    return None if y_e is None else float(y_e[2 * b + 1])


def _collision_result(L, y_f, a, tc, tq, tq2, scale, base):
    """Classification when the closing is an active fold edge reaching the frozen atom a:
    the edge stays a square-root edge up to the contact, so the kind is 'fold'."""
    b = L.b
    xa = (a - L.c) / L.delta
    e = _edge_from_fold(L, y_f, tq2 / L.delta ** 2)
    if e is None:
        return BlockCausticResult(tc, "fold", t=tq, **base)
    lo, hi = sorted((e, xa))
    edges = (float(L.c + L.delta * lo), float(L.c + L.delta * hi))
    gw = (hi - lo) * L.delta / scale
    side = 1.0 if e > xa else -1.0                       # the active band lies beyond the edge
    expo = _edge_exponent(L, e, tq2 / L.delta ** 2, side, 1.0)
    return BlockCausticResult(tc, "fold", t=tq, gap_width=gw, edges=edges, edge_exponent=expo, **base)


def _closing_certificate(A_blocks, variance_profile, t_c, x_star, *, delta=1e-2, n=2001):
    """Independent check of a reported closing (t_c, x_star): the density of the flowed
    spectrum, solved on the real axis by Newton's method continued in Im z, must vanish
    somewhere near x_star at t_c(1 − delta) and be positive throughout that window at
    t_c(1 + delta).  Frozen blocks (zero rows of the profile) are left out of the flow
    (their atoms do not move); when x_star is one of their atoms, the closing is the
    active spectrum reaching it, and the check is that the active density vanishes at
    x_star at t_c(1 − delta) and is positive there at t_c(1 + delta).  Returns (passed,
    details)."""
    nodes, weights, sizes = _parse_blocks(A_blocks)
    S = np.asarray(np.real(variance_profile), float)
    wts = sizes / sizes.sum()
    sbar2 = float(wts @ S @ wts)
    if not (math.isfinite(t_c) and x_star is not None and sbar2 > 0):
        return False, {}
    frozen = _frozen_blocks(S)
    act = ~frozen
    na = [nodes[k] for k in range(len(nodes)) if act[k]]
    wa = [weights[k] for k in range(len(nodes)) if act[k]]
    wtsa, Sa = wts[act], S[np.ix_(act, act)] / sbar2
    lam_a, _, cand = _union_gaps(na, wa, wtsa)
    if frozen.any():
        obst = _obstacles(nodes, frozen, lam_a)
        tol = 1e-12 * (float(np.abs(np.concatenate([lam_a, obst])).max()) or 1.0)
        on = obst[np.abs(obst - x_star) <= tol] if obst.size else obst
        if on.size:
            c, d, xa = _atom_frame(lam_a, float(on[0]))
            L = _Local(na, wa, wtsa, Sa, c, d)
            tau = t_c / d ** 2
            before = float(_density_real(L, [xa], tau * (1 - delta))[0])
            after = float(_density_real(L, [xa], tau * (1 + delta))[0])
            X = np.linspace(xa - 0.5, xa + 0.5, n)
            ref = float(np.max(_density_real(L, X, tau * (1 + delta))))
            passed = bool(ref > 0 and before <= 1e-8 * ref and after > 1e-6 * ref)
            return passed, dict(min_before=before, min_after=after, ref=ref)
    hit = [r for r in cand if lam_a[r] < x_star < lam_a[r + 1]]
    if not hit:
        return False, {}
    r = hit[0]
    L = _Local(na, wa, wtsa, Sa, 0.5 * (lam_a[r] + lam_a[r + 1]), float(lam_a[r + 1] - lam_a[r]))
    xs, tau = (x_star - L.c) / L.delta, t_c / L.delta ** 2
    half = min(0.5, 20.0 * delta * max(1.0, tau))
    X = np.linspace(max(-0.5 + 1e-9, xs - half), min(0.5 - 1e-9, xs + half), n)
    before = _density_real(L, X, tau * (1 - delta))
    after = _density_real(L, X, tau * (1 + delta))
    ref = float(np.median(after))
    gap_before = bool(before.min() <= 1e-8 * ref)
    closed_after = bool(after.min() > 1e-6 * ref)
    return gap_before and closed_after, dict(min_before=float(before.min()), min_after=float(after.min()), ref=ref)

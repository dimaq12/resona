"""Randomised O(k·n²) verification of factorisation identities (Freivalds).

A claimed identity L = R between two matrix products is tested on k Gaussian
probes r: the residual ‖L r − R r‖ is compared with the a-priori rounding
bound of evaluating both sides, τ = 4(d + 2)·u·‖|L||r| + |R||r|‖ (d the inner
dimension, u the unit roundoff), computed with absolute values at the same
O(n²) cost.  In exact arithmetic a Gaussian probe misses a nonzero defect with
probability zero; in floating point a defect below τ is invisible by
construction, and τ is reported with the verdict.

``freivalds`` certifies a polar-type factorisation X̂ = Û P̂ through the
eigen-witness (V, s) of P̂ = V diag(s) Vᴴ: Freivalds alone cannot certify
P̂ ⪰ 0, the witness can —

    s ≥ −τ_s,   VᴴV = I,   X̂(V r) = Û(V(s ∘ r)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ._backend import _astype, _dtype_of, _host, _iscomplex, _put, _safe_host_norm, _xp

__all__ = ["freivalds", "freivalds_identity", "unit_roundoff", "FreivaldsCertificate", "FREIVALDS_K", "FREIVALDS_SEED"]

U_RO = float(np.finfo(float).eps) / 2
FREIVALDS_K = 30
FREIVALDS_SEED = 20261206


@dataclass(frozen=True)
class FreivaldsCertificate:
    """Verdict of a randomised identity check.

    ``accept``  every check passed; ``ratios`` maps each check to its worst
    residual / rounding-bound ratio (≤ 1 passes); ``k`` probes; ``seed``.
    """

    accept: bool
    ratios: dict = field(default_factory=dict)
    k: int = FREIVALDS_K
    seed: int = FREIVALDS_SEED
    scope: str = "polar_factorization_identity_psd_and_partial_isometry"

    def __bool__(self):
        return bool(self.accept)

    @property
    def certified(self) -> bool:
        return bool(self.accept)

    @property
    def tier(self) -> str:
        return "a_posteriori_estimate"

    @property
    def kind(self) -> str:
        return "randomized_freivalds_witness"

    @property
    def assumptions(self):
        return ("input_independent_of_probe_seed", "defect_above_roundoff_threshold_tau")

    @property
    def error_bound(self):
        return None

    @property
    def failure_probability(self):
        # Continuous floating-point probes with fixed seed and roundoff tolerance tau > 0
        # cannot claim a universal 2**(-k) adversarial bound over R/C.
        return None

    @property
    def roundoff_accounted(self) -> bool:
        return True


def unit_roundoff(*arrays) -> float:
    """Unit roundoff u = eps/2 of the working precision of ``arrays``.

    The precision is the widest real floating type among the operands (at
    least single precision); integer operands count as float64.  Inspects
    dtypes in O(1) without transferring device arrays to the host.
    """
    dts = []
    for a in arrays:
        dt = np.dtype(_dtype_of(a))
        if np.issubdtype(dt, np.complexfloating):
            dt = np.float32 if dt == np.complex64 else np.float64
        dts.append(dt)
    dt = np.result_type(*dts, np.float32) if dts else np.float64
    if not np.issubdtype(dt, np.floating):
        dt = np.float64
    return float(np.finfo(dt).eps) / 2


def _ratio(res, tau):
    if not (math.isfinite(res) and math.isfinite(tau)) or res < 0.0 or tau < 0.0:
        return math.inf
    if res == 0.0:
        return 0.0
    if tau == 0.0:
        return math.inf
    return res / tau


def freivalds_identity(lhs: Callable, rhs: Callable, dim: int, *, inner: int,
                       lhs_bound: Optional[Callable] = None, rhs_bound: Optional[Callable] = None,
                       k: int = FREIVALDS_K, seed: int = FREIVALDS_SEED, slack: float = 1.0,
                       rng=None, u: float = U_RO) -> float:
    """Worst ratio ‖L r − R r‖ / τ over k Gaussian probes r ∈ R^dim.

    Fail-closed: any non-finite vector, residual or bound yields ``inf``.
    """
    if int(k) < 1 or int(dim) < 0 or not (math.isfinite(slack) and slack > 0.0 and math.isfinite(u) and u > 0.0):
        return math.inf
    if int(dim) == 0:
        return 0.0
    rng = np.random.default_rng(seed) if rng is None else rng
    worst = 0.0
    for _ in range(int(k)):
        r = rng.standard_normal(dim)
        lr, rr = np.asarray(lhs(r)), np.asarray(rhs(r))
        if lr.shape != rr.shape or not (np.all(np.isfinite(lr)) and np.all(np.isfinite(rr))):
            return math.inf
        res = _safe_host_norm(lr - rr)
        if lhs_bound is not None and rhs_bound is not None:
            ar = np.abs(r)
            lb, rb = np.asarray(lhs_bound(ar)), np.asarray(rhs_bound(ar))
            if lb.shape != rb.shape or not (np.all(np.isfinite(lb)) and np.all(np.isfinite(rb))):
                return math.inf
            tau = slack * 4.0 * (inner + 2) * u * _safe_host_norm(lb + rb)
        else:
            tau = slack * 4.0 * (inner + 2) * u * (_safe_host_norm(lr) + _safe_host_norm(rr))
        ratio = _ratio(res, tau)
        if not math.isfinite(ratio):
            return math.inf
        if ratio > worst:
            worst = ratio
    return worst


def freivalds(X, factor, V, s, *, k: int = FREIVALDS_K, seed: int = FREIVALDS_SEED,
              slack: float = 1.0) -> FreivaldsCertificate:
    """Certify polar decomposition X = factor · (V diag(s) Vᴴ) with P = V diag(s) Vᴴ ⪰ 0
    and partial-isometry polar factor ``factor`` on the full domain R^n / C^n.
    """
    if _xp(X) is not None and _xp(factor) is not None and _xp(V) is not None:
        return _certify_polar_device(X, factor, V, s, k=k, seed=seed, slack=slack)
    X, Q, V, s = (np.asarray(_host(a)) for a in (X, factor, V, s))
    if (
        X.ndim != 2 or Q.ndim != 2 or Q.shape != X.shape
        or V.ndim != 2 or V.shape[0] != X.shape[1]
        or s.ndim != 1 or s.shape[0] != V.shape[1]
        or not (np.all(np.isfinite(X)) and np.all(np.isfinite(Q)) and np.all(np.isfinite(V)) and np.all(np.isfinite(s)))
    ):
        inf_r = {"psd": math.inf, "orthogonality": math.inf, "identity": math.inf}
        return FreivaldsCertificate(accept=False, ratios=inf_r, k=int(k), seed=int(seed))
    x_max = max(float(np.max(np.abs(X))) if X.size else 0.0, float(np.max(np.abs(s))) if s.size else 0.0)
    if x_max > 0.0 and (x_max < 1e-120 or x_max > 1e120):
        inv_sc = math.ldexp(1.0, -max(-1022, min(1022, math.frexp(x_max)[1])))
        X = X * inv_sc
        s = s * inv_sc
    aX = np.abs(X)
    return _witness_checks(lambda y: X @ y, lambda ay: aX @ ay, X.shape[0], X.shape[0] + V.shape[0],
                           Q, V, s, unit_roundoff(X, Q, V), k=k, seed=seed, slack=slack)


def _dev_mT(mod, A):
    linalg = getattr(mod, "linalg", None)
    if linalg is not None and hasattr(linalg, "matrix_transpose"):
        return linalg.matrix_transpose(A)
    if hasattr(mod, "swapaxes"):
        return mod.swapaxes(A, -1, -2)
    return mod.permute_dims(A, (1, 0))


def _dev_mH(xp, A):
    t = _dev_mT(xp.mod, A)
    return xp.conj(t) if _iscomplex(A) else t


def _dev_col_norms(xp, M) -> np.ndarray:
    """Overflow/underflow-safe column Euclidean norms of a (d, kk) device matrix,
    transferring only O(kk) scalars to the host."""
    mod = xp.mod
    d, kk = int(M.shape[0]), int(M.shape[1])
    if d == 0:
        return np.zeros(kk, dtype=np.float64)
    aM = mod.abs(M)
    cmax_d = aM.amax(0) if (hasattr(aM, "amax") and hasattr(aM, "clone")) else mod.max(aM, axis=0)
    cmax_h = np.asarray(xp.host(cmax_d), dtype=np.float64)
    if not np.all(np.isfinite(cmax_h)):
        return np.full(kk, np.nan, dtype=np.float64)
    if not np.any(cmax_h > 0.0):
        return np.zeros(kk, dtype=np.float64)
    c_safe = mod.where(cmax_d > 0, cmax_d, mod.ones_like(cmax_d))
    Ms = aM / mod.reshape(c_safe, (1, kk))
    nrm_s = np.asarray(xp.host(mod.sqrt(mod.sum(Ms * Ms, axis=0))), dtype=np.float64)
    return cmax_h * nrm_s


def _dev_batch_ratio(xp, L_d, R_d, B_d, inner: int, slack: float, u: float) -> float:
    if tuple(L_d.shape) != tuple(R_d.shape) or tuple(L_d.shape) != tuple(B_d.shape):
        return math.inf
    c_tau = slack * 4.0 * (inner + 2) * u
    if not (math.isfinite(c_tau) and c_tau > 0.0):
        return math.inf
    res_v = _dev_col_norms(xp, L_d - R_d)
    bnd_v = _dev_col_norms(xp, B_d)
    if not (np.all(np.isfinite(res_v)) and np.all(np.isfinite(bnd_v))):
        return math.inf
    if not np.any(res_v > 0.0):
        return 0.0
    worst = 0.0
    for j in range(len(res_v)):
        rj = float(res_v[j])
        bj = float(bnd_v[j])
        if rj < 0.0 or bj < 0.0:
            return math.inf
        if rj == 0.0:
            ratio = 0.0
        elif bj == 0.0:
            return math.inf
        else:
            ratio = (rj / bj) / c_tau
        if not math.isfinite(ratio):
            return math.inf
        if ratio > worst:
            worst = ratio
    return worst


def _certify_polar_device(X, Q, V, s_in, *, weights=None, weight_condition=None,
                          k: int = FREIVALDS_K, seed: int = FREIVALDS_SEED,
                          slack: float = 1.0) -> FreivaldsCertificate:
    """On-device Freivalds certificate for device / Array-API matrices X, Q (m, n) and V (n, r).

    All matrix-probe products run in X's namespace on its device; only O(k) scalar
    column norms (k = 30) and the 1-D vector s (when not already on host) are moved
    to the host — never the m×n matrices X or Q, nor the n×r matrix V.
    """
    xp = _xp(X)
    mod = xp.mod
    kk = int(k)
    s_raw = np.asarray(s_in if isinstance(s_in, np.ndarray) else _host(s_in))
    u = unit_roundoff(X, Q, V)
    if (
        len(X.shape) != 2 or len(Q.shape) != 2 or tuple(Q.shape) != tuple(X.shape)
        or len(V.shape) != 2 or int(V.shape[0]) != int(X.shape[1])
        or s_raw.ndim != 1 or int(s_raw.shape[0]) != int(V.shape[1])
        or kk < 1 or not (math.isfinite(slack) and slack > 0.0 and math.isfinite(u) and u > 0.0)
        or not np.all(np.isfinite(s_raw))
    ):
        inf_r = {"psd": math.inf, "orthogonality": math.inf, "identity": math.inf}
        return FreivaldsCertificate(accept=False, ratios=inf_r, k=kk, seed=int(seed))
    if np.iscomplexobj(s_raw) and float(np.max(np.abs(s_raw.imag))) > 0.0:
        inf_r = {"psd": math.inf, "orthogonality": math.inf, "identity": math.inf}
        return FreivaldsCertificate(accept=False, ratios=inf_r, k=kk, seed=int(seed))
    if (
        (X.shape[0] * X.shape[1] > 0 and not (bool(mod.all(mod.isfinite(X))) and bool(mod.all(mod.isfinite(Q)))))
        or (V.shape[0] * V.shape[1] > 0 and not bool(mod.all(mod.isfinite(V))))
    ):
        inf_r = {"psd": math.inf, "orthogonality": math.inf, "identity": math.inf}
        return FreivaldsCertificate(accept=False, ratios=inf_r, k=kk, seed=int(seed))

    m, n, r_dim = int(X.shape[0]), int(X.shape[1]), int(V.shape[1])
    s = s_raw.real.astype(np.float64)
    a_s = np.abs(s)
    has_weighted_x = False
    w_factor_h = None
    w_bound_h = None
    s_bound_h = a_s
    if weights is not None:
        w_h = np.asarray(weights if isinstance(weights, np.ndarray) else _host(weights), dtype=np.float64)
        if not np.all(np.isfinite(w_h)):
            inf_r = {"psd": math.inf, "orthogonality": math.inf, "identity": math.inf}
            return FreivaldsCertificate(accept=False, ratios=inf_r, k=kk, seed=int(seed))
        if not (np.all(w_h == 1.0) and r_dim == min(m, n)):
            has_weighted_x = True
            w_factor_h = w_h
            w_bound_h = np.abs(w_h)
            if weight_condition is not None:
                wc = np.asarray(weight_condition, dtype=np.float64)
                if not np.all(np.isfinite(wc)):
                    inf_r = {"psd": math.inf, "orthogonality": math.inf, "identity": math.inf}
                    return FreivaldsCertificate(accept=False, ratios=inf_r, k=kk, seed=int(seed))
                s_bound_h = a_s * (1.0 + wc)
                w_bound_h = w_bound_h * (1.0 + wc)

    w_iso = np.ones_like(s) if w_factor_h is None else w_factor_h
    wb_iso = np.abs(w_iso) if w_bound_h is None else w_bound_h
    aw_iso = np.abs(w_iso)
    scale = float(a_s.max()) if s.size else 0.0
    neg = float(max(0.0, -float(s.min()))) if s.size else 0.0
    if neg > 0.0:
        psd = math.inf if scale == 0.0 else (neg / scale) / (slack * 4.0 * (m + 2) * u)
    else:
        psd = 0.0

    dt = _dtype_of(X)
    aX = mod.abs(X)
    aQ = mod.abs(Q)
    aV = mod.abs(V)
    rdt = _dtype_of(aX)
    QH = _dev_mH(xp, Q)
    VH = _dev_mH(xp, V)
    aQH = _dev_mT(mod, aQ)
    aVH = _dev_mT(mod, aV)

    def _to_dt(arr):
        return _astype(_put(np.ascontiguousarray(arr, dtype=rdt), aX), dt, copy=False)

    def _to_rdt(arr):
        return _astype(_put(np.ascontiguousarray(arr, dtype=rdt), aX), rdt, copy=False)

    rng = np.random.default_rng(seed)
    if r_dim > 0:
        R_r = rng.standard_normal((r_dim, kk))
        R_r_d = _to_dt(R_r)
        aR_r_d = _to_rdt(np.abs(R_r))
        orth_v = _dev_batch_ratio(xp, VH @ (V @ R_r_d), R_r_d, aVH @ (aV @ aR_r_d) + aR_r_d, n, slack, u)
    else:
        orth_v = 0.0

    if n > 0:
        Y = rng.standard_normal((n, kk))
        Y_d = _to_dt(Y)
        aY_d = _to_rdt(np.abs(Y))
        VHY = VH @ Y_d if r_dim > 0 else None
        aVHY = aVH @ aY_d if r_dim > 0 else None
        if has_weighted_x:
            wx_col = mod.reshape(_to_dt(w_factor_h), (r_dim, 1))
            aw_col = mod.reshape(_to_rdt(np.abs(w_factor_h)), (r_dim, 1))
            XY = X @ (V @ (wx_col * VHY))
            aXY = aX @ (aV @ (aw_col * aVHY))
            inner_x = m + 2 * n + r_dim
        else:
            XY = X @ Y_d
            aXY = aX @ aY_d
            inner_x = m + n

        if r_dim > 0:
            s_col = mod.reshape(_to_dt(s), (r_dim, 1))
            bs_col = mod.reshape(_to_rdt(s_bound_h), (r_dim, 1))
            RHS_id = Q @ (V @ (s_col * VHY))
            aRHS_id = aQ @ (aV @ (bs_col * aVHY))
            ident = _dev_batch_ratio(xp, XY, RHS_id, aXY + aRHS_id, inner_x + n + r_dim, slack, u)

            w2s_col = mod.reshape(_to_dt(w_iso * w_iso * s), (r_dim, 1))
            aw2s_col = mod.reshape(_to_rdt(aw_iso * np.maximum(a_s, 2.0 * s_bound_h - a_s)), (r_dim, 1))
            RHS_iso = V @ (w2s_col * VHY)
            aRHS_iso = aV @ (aw2s_col * aVHY)
            orth_q = _dev_batch_ratio(xp, QH @ XY, RHS_iso, aQH @ aXY + aRHS_iso, inner_x + m + r_dim, slack, u)
        else:
            z_id = xp._make(mod.zeros, (m, kk), dtype=X.dtype, like=X)
            ident = _dev_batch_ratio(xp, XY, z_id, aXY, inner_x + n, slack, u)
            z_iso = xp._make(mod.zeros, (n, kk), dtype=X.dtype, like=X)
            orth_q = _dev_batch_ratio(xp, QH @ XY, z_iso, aQH @ aXY, inner_x + m, slack, u)

        k_pi = min(kk, 8)
        Yp_d = Y_d[:, :k_pi]
        aYp_d = aY_d[:, :k_pi]
        QYp = Q @ Yp_d
        aQYp = aQ @ aYp_d
        QHQYp = QH @ QYp
        aQHQYp = aQH @ aQYp
        if w_factor_h is None:
            orth_pi = _dev_batch_ratio(xp, Q @ QHQYp, QYp, aQ @ aQHQYp + aQYp, m + n, slack, u)
        else:
            if r_dim > 0:
                w2_col = mod.reshape(_to_dt(w_iso * w_iso), (r_dim, 1))
                w2_bnd = np.maximum(aw_iso * aw_iso, 2.0 * aw_iso * wb_iso - aw_iso * aw_iso)
                aw2_col = mod.reshape(_to_rdt(w2_bnd), (r_dim, 1))
                RHS_w = V @ (w2_col * VHY[:, :k_pi])
                aRHS_w = aV @ (aw2_col * aVHY[:, :k_pi])
            else:
                RHS_w = xp._make(mod.zeros, (n, k_pi), dtype=X.dtype, like=X)
                aRHS_w = xp._make(mod.zeros, (n, k_pi), dtype=aX.dtype, like=aX)
            orth_pi = _dev_batch_ratio(xp, QHQYp, RHS_w, aQHQYp + aRHS_w, inner_x + m + r_dim, slack, u)

        nqy_v = _dev_col_norms(xp, QYp)
        nyp_v = np.linalg.norm(Y[:, :k_pi], axis=0)
        aqyp_v = _dev_col_norms(xp, aQYp)
        if not (np.all(np.isfinite(nqy_v)) and np.all(np.isfinite(aqyp_v))):
            norm_q_excess = math.inf
        elif not np.any(nqy_v > 0.0):
            norm_q_excess = 0.0
        else:
            w_cap = max(1.0, float(aw_iso.max()) if aw_iso.size else 1.0)
            norm_q_excess = 0.0
            for j in range(k_pi):
                exc = max(0.0, float(nqy_v[j]) - w_cap * float(nyp_v[j]))
                if exc > 0.0:
                    tau_n = slack * 4.0 * (max(m, n) + 2) * u * max(w_cap * float(nyp_v[j]), float(aqyp_v[j]))
                    norm_q_excess = max(norm_q_excess, _ratio(exc, tau_n))
        orth = max(orth_v, orth_q, orth_pi, norm_q_excess) if all(
            math.isfinite(v) for v in (orth_v, orth_q, orth_pi, norm_q_excess)
        ) else math.inf
    else:
        ident = 0.0
        orth = orth_v

    ratios = {"psd": psd, "orthogonality": orth, "identity": ident}
    ok = all(math.isfinite(v) and v <= 1.0 for v in ratios.values())
    return FreivaldsCertificate(accept=ok, ratios=ratios, k=kk, seed=int(seed))


def _batch_ratio(L_mat: np.ndarray, R_mat: np.ndarray, B_mat: np.ndarray, inner: int, slack: float, u: float) -> float:
    """Worst column-wise Freivalds ratio ‖L[:, j] − R[:, j]‖₂ / τ_j across a (d, k) probe block."""
    if L_mat.shape != R_mat.shape or L_mat.shape != B_mat.shape:
        return math.inf
    if not (np.all(np.isfinite(L_mat)) and np.all(np.isfinite(R_mat)) and np.all(np.isfinite(B_mat))):
        return math.inf
    diff = L_mat - R_mat
    c_tau = slack * 4.0 * (inner + 2) * u
    if not (math.isfinite(c_tau) and c_tau > 0.0):
        return math.inf
    if not np.any(diff):
        return 0.0
    with np.errstate(over="ignore", under="ignore"):
        res_v = np.linalg.norm(diff, axis=0)
        bnd_v = np.linalg.norm(B_mat, axis=0)
    if np.all((bnd_v >= 1e-120) & (bnd_v <= 1e140) & (res_v <= 1e140)):
        return float(np.max(res_v / bnd_v)) / c_tau
    worst = 0.0
    for j in range(L_mat.shape[1]):
        rj = float(res_v[j])
        bj = float(bnd_v[j])
        if not (math.isfinite(rj) and math.isfinite(bj)) or rj > 1e140 or bj > 1e140 or rj < 1e-140 or bj < 1e-140:
            rj = _safe_host_norm(diff[:, j])
            bj = _safe_host_norm(B_mat[:, j])
        if not (math.isfinite(rj) and math.isfinite(bj)) or rj < 0.0 or bj < 0.0:
            return math.inf
        if rj == 0.0:
            ratio = 0.0
        elif bj == 0.0:
            return math.inf
        else:
            ratio = (rj / bj) / c_tau
        if not math.isfinite(ratio):
            return math.inf
        if ratio > worst:
            worst = ratio
    return worst


def _witness_checks(x_apply, x_bound, m, inner, Q, V, s, u, *, k, seed, slack, s_bound=None, w_factor=None,
                    w_bound=None):
    """Fail-closed BLAS-3 batched Freivalds + witness checks on the full ambient domain C^n:
    1. ``psd``: s is real, finite, and min(s) >= -4(m + 2) u max|s|
    2. ``orthogonality``: Vᴴ V = I_r, Qᴴ X = V diag(w² · s) Vᴴ, full-domain partial-isometry
       (Q Qᴴ Q = Q for unweighted polar, or Qᴴ Q = V diag(w²) Vᴴ for canonical/weighted polar),
       and contraction guard ‖Q y‖₂ ≤ max(1, max|w|)‖y‖₂ + τ
    3. ``identity``: X y = Q V diag(s) Vᴴ y across all y ∈ R^n (catches incomplete subspace V).
    """
    s_raw = np.asarray(s)
    if (
        Q.ndim != 2 or V.ndim != 2 or Q.shape[0] != m or Q.shape[1] != V.shape[0]
        or s_raw.ndim != 1 or s_raw.shape[0] != V.shape[1]
        or int(k) < 1 or not (math.isfinite(slack) and slack > 0.0 and math.isfinite(u) and u > 0.0)
        or not (np.all(np.isfinite(Q)) and np.all(np.isfinite(V)) and np.all(np.isfinite(s_raw)))
    ):
        inf_r = {"psd": math.inf, "orthogonality": math.inf, "identity": math.inf}
        return FreivaldsCertificate(accept=False, ratios=inf_r, k=int(k), seed=int(seed))
    if np.iscomplexobj(s_raw) and float(np.max(np.abs(s_raw.imag))) > 0.0:
        inf_r = {"psd": math.inf, "orthogonality": math.inf, "identity": math.inf}
        return FreivaldsCertificate(accept=False, ratios=inf_r, k=int(k), seed=int(seed))
    s = s_raw.real.astype(float)
    n = V.shape[0]
    r_dim = V.shape[1]
    kk = int(k)
    rng = np.random.default_rng(seed)
    aQ, aV, a_s = np.abs(Q), np.abs(V), np.abs(s)
    b_s = a_s if s_bound is None else np.asarray(s_bound, dtype=float)
    w_iso = np.ones_like(s) if w_factor is None else np.asarray(w_factor, dtype=float)
    wb_iso = np.abs(w_iso) if w_bound is None else np.asarray(w_bound, dtype=float)
    if not (np.all(np.isfinite(b_s)) and np.all(np.isfinite(w_iso)) and np.all(np.isfinite(wb_iso))):
        inf_r = {"psd": math.inf, "orthogonality": math.inf, "identity": math.inf}
        return FreivaldsCertificate(accept=False, ratios=inf_r, k=kk, seed=int(seed))
    aw_iso = np.abs(w_iso)
    scale = float(a_s.max()) if s.size else 0.0
    neg = float(max(0.0, -float(s.min()))) if s.size else 0.0
    if neg > 0.0:
        psd = math.inf if scale == 0.0 else (neg / scale) / (slack * 4.0 * (m + 2) * u)
    else:
        psd = 0.0

    QH, VH, aQH, aVH = Q.conj().T, V.conj().T, aQ.T, aV.T

    # 1. Witness column orthonormality V^H (V R_r) = R_r in one BLAS-3 product
    if r_dim > 0:
        R_r = rng.standard_normal((r_dim, kk))
        aR_r = np.abs(R_r)
        orth_v = _batch_ratio(VH @ (V @ R_r), R_r, aVH @ (aV @ aR_r) + aR_r, n, slack, u)
    else:
        orth_v = 0.0

    # 2. Shared full-space probe block Y in R^(n x k): evaluates X Y, Q Y, and V^H Y ONCE for
    #    full-space identity, polar isometry, and full-domain partial-isometry / weighted Gram check
    if n > 0:
        Y = rng.standard_normal((n, kk))
        aY = np.abs(Y)
        XY = np.asarray(x_apply(Y))
        aXY = np.asarray(x_bound(aY))
        if r_dim > 0:
            VHY = VH @ Y
            aVHY = aVH @ aY
            RHS_id = Q @ (V @ (s[:, None] * VHY))
            aRHS_id = aQ @ (aV @ (b_s[:, None] * aVHY))
            ident = _batch_ratio(XY, RHS_id, aXY + aRHS_id, inner + n + r_dim, slack, u)
            del RHS_id, aRHS_id
            RHS_iso = V @ ((w_iso * w_iso * s)[:, None] * VHY)
            aRHS_iso = aV @ ((aw_iso * np.maximum(a_s, 2.0 * b_s - a_s))[:, None] * aVHY)
            orth_q = _batch_ratio(QH @ XY, RHS_iso, aQH @ aXY + aRHS_iso, inner + m + r_dim, slack, u)
            del RHS_iso, aRHS_iso
        else:
            VHY = None
            aVHY = None
            z_id = np.zeros((m, kk), dtype=XY.dtype)
            ident = _batch_ratio(XY, z_id, aXY, inner + n, slack, u)
            del z_id
            z_iso = np.zeros((n, kk), dtype=XY.dtype)
            orth_q = _batch_ratio(QH @ XY, z_iso, aQH @ aXY, inner + m, slack, u)
            del z_iso
        del XY, aXY

        # Full-domain factor isometry check on k_pi <= 8 columns of Y (catches defects inside ker(X),
        # e.g. Q = diag(1, 0.5), with 0 extra peak heap since XY / RHS_id are already freed):
        k_pi = min(kk, 8)
        Yp = Y[:, :k_pi]
        aYp = aY[:, :k_pi]
        QYp = Q @ Yp
        aQYp = aQ @ aYp
        QHQYp = QH @ QYp
        aQHQYp = aQH @ aQYp
        if w_factor is None:
            orth_pi = _batch_ratio(Q @ QHQYp, QYp, aQ @ aQHQYp + aQYp, m + n, slack, u)
        else:
            if r_dim > 0:
                VHYp = VHY[:, :k_pi]
                aVHYp = aVHY[:, :k_pi]
                RHS_w = V @ ((w_iso * w_iso)[:, None] * VHYp)
                w2_bnd = np.maximum(aw_iso * aw_iso, 2.0 * aw_iso * wb_iso - aw_iso * aw_iso)
                aRHS_w = aV @ (w2_bnd[:, None] * aVHYp)
            else:
                RHS_w = np.zeros((n, k_pi), dtype=QHQYp.dtype)
                aRHS_w = np.zeros((n, k_pi), dtype=float)
            orth_pi = _batch_ratio(QHQYp, RHS_w, aQHQYp + aRHS_w, inner + m + r_dim, slack, u)

        # Contraction guard ||Q Yp||_2 <= max(1, max|w_iso|) ||Yp||_2 + tau
        if not np.all(np.isfinite(QYp)):
            norm_q_excess = math.inf
        elif not np.any(QYp):
            norm_q_excess = 0.0
        else:
            w_cap = max(1.0, float(aw_iso.max()) if aw_iso.size else 1.0)
            with np.errstate(over="ignore", under="ignore"):
                nqy_v = np.linalg.norm(QYp, axis=0)
                nyp_v = np.linalg.norm(Yp, axis=0)
            if np.all((nyp_v >= 1e-120) & (nyp_v <= 1e140) & (nqy_v <= 1e140)):
                if np.all(nqy_v <= w_cap * nyp_v):
                    norm_q_excess = 0.0
                else:
                    norm_q_excess = 0.0
                    for j in range(k_pi):
                        exc = max(0.0, float(nqy_v[j]) - w_cap * float(nyp_v[j]))
                        if exc > 0.0:
                            tau_n = slack * 4.0 * (max(m, n) + 2) * u * max(w_cap * float(nyp_v[j]), _safe_host_norm(aQYp[:, j]))
                            norm_q_excess = max(norm_q_excess, _ratio(exc, tau_n))
            else:
                norm_q_excess = 0.0
                for j in range(k_pi):
                    nqy = _safe_host_norm(QYp[:, j])
                    nyp = _safe_host_norm(Yp[:, j])
                    exc = max(0.0, nqy - w_cap * nyp)
                    if exc > 0.0:
                        tau_n = slack * 4.0 * (max(m, n) + 2) * u * max(w_cap * nyp, _safe_host_norm(aQYp[:, j]))
                        norm_q_excess = max(norm_q_excess, _ratio(exc, tau_n))
        orth = max(orth_v, orth_q, orth_pi, norm_q_excess) if all(
            math.isfinite(v) for v in (orth_v, orth_q, orth_pi, norm_q_excess)
        ) else math.inf
    else:
        ident = 0.0
        orth = orth_v

    ratios = {"psd": psd, "orthogonality": orth, "identity": ident}
    ok = all(math.isfinite(v) and v <= 1.0 for v in ratios.values())
    return FreivaldsCertificate(accept=ok, ratios=ratios, k=kk, seed=int(seed))

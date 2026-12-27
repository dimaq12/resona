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

from ._backend import _host, _safe_host_norm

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
    least single precision); integer operands count as float64.
    """
    dts = [np.asarray(_host(a)).real.dtype for a in arrays]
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
    X, Q, V, s = (np.asarray(_host(a)) for a in (X, factor, V, s))
    if (
        X.ndim != 2 or Q.ndim != 2 or Q.shape != X.shape
        or V.ndim != 2 or V.shape[0] != X.shape[1]
        or s.ndim != 1 or s.shape[0] != V.shape[1]
        or not (np.all(np.isfinite(X)) and np.all(np.isfinite(Q)) and np.all(np.isfinite(V)) and np.all(np.isfinite(s)))
    ):
        inf_r = {"psd": math.inf, "orthogonality": math.inf, "identity": math.inf}
        return FreivaldsCertificate(accept=False, ratios=inf_r, k=int(k), seed=int(seed))
    aX = np.abs(X)
    return _witness_checks(lambda y: X @ y, lambda ay: aX @ ay, X.shape[0], X.shape[0] + V.shape[0],
                           Q, V, s, unit_roundoff(X, Q, V), k=k, seed=seed, slack=slack)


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

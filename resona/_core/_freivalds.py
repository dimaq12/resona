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

    @property
    def scope(self) -> str:
        return "polar_factorization_identity_psd_and_partial_isometry"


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
    return res / max(tau, 1e-300)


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
    with np.errstate(over="ignore", under="ignore"):
        res_v = np.linalg.norm(diff, axis=0)
        bnd_v = np.linalg.norm(B_mat, axis=0)
    worst = 0.0
    c_tau = slack * 4.0 * (inner + 2) * u
    for j in range(L_mat.shape[1]):
        rj = float(res_v[j])
        bj = float(bnd_v[j])
        if not (math.isfinite(rj) and math.isfinite(bj)) or rj > 1e140 or bj > 1e140 or (0.0 < bj < 1e-140):
            rj = _safe_host_norm(diff[:, j])
            bj = _safe_host_norm(B_mat[:, j])
        ratio = _ratio(rj, c_tau * bj)
        if not math.isfinite(ratio):
            return math.inf
        if ratio > worst:
            worst = ratio
    return worst


def _witness_checks(x_apply, x_bound, m, inner, Q, V, s, u, *, k, seed, slack, s_bound=None, w_factor=None):
    """Fail-closed BLAS-3 batched Freivalds + witness checks on the full ambient domain C^n:
    1. ``psd``: s is real, finite, and min(s) >= -4(m + 2) u max|s|
    2. ``orthogonality``: Vᴴ V = I_r AND polar factor partial-isometry Qᴴ X = V diag(w · s) Vᴴ
       with contraction guard ‖Q y‖₂ ≤ (1 + τ)‖y‖₂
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
    if not (np.all(np.isfinite(b_s)) and np.all(np.isfinite(w_iso))):
        inf_r = {"psd": math.inf, "orthogonality": math.inf, "identity": math.inf}
        return FreivaldsCertificate(accept=False, ratios=inf_r, k=kk, seed=int(seed))
    aw_iso = np.abs(w_iso)
    scale = float(a_s.max()) if s.size else 0.0
    neg = float(max(0.0, -float(s.min()))) if s.size else 0.0
    psd = _ratio(neg, slack * 4.0 * (m + 2) * u * max(scale, 1e-300)) if neg > 0 else 0.0

    QH, VH, aQH, aVH = Q.conj().T, V.conj().T, aQ.T, aV.T

    # 1. Witness column orthonormality V^H (V R_r) = R_r in one BLAS-3 product
    if r_dim > 0:
        R_r = rng.standard_normal((r_dim, kk))
        aR_r = np.abs(R_r)
        orth_v = _batch_ratio(VH @ (V @ R_r), R_r, aVH @ (aV @ aR_r) + aR_r, n, slack, u)
    else:
        orth_v = 0.0

    # 2. Shared full-space probe block Y in R^(n x k): evaluates X Y and V^H Y ONCE for both
    #    full-space identity (X Y = Q V (s * V^H Y)) and polar isometry (Q^H X Y = V (w*s * V^H Y))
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
            RHS_iso = V @ ((w_iso * w_iso * s)[:, None] * VHY)
            aRHS_iso = aV @ ((aw_iso * np.maximum(a_s, 2.0 * b_s - a_s))[:, None] * aVHY)
        else:
            RHS_id = np.zeros((m, kk), dtype=XY.dtype)
            aRHS_id = np.zeros((m, kk), dtype=float)
            RHS_iso = np.zeros((n, kk), dtype=XY.dtype)
            aRHS_iso = np.zeros((n, kk), dtype=float)
        ident = _batch_ratio(XY, RHS_id, aXY + aRHS_id, inner + n + r_dim, slack, u)
        orth_q = _batch_ratio(QH @ XY, RHS_iso, aQH @ aXY + aRHS_iso, inner + m + r_dim, slack, u)

        # Contraction guard ||Q Y||_2 <= max(1, max|w_iso|) ||Y||_2 + tau (one BLAS-3 Q @ Y[:, :8])
        Yq = Y[:, :min(kk, 8)]
        QYq = Q @ Yq
        if not np.all(np.isfinite(QYq)):
            norm_q_excess = math.inf
        else:
            aQYq = aQ @ np.abs(Yq)
            w_cap = max(1.0, float(aw_iso.max()) if aw_iso.size else 1.0)
            norm_q_excess = 0.0
            for j in range(Yq.shape[1]):
                nqy = _safe_host_norm(QYq[:, j])
                nyp = _safe_host_norm(Yq[:, j])
                exc = max(0.0, nqy - w_cap * nyp)
                if exc > 0.0:
                    tau_n = slack * 4.0 * (max(m, n) + 2) * u * max(w_cap * nyp, _safe_host_norm(aQYq[:, j]))
                    norm_q_excess = max(norm_q_excess, _ratio(exc, tau_n))
        orth = max(orth_v, orth_q, norm_q_excess) if all(
            math.isfinite(v) for v in (orth_v, orth_q, norm_q_excess)
        ) else math.inf
    else:
        ident = 0.0
        orth = orth_v

    ratios = {"psd": psd, "orthogonality": orth, "identity": ident}
    ok = all(math.isfinite(v) and v <= 1.0 for v in ratios.values())
    return FreivaldsCertificate(accept=ok, ratios=ratios, k=kk, seed=int(seed))

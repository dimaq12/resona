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

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ._backend import _host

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
    def kind(self) -> str:
        return "randomized_freivalds_witness"

    @property
    def assumptions(self):
        return ("independent_gaussian_probes",)

    @property
    def error_bound(self):
        return None

    @property
    def failure_probability(self) -> float:
        return float(2.0 ** (-max(int(self.k), 0)))

    @property
    def roundoff_accounted(self) -> bool:
        return True

    @property
    def scope(self) -> str:
        return "factorization_identity_psd_and_orthogonality"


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
    return res / max(tau, 1e-300)


def freivalds_identity(lhs: Callable, rhs: Callable, dim: int, *, inner: int,
                       lhs_bound: Optional[Callable] = None, rhs_bound: Optional[Callable] = None,
                       k: int = FREIVALDS_K, seed: int = FREIVALDS_SEED, slack: float = 1.0,
                       rng=None, u: float = U_RO) -> float:
    """Worst ratio ‖L r − R r‖ / τ over k Gaussian probes r ∈ R^dim.

    ``lhs(r)``, ``rhs(r)`` apply the two sides; ``lhs_bound(|r|)``,
    ``rhs_bound(|r|)`` apply their entry-wise absolute values (|L||r|, |R||r|)
    and fix the rigorous rounding bound; when omitted the bound falls back to
    4(inner + 2)·u·(‖L r‖ + ‖R r‖).  ``u`` is the unit roundoff of the
    arithmetic the two sides were computed in (float64 by default; pass
    ``unit_roundoff(*operands)`` for single precision).  A ratio ≤ 1 accepts.
    """
    rng = np.random.default_rng(seed) if rng is None else rng
    worst = 0.0
    for _ in range(int(k)):
        r = rng.standard_normal(dim)
        lr, rr = np.asarray(lhs(r)), np.asarray(rhs(r))
        res = float(np.linalg.norm(lr - rr))
        if lhs_bound is not None and rhs_bound is not None:
            ar = np.abs(r)
            tau = slack * 4.0 * (inner + 2) * u * float(np.linalg.norm(
                np.asarray(lhs_bound(ar)) + np.asarray(rhs_bound(ar))))
        else:
            tau = slack * 4.0 * (inner + 2) * u * (float(np.linalg.norm(lr)) + float(np.linalg.norm(rr)))
        worst = max(worst, _ratio(res, tau))
    return worst


def freivalds(X, factor, V, s, *, k: int = FREIVALDS_K, seed: int = FREIVALDS_SEED,
              slack: float = 1.0) -> FreivaldsCertificate:
    """Certify X = factor · (V diag(s) Vᴴ) with P = V diag(s) Vᴴ ⪰ 0.

    ``X``, ``factor``: (m, n); ``V``: (n, r) eigen-witness columns; ``s``: (r,)
    eigenvalues of P.  Three checks, each with the a-priori rounding bound of
    its own evaluation:

    ``psd``            min(s) ≥ −4(m + 2)·u·max|s|
    ``orthogonality``  Vᴴ(V r) = r
    ``identity``       X(V r) = factor(V(s ∘ r))

    The rounding bounds use the unit roundoff of the operands' precision, so
    a correct single-precision factor is accepted at its own accuracy.
    O(k·(m + n)·r) work.  Host arrays; device arrays are read to the host.
    A planted sign flip of one singular pair makes P indefinite: the honest
    witness then fails ``psd`` and a forged one (|s|) fails ``identity``.
    """
    X, Q, V, s = (np.asarray(_host(a)) for a in (X, factor, V, s))
    aX = np.abs(X)
    return _witness_checks(lambda y: X @ y, lambda ay: aX @ ay, X.shape[0], X.shape[0] + V.shape[0],
                           Q, V, s, unit_roundoff(X, Q, V), k=k, seed=seed, slack=slack)


def _witness_checks(x_apply, x_bound, m, inner, Q, V, s, u, *, k, seed, slack, s_bound=None):
    """The three checks of ``freivalds`` with X given by its action: ``x_apply(y)``
    = X y, ``x_bound(|y|)`` an entry-wise bound of |fl(X y)| (|X||y| for a stored
    X, the absolute product chain for a factored one) and ``inner`` the summed
    inner dimension of evaluating X(V r).  ``s_bound`` (default |s|) replaces |s|
    in the bound |Q||V|(|s| ∘ |r|) of the right-hand side."""
    s = np.asarray(s).real.astype(float)
    n = V.shape[0]
    r_dim = V.shape[1]
    rng = np.random.default_rng(seed)
    aQ, aV, a_s = np.abs(Q), np.abs(V), np.abs(s)
    b_s = a_s if s_bound is None else np.asarray(s_bound, dtype=float)
    scale = float(a_s.max()) if s.size else 0.0
    neg = float(max(0.0, -float(s.min()))) if s.size else 0.0
    psd = _ratio(neg, slack * 4.0 * (m + 2) * u * max(scale, 1e-300)) if neg > 0 else 0.0
    orth = freivalds_identity(lambda r: V.conj().T @ (V @ r), lambda r: r, r_dim, inner=n,
                              lhs_bound=lambda ar: aV.T @ (aV @ ar), rhs_bound=lambda ar: ar,
                              k=k, slack=slack, rng=rng, u=u)
    ident = freivalds_identity(lambda r: x_apply(V @ r), lambda r: Q @ (V @ (s * r)), r_dim, inner=inner,
                               lhs_bound=lambda ar: x_bound(aV @ ar),
                               rhs_bound=lambda ar: aQ @ (aV @ (b_s * ar)),
                               k=k, slack=slack, rng=rng, u=u)
    ratios = {"psd": psd, "orthogonality": orth, "identity": ident}
    return FreivaldsCertificate(accept=all(v <= 1.0 for v in ratios.values()), ratios=ratios,
                                k=int(k), seed=int(seed))

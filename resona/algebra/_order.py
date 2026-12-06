"""
resona.algebra — free probability: free cumulants, freeness, cross-moments.

The canonical coordinates of the response algebra are the FREE cumulants κ_n
(Voiculescu / Speicher).  They linearize composition: κ_n(A⊞B) = κ_n(A) + κ_n(B),
the moment↔cumulant map running over NON-CROSSING partitions (the 2κ₂² vs the
classical 3κ₂² is exactly the free-vs-classical signature).

WHY FREE PROBABILITY IS EVERYWHERE — the free CLT: summing K free copies
(normalized) kills every cumulant beyond the second, κ_{n>2} → 0, so the
spectrum flows to the SEMICIRCLE — the free Gaussian, the universal
attractor.  Every random/disordered/generic system is asymptotically free at
scale; that is why ⊞ keeps appearing.  (Verified: theory/free_clt.py —
κ₄ ∝ 1/K measured.)

FREENESS — the exact condition under which the response composes — is the
vanishing of MIXED cumulants, equivalently of alternating CENTERED moments
τ(Å B̊ Å B̊ …) with Å = A − τ(A).  Their magnitude is the freeness DEFECT: ≈0
(O(1/√N)) for a free pair, O(1) otherwise.  And the CROSS-moments τ(AB…) are the
orientation information the spectrum alone discards (Horn's obstruction).
"""
from __future__ import annotations

from .._core.errors import DomainError

import warnings
from typing import Callable, Mapping, Sequence

import numpy as np

__all__ = ["order_matrix"]
_OLD_ALL = ["free_cumulants", "moments_from_cumulants", "freeness_defect", "cross_moment",
           "order_matrix", "rie_clean", "rie_clean_additive"]


from .._core._backend import _ACCEL

def order_matrix(seq: Sequence[int], m: int | None = None,
                 whiten: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The ORDER matrix of a symbol sequence — the second-order (commutator)
    coordinate of a word in non-commuting operators.

    For a product ∏_t exp(h·A_{x_t}) the Magnus/BCH expansion is
        Ω₁ = h Σ_a n_a A_a      (letter counts only — order-blind),
        Ω₂ = (h²/2) Σ_{a<b} K_ab [A_a, A_b],
        K_ab = #{t₁<t₂ : x_{t₁}=b, x_{t₂}=a} − #{t₁<t₂ : x_{t₁}=a, x_{t₂}=b},
    so K (antisymmetric) is everything the ORDER of the word contributes at
    second order: K ≡ 0 ⇒ the commutator term vanishes (balanced schedules
    such as Thue–Morse).  Computed in one pass (one-hot prefix counts, a single
    matrix product), O(L·m).

    whiten=True → Z_ab = K_ab / √Var₀, with the exact null variance under a
    random shuffle of the same letters, Var₀ = n_a n_b (n_a+n_b+1)/3 (K is a
    centred Mann–Whitney statistic: K = n_a n_b − 2U).  |Z| ≈ 1 is
    shuffle-like; |Z| ≫ 1 is a genuine ordering / drift.
    seq : integer symbols 0..m−1.   Returns (K or Z, counts n_a).
    """
    x = np.asarray(seq, dtype=np.int64).ravel()
    if x.size and x.min() < 0:
        raise DomainError("order_matrix expects non-negative integer symbols 0..m-1")
    mm = int(m) if m is not None else (int(x.max()) + 1 if x.size else 0)
    if x.size and x.max() >= mm:
        raise DomainError(f"symbol {int(x.max())} outside alphabet 0..{mm - 1}")
    H = np.zeros((x.size, mm))
    H[np.arange(x.size), x] = 1.0
    counts = H.sum(axis=0)
    C = H.T @ (np.cumsum(H, axis=0) - H)          # C[a,b] = #{b before a}
    K = np.rint(C - C.T)
    if not whiten:
        return K, counts
    na, nb = counts[:, None], counts[None, :]
    var0 = na * nb * (na + nb + 1.0) / 3.0
    Z = np.divide(K, np.sqrt(var0), out=np.zeros_like(K), where=var0 > 0)
    return Z, counts



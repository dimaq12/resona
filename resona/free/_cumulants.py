"""
resona.free — free probability: free cumulants, freeness, cross-moments.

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

import warnings
from typing import Callable, Mapping, Sequence

import numpy as np

__all__ = ["free_cumulants", "moments_from_cumulants", "freeness_defect", "cross_moment"]
_OLD_ALL = ["free_cumulants", "moments_from_cumulants", "freeness_defect", "cross_moment",
           "order_matrix", "rie_clean", "rie_clean_additive"]


from .._core._backend import _ACCEL

def free_cumulants(moments: Sequence[float]) -> list[float]:
    """Free cumulants κ_1..κ_N from moments m_1..m_N.

    Solves the non-crossing functional equation M(z) = 1 + Σ κ_n zⁿ M(z)ⁿ order by
    order (M(z)=Σ m_k z^k, m_0=1).  E.g. the semicircle has only κ₂=1.
    """
    N = len(moments)
    if N == 0:
        return []
    if _ACCEL is not None:
        out = np.empty(N); _ACCEL.free_cumulants(np.ascontiguousarray(moments, float), out)
        return out.tolist()
    m = np.concatenate([[1.0], np.asarray(moments, float)])
    P = np.zeros((N + 1, N + 1)); P[0, 0] = 1.0           # P[n] = M(z)ⁿ mod z^{N+1}
    for n in range(1, N + 1):
        P[n] = np.convolve(P[n - 1], m)[:N + 1]
    kappa = np.zeros(N + 1)
    for j in range(1, N + 1):
        n = np.arange(1, j)
        kappa[j] = m[j] - float(kappa[n] @ P[n, j - n])
    return kappa[1:].tolist()


def moments_from_cumulants(kappa: Sequence[float]) -> list[float]:
    """Inverse of free_cumulants: moments m_1..m_N from free cumulants κ.

    Solves M(z) = 1 + Σ κ_n zⁿ M(z)ⁿ order by order — the other direction of the
    moment↔free-cumulant bijection.
    """
    kap = np.asarray(kappa, float); N = len(kap)
    if N == 0:
        return []
    if _ACCEL is not None:
        out = np.empty(N); _ACCEL.free_cumulants(np.ascontiguousarray(kap), out, True)
        return out.tolist()
    m = np.zeros(N + 1); m[0] = 1.0
    P = np.zeros((N + 1, N + 1)); P[0, 0] = 1.0           # P[n][d] = [z^d] M(z)ⁿ
    for j in range(1, N + 1):
        # coefficients of degree j−n of Mⁿ need only m[0..j−1] (already known)
        for n in range(1, j + 1):
            d = j - n
            P[n, d] = float(P[n - 1, :d + 1] @ m[d::-1])
        n = np.arange(1, j + 1)
        m[j] = float(kap[n - 1] @ P[n, j - n])
    return m[1:].tolist()


def _htrace(matvec, N, probes, rng, samples=False):
    """Hutchinson estimate of Tr(matvec) with Rademacher probes (the per-probe
    quadratic forms too, when ``samples=True``)."""
    from .._core._backend import _supports_block, _supports_block_xp, _probe_operator
    X = rng.choice([-1.0, 1.0], size=(probes, N))               # same draws as one probe at a time
    _, xp, ref = _probe_operator(matvec, N)
    if xp is not None:                                           # device operator: probes moved once
        Xd = xp.asarray(X.T, like=ref)
        if probes > 1 and _supports_block_xp(matvec, N, xp, ref):
            q = xp.colsum(xp.mod.real(Xd * matvec(Xd)))
        else:
            q = np.array([xp.rdot(Xd[:, p], matvec(Xd[:, p])) for p in range(probes)])
    elif probes > 1 and _supports_block(matvec, N):              # one block matvec (BLAS-3)
        q = np.einsum('pn,np->p', X, np.asarray(matvec(X.T))).real
    else:
        q = np.array([float(x @ matvec(x)) for x in X])
    return (float(q.mean()), q) if samples else float(q.mean())


def freeness_defect(Amv: Callable, Bmv: Callable, N: int, word: str = "ABAB",
                    probes: int = 24, seed: int = 0, with_err: bool = False):
    """|τ(Å B̊ Å …)| for the alternating centered word — the freeness criterion.

    ≈0 (O(1/√N)) ⇔ A and B are free ⇔ their response composes exactly; O(1) marks
    the non-closable residue (correlated eigenbases).  τ(X)=Tr(X)/N via Hutchinson.

    RESOLUTION NOTE: the Hutchinson stderr at default probes is itself
    O(1/√N) — the read reliably separates O(1) (non-free) from small, but
    cannot resolve structure AT the O(1/√N) scale; raise `probes` to push
    the floor down.  ``with_err=True`` → (value, stderr): the scatter of the
    word's per-probe quadratic forms (conditional on the centring traces τ(A),
    τ(B), whose own noise is not propagated).
    """
    rng = np.random.default_rng(seed)
    a = _htrace(Amv, N, probes, rng) / N
    b = _htrace(Bmv, N, probes, rng) / N
    ops = {"A": (lambda x: Amv(x) - a * x), "B": (lambda x: Bmv(x) - b * x)}

    def wordmv(x):
        for ch in reversed(word):
            x = ops[ch](x)
        return x
    tr, q = _htrace(wordmv, N, probes, rng, samples=True)
    val = abs(tr / N)
    if with_err:
        return val, float(np.std(q / N, ddof=1) / np.sqrt(probes)) if probes > 1 else float("nan")
    return val


def cross_moment(matvecs: Mapping[str, Callable], word: str, N: int,
                 probes: int = 24, seed: int = 0, normalize: bool = True,
                 with_err: bool = False):
    """τ(word) = Tr(word)/N for a word in operators, e.g. word='AB' with
    matvecs={'A':..,'B':..} — the orientation info the spectrum discards.
    ``with_err=True`` → (value, stderr) from the per-probe scatter."""
    rng = np.random.default_rng(seed)

    def wordmv(x):
        for ch in reversed(word):
            x = matvecs[ch](x)
        return x
    tr, q = _htrace(wordmv, N, probes, rng, samples=True)
    scale = N if normalize else 1.0
    if with_err:
        se = float(np.std(q, ddof=1) / np.sqrt(probes)) / scale if probes > 1 else float("nan")
        return tr / scale, se
    return tr / scale



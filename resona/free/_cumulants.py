"""
resona.free — free probability: free cumulants, freeness, cross-moments.

The canonical coordinates of the response algebra are the FREE cumulants κ_n
(Voiculescu / Speicher).  They linearize composition: κ_n(A⊞B) = κ_n(A) + κ_n(B),
the moment↔cumulant map running over NON-CROSSING partitions (the 2κ₂² vs the
classical 3κ₂² is exactly the free-vs-classical signature).

WHY FREE PROBABILITY APPEARS IN RANDOM MATRIX THEORY — the free CLT and
Voiculescu's asymptotic freeness theorem: summing K free copies (normalized)
sends higher cumulants κ_{n>2} → 0, so the law converges to the SEMICIRCLE
(the free Gaussian).  Independent sequences of N×N matrices A_N, B_N with
convergent empirical spectral distributions and uniformly bounded operator
norms (or bounded moments of all orders) become asymptotically free as N → ∞
when at least one ensemble has a Haar-unitarily (or Haar-orthogonally)
invariant eigenbasis (e.g. Wigner / Wishart ensembles or U_N B_N U_N^* with
U_N ~ Haar(U(N))).  Mere probabilistic independence is NOT sufficient:
independent random diagonal matrices commute and remain classically
independent, not free (for instance, independent random ±1 diagonals satisfy
τ(ABAB) = 1 ≠ 0 for every even N).  (Verified: theory/free_clt.py —
κ₄ ∝ 1/K measured on unitarily rotated ensembles.)

FREENESS — the exact condition under which the response composes — is the
vanishing of MIXED cumulants, equivalently of alternating CENTERED moments
τ(Å B̊ Å B̊ …) with Å = A − τ(A).  Their magnitude is the freeness DEFECT: ≈0
(O(1/√N)) for a free pair, O(1) otherwise.  And the CROSS-moments τ(AB…) are the
orientation information the spectrum alone discards (Horn's obstruction).
"""
from __future__ import annotations

import warnings
from typing import Callable, Mapping, Sequence

from .._core.errors import InvalidArgument

import numpy as np

__all__ = ["free_cumulants", "moments_from_cumulants", "freeness_defect", "cross_moment"]
_OLD_ALL = ["free_cumulants", "moments_from_cumulants", "freeness_defect", "cross_moment",
           "order_matrix", "rie_clean", "rie_clean_additive"]


from .._core import _backend

def free_cumulants(moments: Sequence[float]) -> list[float]:
    """Free cumulants κ_1..κ_N from moments m_1..m_N.

    Solves the non-crossing functional equation M(z) = 1 + Σ κ_n zⁿ M(z)ⁿ order by
    order (M(z)=Σ m_k z^k, m_0=1).  E.g. the semicircle has only κ₂=1.
    """
    N = len(moments)
    if N == 0:
        return []
    accel = _backend._ACCEL
    if accel is not None:
        out = np.empty(N); accel.free_cumulants(np.ascontiguousarray(moments, float), out)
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
    accel = _backend._ACCEL
    if accel is not None:
        out = np.empty(N); accel.free_cumulants(np.ascontiguousarray(kap), out, True)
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
    quadratic forms too, when ``samples=True``).  Preserves complex values when
    the operator action is complex (e.g. non-commuting products of Hermitian
    matrices such as Pauli X Y Z = i I)."""
    from .._core._backend import _supports_block, _supports_block_xp, _probe_operator, _host
    X = rng.choice([-1.0, 1.0], size=(probes, N))               # same draws as one probe at a time
    is_cplx, xp, ref = _probe_operator(matvec, N)
    if xp is not None:                                           # device operator: probes moved once
        Xd = xp.asarray(X.T, like=ref)
        if probes > 1 and _supports_block_xp(matvec, N, xp, ref):
            prod = Xd * matvec(Xd)
            if is_cplx:
                q = np.asarray(_host(xp.mod.sum(prod, axis=0)), dtype=complex)
            else:
                q = xp.colsum(xp.mod.real(prod))
        else:
            if is_cplx:
                q = np.array([
                    complex(np.sum(np.asarray(_host(Xd[:, p])) * np.asarray(_host(matvec(Xd[:, p])))))
                    for p in range(probes)
                ], dtype=complex)
            else:
                q = np.array([xp.rdot(Xd[:, p], matvec(Xd[:, p])) for p in range(probes)])
    elif probes > 1 and _supports_block(matvec, N):              # one block matvec (BLAS-3)
        Y = np.asarray(matvec(X.T))
        q = np.einsum('pn,np->p', X, Y)
        if not np.iscomplexobj(Y):
            q = np.asarray(q.real, dtype=float)
    else:
        ys = [np.asarray(matvec(x)) for x in X]
        if any(np.iscomplexobj(y) for y in ys):
            q = np.array([complex(np.dot(x, y)) for x, y in zip(X, ys)], dtype=complex)
        else:
            q = np.array([float(np.dot(x, y)) for x, y in zip(X, ys)], dtype=float)
    mean_val = complex(q.mean()) if np.iscomplexobj(q) else float(q.mean())
    return (mean_val, q) if samples else mean_val


#: the alternating centered words the default diagnostic maximizes over —
#: polynomial in each operand up to degree 2, so a pair whose LINEAR centered
#: words all vanish (orthogonal supports, A B = B A = 0) cannot hide
_FREENESS_WORDS = ("ABAB", "A2B2", "A2BAB", "AB2AB")


def _word_tokens(word):
    """('A', 'B2', …) for an alternating word over A, B and their squares A2, B2."""
    if not isinstance(word, str) or not word:
        raise InvalidArgument(
            f"freeness_defect: word {word!r} must be a non-empty alternating string "
            "over 'A', 'B', 'A2', 'B2'"
        )
    toks, i = [], 0
    while i < len(word):
        ch = word[i]
        if ch not in ("A", "B"):
            raise InvalidArgument(f"freeness_defect: word {word!r} must be over "
                                  "'A', 'B', 'A2', 'B2'")
        if word[i + 1:i + 2] == "2":
            toks.append(ch + "2"); i += 2
        else:
            toks.append(ch); i += 1
    if len(toks) < 2 or any(toks[k][0] == toks[k + 1][0] for k in range(len(toks) - 1)):
        raise InvalidArgument(
            f"freeness_defect: word {word!r} must be an alternating mixed word of "
            "at least two factors (e.g. 'ABAB', 'A2B2', 'A2BAB')"
        )
    return tuple(toks)


def freeness_defect(Amv: Callable, Bmv: Callable, N: int, word=None,
                    probes: int = 24, seed: int = 0, with_err: bool = False):
    """|τ(Å B̊ Å …)| over alternating CENTERED words — the freeness diagnostic.

    Freeness (Voiculescu) is the vanishing of τ(P₁(A) Q₁(B) P₂(A) Q₂(B) …) for
    ALL centered polynomials, so this read is a NECESSARY condition tested on a
    finite set of words: an O(1) value DISPROVES freeness (and with it the
    exactness of ⊞), while a small value only says the words tested vanish —
    it does not prove free independence at every higher degree.  For an
    asymptotically free pair the defect is O(1/√N).  τ(X)=Tr(X)/N via Hutchinson.

    ``word=None`` (the default) maximizes over the degree-≤2 alternating words
    ('ABAB', 'A2B2', 'A2BAB', 'AB2AB'), where 'A2' is the centered square
    Å₂ = A² − τ(A²)I: the merely MULTILINEAR word 'ABAB' is identically zero
    for a pair with orthogonal supports (A = diag(1,−1,0,0), B = diag(0,0,1,−1),
    A B = B A = 0), which is not free — 'A2B2' reads 0.25 there.  Pass an
    explicit ``word`` (or a sequence of words) to read exactly that word, or
    that set's maximum.

    RESOLUTION NOTE: the Hutchinson stderr at default probes is itself
    O(1/√N) — the read reliably separates O(1) (non-free) from small, but
    cannot resolve structure AT the O(1/√N) scale; raise `probes` to push
    the floor down.  ``with_err=True`` → (value, stderr) of the DOMINATING
    word: the scatter of its per-probe quadratic forms (conditional on the
    centring traces τ(A), τ(B), τ(A²), τ(B²), whose own noise is not
    propagated).
    """
    words = _FREENESS_WORDS if word is None else ((word,) if isinstance(word, str) else tuple(word))
    if not words:
        raise InvalidArgument("freeness_defect: word must be a word or a non-empty sequence of words")
    toks = [_word_tokens(w) for w in words]
    rng = np.random.default_rng(seed)
    a = _htrace(Amv, N, probes, rng) / N
    b = _htrace(Bmv, N, probes, rng) / N
    sq = {t for tt in toks for t in tt if t.endswith("2")}
    tau2 = {}
    for t in sorted(sq):                       # τ(A²), τ(B²) on the same probes
        mv = Amv if t[0] == "A" else Bmv
        tau2[t] = _htrace(lambda x, mv=mv: mv(mv(x)), N, probes, rng) / N
    ops = {"A": (lambda x: Amv(x) - a * x), "B": (lambda x: Bmv(x) - b * x)}
    for t, t2 in tau2.items():
        mv = Amv if t[0] == "A" else Bmv
        ops[t] = (lambda x, mv=mv, t2=t2: mv(mv(x)) - t2 * x)

    def wordmv(x, tt):
        for t in reversed(tt):
            x = ops[t](x)
        return x

    best = None
    for tt in toks:
        tr, q = _htrace(lambda x, tt=tt: wordmv(x, tt), N, probes, rng, samples=True)
        val = abs(tr / N)
        se = float(np.std(q / N, ddof=1) / np.sqrt(probes)) if probes > 1 else float("nan")
        if best is None or val > best[0]:
            best = (val, se)
    return best if with_err else best[0]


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
    scale = float(N) if normalize else 1.0
    val = tr / scale
    if with_err:
        if probes > 1:
            centered = np.abs(q - q.mean())
            se = float(np.sqrt(np.sum(centered ** 2) / (probes - 1)) / np.sqrt(probes)) / scale
        else:
            se = float("nan")
        return val, se
    return val



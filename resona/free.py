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

__all__ = ["free_cumulants", "moments_from_cumulants", "freeness_defect", "cross_moment",
           "order_matrix", "rie_clean", "rie_clean_additive"]


from .spectral import _ACCEL        # optional C99 kernels (None → numpy path)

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
    from .spectral import _supports_block, _supports_block_xp, _probe_operator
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
        raise ValueError("order_matrix expects non-negative integer symbols 0..m-1")
    mm = int(m) if m is not None else (int(x.max()) + 1 if x.size else 0)
    if x.size and x.max() >= mm:
        raise ValueError(f"symbol {int(x.max())} outside alphabet 0..{mm - 1}")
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


def _stieltjes_at(eigs, points, eta):
    """G_E(x − iη) of the empirical measure, vectorized over all query points."""
    eigs = np.asarray(eigs, float)
    z = np.asarray(points, float) - 1j * eta
    return (1.0 / (z[:, None] - eigs[None, :])).mean(axis=1)


def _rie_shrink(lam, q, eta, loo):
    """ξ_i = λ_i / |1 − q + q·λ_i·G(λ_i − iη)|² for a spectrum without
    structural zeros (the leave-one-out or the plain Stieltjes transform).
    Also returns the per-atom neighbour-density weight w ∈ [0, 1) (loo) or
    ones (plain)."""
    n = len(lam)
    if loo:
        scale = float(np.median(np.abs(lam))) or 1.0
        eta_r = 1.0 / np.sqrt(n) if eta is None else eta / scale
        x = lam / scale
        D = x[:, None] - 1j * eta_r - x[None, :]
        np.fill_diagonal(D, np.inf)                         # drop the self-term …
        g_loo = (1.0 / D).sum(axis=1) / max(n - 1, 1)
        im2 = g_loo.imag ** 2
        w = im2 / (im2 + 0.25)                              # … re-admit by density
        g = ((n - 1) * g_loo + w * (1j / eta_r)) / ((n - 1) + w)
        return lam / np.abs(1.0 - q + q * x * g) ** 2, w
    if eta is None:
        # dimensionless units, as for loo=True: η = N^{-1/2} on λ / median|λ|,
        # so that ξ(c·λ) = c·ξ(λ) (an absolute η would mix units)
        scale = float(np.median(np.abs(lam))) or 1.0
        x = lam / scale
        g = _stieltjes_at(x, x, 1.0 / np.sqrt(n))
        return lam / np.abs(1.0 - q + q * x * g) ** 2, np.ones(n)
    g = _stieltjes_at(lam, lam, eta)
    return lam / np.abs(1.0 - q + q * lam * g) ** 2, np.ones(n)


def _fit_trace(xi, target, cap, w, uniform=False):
    """Rescale ξ_i → ξ_i·(1 + t·w_i) with t solving Σ ξ = target in closed
    form.  Entries the step would push above ``cap`` or below 0 are pinned
    there (their weight set to 0) and t is re-solved on the rest, until no new
    entry is pinned — every round pins at least one more entry, so at most
    len(xi) + 1 rounds.  With w ≡ 1 this is a plain proportional rescaling;
    with the leave-one-out density weight w the correction lands on the bulk
    and leaves isolated spikes untouched.  If the weighted entries alone
    cannot absorb the correction, a proportional pass (w ≡ 1, always feasible
    for 0 < target ≤ n·cap) completes it."""
    xi = xi.copy()
    w = np.asarray(w, float).copy()
    for _ in range(len(xi) + 1):
        den = float(w @ xi)
        if den <= 0.0:
            break
        t = (target - float(xi.sum())) / den
        raw = xi * (1.0 + t * w)
        over, under = raw > cap, raw < 0.0
        if not (over.any() or under.any()):
            xi = raw
            break
        xi[over], xi[under] = cap, 0.0                  # pin, then re-solve t on the rest
        w[over | under] = 0.0
    if not np.isclose(xi.sum(), target, rtol=1e-13, atol=0.0) and not uniform:
        return _fit_trace(xi, target, cap, np.ones(len(xi)), uniform=True)
    return xi


def rie_clean(eigenvalues: Sequence[float], q: float, eta: float | None = None,
              loo: bool = True, preserve_trace: bool = True) -> np.ndarray:
    """FREE DECONVOLUTION of a sample covariance: the rotationally-invariant
    estimator (Ledoit–Péché / Bun–Bouchaud–Potters).

    A sample covariance E (N assets, T observations, q = N/T) is the TRUE
    covariance ⊠-multiplied by Marchenko–Pastur noise.  The RIE inverts that
    free multiplication at the eigenvalue level:

        ξ_i = λ_i / |1 − q + q·λ_i·G_E(λ_i − iη)|² ,

    keeping E's eigenvectors.

    loo=True (default since 4.0): G_E is evaluated in bulk units (λ / median|λ|,
    η = N^{-1/2} there — exactly scale-covariant, ξ(c·λ) = c·ξ(λ)) as the
    LEAVE-ONE-OUT Stieltjes transform, with the atom's own smoothing term
    i/η re-admitted only in proportion to the local neighbour density,
    w = (Im G_loo)² / ((Im G_loo)² + ¼): an isolated spike (Im G_loo → 0)
    no longer annihilates itself, while inside the bulk the η-smoothing is
    kept.  Measured on 84 spiked / unspiked Wisharts (N = 50…400, q = 0.2…0.9,
    heterogeneous bulk): mean Frobenius to the oracle 62.0 → 6.2, bulk error
    below the 3.x estimator in 77/84; the 3×3 array case of GitHub #2
    [83.6, 257.6, 55675.3], q = 1/12 keeps its spike (55675 → 55647) instead
    of returning 0.008.  (The ¼ was set on one benchmark — then held out.)
    loo=False: the 3.x estimator (η = N^{-1/2}, self-term included) — kept
    for reproducibility; it crushes spikes ≫ √N/q in bulk units.  Since 5.2.1
    the default η is taken in the same bulk units (λ / median|λ|) as for
    loo=True, so this estimator is scale-covariant too, ξ(c·λ) = c·ξ(λ);
    before, η = N^{-1/2} was subtracted from λ in its own physical units.

    preserve_trace=True (default since 5.2): for a full-rank PSD spectrum the
    cleaned values are rescaled so that Σ ξ_i = Σ λ_i.  This is an identity of
    the oracle, Σ_i u_iᵀ C u_i = Tr C, and E[Tr E] = Tr C, whereas the
    shrinkage formula alone inflates the trace (measured +5…+8 % at
    q = 0.5, +16…+20 % at q ≈ 0.86 with loo=True).  With loo=True the
    correction is weighted by the neighbour density w above, so it lands on
    the bulk (where the inflation arises) and leaves isolated spikes intact;
    measured on 56 heterogeneous Wisharts (N = 50…400, q = 0.2…0.97, with and
    without spikes) the mean Frobenius distance to the oracle drops
    6.94 → 4.65 and is lower in every configuration.  With loo=False the
    rescaling is proportional.  Values pinned at max λ stay there, so the
    clipping to [0, max λ] is kept.
    preserve_trace=False reproduces the 5.1 values bit for bit.

    q > 1 (N > T): E has N − T structural zeros, which stay exactly zero.  The
    zero atoms are taken in G_E exactly (no η-smoothing): with r positive
    eigenvalues and c = q·r/N (c = 1 when r = T), the formula reduces to the
    same estimator on the positive spectrum alone,
        ξ_i = λ_i / |1 − c + c·λ_i·g₊(λ_i − iη)|²,  g₊ = (1/r) Σ_{λ_j>0} 1/(z − λ_j),
    i.e. the RIE of the T×T companion matrix XXᵀ/T, whose non-zero spectrum
    coincides with E's.  The trace is not rescaled in this regime: the zero
    modes carry a share of Tr C that the positive spectrum cannot recover.
    A spectrum with more than N/q positive eigenvalues is inconsistent with
    q > 1 and is refused (usually a transposed data matrix).

    Cleaned values of a PSD spectrum are clipped to [0, max λ] (near q → 1 the
    smallest eigenvalues sit on the MP hard edge and the formula blows them
    up); N < 30 warns — the RIE is a large-N statement.

    eigenvalues    : eigenvalues of the sample covariance E (ascending or not)
    q              : N/T (dimension over observations), q > 0
    eta            : smoothing width (absolute units); default N^{-1/2} in the
                     units described above
    loo            : leave-one-out Stieltjes transform (see above)
    preserve_trace : rescale a full-rank PSD result to Σ ξ = Σ λ (see above)
    → cleaned eigenvalues ξ (same order); rebuild  Ξ = U·diag(ξ)·Uᵀ  with E's
    eigenvectors U.

    Note: optimal *given E's eigenvectors* — it cannot repair the
    eigenbasis itself; for q → 0 it converges to no-op (E is already good).
    """
    lam = np.asarray(eigenvalues, float)
    if lam.ndim != 1:
        raise ValueError(f"eigenvalues must be a 1-D sequence; got shape {lam.shape}")
    if not np.isfinite(lam).all():
        raise ValueError("eigenvalues must be finite")
    q = float(q)
    if not (np.isfinite(q) and q > 0.0):
        raise ValueError(f"q = N/T (dimension/observations) must be positive; got {q}")
    if eta is not None and not (np.isfinite(eta) and eta > 0.0):
        raise ValueError(f"eta must be positive; got {eta}")
    n = len(lam)
    if n == 0:
        return lam.copy()
    if n < 30:
        warnings.warn(f"rie_clean: N = {n} < 30 — the RIE is an asymptotic "
                      "(large-N) formula; treat the cleaned values as rough",
                      RuntimeWarning, stacklevel=2)
    top = float(np.abs(lam).max())
    psd = bool(lam.min() >= -1e-12 * max(top, 1.0)) and lam.sum() > 0.0
    pos = lam > 1e-10 * top
    r = int(pos.sum())
    if q > 1.0 and psd and r < n:                       # N > T: structural zeros
        if r > np.ceil(n / q * (1.0 + 1e-9)):
            raise ValueError(f"q = {q} implies at most N/q = {n / q:.4g} positive "
                             f"eigenvalues; got {r} — check which way your data "
                             "matrix is oriented")
        lp = lam[pos]
        c = min(q * r / n, 1.0)
        xi = np.zeros_like(lam)
        if r == 1:
            xi[pos] = lp                                # nothing to deconvolve against
        else:
            xi[pos] = np.clip(_rie_shrink(lp, c, eta, loo)[0], 0.0, float(lp.max()))
        return xi
    if q > 1.1:
        raise ValueError(f"q = {q} > 1 requires N − T structural zeros in the "
                         f"spectrum; got {r} positive of {n} — check which way "
                         "your data matrix is oriented")
    xi, w = _rie_shrink(lam, q, eta, loo)
    if np.all(lam >= 0.0) or psd:
        cap = float(lam.max())
        xi = np.clip(xi, 0.0, cap)
        if preserve_trace and psd:
            xi = _fit_trace(xi, float(lam.sum()), cap, w)
    return xi


def rie_clean_additive(eigenvalues: Sequence[float], sigma: float,
                       eta: float | None = None) -> np.ndarray:
    """FREE DECONVOLUTION of additive noise:  E = A + σ·(GOE-like W).

    The optimal rotation-invariant cleaning of the eigenvalues,

        ξ_i = λ_i − 2σ²·Re G_E(λ_i − iη) ,

    i.e. subtract the semicircle ⊞-component at the eigenvalue level (the
    additive counterpart of `rie_clean`; measured: reaches the oracle).
    Same limit: E's eigenvectors are kept.

    eta : smoothing width in the units of λ.  Default: N^{-1/2} in units of
          the spectrum's natural scale s = max(std λ, σ, 1e-12·max|λ|), i.e.
          η = s·N^{-1/2} — so the cleaning is scale-covariant,
          ξ(c·λ, c·σ) = c·ξ(λ, σ).  (Before 5.2.1 the default was the absolute
          η = N^{-1/2}, which mixed units.)
    """
    lam = np.asarray(eigenvalues, float)
    if eta is None:
        n = max(len(lam), 1)
        top = float(np.abs(lam).max()) if len(lam) else 0.0
        scale = max(float(np.std(lam)) if len(lam) else 0.0, abs(float(sigma)),
                    1e-12 * top) or 1.0
        x = lam / scale
        g = _stieltjes_at(x, x, 1.0 / np.sqrt(n)) / scale
    else:
        g = _stieltjes_at(lam, lam, eta)
    xi = lam - 2.0 * sigma ** 2 * np.real(g)
    if np.any(xi < 0.0) and np.all(lam >= 0.0):
        warnings.warn(
            "rie_clean_additive: cleaning drove eigenvalue(s) negative — the "
            "additive model (E = A + σ·W) has broken down, likely σ too large "
            "for this spectrum.  Treat the negative cleaned values as unreliable.",
            stacklevel=2,
        )
    return xi

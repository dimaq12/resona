"""
resona.cost — the Extraction Law: how hard is the answer to extract?

The answer pre-exists in the resolvent field G(z)=(z−A)⁻¹; a solver only EXTRACTS
from it.  The cost of extracting to accuracy ε near a query z follows

        Cost(ε, z)  ~  ε^{-a} · dist(z, Σ*)^{-b},

where Σ* is the NON-removable singular set (edges / branch points / shocks /
continua — NOT isolated poles, which deflate away).  Φ₁ = Tr(A)²/Tr(A²) is the
GLOBAL summary (low ⇒ structured/cheap, high ⇒ genuine frontier).

The operational test — REMOVABLE vs GENUINE — is lift-rank SATURATION: lift a
signal to its trajectory (Hankel) operator at growing window k.  If the effective
rank SATURATES, the singularity is removable → a finite chart linearizes it →
EXTRACTABLE.  If the rank keeps GROWING with k, there is no finite chart →
a genuine wall (structureless, e.g. aˣ mod N).  This is the dial that says
dequantizable-vs-quantum, easy-vs-hard, from the signal itself.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = ["lift_rank", "is_extractable", "level_spacing_ratio", "rmt_class", "weyl_exponent",
           "mp_rank", "extraction_cost", "fit_law"]


def lift_rank(signal: Sequence, k: int = 60) -> float:
    """Effective rank of the trajectory (Hankel) operator of a signal at window k.
    = (Σσ²)²/Σσ⁴ of the Hankel singular values — the size of the linearizing chart.

    Needs at least ``2*k - 1`` samples to fill the (k × k) Hankel window; a
    shorter signal builds a degenerate/empty operator and is rejected.  A
    constant or all-zero signal has no trajectory structure → NaN."""
    s = np.asarray(signal, float)
    if len(s) < 2 * k - 1:
        raise ValueError(f"lift_rank needs len(signal) >= 2*k-1 = {2 * k - 1} "
                         f"for window k={k}, got {len(s)}")
    s = (s - s.mean()) / (s.std() + 1e-12)
    H = np.lib.stride_tricks.sliding_window_view(s[:2 * k - 1], k)   # Hankel view, no copy
    s2 = np.linalg.svd(H, compute_uv=False) ** 2
    if (s2 ** 2).sum() < 1e-30:                      # constant/zero signal → no chart
        return float("nan")
    return float(s2.sum() ** 2 / (s2 ** 2).sum())


def is_extractable(signal: Sequence, windows: Sequence[int] = (20, 40, 80, 120),
                   grow: float = 0.25) -> tuple[bool, list]:
    """The REMOVABLE-vs-GENUINE dichotomy, read by lift-rank saturation.

    REMOVABLE singularity (shock, exceptional point, pole): a FINITE lift
    linearizes it — the trajectory rank SATURATES with the window; the
    apparent wall is a coordinate artifact and the answer extracts through
    it.  GENUINE wall (structureless, e.g. aˣ mod N): rank GROWS ~ window —
    no finite chart exists, extraction stays extensive.

    Returns (extractable: bool, ranks: list).  The binary cutoff (`grow`)
    was calibrated on sharp walls; for borderline dynamics (e.g. Lorenz at
    coarse sampling) read the RANK CURVE itself — see
    examples/science/koopman_dynamics.py, where the curve is unambiguous
    while the binary is lenient.
    """
    n = len(np.asarray(signal))
    # a window k needs 2*k-1 samples (see lift_rank) — drop windows the signal
    # cannot fill rather than building a degenerate Hankel.
    usable = [k for k in windows if n >= 2 * k - 1]
    if len(usable) < 2:
        raise ValueError(f"is_extractable needs >=2 windows the signal can fill "
                         f"(each needs 2*k-1 samples); signal length {n} fills "
                         f"only {usable} of windows {tuple(windows)}")
    ranks = [lift_rank(signal, k) for k in usable]
    # genuine if the rank is still climbing with the window (chart never closes)
    growth = (ranks[-1] - ranks[-2]) / (usable[-1] - usable[-2])
    extractable = growth < grow and ranks[-1] < 0.4 * usable[-1]
    return bool(extractable), ranks


def level_spacing_ratio(eigenvalues: Sequence, eps: float = 1e-9) -> float:
    """The integrability detector: mean consecutive level-spacing ratio
    ⟨r⟩ = ⟨min(s_i, s_{i+1}) / max(s_i, s_{i+1})⟩ of a spectrum.

        ⟨r⟩ ≈ 0.386  → Poisson statistics → integrable (a lift EXISTS)
        ⟨r⟩ ≈ 0.531  → GOE level repulsion → chaotic (no lift)
        (GUE 0.600, GSE 0.676; rigid picket-fence → 1.)

    Unfolding-free (ratios cancel the local density), 3 lines, O(N log N).

    LOUD CAVEAT (a real numerics trap): RESOLVE ALL SYMMETRY SECTORS FIRST.
    Levels from different sectors do not repel; mixing sectors overlays
    independent series and FAKES Poisson — an un-projected chaotic Hamiltonian
    will read "integrable".  Project H into one sector (one reflection /
    momentum / magnetization sector) before calling this.
    """
    s = np.diff(np.sort(np.asarray(eigenvalues, float)))
    s = s[s > eps]
    if s.size < 2:                                   # need two spacings for a ratio
        return float("nan")
    return float(np.mean(np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])))


def rmt_class(eigenvalues: Sequence, deg: int = 8) -> tuple[str, float]:
    """Random-matrix UNIVERSALITY CLASS of a spectrum — Poisson / GOE / GUE / GSE —
    from the rigidity meter  R4 = ω₄(sorted UNFOLDED spacings),
        ω_k(s) = (s_max − s_{[M/k]}) / (|s_max| + |s_min|) − (1 − 1/k).

    The companion to `level_spacing_ratio` (which returns ⟨r⟩): R4 reads the same
    physics from the spacing-tail rigidity and resolves all FOUR Dyson classes —
    measured strictly ordered against the calibrated reference centres
    Poisson(+0.199) > GOE(+0.009) > GUE(−0.080) > GSE(−0.230),
    Spearman(R4, β) ≈ −0.95 (matrix-free-friendly: works on a window of interior
    eigenvalues, not just the full spectrum).  Returns (class, R4); a spectrum
    too short to unfold (< 5 levels) returns ("undetermined", nan).

    Unfolds internally (smooth empirical CDF → the local density flattened).

    Caveats.  (1) needs an UNFOLDABLE spectrum — a single smooth density;
    a multi-band / multi-sector spectrum must be split first (the same trap as
    `level_spacing_ratio` — resolve symmetry sectors).  (2) R4 is a POSITIVELY-BIASED
    rigidity proxy, not a β-on-the-nose readout — trust the class, not the decimals.
    (3) a SINGLE realization is NOISY near class boundaries (GOE↔GUE are only ~2σ
    apart at D≈600) — average R4 over realizations, or use large D, for a confident
    class; Poisson-vs-chaotic is robust per-draw.
    """
    lam = np.sort(np.asarray(eigenvalues, float))
    D = len(lam)
    if D < 5:                                       # too short to unfold meaningfully
        return "undetermined", float("nan")
    coef = np.polyfit(lam, np.arange(D) + 0.5, deg=min(deg, max(2, D // 8)))   # smooth CDF
    s = np.diff(np.polyval(coef, lam))                          # unfolded spacings
    s = np.sort(s[s > 0])
    if s.size < 2:                                  # degenerate spacings → undetermined
        return "undetermined", float("nan")
    idx = max(0, len(s) // 4 - 1)                   # never wrap to s[-1] on a short tail
    R4 = (s[-1] - s[idx]) / (abs(s[-1]) + abs(s[0]) + 1e-15) - 0.75
    refs = {"Poisson": 0.199, "GOE": 0.009, "GUE": -0.080, "GSE": -0.230}
    cls = min(refs, key=lambda c: abs(R4 - refs[c]))
    return cls, float(R4)


def weyl_exponent(eigenvalues: Sequence, k: float = 2.0,
                  projective: bool = True) -> tuple[float, float]:
    """The Weyl growth exponent α of an ordered level sequence λ_n ~ c·n^α.

    projective=True (default): the 4-point quantile CROSS-RATIO at geometric
    scale k,
        CR_k = (λ_N − λ_{N/k²})(λ_{N/k} − λ_{N/k³}) / [(λ_N − λ_{N/k})(λ_{N/k²} − λ_{N/k³})]
             → 2 + k^α + k^{−α}  = 2 + 2 cosh(α ln k),
    so α = arccosh((CR_k − 2)/2) / ln k.  A cross-ratio is invariant under
    EVERY Möbius map T(λ) = (aλ+b)/(cλ+d): an unknown energy shift E₀, a
    rescaling, or reading the levels through a resolvent (z − λ)⁻¹ leave the
    read unchanged — to machine precision (the plain log-ratio read breaks
    under all three).
    projective=False: the classic scale-invariant read α = −ln(λ_{N/k}/λ_N)/ln k
    (needs λ > 0, not shift-invariant).

    eigenvalues : levels IN INDEX ORDER n = 1..N (not re-sorted: a decreasing
                  Möbius map such as a resolvent reverses the values but not
                  the index).  Fractional indices N/k^j are linearly interpolated.
    Returns (alpha, invariant): α and the raw CR_k (or the ratio λ_{N/k}/λ_N).

    Note: an ASYMPTOTIC read — sub-leading Weyl terms (c₁ n^β, β < α) bias it
    at finite N as (N/k³)^{β−α}; use the largest k³ ≪ N the data allow.
    """
    lam = np.asarray(eigenvalues, float)
    N = len(lam)
    if N < 8:
        raise ValueError(f"weyl_exponent needs at least 8 levels, got {N}")
    if not k > 1.0:
        raise ValueError(f"scale factor k must be > 1, got {k}")
    if N / k ** (3 if projective else 1) < 1.0:
        raise ValueError(f"k={k} too large for N={N} levels (need N/k^3 ≥ 1)")
    idx = np.arange(1.0, N + 1.0)
    q = lambda pos: float(np.interp(pos, idx, lam))
    q0, q1 = q(float(N)), q(N / k)
    if not projective:
        ratio = q1 / q0
        if not ratio > 0:
            raise ValueError("projective=False needs positive levels; use projective=True")
        return float(-np.log(ratio) / np.log(k)), float(ratio)
    q2, q3 = q(N / k ** 2), q(N / k ** 3)
    denom = (q0 - q1) * (q2 - q3)
    if denom == 0.0:
        raise ValueError("degenerate quantiles (repeated levels) — cross-ratio undefined")
    cr = (q0 - q2) * (q1 - q3) / denom
    return float(np.arccosh(max(1.0, 0.5 * (cr - 2.0))) / np.log(k)), float(cr)


def mp_rank(A, N: int | None = None, probes: int = 32, rtol: float = 1e-8,
            seed: int = 0, gram: bool = False, center: bool = False) -> tuple[float, float]:
    """Rank of an operator — or of a DATA matrix — from `probes` sketch
    products: a Gaussian sketch Y = A·G (G ∈ R^{n×p}), two reads.

    1. sketch rank — #singular values of Y above rtol·σ₁.  When rank(A) < p
       this IS rank(A) (with probability 1); when rank(A) ≥ p it saturates at
       p (read it as "≥ p").
    2. effective rank — the participation ratio (Tr B)²/Tr B² of B = AᴴA
       (same non-zero spectrum as A Aᴴ), estimated WITHOUT the sketch's
       Marchenko–Pastur bias: the naive ‖Y‖⁴_F/‖YᴴY‖²_F inflates Tr B² by the
       diagonal self-contractions E(gᵀBg)² = (Tr B)² + 2 Tr B²; the
       U-statistics over DISTINCT probe pairs i≠j,
           Tr B²  ≈ mean_{i≠j} |g_iᵀ B g_j|²,   (Tr B)² ≈ mean_{i≠j} (g_iᵀBg_i)(g_jᵀBg_j),
       are unbiased, so the ratio is consistent.

    A may be
      * a square operator (matvec / LinearOperator / sparse / dense), as before;
      * a RECTANGULAR 2-D array or sparse matrix X (m×n, m ≠ n) — e.g. a
        sub-patch data matrix: the read is the effective rank of the
        covariance XᴴX, sketched from the smaller side (min(m, n) columns of G);
      * with ``gram=True``: an already-formed PSD Gram / covariance C (square)
        — the read is (Tr C)²/Tr C² via the quadratic forms gᵢᵀCgⱼ, NOT the
        participation ratio of C² that the default (operator) reading gives.
        ``mp_rank(X)`` and ``mp_rank(XᴴX, gram=True)`` read the same quantity.
      * ``center=True`` (data matrices only): the rank of the CENTRED covariance
        (X − 1x̄)ᴴ(X − 1x̄) — the column mean is removed inside the sketch
        (one line, X is never copied; sparse stays sparse).  Without it a
        non-zero mean adds a rank-one spike that drags the read toward 1.

    Returns (sketch_rank, effective_rank).

    Note: the effective rank is a PARTICIPATION ratio — it equals the true
    rank only for a flat nonzero spectrum; decaying spectra read lower (that
    is what it measures).  It is a ratio of noisy estimates: raise `probes`
    for a tighter read.
    """
    from .spectral import (_as_operator, _supports_block, _supports_block_xp, _asarray,
                           _host, _put, _probe_operator, _xp)
    p = int(probes)
    if p < 2:
        raise ValueError("mp_rank needs probes ≥ 2 (the U-statistic uses distinct pairs)")
    if center and gram:
        raise ValueError("center=True applies to a data matrix X (rows = samples), not to a Gram matrix")
    rng = np.random.default_rng(seed)
    shape = getattr(A, "shape", None)
    rect = shape is not None and len(shape) == 2 and shape[0] != shape[1] and not callable(A)
    if rect:
        if gram:
            raise ValueError("gram=True expects a square PSD Gram/covariance matrix")
        m, n = int(shape[0]), int(shape[1])
        X = A if hasattr(A, "tocsr") else _asarray(A)          # a device X stays on its device
        if n <= m:                                   # sketch the column side: B = XᴴX
            Y = _asarray(X @ _put(rng.standard_normal((n, p)), X))
            if center:                               # (I − 11ᵀ/m) X G  =  Y − mean₀(Y)
                Y = Y - Y.mean(axis=0, keepdims=True)
        else:                                        # sketch the row side: X Xᴴ, same spectrum
            G = rng.standard_normal((m, p))
            if center:                               # Xᴴ (I − 11ᵀ/m) G  =  Xᴴ (G − mean₀(G))
                G = G - G.mean(axis=0, keepdims=True)
            Y = _asarray(X.conj().T @ _put(G, X))
        dim = min(m, n)
        Gm = Y.conj().T @ Y
    else:
        matvec, dim = _as_operator(A, N)
        G = rng.standard_normal((dim, p))
        explicit = isinstance(A, np.ndarray) or hasattr(A, "tocsr") or _xp(A) is not None
        xp = ref = None
        if _xp(A) is not None:                       # device matrix: the sketch goes to it once
            xp, ref = _xp(A), A
        elif not explicit:
            _, xp, ref = _probe_operator(matvec, dim)   # a matvec that speaks device arrays
        if xp is not None:
            G = _put(G, ref)
            Y = (matvec(G) if explicit or _supports_block_xp(matvec, dim, xp, ref)
                 else xp.mod.stack([matvec(G[:, j]) for j in range(p)], 1))
        else:
            Y = (np.asarray(matvec(G)) if explicit or _supports_block(matvec, dim)
                 else np.column_stack([np.asarray(matvec(G[:, j])) for j in range(p)]))
        if center:                                   # square data matrix: centre its rows
            Y = Y - Y.mean(axis=0, keepdims=True)
        Gm = (G.T @ Y) if gram else (Y.conj().T @ Y)  # (gᵢᵀ C gⱼ)  vs  (gᵢᵀ AᴴA gⱼ)
    sv = _host(np.linalg.svd(Y, compute_uv=False))   # device sketch: only p numbers and
    Gm = _host(Gm)                                   # the p×p Gram cross to the host
    if sv.size == 0 or sv[0] == 0.0:
        return 0.0, 0.0
    sketch = float(np.sum(sv > rtol * sv[0]))
    d = np.real(np.diag(Gm))
    off = ~np.eye(p, dtype=bool)
    t2 = float(np.mean(np.abs(Gm[off]) ** 2))
    t11 = float((d.sum() ** 2 - (d ** 2).sum()) / (p * (p - 1)))
    eff = float(np.clip(t11 / t2, 1.0, dim)) if t2 > 0 else 0.0
    return sketch, eff


def extraction_cost(eps, dist, a: float = 1.0, b: float = 1.0,
                    c: float = 1.0) -> np.ndarray:
    """The law value  Cost = c · ε^{-a} · dist^{-b}."""
    return c * np.asarray(eps, float) ** (-a) * np.asarray(dist, float) ** (-b)


def fit_law(costs, eps, dist) -> tuple[float, float, float]:
    """Fit (a, b, c) of Cost ~ c·ε^{-a}·dist^{-b} by log-log least squares."""
    L = np.log(np.asarray(costs, float))
    A = np.column_stack([-np.log(eps), -np.log(dist), np.ones_like(L)])
    a, b, logc = np.linalg.lstsq(A, L, rcond=None)[0]
    return float(a), float(b), float(np.exp(logc))

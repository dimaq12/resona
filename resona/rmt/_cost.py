"""
resona.rmt — the Extraction Law: how hard is the answer to extract?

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

from .._core.errors import DomainError, InvalidArgument, NonFiniteInput, OperatorAccessError, ShapeError, UnsupportedType

import functools
import math
from typing import NamedTuple, Sequence

import numpy as np

__all__ = ["level_spacing_ratio", "rmt_class", "weyl_exponent", "mp_rank", "mp_spikes", "MPSpikes", "mp_shrink"]
_OLD_ALL = ["lift_rank", "is_extractable", "level_spacing_ratio", "rmt_class", "weyl_exponent",
           "mp_rank", "mp_spikes", "MPSpikes", "mp_shrink", "extraction_cost", "fit_law"]


from .._core._shrink import (MPSpikes, _SHRINK_MODES, _mp_fit, _shrink_values)
from .._core._backend import (_as_operator, _asarray, _host, _mean0, _probe_operator, _put, _supports_block, _supports_block_xp, _svdvals, _xp)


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

    `eps` is RELATIVE: spacings ≤ eps·max(ptp(λ), max|λ|) count as degenerate
    (coincident levels) and are dropped, so ⟨r⟩ is invariant under λ → c·λ for
    any c > 0 (an absolute cut erased every spacing of a spectrum scaled by 1e-13).
    """
    lam = np.sort(np.asarray(eigenvalues, float))
    s = np.diff(lam)
    if lam.size:                                     # max(hi,0) − min(lo,0) = max(ptp, max|λ|)
        s = s[s > eps * (max(lam[-1], 0.0) - min(lam[0], 0.0))]
    if s.size < 2:                                   # need two spacings for a ratio
        return float("nan")
    a, b = s[:-1], s[1:]
    return float((np.minimum(a, b) / np.maximum(a, b)).mean())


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
        raise InvalidArgument(f"weyl_exponent needs at least 8 levels, got {N}")
    if not k > 1.0:
        raise InvalidArgument(f"scale factor k must be > 1, got {k}")
    if N / k ** (3 if projective else 1) < 1.0:
        raise DomainError(f"k={k} too large for N={N} levels (need N/k^3 ≥ 1)")
    idx = np.arange(1.0, N + 1.0)
    q = lambda pos: float(np.interp(pos, idx, lam))
    q0, q1 = q(float(N)), q(N / k)
    if not projective:
        ratio = q1 / q0
        if not ratio > 0:
            raise DomainError("projective=False needs positive levels; use projective=True")
        return float(-np.log(ratio) / np.log(k)), float(ratio)
    q2, q3 = q(N / k ** 2), q(N / k ** 3)
    denom = (q0 - q1) * (q2 - q3)
    if denom == 0.0:
        raise DomainError("degenerate quantiles (repeated levels) — cross-ratio undefined")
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
    from .._core._backend import _as_operator, _supports_block, _supports_block_xp, _asarray, _host, _mean0, _put, _probe_operator, _svdvals, _xp
    p = int(probes)
    if p < 2:
        raise InvalidArgument("mp_rank needs probes ≥ 2 (the U-statistic uses distinct pairs)")
    if center and gram:
        raise DomainError("center=True applies to a data matrix X (rows = samples), not to a Gram matrix")
    rng = np.random.default_rng(seed)
    shape = getattr(A, "shape", None)
    rect = shape is not None and len(shape) == 2 and shape[0] != shape[1] and not callable(A)
    if rect:
        if gram:
            raise DomainError("gram=True expects a square PSD Gram/covariance matrix")
        m, n = int(shape[0]), int(shape[1])
        X = A if hasattr(A, "tocsr") else _asarray(A)          # a device X stays on its device
        if n <= m:                                   # sketch the column side: B = XᴴX
            Y = _asarray(X @ _put(rng.standard_normal((n, p)), X))
            if center:                               # (I − 11ᵀ/m) X G  =  Y − mean₀(Y)
                Y = Y - _mean0(Y)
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
            Y = Y - _mean0(Y)
        Gm = (G.T @ Y) if gram else (Y.conj().T @ Y)  # (gᵢᵀ C gⱼ)  vs  (gᵢᵀ AᴴA gⱼ)
    sv = _svdvals(Y)                                 # device sketch: only p numbers and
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


def _real_eps(dtype) -> float:
    """Machine ε of the real counterpart of a numpy or namespace dtype (float64 if not inexact)."""
    try:
        dt = np.dtype(dtype)
    except TypeError:
        dt = np.dtype(str(dtype).rpartition(".")[2])
    return float(np.finfo(dt).eps) if np.issubdtype(dt, np.inexact) else float(np.finfo(np.float64).eps)


def _linalg_errors(xp) -> tuple:
    """The non-convergence exceptions of numpy and of X's namespace (torch.linalg.LinAlgError)."""
    extra = getattr(getattr(xp.mod, "linalg", None), "LinAlgError", None) if xp is not None else None
    return (np.linalg.LinAlgError,) + ((extra,) if isinstance(extra, type) else ())


def _all_finite(X, xp) -> bool:
    """True iff every entry of X is finite — one reduction on X's own device
    (a single scalar crosses to the host; the matrix itself never does).
    A finite sum proves every entry finite (inf/nan propagate through a sum);
    only a non-finite sum — a bad entry, or overflow of huge finite ones —
    pays for the exact entrywise test."""
    if xp is None:
        if X.size <= 16384:                      # small: the entrywise test is cheapest
            return bool(np.isfinite(X).all())
        with np.errstate(over="ignore", invalid="ignore"):
            tot = np.add.reduce(X, axis=None)
        if X.dtype.kind == "c":
            if math.isfinite(tot.real) and math.isfinite(tot.imag):
                return True
        elif math.isfinite(tot):
            return True
        return bool(np.isfinite(X).all())
    if bool(xp.mod.isfinite(xp.mod.sum(X))):
        return True
    return bool(xp.mod.all(xp.mod.isfinite(X)))


def mp_spikes(X, center: bool = False) -> MPSpikes:
    """How many singular directions of a DATA matrix X (m×n) stand above the
    Marchenko–Pastur noise bulk — the signal rank of X = S + σZ, σ unknown.

    The noise level is read from the bulk itself (Gavish–Donoho 2014:
    σ̂² = median(λ)/μ_β, λ the eigenvalues of XᴴX/max(m, n) — the smaller Gram,
    one GEMM + one eigvalsh, on X's device for torch / CuPy — β = min/max, μ_β
    the exact MP median), refined to a fixed point that takes the r counted
    spikes OUT: the d−r bulk values are the noise on the (D−r)×(d−r)
    complement of the signal, an MP law of ratio (d−r)/(D−r) scaled by (D−r)/D
    — with many spikes the plain median over-reads σ² and under-counts (see
    tests/test_mp_spikes.py for the measured counts).  Then
        spikes  = #{λ > the bulk edge}           (the complement's MP edge)
        gd_rank = #{λ > σ̂²·λ*(β)²}             (Gavish–Donoho optimal hard threshold)
    Truncating the SVD at ``gd_rank`` is the GD denoiser of S (measured: Frobenius
    error to S 0.24 vs 0.78 for raw X on a 400×150 rank-10 matrix); `mp_shrink`
    does this and the optimal continuous shrinkers in one call.

    ``spikes`` counts at the edge itself, where the top noise eigenvalue sits
    with O(max(m,n)^{-2/3}) Tracy–Widom scatter: on pure noise it reads 0 or 1;
    ``gd_rank`` sits safely above the edge.  The median is robust while the
    spikes are a minority of the min(m, n) values.  Unlike `mp_rank`
    (a sketch of rank and participation ratio, matrix-free) this needs the
    explicit matrix and has no saturation.  ``center=True`` removes the
    column means first (rows = samples).

    Precision.  In double precision λ comes from eigvalsh of the smaller Gram;
    in single precision (float32 / complex64) forming the Gram would square the
    condition number and drown the bulk under a large outlier (ε·λ_max ≫ σ²),
    so λ = s²/max(m, n) from the singular values of X itself, on X's device.

    Degenerate inputs.  A noiseless matrix of exact rank r < min(m, n) reads
    σ̂² = 0, edge = eps_floor and spikes = gd_rank = r, where eps_floor is the
    round-off level of λ (64·ε·λ_max from the Gram, (32·ε)²·λ_max from singular
    values; ε of X's dtype); the zero matrix reads (0, 0, 0.0, 0.0).
    A 1×n or m×1 matrix has a single eigenvalue and no bulk to compare it with:
    it reads 0 spikes unless it is noiseless.  An empty matrix or non-finite
    entries raise ValueError.
    """
    from .._core._backend import _asarray, _astype, _dtype_of, _host, _mean0, _svdvals, _xp
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = _asarray(X)
    if len(X.shape) != 2:
        raise ShapeError("mp_spikes needs a 2-D data matrix")
    m, n = int(X.shape[0]), int(X.shape[1])
    if m == 0 or n == 0:
        raise ShapeError(f"mp_spikes needs a non-empty data matrix, got shape {(m, n)}")
    xp = _xp(X)
    dt = _dtype_of(X)
    if dt == object or not (np.issubdtype(dt, np.number) or dt == np.bool_):
        raise UnsupportedType(f"mp_spikes needs a numeric data matrix, got dtype {dt}")
    if xp is None:
        if not np.issubdtype(X.dtype, np.inexact):
            X = X.astype(np.float64)
        elif X.dtype == np.float16:
            X = X.astype(np.float32)
    elif dt.kind in "biu" or dt == np.float16:
        X = _astype(X, np.float64 if dt.kind in "biu" else np.float32)
    if not _all_finite(X, xp):
        raise NonFiniteInput("mp_spikes: X contains non-finite entries")
    if center:
        X = X - _mean0(X)
    d, D = min(m, n), max(m, n)
    eps = _real_eps(X.dtype)
    try:
        if eps > 1e-12:                          # single precision: singular values of X
            sv = np.asarray(_svdvals(X), dtype=np.float64)
            return _mp_fit(sv ** 2 / D, d, D, (32.0 * eps) ** 2)
        G = (X.conj().T @ X) if n <= m else (X @ X.conj().T)
        lam = np.linalg.eigvalsh(G) if xp is None else _host(xp.mod.linalg.eigvalsh(G))
    except _linalg_errors(xp) as exc:
        raise NonFiniteInput("mp_spikes: eigendecomposition failed (non-finite entries?)") from exc
    return _mp_fit(lam / D, d, D, 64.0 * eps)


def mp_shrink(X, mode: str = "optshrink", center: bool = False, sigma: float | None = None):
    """Optimal singular-value shrinkage of a noisy data matrix X = S + σZ (m×n),
    or of a batch (..., m, n) — the estimate Ŝ = Σ η(s_i) u_i v_iᴴ of the
    low-rank signal S, with the same shape, dtype and device as X.

    Z has i.i.d. unit-variance entries; d = min(m, n), D = max(m, n), β = d/D.
    The singular values of the noise fill the Marchenko–Pastur bulk with edge
    σ√D·(1 + √β); a signal direction is visible only above it.  Modes:

      "optshrink"      Nadakuditi's data-driven OptShrink (IEEE Trans. Inf.
                       Theory 60, 2014): the r̂ = `mp_spikes` count of
                       directions above the edge are kept with weights
                           η_i = −2·D(s_i)/D′(s_i),
                       D the D-transform of the empirical bulk s_{r̂+1..d} on the
                       (m−r̂)×(n−r̂) noise complement.  Frobenius-optimal for any
                       bi-unitarily invariant noise; σ enters only through r̂.
      "gavish_donoho"  the Gavish–Donoho (2017) optimal Frobenius shrinker:
                       with y = s/(σ√D),  η(y) = √((y² − β − 1)² − 4β) / y for
                       y > 1 + √β, else 0  (η in units of σ√D).
      "hard"           Gavish–Donoho optimal hard threshold: keep s_i unchanged
                       iff s_i > λ*(β)·σ√D — truncation at `mp_spikes(X).gd_rank`.
      "soft"           soft threshold at the bulk edge: max(s_i − √(edge·D), 0),
                       edge as in `mp_spikes` (σ²(1+√β)² when σ is given).

    sigma=None estimates σ per matrix from the bulk median (the `mp_spikes` fixed
    point on the exact Marchenko–Pastur median); a given sigma (≥ 0, the entrywise
    noise standard deviation) is used for every matrix of a batch.  A noiseless
    matrix (σ̂ = 0 or sigma=0) is returned with only its round-off modes removed.
    A single row or column (min(m, n) = 1) has one singular value and no bulk to
    read σ from: sigma=None raises ValueError there — pass sigma explicitly.
    Non-finite entries raise ValueError before any factorization.

    center=True treats rows as samples: the column means x̄ = mean over the
    m rows (axis −2, per matrix of a batch) are subtracted, the centred matrix
    is shrunk, and the means are added back, Ŝ = shrink(X − 1x̄) + 1x̄.

    One compact SVD per matrix, batched, on X's device (numpy, torch, CuPy);
    only the d singular values of each matrix go to the host for σ̂ and η, and
    the d weights return — the matrix itself never leaves its device.
    """
    from .._core._backend import _asarray, _dtype_of, _host, _put, _xp
    if mode not in _SHRINK_MODES:
        raise InvalidArgument(f"mp_shrink mode must be one of {_SHRINK_MODES}, got {mode!r}")
    if sigma is not None:
        try:
            sigma = float(sigma)
        except (TypeError, ValueError) as exc:
            raise InvalidArgument(f"sigma must be a non-negative number or None, got {sigma!r}") from exc
        if not (np.isfinite(sigma) and sigma >= 0.0):
            raise InvalidArgument(f"sigma must be a finite non-negative number or None, got {sigma}")
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = _asarray(X)
    shape = tuple(int(k) for k in X.shape)
    if len(shape) < 2:
        raise ShapeError(f"mp_shrink needs a matrix (m, n) or a batch (..., m, n), got shape {shape}")
    if 0 in shape:
        raise ShapeError(f"mp_shrink needs a non-empty input, got shape {shape}")
    xp = _xp(X)
    if xp is None and not np.issubdtype(X.dtype, np.inexact):
        X = X.astype(np.float64)
    m, n = shape[-2], shape[-1]
    if sigma is None and min(m, n) == 1:
        raise OperatorAccessError("mp_shrink(..., sigma=None) needs min(m, n) >= 2 to estimate "
                         "noise from the bulk; pass sigma explicitly")
    if not _all_finite(X, xp):
        raise NonFiniteInput("mp_shrink: X contains non-finite entries")
    mean = None
    if center:
        mean = (X.mean(-2, keepdim=True) if xp is not None and hasattr(X, "clone")
                else X.mean(axis=-2, keepdims=True))
        X = X - mean
    try:
        U, s, Vh = (np.linalg.svd(X, full_matrices=False) if xp is None
                    else xp.mod.linalg.svd(X, full_matrices=False))
    except _linalg_errors(xp) as exc:
        raise NonFiniteInput("mp_shrink: SVD failed (non-finite entries?)") from exc
    sh = np.asarray(_host(s), dtype=np.float64)
    if not np.all(np.isfinite(sh)):
        raise NonFiniteInput("mp_shrink: the input contains non-finite entries")
    eps = _real_eps(s.dtype)
    flat = sh.reshape(-1, sh.shape[-1])
    eta = np.stack([_shrink_values(v, m, n, mode, sigma, eps) for v in flat]).reshape(sh.shape)
    eta = eta.astype(_dtype_of(s), copy=False)
    eta = eta if xp is None else _put(eta, s)   # dtype follows s
    out = (U * eta[..., None, :]) @ Vh
    if mean is not None:
        out = out + mean
    return out if xp is not None else out.astype(X.dtype, copy=False)



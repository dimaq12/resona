"""
operator.probe(..., hermitian=False) — the non-Hermitian probe: a complex Ritz CLOUD.

THE WARNING COMES FIRST.  For a non-normal operator, Ritz values are NOT
eigenvalue estimates in the Hermitian sense: they live in the numerical range
and can sit far from any eigenvalue — that distance IS the pseudospectrum
phenomenon (see `defect.pseudospectral_radius`, the ε^{1/q} bloom).
This module therefore ships a deliberately SMALL object: probe + read only.
There is no compose — free probability for non-normal operators without
extra structure does not exist, and we do not fake it.

What the cloud is good for, with the right epistemics:
- `abscissa()`  — max Re of the cloud: an estimate (from below) of the
  NUMERICAL abscissa ω(A) = max Re W(A) — the dial of TRANSIENT growth
  (d/dt ‖e^{tA}‖ at t=0⁺).  For non-normal A it can sit far ABOVE the
  spectral abscissa: that gap is the pseudospectrum phenomenon, and it is
  physical (transients grow even when every eigenvalue decays).
- `radius()`    — max |cloud|: between the spectral and the numerical radius.
  For row-stochastic/Markov operators the leading mode is normal-like and
  this reads the mixing structure reliably.
- `nodes`       — the raw cloud: Koopman/DMD frequencies, Markov spectra,
  damping rates; for NORMAL operators these are ordinary Ritz values and
  converge to eigenvalues.
"""
from __future__ import annotations

import math
import numpy as np

from .._core.errors import InvalidArgument, NonFiniteInput, OperatorAccessError

__all__ = ["NonHermitianSpectrum", "cloud"]


def _arnoldi_ritz(matvec, v0, k, full=False):
    """k-step Arnoldi (classical Gram–Schmidt, twice = DGKS) → complex Ritz
    values θ_j AND their relative full-space residuals

        ‖(A − θ_j I) u_j‖₂ / ‖H_m‖_F  =  |h_{m+1,m}| · |e_mᵀ y_j| / (‖y_j‖ ‖H_m‖_F)

    read off the Arnoldi relation A Q_m = Q_m H_m + h_{m+1,m} q_{m+1} e_mᵀ —
    zero extra matvecs (u_j = Q_m y_j / ‖y_j‖).  ``full=True`` also
    returns the per-value certificate data of `NonHermitianSpectrum.certify` (all O(k³) on
    the k×k projection, zero matvecs): ‖H_m‖_F, a ‖H_m‖₂ bound, the
    projected eigenvalue condition κ_j = ‖(Y⁻¹)_{j,:}‖·‖Y_{:,j}‖ (∞ when Y
    is singular) and the gap from θ_j to the nearest other Ritz value."""
    from .._core._backend import _asarray, _astype, _dtype_of, _host, _norm, _safe_host_norm, _zeros
    N = v0.shape[0]                               # v0 on a device → the basis lives there
    q0 = v0 / _norm(v0)
    w0 = _asarray(matvec(q0))
    # real operator + real probe: the whole recurrence is real — run it in real
    # arithmetic (numpy would otherwise promote a real dense A to complex on
    # every matvec with a complex vector)
    dt = np.result_type(_dtype_of(v0), _dtype_of(w0))
    Q = _zeros((N, k + 1), dt, v0)
    H = np.zeros((k + 1, k), complex)
    Q[:, 0] = q0
    m = k
    for j in range(k):
        w = _astype(w0 if j == 0 else _asarray(matvec(Q[:, j])), dt)
        norm_before = _norm(w)                    # RELATIVE breakdown reference
        Qj = Q[:, :j + 1]
        for _ in range(2):                        # CGS2 (DGKS): twice is enough —
            c = Qj.conj().T @ w                   # keeps the Ritz cloud inside W(A)
            H[:j + 1, j] += _host(c)
            w -= Qj @ c
        h = _norm(w)
        H[j + 1, j] = h
        # breakdown is a RELATIVE loss of rank: scale by the pre-orthogonalization
        # norm so a tiny-norm operator is not truncated by an absolute floor.
        if h <= 1e-12 * norm_before:
            m = j + 1
            break
        Q[:, j + 1] = w / h
    if not np.isfinite(H[:m + 1, :m]).all():
        raise NonFiniteInput("the operator returned non-finite values (inf/NaN) "
                         "during the Arnoldi recurrence")
    Hm = H[:m, :m]
    # real operator + real probe → H is exactly real: the real solver returns
    # EXACT conjugate pairs (equal modulus), the complex one only to rounding
    Hr = Hm.real if not np.any(Hm.imag) else Hm
    vals, Y = np.linalg.eig(Hr)
    scale = max(_safe_host_norm(Hm), 1e-300)
    ycol = np.array([_safe_host_norm(Y[:, j]) for j in range(m)], dtype=float)
    h_rel = abs(H[m, m - 1]) / scale
    rel_res = h_rel * (np.abs(Y[-1, :]) / np.maximum(ycol, 1e-300))
    if full:
        try:
            Yi = np.linalg.inv(Y)
            yi_row = np.array([_safe_host_norm(Yi[j, :]) for j in range(m)], dtype=float)
            with np.errstate(over="ignore", invalid="ignore"):
                kappa = yi_row * ycol
            kappa[~np.isfinite(kappa)] = np.inf
        except np.linalg.LinAlgError:
            kappa = np.full(m, np.inf)
        if m > 1:
            gap = np.empty(m, dtype=float)
            for j in range(m):
                dists = [math.hypot(float(vals[j].real - vals[r].real),
                                    float(vals[j].imag - vals[r].imag))
                         for r in range(m) if r != j]
                gap[j] = min(dists)
        else:
            gap = np.full(m, np.inf)
        A1 = np.abs(Hr)
        cmax = float(A1.sum(axis=0).max())
        rmax = float(A1.sum(axis=1).max())
        nrm2 = float(math.sqrt(cmax) * math.sqrt(rmax))  # ≥ ‖H_m‖₂, overflow-free
        return vals, rel_res, scale, nrm2, kappa, gap
    return vals, rel_res


class NonHermitianSpectrum:
    """Complex Ritz cloud of a (possibly non-normal) operator.

    `nodes` are Arnoldi Ritz values pooled over probes.  Reads are LOWER
    bounds by construction (the cloud sits inside the numerical range).

    `residuals` (when built by `cloud`) are the exact relative Ritz residuals
    ‖(A − θ_j I) u_j‖ / ‖H_m‖_F, free from the Arnoldi relation.  A residual r
    PROVES θ_j ∈ Λ_ε(A) with ε = r·‖H_m‖_F (the ε-pseudospectrum) — small for
    converged eigenvalues, O(1) for numerical-range ghosts.  Note: for a
    strongly non-normal A a tiny residual certifies pseudospectral membership,
    not closeness to an eigenvalue (the ε^{1/q} bloom of a defect) — which is
    why `certify` adds the two eigenvalue-level checks described there
    (both read off the k×k projections: no extra matvecs)."""

    def __init__(self, nodes, matvec=None, N=None, probe_sizes=None,
                 residuals=None):
        self.nodes = np.asarray(nodes, complex)
        self.matvec = matvec
        self.N = N
        self.probe_sizes = probe_sizes
        self.residuals = None if residuals is None else np.asarray(residuals, float)
        # certificate data stored by `cloud` (per node; O(k³) per probe, no matvecs)
        self._scales = None      # (‖H_m‖_F, ‖H_m‖₂ bound) of the node's probe
        self._err = None         # first-order error bound κ_j·(ρ_j + ε‖H_m‖_F)
        self._gap = None         # distance to the nearest other Ritz value of its probe
        self._kappa = None       # eigenvalue condition κ_j of θ_j in the projection
        self._backend = "numpy"  # array namespace of the operator
        self._n_matvecs = 0      # operator applications of the Arnoldi runs
        self._certificate = None  # set by certify()

    def _derive(self, keep, probe_sizes=None):
        c = NonHermitianSpectrum(self.nodes[keep], self.matvec, self.N, probe_sizes=probe_sizes,
                  residuals=None if self.residuals is None else self.residuals[keep])
        for name in ("_scales", "_err", "_gap", "_kappa"):
            v = getattr(self, name, None)
            setattr(c, name, None if v is None else v[keep])
        c._backend = getattr(self, "_backend", "numpy")
        c._n_matvecs = getattr(self, "_n_matvecs", 0)
        return c

    # ── 6.0 extensions ───────────────────────────────────────────────────────
    @property
    def backend(self) -> str:
        """Array namespace the operator ran on ('numpy', 'torch', 'cupy', …)."""
        return getattr(self, "_backend", "numpy")

    @property
    def krawczyk_radius(self):
        """Per-node inclusion radius κ_j·(ρ_j + m·ε‖H_m‖_F) of the first-order
        error disk around each Ritz value (None for a hand-built cloud)."""
        return getattr(self, "_err", None)

    @property
    def escalation_bits(self):
        """Per-node extra binary digits the eigenvalue condition consumes,
        ⌈log₂ max(κ_j, 1)⌉ (inf for a defective projection): the precision a
        recomputation must add to keep the working accuracy."""
        k = getattr(self, "_kappa", None)
        if k is None:
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.ceil(np.log2(np.maximum(k, 1.0)))

    @property
    def n_matvecs(self) -> int:
        """Operator applications spent by the Arnoldi runs (0 for a hand-built cloud)."""
        return int(getattr(self, "_n_matvecs", 0))

    @property
    def certificate(self):
        """After ``certify``: dict(tol, kept, rejected, checks) of the filter that
        produced this cloud; None otherwise."""
        return getattr(self, "_certificate", None)

    def _probe_stable(self, keep):
        """Cross-probe invariance.  A true eigenvalue λ with condition κ is
        reproduced by every independent Arnoldi probe within κ·ρ (ρ the
        absolute Ritz residual), while a pseudospectral mirage of a defect of
        order q wanders over a disk of radius ~ρ^{1/q} — and moves with the
        random start vector.  Node θ_i (probe p) is kept iff EVERY other probe q
        holds a node θ_j with

            |θ_i − θ_j|² ≤ S·(0.01·(ρ_i + ρ_j) + ε·S),

        S the larger ‖H_m‖₂ bound of the two probes: an eigenvalue conditioned up to
        κ ≈ 0.1·√(S/ρ) passes, a mirage with ρ^{1/q} ≫ √ρ does not."""
        sizes = self.probe_sizes
        if (sizes is None or len(sizes) < 2 or self._scales is None
                or int(np.sum(sizes)) != len(self.nodes)):
            return keep
        bounds = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        cand = np.flatnonzero(keep)
        if cand.size == 0:
            return keep
        z = self.nodes
        fro, nrm = self._scales[:, 0], self._scales[:, 1]
        s_max = float(np.max(np.maximum(fro, nrm))) if len(fro) else 0.0
        if s_max > 0.0 and not (1e-140 < s_max < 1e140):
            _, e2 = math.frexp(s_max)
            x, y = np.ldexp(z.real, -e2), np.ldexp(z.imag, -e2)
            fro = np.ldexp(fro, -e2)
            nrm = np.ldexp(nrm, -e2)
        else:
            x, y = z.real, z.imag
        rho = self.residuals * fro                       # absolute residuals
        S = np.maximum(nrm[cand, None], nrm[None, :])
        rad2 = S * (0.01 * (rho[cand, None] + rho[None, :]) + np.finfo(float).eps * S)
        close = (x[cand, None] - x[None, :]) ** 2 + (y[cand, None] - y[None, :]) ** 2 <= rad2
        probe = np.repeat(np.arange(len(sizes)), sizes)
        ok = np.ones(cand.size, bool)
        for q in range(len(sizes)):
            if bounds[q] == bounds[q + 1]:
                continue
            hit = close[:, bounds[q]:bounds[q + 1]].any(axis=1)
            ok &= hit | (probe[cand] == q)
        out = keep.copy()
        out[cand[~ok]] = False
        return out

    def certify(self, tol: float = 0.05) -> "NonHermitianSpectrum":
        """The sub-cloud of Ritz values that are certified eigenvalue
        estimates — computed from the k×k Arnoldi projections already in hand,
        ZERO extra matvecs:

        1. relative Arnoldi residual r_j ≤ tol — drops the numerical-range
           ghosts;
        2. an ISOLATED first-order error disk (cloud built by `cloud`): with
           κ_j = ‖(Y⁻¹)_{j,:}‖·‖Y_{:,j}‖ the eigenvalue condition of θ_j in
           the projection H_m = Y Θ Y⁻¹ and ρ_j the absolute residual, the
           Bauer–Fike-type radius e_j = κ_j·(ρ_j + ε‖H_m‖_F) must satisfy
           e_j ≤ tol·‖H_m‖_F and e_j ≤ ½·(distance to the nearest other Ritz
           value) — disjoint disks, one eigenvalue each.  The ε term makes an
           exact-looking value (ρ = 0, e.g. a full Jordan block at m = N, κ ≈
           1e14) pay for its conditioning;
        3. cross-probe invariance (probes ≥ 2, see `_probe_stable`):
           pseudospectral rings/arcs rotate with the random start vector,
           eigenvalues do not.

        Measured (k = min(48, N−1), 4 probes, tol = 0.05): Jordan16,
        Hatano–Nelson (N = 40, g = 1) and the A_70 triangular matrix keep no
        node at all (residual-only: 60, 155 and 171 nodes ≥ 1e-2·‖A‖_F away
        from every eigenvalue), while a well-conditioned non-normal control
        keeps every eigenvalue the residual test found.  Strongly
        ill-conditioned eigenvalues that floating point cannot resolve are
        rejected rather than reported.  A single-probe cloud lacks check 3."""
        if self.residuals is None:
            raise OperatorAccessError("this spectrum carries no Arnoldi residuals (build it with cloud())")
        if not tol >= 0:
            raise InvalidArgument(f"tol must be >= 0, got {tol!r}")
        keep = np.isfinite(self.residuals) & (self.residuals <= tol)
        if self._err is not None and self._scales is not None:
            keep &= (np.isfinite(self._err) & np.isfinite(self._scales[:, 0])
                     & (self._err <= tol * self._scales[:, 0]) & (self._err <= 0.5 * self._gap))
        keep = self._probe_stable(keep)
        out = self._derive(keep)
        checks = ("residual",) + (("isolated_disk",) if self._err is not None else ()) + \
            (("probe_invariance",) if self.probe_sizes is not None and len(self.probe_sizes) >= 2 else ())
        out._certificate = {"tol": float(tol), "kept": int(np.sum(keep)), "rejected": int(np.size(keep) - np.sum(keep)),
                            "checks": checks}
        return out

    def radius(self) -> float:
        """max |cloud| — between the spectral radius ρ(A) and the numerical
        radius r(A); equal to ρ(A) for normal operators."""
        return float(np.max(np.abs(self.nodes)))

    def abscissa(self) -> float:
        """max Re of the cloud ≈ the NUMERICAL abscissa ω(A), from below —
        the transient-growth dial.  ω(A) ≥ spectral abscissa, with a gap
        exactly when the operator is non-normal (then transients grow even
        though every eigenvalue decays).  For eigenvalue-level stability of a
        non-normal operator use `defect.pseudospectral_radius`."""
        return float(np.max(self.nodes.real))

    def __repr__(self):
        if len(self.nodes) == 0:
            return f"NonHermitianSpectrum(N={self.N}, nodes=0)"
        return (f"NonHermitianSpectrum(N={self.N}, nodes={len(self.nodes)}, "
                f"radius≥{self.radius():.3g}, abscissa≥{self.abscissa():.3g})")


def cloud(matvec, N: int | None = None, k: int = 48, probes: int = 4,
          seed: int = 0) -> "NonHermitianSpectrum":
    """Probe a NON-HERMITIAN operator: Arnoldi from `probes` random vectors,
    pooled complex Ritz values.  See the module docstring for what these
    values are — and are not.

    `matvec` may be a callable (then N is required), or a scipy
    LinearOperator / sparse matrix / dense array (then N is read off .shape)."""
    from .._core._backend import _as_operator, _count, _device_ref, _put, _xp
    _count("k", k)
    _count("probes", probes)
    if isinstance(matvec, np.ndarray) and not np.isfinite(matvec).all():
        raise NonFiniteInput("the matrix has non-finite entries (inf/NaN)")
    ref = matvec if _xp(matvec) is not None else None           # a device matrix
    matvec, N = _as_operator(matvec, N)
    _count("N", N)
    ref = ref if ref is not None else _device_ref(matvec, N)     # …or a device matvec
    rng = np.random.default_rng(seed)
    nodes, res, sizes, scales, err, gaps, kappas = [], [], [], [], [], [], []
    eps = np.finfo(float).eps
    for _ in range(probes):
        th, r, fro, nrm2, kappa, gap = _arnoldi_ritz(
            matvec, _put(rng.standard_normal(N), ref), k, full=True)
        nodes.append(th)
        res.append(r)
        sizes.append(len(th))
        scales.append(np.tile((fro, nrm2), (len(th), 1)))
        with np.errstate(over="ignore", invalid="ignore"):
            err.append(kappa * ((r + len(th) * eps) * fro))          # m-step Arnoldi+QR backward error ~ m·eps
        gaps.append(gap)
        kappas.append(np.broadcast_to(kappa, np.shape(th)).astype(float))
    c = NonHermitianSpectrum(np.concatenate(nodes), matvec, N, probe_sizes=sizes,
              residuals=np.concatenate(res))
    c._scales = np.concatenate(scales)
    c._err = np.concatenate(err)
    c._gap = np.concatenate(gaps)
    c._kappa = np.concatenate(kappas)
    c._backend = "numpy" if ref is None or _xp(ref) is None else type(ref).__module__.partition(".")[0]
    c._n_matvecs = int(np.sum(sizes))
    return c

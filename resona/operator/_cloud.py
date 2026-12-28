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
- `radius()`    — max |Ritz value| over the probed subspaces (including the
  joint Rayleigh–Ritz projection across probes): a lower bound lying between
  the spectral radius ρ(A) and the numerical radius r(A), matching ρ(A) for
  normal operators when the probed subspace spans the dominant eigenspace.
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


def _henrici_departure(raw_op) -> float | None:
    """Rigorous upper bound ν ≥ Δ(A) on Henrici's (1962) Schur departure from
    normality Δ(A) = ‖M‖_F for an explicit dense n×n matrix A (power-of-two scaled
    so extreme magnitudes never overflow), or None for an opaque callable."""
    from .._core._backend import _host, _safe_host_norm, _xp

    xp = _xp(raw_op)
    if isinstance(raw_op, np.ndarray):
        if raw_op.ndim != 2 or raw_op.shape[0] != raw_op.shape[1]:
            return None
        M = raw_op
    elif xp is not None and not callable(raw_op) and not hasattr(raw_op, "matvec"):
        shp = getattr(raw_op, "shape", ())
        if len(shp) != 2 or shp[0] != shp[1] or int(shp[0]) > 512:
            return None
        M = np.asarray(_host(raw_op))
    else:
        return None

    n = int(M.shape[0])
    if n <= 1:
        return 0.0
    dt = np.complex128 if np.iscomplexobj(M) else np.float64
    Mw = M.astype(dt, copy=False)
    amax = float(np.max(np.abs(Mw)))
    if amax == 0.0 or not math.isfinite(amax):
        return 0.0
    _, e2 = math.frexp(amax)
    if np.iscomplexobj(Mw):
        As = np.ldexp(Mw.real, -e2) + 1j * np.ldexp(Mw.imag, -e2)
    else:
        As = np.ldexp(Mw, -e2)

    # Fast exact zero-departure check for Hermitian / skew-Hermitian matrices
    AsH = As.conj().T
    if np.array_equal(As, AsH) or np.array_equal(As, -AsH):
        return 0.0

    # Bound 1 (O(n²)): Δ(A) ≤ ‖A − (tr(A)/n) I‖_F
    tr_mean = np.trace(As) / float(n)
    Bs = As.copy()
    Bs.flat[::n + 1] -= tr_mean
    nu_fro = _safe_host_norm(Bs)

    # Bound 2 (Henrici 1962 commutator inequality): Δ(A) ≤ ((n³ − n)/12)^{1/4} ‖A Aᴴ − Aᴴ A‖_F^{1/2}
    if n <= 512:
        comm = As @ AsH - AsH @ As
        c_nrm = _safe_host_norm(comm)
        if c_nrm == 0.0:
            return 0.0
        nu_comm = (((float(n) ** 3 - float(n)) / 12.0) ** 0.25) * math.sqrt(c_nrm)
        nu_s = min(nu_fro, nu_comm)
    else:
        nu_s = nu_fro
    return math.ldexp(nu_s, e2)


def _henrici_radius(r_abs: np.ndarray, nu: float, n: int) -> np.ndarray:
    """Solve Σ_{j=0}^{n-1} ν^j d^{n-1-j} = d^n / r for d ≥ r (Henrici 1962, Thm. 2).

    Every closed disk {z : |z − θ| ≤ d} rigorously contains at least one eigenvalue
    of A whenever ‖(A − θI)u‖₂ ≤ r for unit u and Δ(A) ≤ ν.  Returns d = r when
    ν = 0 (normal matrix: zero inflation), the exact quadratic root for n = 2, and a
    monotone 28-step bisection upper bracket on [r, r + ν] for n ≥ 3."""
    r = np.asarray(r_abs, dtype=float)
    if n <= 1 or nu <= 0.0:
        return r.copy()
    if not math.isfinite(nu):
        return np.full_like(r, np.inf)
    out = np.empty_like(r)
    if n == 2:
        for idx, ri in enumerate(r):
            if not math.isfinite(ri) or ri < 0.0:
                out[idx] = np.inf
            elif ri == 0.0:
                out[idx] = 0.0
            else:
                m = max(ri, nu)
                rs = ri / m
                nus = nu / m
                out[idx] = m * 0.5 * (rs + math.sqrt(rs * rs + 4.0 * rs * nus))
        return out
    nf = float(n)
    for idx, ri in enumerate(r):
        if not math.isfinite(ri) or ri < 0.0:
            out[idx] = np.inf
            continue
        if ri == 0.0:
            out[idx] = 0.0
            continue
        # At d = ν, g(ν) = n · r / ν. Split at ν so base ratios always lie in (0, 1] (overflow-free for all n).
        if nf * ri >= nu:
            lo = max(ri, nu)
            hi = ri + nu
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                if mid <= lo or mid >= hi:
                    break
                q = nu / mid
                # g(mid) >= 1  <==>  r * (1 - q^n) >= mid - nu
                qn = math.exp(nf * math.log(q)) if q > 0.0 else 0.0
                if ri * (1.0 - qn) >= (mid - nu):
                    lo = mid
                else:
                    hi = mid
            out[idx] = hi
        else:
            ratio = ri / nu
            # j = n-1 term alone gives d > ν * (r / ν)^{1/n}
            u_lo = max(ratio, math.exp(math.log(ratio) / nf))
            u_hi = 1.0
            for _ in range(28):
                u_mid = 0.5 * (u_lo + u_hi)
                if u_mid <= u_lo or u_mid >= u_hi:
                    break
                un = math.exp(nf * math.log(u_mid))
                # g(u_mid * ν) >= 1  <==>  (r / ν) * (1 - u^n) >= u^n * (1 - u)
                if ratio * (1.0 - un) >= un * (1.0 - u_mid):
                    u_lo = u_mid
                else:
                    u_hi = u_mid
            out[idx] = nu * u_hi
    return out


def _joint_rayleigh_ritz_nodes(v_blocks: list, w_blocks: list) -> np.ndarray | None:
    """Project A onto span(V) from already-computed Arnoldi pairs W = A·V (zero extra matvecs)."""
    from .._core._backend import _host, _xp

    if not v_blocks:
        return None
    xp = _xp(v_blocks[0])
    if xp is None:
        V = np.column_stack(v_blocks)
        W = np.column_stack(w_blocks)
        G = V.conj().T @ V
        B = V.conj().T @ W
    else:
        M = sum(int(v.shape[1]) for v in v_blocks)
        G = np.zeros((M, M), complex)
        B = np.zeros((M, M), complex)
        offs = [0]
        for vb in v_blocks:
            offs.append(offs[-1] + int(vb.shape[1]))
        for a_i, va in enumerate(v_blocks):
            r0, r1 = offs[a_i], offs[a_i + 1]
            vaH = xp.conj(va).T
            for b_i in range(len(v_blocks)):
                c0, c1 = offs[b_i], offs[b_i + 1]
                G[r0:r1, c0:c1] = np.asarray(_host(vaH @ v_blocks[b_i]))
                B[r0:r1, c0:c1] = np.asarray(_host(vaH @ w_blocks[b_i]))
    if not (np.all(np.isfinite(G)) and np.all(np.isfinite(B))):
        return None
    s2, U = np.linalg.eigh(0.5 * (G + G.conj().T))
    s2_max = float(s2[-1]) if s2.size else 0.0
    if s2_max <= 0.0:
        return None
    keep = s2 > 1e-12 * s2_max
    if not np.any(keep):
        return None
    S_inv_half = U[:, keep] / np.sqrt(s2[keep])[None, :]
    b_max = float(np.max(np.abs(B)))
    if b_max == 0.0:
        return np.zeros(int(np.sum(keep)), dtype=complex)
    e2 = 0
    if not (1e-140 < b_max < 1e140):
        _, e2 = math.frexp(b_max)
        Bs = (np.ldexp(B.real, -e2) + 1j * np.ldexp(B.imag, -e2)) if np.iscomplexobj(B) else np.ldexp(B, -e2)
    else:
        Bs = B
    Hj = S_inv_half.conj().T @ Bs @ S_inv_half
    ev = np.linalg.eigvals(Hj.real if not np.any(Hj.imag) else Hj).astype(complex)
    if e2 != 0:
        ev = np.ldexp(ev.real, e2) + 1j * np.ldexp(ev.imag, e2)
    return ev


def _arnoldi_ritz(matvec, v0, k, full=False, joint_cap: int = 0):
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
        if joint_cap > 0:
            cj = min(m, int(joint_cap))
            Vc = Q[:, :cj]
            if cj == 1 and m == 1:
                Wc = _astype(w0, dt)[:, None]
            else:
                Hc_sub = H[:cj + 1, :cj]
                if not np.any(Hc_sub.imag) and not np.issubdtype(_dtype_of(Q), np.complexfloating):
                    Hc_sub = Hc_sub.real
                from .._core._backend import _to
                Wc = Q[:, :cj + 1] @ _to(Hc_sub, Q)
            return vals, rel_res, scale, nrm2, kappa, gap, Vc, Wc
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
        self._err = None         # Henrici rigorous inclusion radius (explicit matrix) or projected bound
        self._proj_err = None    # projected Arnoldi conditioning radius κ_j·(ρ_j + m·ε‖H_m‖_F)
        self._gap = None         # distance to the nearest other Ritz value of its probe
        self._kappa = None       # eigenvalue condition κ_j of θ_j in the projection
        self._henrici_nu = None  # Henrici departure-from-normality bound ν(A) when A is explicit
        self._joint_nodes = None # joint Rayleigh–Ritz eigenvalues across probes (0 extra matvecs)
        self._backend = "numpy"  # array namespace of the operator
        self._n_matvecs = 0      # operator applications of the Arnoldi runs
        self._certificate = None  # set by certify()

    def _derive(self, keep, probe_sizes=None):
        c = NonHermitianSpectrum(self.nodes[keep], self.matvec, self.N, probe_sizes=probe_sizes,
                  residuals=None if self.residuals is None else self.residuals[keep])
        for name in ("_scales", "_err", "_proj_err", "_gap", "_kappa"):
            v = getattr(self, name, None)
            setattr(c, name, None if v is None else v[keep])
        c._henrici_nu = getattr(self, "_henrici_nu", None)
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
        """Per-node inclusion disk radius around each Ritz value (None for a
        hand-built cloud).  For an explicit dense matrix A this is Henrici's
        (1962) rigorous Schur departure-from-normality inclusion radius d ≥ r
        solving Σ_{j=0}^{n-1} ν^j d^{n-1-j} = d^n / r (guaranteed to enclose at
        least one true eigenvalue of A, reducing to d = r when ν = 0 on normal
        matrices); for an opaque matvec callable where ν(A) is unavailable it is
        the projected Arnoldi first-order heuristic κ_proj·(ρ_j + m·ε‖H_m‖_F)."""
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
        """Filter the Ritz cloud for stable, well-conditioned eigenvalue candidates
        using the k×k Arnoldi projections already in hand (ZERO extra matvecs):

        1. relative Arnoldi residual r_j ≤ tol — drops numerical-range ghosts;
        2. projection conditioning & separation: the projected first-order error
           estimate e_proj = κ_j·(ρ_j + m·ε‖H_m‖_F) on H_m = Y Θ Y⁻¹ must satisfy
           e_proj ≤ tol·‖H_m‖_F and e_proj ≤ ½·(distance to the nearest other Ritz
           value in the same probe);
        3. cross-probe invariance (probes ≥ 2, see `_probe_stable`):
           pseudospectral rings/arcs rotate with the random start vector while
           true eigenvalues stay fixed.

        Guarantees: when built from an explicit dense matrix A, each retained node's
        ``krawczyk_radius`` is Henrici's (1962) rigorous Schur departure-from-normality
        inclusion radius (every disk ``|z − θ_j| ≤ krawczyk_radius[j]`` provably
        contains at least one eigenvalue of A, even for defective Jordan blocks at
        k = 1 where κ_proj = 1).  For an opaque matvec callable where Aᴴ and ν(A)
        are unavailable without extra operator access, ``certify()`` acts as a
        heuristic residual and cross-probe stability filter."""
        if self.residuals is None:
            raise OperatorAccessError("this spectrum carries no Arnoldi residuals (build it with cloud())")
        if not tol >= 0:
            raise InvalidArgument(f"tol must be >= 0, got {tol!r}")
        keep = np.isfinite(self.residuals) & (self.residuals <= tol)
        filt_err = self._proj_err if getattr(self, "_proj_err", None) is not None else self._err
        if filt_err is not None and self._scales is not None:
            keep &= (np.isfinite(filt_err) & np.isfinite(self._scales[:, 0])
                     & (filt_err <= tol * self._scales[:, 0]) & (filt_err <= 0.5 * self._gap))
        keep = self._probe_stable(keep)
        out = self._derive(keep)
        has_henrici = getattr(self, "_henrici_nu", None) is not None
        disk_tag = ("henrici_disk",) if has_henrici else (("isolated_disk",) if filt_err is not None else ())
        checks = ("residual",) + disk_tag + \
            (("probe_invariance",) if self.probe_sizes is not None and len(self.probe_sizes) >= 2 else ())
        out._certificate = {"tol": float(tol), "kept": int(np.sum(keep)), "rejected": int(np.size(keep) - np.sum(keep)),
                            "checks": checks}
        return out

    def radius(self) -> float:
        """Lower bound on the spectral/numerical radius from the probed subspaces
        (max |Ritz value|, including the joint Rayleigh–Ritz projection across
        probes); lies between ρ(A) and the numerical radius r(A), and equals ρ(A)
        for normal operators when the probed subspace spans the dominant eigenspace."""
        r = float(np.max(np.abs(self.nodes)))
        jn = getattr(self, "_joint_nodes", None)
        if jn is not None and len(jn):
            r = max(r, float(np.max(np.abs(jn))))
        return r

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
    raw_op = matvec
    if isinstance(matvec, np.ndarray) and not np.isfinite(matvec).all():
        raise NonFiniteInput("the matrix has non-finite entries (inf/NaN)")
    ref = matvec if _xp(matvec) is not None else None           # a device matrix
    matvec, N = _as_operator(matvec, N)
    _count("N", N)
    ref = ref if ref is not None else _device_ref(matvec, N)     # …or a device matvec
    henrici_nu = _henrici_departure(raw_op)
    rng = np.random.default_rng(seed)
    nodes, res, sizes, scales, proj_err, hen_err, gaps, kappas = [], [], [], [], [], [], [], []
    v_blocks, w_blocks = [], []
    joint_cap = min(int(k), max(1, 32 // int(probes))) if probes > 1 else 0
    eps = np.finfo(float).eps
    for _ in range(probes):
        if joint_cap > 0:
            th, r, fro, nrm2, kappa, gap, vc, wc = _arnoldi_ritz(
                matvec, _put(rng.standard_normal(N), ref), k, full=True, joint_cap=joint_cap)
            v_blocks.append(vc)
            w_blocks.append(wc)
        else:
            th, r, fro, nrm2, kappa, gap = _arnoldi_ritz(
                matvec, _put(rng.standard_normal(N), ref), k, full=True)
        nodes.append(th)
        res.append(r)
        sizes.append(len(th))
        scales.append(np.tile((fro, nrm2), (len(th), 1)))
        r_abs = (r + len(th) * eps) * fro                        # m-step Arnoldi+QR backward error ~ m·eps
        with np.errstate(over="ignore", invalid="ignore"):
            pe = kappa * r_abs
        proj_err.append(pe)
        if henrici_nu is not None:
            hen_err.append(_henrici_radius(r_abs, henrici_nu, int(N)))
        gaps.append(gap)
        kappas.append(np.broadcast_to(kappa, np.shape(th)).astype(float))
    c = NonHermitianSpectrum(np.concatenate(nodes), matvec, N, probe_sizes=sizes,
              residuals=np.concatenate(res))
    c._scales = np.concatenate(scales)
    c._proj_err = np.concatenate(proj_err)
    c._err = np.concatenate(hen_err) if henrici_nu is not None else c._proj_err
    c._henrici_nu = henrici_nu
    c._gap = np.concatenate(gaps)
    c._kappa = np.concatenate(kappas)
    if v_blocks:
        c._joint_nodes = _joint_rayleigh_ritz_nodes(v_blocks, w_blocks)
    c._backend = "numpy" if ref is None or _xp(ref) is None else type(ref).__module__.partition(".")[0]
    c._n_matvecs = int(np.sum(sizes))
    return c

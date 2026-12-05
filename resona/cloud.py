"""
resona.cloud — the non-Hermitian probe: a complex Ritz CLOUD.

THE WARNING COMES FIRST.  For a non-normal operator, Ritz values are NOT
eigenvalue estimates in the Hermitian sense: they live in the numerical range
and can sit far from any eigenvalue — that distance IS the pseudospectrum
phenomenon (see `resona.defect.pseudospectrum_radius`, the ε^{1/q} bloom).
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

import numpy as np

__all__ = ["Cloud", "cloud"]


def _arnoldi_ritz(matvec, v0, k):
    """k-step Arnoldi (classical Gram–Schmidt, twice = DGKS) → complex Ritz
    values θ_j AND their relative full-space residuals

        ‖(A − θ_j I) u_j‖₂ / ‖H_m‖_F  =  |h_{m+1,m}| · |e_mᵀ y_j| / (‖y_j‖ ‖H_m‖_F)

    read off the Arnoldi relation A Q_m = Q_m H_m + h_{m+1,m} q_{m+1} e_mᵀ —
    zero extra matvecs (u_j = Q_m y_j / ‖y_j‖)."""
    from .spectral import _asarray, _astype, _dtype_of, _host, _norm, _zeros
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
    Hm = H[:m, :m]
    # real operator + real probe → H is exactly real: the real solver returns
    # EXACT conjugate pairs (equal modulus), the complex one only to rounding
    vals, Y = np.linalg.eig(Hm.real if not np.any(Hm.imag) else Hm)
    scale = max(float(np.linalg.norm(Hm)), 1e-300)
    res = abs(H[m, m - 1]) * np.abs(Y[-1, :]) / np.maximum(np.linalg.norm(Y, axis=0), 1e-300)
    return vals, res / scale


class Cloud:
    """Complex Ritz cloud of a (possibly non-normal) operator.

    `nodes` are Arnoldi Ritz values pooled over probes.  Reads are LOWER
    bounds by construction (the cloud sits inside the numerical range).

    `residuals` (when built by `cloud`) are the exact relative Ritz residuals
    ‖(A − θ_j I) u_j‖ / ‖H_m‖_F, free from the Arnoldi relation.  A residual r
    PROVES θ_j ∈ Λ_ε(A) with ε = r·‖H_m‖_F (the ε-pseudospectrum) — small for
    converged eigenvalues, O(1) for numerical-range ghosts.  Note: for a
    strongly non-normal A a tiny residual certifies pseudospectral membership,
    not closeness to an eigenvalue (the ε^{1/q} bloom of a defect)."""

    def __init__(self, nodes, matvec=None, N=None, probe_sizes=None,
                 residuals=None):
        self.nodes = np.asarray(nodes, complex)
        self.matvec = matvec
        self.N = N
        self.probe_sizes = probe_sizes
        self.residuals = None if residuals is None else np.asarray(residuals, float)

    def certify(self, tol: float = 0.05) -> "Cloud":
        """The sub-cloud of Ritz values with relative residual ≤ tol — the
        Arnoldi ghosts (numerical-range values that are not converged
        eigen-pairs) dropped, at zero extra matvecs.  See the class note for
        what the certificate does and does not prove."""
        if self.residuals is None:
            raise ValueError("this Cloud carries no Arnoldi residuals (build it with cloud())")
        if not tol >= 0:
            raise ValueError(f"tol must be >= 0, got {tol!r}")
        keep = self.residuals <= tol
        return Cloud(self.nodes[keep], self.matvec, self.N,
                     probe_sizes=None, residuals=self.residuals[keep])

    def radius(self) -> float:
        """max |cloud| — between the spectral radius ρ(A) and the numerical
        radius r(A); equal to ρ(A) for normal operators."""
        return float(np.max(np.abs(self.nodes)))

    def abscissa(self) -> float:
        """max Re of the cloud ≈ the NUMERICAL abscissa ω(A), from below —
        the transient-growth dial.  ω(A) ≥ spectral abscissa, with a gap
        exactly when the operator is non-normal (then transients grow even
        though every eigenvalue decays).  For eigenvalue-level stability of a
        non-normal operator use `defect.pseudospectrum_radius`."""
        return float(np.max(self.nodes.real))

    def __repr__(self):
        return (f"Cloud(N={self.N}, nodes={len(self.nodes)}, "
                f"radius≥{self.radius():.3g}, abscissa≥{self.abscissa():.3g})")


def cloud(matvec, N: int | None = None, k: int = 48, probes: int = 4,
          seed: int = 0) -> "Cloud":
    """Probe a NON-HERMITIAN operator: Arnoldi from `probes` random vectors,
    pooled complex Ritz values.  See the module docstring for what these
    values are — and are not.

    `matvec` may be a callable (then N is required), or a scipy
    LinearOperator / sparse matrix / dense array (then N is read off .shape)."""
    from .spectral import _as_operator, _device_ref, _put, _xp
    ref = matvec if _xp(matvec) is not None else None           # a device matrix
    matvec, N = _as_operator(matvec, N)
    ref = ref if ref is not None else _device_ref(matvec, N)     # …or a device matvec
    rng = np.random.default_rng(seed)
    nodes, res, sizes = [], [], []
    for _ in range(probes):
        th, r = _arnoldi_ritz(matvec, _put(rng.standard_normal(N), ref), k)
        nodes.append(th)
        res.append(r)
        sizes.append(len(th))
    return Cloud(np.concatenate(nodes), matvec, N, probe_sizes=sizes,
                 residuals=np.concatenate(res))

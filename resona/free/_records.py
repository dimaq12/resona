"""Result records of the free subsystem."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

__all__ = ["CausticResult", "BlockCert", "BlockSubordinationResult", "BlockCausticResult"]


def _locked(a, dtype=None):
    arr = np.array(a, dtype=dtype, copy=True)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class CausticResult:
    """Exact gap-closing time of the free heat flow μ ⊞ semicircle(t).

    ``t_c``      earliest closing time over all genuine gaps (unit Op², a variance);
                 ``inf`` for a gapless measure or beyond the horizon ``t_max``
    ``gapless``  True iff the measure has no genuine spectral gap
    """

    t_c: float
    gapless: bool


@dataclass(frozen=True)
class BlockCert:
    """Per-point certificate of a block subordination solve (``BlockSubordinationResult.cert``).

    ``residual``     max_k |g_k − G_k(z − S[g]_k)| / max_k |g_k| recomputed from the returned G
    ``contraction``  observed contraction factor of the averaged iteration in the hyperbolic
                     metric of the lower half-plane (median of the last ratios; < 1)
    ``stalled``      the Shiryaev–Roberts stall detector stopped the iteration
    ``iterations``   iterations spent at each point
    ``converged``    the relative step dropped below ``rtol`` before ``iters`` ran out
    ``herglotz``     every Im g_k ≤ 0 (the solution lies on the physical branch)
    """

    residual: Any
    contraction: Any
    stalled: Any
    iterations: Any
    converged: Any
    herglotz: Any
    rtol: float = 1e-12

    def __post_init__(self):
        object.__setattr__(self, "residual", _locked(self.residual, float))
        object.__setattr__(self, "contraction", _locked(self.contraction, float))
        object.__setattr__(self, "stalled", _locked(self.stalled, bool))
        object.__setattr__(self, "iterations", _locked(self.iterations, int))
        object.__setattr__(self, "converged", _locked(self.converged, bool))
        object.__setattr__(self, "herglotz", _locked(self.herglotz, bool))
        object.__setattr__(self, "rtol", float(self.rtol))

    def __bool__(self):
        tol = max(100.0 * self.rtol, 64.0 * float(np.finfo(float).eps))
        return bool(
            np.all(self.converged)
            and np.all(self.herglotz)
            and np.all(np.isfinite(self.residual))
            and np.all(self.residual <= tol)
        )


@dataclass(frozen=True)
class BlockSubordinationResult:
    """Block Stieltjes transforms of A + X, X with a block variance profile (``free.block_subordination``).

    ``G``            (b, len(zs)) block transforms g_k(z) = (1/n_k) tr_k (z − H)⁻¹, Im g_k ≤ 0 (unit Op⁻¹)
    ``density``      −Im Σ_k w_k g_k(z) / π at each z (the smoothed density of the whole spectrum)
    ``zs``           the query points
    ``block_weights`` w_k = n_k/N
    ``cert``         ``BlockCert`` (residual, contraction, stall flag, iterations per point)
    """

    G: Any
    density: Any
    zs: Any
    block_weights: Any
    cert: BlockCert

    def __post_init__(self):
        object.__setattr__(self, "G", _locked(self.G, complex))
        object.__setattr__(self, "density", _locked(self.density, float))
        object.__setattr__(self, "zs", _locked(self.zs, complex))
        object.__setattr__(self, "block_weights", _locked(self.block_weights, float))

    @property
    def g(self):
        """Σ_k w_k g_k(z): the Stieltjes transform of the whole spectrum."""
        return self.block_weights @ self.G


@dataclass(frozen=True)
class BlockCausticResult:
    """First gap closing of the block free heat flow (``free.block_caustic``).

    The flow adds a Wigner-type matrix with profile (t/σ̄²)·S, σ̄² = Σ_kl w_k S_kl w_l,
    so t is the flow variance (unit Op², the unit of ``free.caustic_time``).

    ``t_c``           earliest closing time over the gaps of the spectrum (Op²): the top of
                      the closing gap's edge curve; inf when gapless or beyond ``t_max``
    ``kind``          'fold' (square-root edges of an open gap at t), 'cusp' (the gap at t is
                      closed to within cusp_rtol: cube-root cusp), 'gapless' (no gap at t),
                      'beyond_horizon' (the first closing lies past t_max)
    ``t``             the flow variance at which the edge was classified (t_c when not given)
    ``gap_width``     width of the closing gap at t·(1 − cusp_rtol), relative to the spectral
                      scale (0 when closed, None when not applicable)
    ``edges``         (left, right) gap edges at that time (Op), or None
    ``x_star``        location of the cusp at t_c (Op), or None
    ``edge_exponent`` local log–log exponent of the density at the classified edge
                      (≈ 1/2 fold, ≈ 1/3 cusp), or None
    ``sigma_bar2``    σ̄² (Op²); t_c / sigma_bar2 is the multiplier of S at closing
    ``scale``         spectral scale max λ − min λ (Op)
    ``residual``      residual of the cusp system at the returned (t_c, x_star); for a band edge
                      reaching an atom of a noiseless block, the residual of the fold system
                      (0 on the scalar route, where t_c is the exact Biane value)
    """

    t_c: float
    kind: str
    t: Optional[float] = None
    gap_width: Optional[float] = None
    edges: Optional[Tuple[float, float]] = None
    x_star: Optional[float] = None
    edge_exponent: Optional[float] = None
    sigma_bar2: float = float("nan")
    scale: float = float("nan")
    residual: float = 0.0

    @property
    def multiplier_c(self) -> float:
        """t_c / σ̄²: the factor by which S itself is multiplied at the closing."""
        return self.t_c / self.sigma_bar2 if self.sigma_bar2 > 0 else float("inf")

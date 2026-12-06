"""Result records of the rmt subsystem."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

__all__ = ["SpikeModel", "CleanCovarianceResult"]


@dataclass(frozen=True)
class SpikeModel:
    """Marchenko–Pastur spike read of a data matrix (``rmt.spikes``).

    ``spikes``      eigenvalues of XᴴX/max(m, n) above the bulk edge
    ``gd_rank``     above the Gavish–Donoho optimal hard threshold
    ``edge``        bulk edge, eigenvalue scale (units of XᴴX/max(m, n))
    ``sigma2``      noise variance σ̂²
    ``bulk_edge``   = edge (canonical name)
    ``noise_sigma`` = √sigma2, entry-wise noise standard deviation
    ``rank``        = gd_rank, the signal rank
    ``backend``     name of the array namespace of the input
    """

    spikes: int
    gd_rank: int
    edge: float
    sigma2: float
    bulk_edge: float
    noise_sigma: float
    rank: int
    backend: str = "numpy"


@dataclass(frozen=True)
class CleanCovarianceResult:
    """Rotation-invariant cleaned covariance (``rmt.clean_covariance``).

    ``eigenvalues``             cleaned eigenvalues ξ (or precision eigenvalues ζ if ``inverse``)
    ``matrix``                  Ξ = V diag(ξ) Vᵀ for matrix input, None for eigenvalue input
    ``preserve_trace_applied``  whether Σξ was renormalised to Σλ
    ``inverse``                 True for the direct precision estimate (unit [C]⁻¹)
    """

    eigenvalues: Any
    matrix: Optional[Any]
    preserve_trace_applied: bool
    inverse: bool = False

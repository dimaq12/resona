"""Result records of the rmt subsystem."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

__all__ = ["SpikeModel", "CleanCovarianceResult", "ConditionalSpikes"]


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

    @property
    def value(self):
        return self.matrix if self.matrix is not None else self.eigenvalues


@dataclass(frozen=True)
class ConditionalSpikes:
    """Sliced conditional-covariance (SAVE) spikes (``rmt.conditional_covariance_spikes``).

    ``eigenvalues``  spectrum of M = Σ_h p_h (I − Cov(z | slice h))², z the whitened
                     predictors, descending (dimensionless)
    ``directions``   unit columns in the coordinates of X, one per eigenvalue
    ``spikes``       number of eigenvalues above ``threshold``
    ``threshold``    largest top eigenvalue of M over the permutations of y (nan without
                     permutations)
    ``n_slices``     number of slices actually used
    """

    eigenvalues: Any
    directions: Any
    spikes: int
    threshold: float
    n_slices: int

    @property
    def rank(self) -> int:
        """Alias of ``spikes`` (the signal rank)."""
        return self.spikes

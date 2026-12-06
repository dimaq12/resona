"""Result records of the dynamics subsystem."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

__all__ = ["KoopmanResult"]


@dataclass(frozen=True)
class KoopmanResult:
    """Reduced Koopman / DMD operator of a snapshot sequence (``dynamics.koopman``).

    ``multipliers``            eigenvalues of M (dimensionless, per step)
    ``rates``                  log(multipliers)/dt (unit time⁻¹)
    ``eigenvalues``            λ(K̃) (= multipliers)
    ``continuous_eigenvalues`` log(λ)/dt (= rates)
    ``basis``                  U, orthonormal POD basis
    ``M``                      reduced operator (rank × rank)
    ``rank``                   r = min(rank, r_MP) when both are given
    ``r_mp``                   OptShrink rank (denoise only)
    ``schur_stable``           max|λ| < 1
    ``spectral_radius``        max|λ|
    ``dt``                     sampling interval
    ``certificate``            UᴴU = I + normal-equation probe; Schur–Cohn on M
    """

    multipliers: Any
    rates: Any
    eigenvalues: Any
    continuous_eigenvalues: Any
    basis: Any
    M: Any
    rank: int
    r_mp: Optional[int]
    schur_stable: bool
    spectral_radius: float
    dt: float = 1.0
    certificate: Optional[Any] = None

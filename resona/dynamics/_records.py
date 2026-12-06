"""Result records of the dynamics subsystem."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["KoopmanResult", "KoopmanCertificate"]


@dataclass(frozen=True)
class KoopmanCertificate:
    """Self-certificate of a reduced Koopman operator (``KoopmanResult.certificate``).

    ``accept``           both randomised checks passed (the fit is the claimed one)
    ``ratios``           worst residual / rounding-bound ratio of each check (≤ 1 passes):
                         ``'orthogonality'``   Uᴴ(U r) = r,
                         ``'normal_equation'`` (M Ŷ₀ − Y₁) Ŷ₀ᴴ = 0 with Ŷ₀ = diag(weights)·UᴴX₀,
                         Y₁ = UᴴX₁, probed through Ŷ₀ᴴ r = X₀ᴴ(U(weights ∘ r))
    ``weights``          weights w of the retained modes in the inverse 1/(w·s): the shrinker's
                         weights floored at 1/2 (all ones without denoising)
    ``schur_cohn``       exact verdict "every eigenvalue of M lies in |z| < 1" (Schur–Cohn
                         recursion on the exact characteristic polynomial of the stored M),
                         or None when M is too large for the exact computation
    ``schur_exact``      True iff ``schur_cohn`` was decided exactly
    ``k``, ``seed``      probe count and seed of the randomised checks

    ``accept`` certifies the computation, not stability: an unstable system
    has an accepted certificate and ``schur_cohn = False``.
    """

    accept: bool
    ratios: dict = field(default_factory=dict)
    weights: Any = None
    schur_cohn: Optional[bool] = None
    schur_exact: bool = False
    k: int = 30
    seed: int = 20261206

    def __bool__(self):
        return bool(self.accept)


@dataclass(frozen=True)
class KoopmanResult:
    """Reduced Koopman / DMD operator of a snapshot sequence (``dynamics.koopman``).

    ``multipliers``      eigenvalues of M, by decreasing modulus (dimensionless, per step)
    ``rates``            log(multipliers)/dt (unit time⁻¹, complex)
    ``basis``            U, orthonormal POD basis (n_features × rank)
    ``M``                reduced operator in the coordinates of U (rank × rank)
    ``rank``             retained rank r (rtol cut, then min(rank, r_mp))
    ``r_mp``             number of modes the shrinker keeps (denoise only, else None)
    ``schur_stable``     max|multipliers| < 1 (the exact Schur–Cohn verdict on M when available)
    ``spectral_radius``  max|multipliers|
    ``dt``               sampling interval
    ``certificate``      ``KoopmanCertificate``: UᴴU = I, normal-equation probe, Schur–Cohn on M

    ``stability_margin`` = 1 − spectral_radius (positive for a stable model).
    """

    multipliers: Any
    rates: Any
    basis: Any
    M: Any
    rank: int
    r_mp: Optional[int]
    schur_stable: bool
    spectral_radius: float
    dt: float = 1.0
    certificate: Optional[Any] = None

    @property
    def stability_margin(self) -> float:
        """1 − spectral_radius: distance of the dominant multiplier to the unit circle."""
        return 1.0 - float(self.spectral_radius)

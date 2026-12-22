"""Result records of the algebra subsystem."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

__all__ = ["PolarResult", "JointDiagResult", "ProcrustesResult", "StreamingSVDResult"]


@dataclass(frozen=True)
class PolarResult:
    """Polar factor of X (``algebra.polar``) with its self-certificate.

    ``factor``           Û = U diag(w) Vᴴ, ‖Û‖₂ ≤ 1 (the orthogonal polar factor when w ≡ 1)
    ``P``                P̂ = V_r diag(s_r) V_rᴴ ⪰ 0
    ``V``, ``s``         eigen-witness of P̂ = V diag(s) Vᴴ
    ``weights``          shrinkage weights w ∈ [0, 1]
    ``rank``             #{w_i ≠ 0}
    ``retained_energy``  ‖Û‖_F² = Σ w_i²
    ``spectral_scale``   √min(m, n) = ‖U_exact‖_F, a shape constant for renormalisation
    ``certificate``      s ≥ −τ, VᴴV = I and Freivalds (Gaussian, k = 30) on X̂(V r) = Û(V(s∘r))
    """

    factor: Any
    P: Any
    V: Any
    s: Any
    weights: Any
    rank: Any
    retained_energy: Any
    spectral_scale: float
    certificate: Optional[Any] = None

    @property
    def value(self):
        return self.factor

    @property
    def converged(self) -> bool:
        return True if self.certificate is None else bool(self.certificate.accept)


@dataclass(frozen=True)
class JointDiagResult:
    """Approximate joint diagonaliser of a stack of operators (``algebra.joint_diag``).

    ``basis`` U, ``diagonals`` (K, n), ``off_F`` the off-diagonal Frobenius residual
    it claims, ``converged`` / ``stalled`` diagnostics, ``certificate`` orthogonality +
    first-order stationarity + Hutchinson residual band.  Iterating the record
    yields ``(basis, diagonals)``.
    """

    basis: Any
    diagonals: Any
    off_F: Any = None
    converged: Optional[bool] = None
    stalled: Optional[bool] = None
    certificate: Optional[Any] = None

    def __iter__(self):
        return iter((self.basis, self.diagonals))

    @property
    def value(self):
        return self.basis


@dataclass(frozen=True)
class ProcrustesResult:
    """Orthogonal Procrustes fit B ≈ scale · A R (``algebra.procrustes``).

    ``rotation``  R, orthogonal / unitary (n, n), batched (..., n, n)
    ``scale``     the optimal isotropic scale (1 unless ``scaling=True``)
    ``residual``  ‖scale · A R − B‖_F
    """

    rotation: Any
    scale: Any
    residual: Any

    @property
    def value(self):
        return self.rotation


@dataclass(frozen=True)
class StreamingSVDResult:
    """Truncated SVD of a column stream (``algebra.streaming_svd``).

    ``basis``                 U (m, rank), orthonormal columns
    ``singular_values``       s (rank,), descending
    ``n_samples``             number of columns seen
    ``truncation_error_bound`` rigorous bound on ‖X − U Uᴴ X‖_F (sum of the
                              norms of every discarded component)
    """

    basis: Any
    singular_values: Any
    n_samples: int
    truncation_error_bound: float

    @property
    def value(self):
        return self.basis

    @property
    def error_estimate(self) -> float:
        return float(self.truncation_error_bound)

"""Immutable records shared by several subsystems.

``Spectrum``        a discrete spectral measure (nodes, weights[, dimension])
``MPDecomposition`` the Marchenko–Pastur read of a data matrix: noise level,
                    bulk edge on both the eigenvalue and the singular scale,
                    spike counts
``KrylovCert``      the a-posteriori certificate attached to a Krylov read

Records are frozen dataclasses; numpy array fields are stored as read-only
copies, so a record can be shared without defensive copying.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

import numpy as np

from ._backend import _xp

__all__ = ["Spectrum", "MPDecomposition", "KrylovCert", "CertificateSpec"]


@dataclass(frozen=True)
class CertificateSpec:
    """Uniform epistemic descriptor exposed on ``result.certificate`` across subsystems.

    ``kind``                mechanism family ('a_posteriori_lanczos_audit',
                            'randomized_freivalds_witness',
                            'deterministic_chebyshev_truncation',
                            'two_grid_quadrature_refinement',
                            'richardson_order_consistency')
    ``accept``              overall boolean verdict (also exposed as ``certified``)
    ``assumptions``         explicit mathematical hypotheses required by the bound
    ``error_bound``         quantitative error estimate / bound (or None for identity tests)
    ``failure_probability`` upper bound on false-accept probability (0.0 for deterministic,
                            None for heuristic grid agreement)
    ``roundoff_accounted``  whether working-precision roundoff enters the bound
    ``scope``               what quantity or relation is checked
    """

    kind: str
    accept: Optional[bool]
    assumptions: Tuple[str, ...]
    error_bound: Optional[float]
    failure_probability: Optional[float]
    roundoff_accounted: bool
    scope: str
    tier: str = "a_posteriori_estimate"

    def __bool__(self) -> bool:
        return bool(self.accept)

    @property
    def certified(self) -> Optional[bool]:
        return self.accept


def _frozen(a, dtype=None):
    """Read-only array of a's own namespace; numpy data is copied and locked."""
    if a is None:
        return None
    if _xp(a) is not None:               # device array: kept as is (no host copy)
        return a
    arr = np.array(a, dtype=dtype, copy=True)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class Spectrum:
    """A discrete spectral measure μ = Σ_i w_i δ_{λ_i}.

    ``nodes`` λ_i (real or complex), ``weights`` w_i ≥ 0, ``n`` the dimension of
    the operator it describes (None for a bare measure).  The weights need not
    sum to one; ``mass`` reports the total.
    """

    nodes: Any
    weights: Any
    n: Optional[int] = None

    def __post_init__(self):
        sn, sw = self.nodes, self.weights
        if (isinstance(sn, np.ndarray) and sn.dtype == np.float64
                and isinstance(sw, np.ndarray) and sw.dtype == np.float64):
            if sn.ndim != 1 or sw.ndim != 1 or sn.shape[0] != sw.shape[0]:
                from .errors import ShapeError
                raise ShapeError("Spectrum needs 1-D nodes and weights of equal length")
            if not (np.all(np.isfinite(sn)) and np.all(np.isfinite(sw))):
                from .errors import NonFiniteInput
                raise NonFiniteInput("Spectrum nodes and weights must be finite")
            if sw.size and float(sw.min()) < 0.0:
                from .errors import InvalidArgument
                raise InvalidArgument("Spectrum weights must be non-negative")
            nodes = _frozen(sn, np.float64)
            weights = _frozen(sw, np.float64)
            if self.n is not None and int(self.n) < 1:
                from .errors import InvalidArgument
                raise InvalidArgument("Spectrum dimension n must be >= 1")
            object.__setattr__(self, "nodes", nodes)
            object.__setattr__(self, "weights", weights)
            if self.n is not None:
                object.__setattr__(self, "n", int(self.n))
            return
        xp_n, xp_w = _xp(sn), _xp(sw)
        nodes_raw = sn if xp_n is not None else np.asarray(sn)
        weights_raw = sw if xp_w is not None else np.asarray(sw)
        if xp_n is None:
            if (nodes_raw.dtype == object or nodes_raw.dtype == np.bool_
                    or not np.issubdtype(nodes_raw.dtype, np.number)):
                from .errors import UnsupportedType
                raise UnsupportedType(f"Spectrum nodes must be numeric, got dtype {nodes_raw.dtype}")
        if xp_w is None:
            if (weights_raw.dtype == object or weights_raw.dtype == np.bool_
                    or not np.issubdtype(weights_raw.dtype, np.number)):
                from .errors import UnsupportedType
                raise UnsupportedType(f"Spectrum weights must be numeric, got dtype {weights_raw.dtype}")
        if np.ndim(nodes_raw) != 1 or np.ndim(weights_raw) != 1 or len(nodes_raw) != len(weights_raw):
            from .errors import ShapeError
            raise ShapeError("Spectrum needs 1-D nodes and weights of equal length")
        if xp_n is None and xp_w is None:
            if not (np.all(np.isfinite(nodes_raw)) and np.all(np.isfinite(weights_raw))):
                from .errors import NonFiniteInput
                raise NonFiniteInput("Spectrum nodes and weights must be finite")
            if np.iscomplexobj(weights_raw):
                if np.any(weights_raw.imag != 0):
                    from .errors import DomainError
                    raise DomainError("Spectrum weights must be real and non-negative")
                weights_raw = weights_raw.real
            if np.any(weights_raw < 0):
                from .errors import InvalidArgument
                raise InvalidArgument("Spectrum weights must be non-negative")
            nodes = _frozen(nodes_raw, np.complex128 if np.iscomplexobj(nodes_raw) else np.float64)
            weights = _frozen(weights_raw, np.float64)
        else:
            nodes, weights = _frozen(self.nodes), _frozen(self.weights)
        if self.n is not None and int(self.n) < 1:
            from .errors import InvalidArgument
            raise InvalidArgument("Spectrum dimension n must be >= 1")
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "n", None if self.n is None else int(self.n))

    @classmethod
    def of(cls, obj, n=None) -> "Spectrum":
        """Coerce a ``Spectrum``, an object with ``nodes``/``weights`` attributes
        (``N`` read as the dimension) or a ``(nodes, weights)`` pair."""
        if isinstance(obj, cls) and n is None:
            return obj
        if hasattr(obj, "nodes") and hasattr(obj, "weights"):
            dim = n if n is not None else getattr(obj, "n", None) or getattr(obj, "N", None)
            return cls(obj.nodes, obj.weights, dim)
        nodes, weights = obj
        return cls(nodes, weights, n)

    @property
    def mass(self) -> float:
        return float(np.sum(self.weights))

    def moment(self, p: int):
        """Σ_i w_i λ_i^p / Σ_i w_i (unit-mass moment)."""
        w = np.asarray(self.weights, float)
        wsum = float(np.sum(w))
        if wsum <= 0.0:
            from .errors import DomainError
            raise DomainError("Spectrum has zero total mass; unit-mass moment is undefined")
        nd = np.asarray(self.nodes)
        is_c = np.iscomplexobj(nd)
        nd_w = nd.astype(np.complex128, copy=False) if is_c else nd.astype(np.float64, copy=False)
        val = np.sum((w / wsum) * (nd_w ** int(p)))
        return complex(val) if is_c else float(val)


@dataclass(frozen=True)
class MPDecomposition:
    """Marchenko–Pastur decomposition of an m×n data matrix X = S + σZ.

    The eigenvalue scale is that of XᴴX / max(m, n) (unit [X]²), the singular
    scale that of X itself (unit [X]·samples^½):

    ``singular_values``     descending singular values of X
    ``shape``               (m, n)
    ``spike_count``         singular directions above the bulk edge
    ``gavish_donoho_rank``  directions above the Gavish–Donoho hard threshold
    ``noise_sigma``         σ̂, entry-wise noise standard deviation  [X]
    ``noise_variance``      σ̂²                                       [X]²
    ``bulk_edge``           MP bulk edge on the eigenvalue scale     [X]²
    ``bulk_edge_singular``  MP bulk edge on the singular scale = √(bulk_edge·max(m, n))
    """

    singular_values: Any
    shape: Tuple[int, int]
    spike_count: int
    gavish_donoho_rank: int
    noise_sigma: float
    noise_variance: float
    bulk_edge: float
    bulk_edge_singular: float

    def __post_init__(self):
        object.__setattr__(self, "singular_values", _frozen(self.singular_values, float))
        object.__setattr__(self, "shape", (int(self.shape[0]), int(self.shape[1])))

    @classmethod
    def from_fit(cls, singular_values, shape, spikes, gd_rank, edge, sigma2) -> "MPDecomposition":
        """Build from an eigenvalue-scale fit (edge and σ² in units of XᴴX/max(m, n))."""
        D = max(int(shape[0]), int(shape[1]))
        return cls(singular_values, shape, int(spikes), int(gd_rank), float(np.sqrt(sigma2)),
                   float(sigma2), float(edge), float(np.sqrt(edge * D)))

    @property
    def aspect_ratio(self) -> float:
        """β = min(m, n) / max(m, n)."""
        return min(self.shape) / max(self.shape)

    @property
    def n_samples(self) -> int:
        """max(m, n), the dimension the eigenvalue scale is normalised by."""
        return max(self.shape)


@dataclass(frozen=True)
class KrylovCert:
    """A-posteriori certificate of a Krylov spectral read.

    ``krylov_dim``          Krylov depth actually used
    ``n_matvecs``           operator applications spent
    ``residual_bound``      Frobenius–Paige bound on ‖A V − V T‖ relative to ‖A‖
    ``orthogonality_loss``  ‖VᴴV − I‖ of the Krylov basis
    ``breakdown``           an invariant subspace was reached (exact Ritz values)
    ``hidden_spike_alert``  the certificate cannot exclude an eigenvalue outside the
                            Ritz hull (probe mass too small near an edge)
    ``certified``           all checks passed
    """

    krylov_dim: int
    n_matvecs: int
    residual_bound: float
    orthogonality_loss: float
    breakdown: bool = False
    hidden_spike_alert: bool = False
    certified: bool = False

    def __bool__(self) -> bool:
        return bool(self.certified)

    @property
    def accept(self) -> bool:
        return bool(self.certified)

    @property
    def tier(self) -> str:
        return "a_posteriori_estimate"

    @property
    def kind(self) -> str:
        return "a_posteriori_lanczos_audit"

    @property
    def assumptions(self) -> Tuple[str, ...]:
        return ("linear_self_adjoint_matvec", "operator_independent_of_probe_seed")

    @property
    def error_bound(self) -> float:
        return float(self.residual_bound)

    @property
    def failure_probability(self) -> Optional[float]:
        # Fixed-seed Krylov subspace audit cannot claim p=0 on an m < N breakdown
        # nor an unconditional adversarial bound on arbitrary matrix-free callables.
        return None

    @property
    def roundoff_accounted(self) -> bool:
        return True

    @property
    def scope(self) -> str:
        return "krylov_subspace_paige_relation_and_probe_edge_visibility"

"""Result records of the dynamics subsystem."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Optional, Union

__all__ = [
    "KoopmanResult",
    "KoopmanCertificate",
    "BirkhoffResult",
    "DuhamelCertificate",
    "DuhamelGradResult",
    "ExactEPCertificate",
    "ExactEPPoint",
    "ExactEPAtlasResult",
]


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

    @property
    def certified(self) -> bool:
        return bool(self.accept)

    @property
    def tier(self) -> str:
        return "a_posteriori_estimate"

    @property
    def kind(self) -> str:
        return "randomized_koopman_subspace_and_schur_cohn"

    @property
    def assumptions(self):
        return ("input_independent_of_probe_seed", "defect_above_roundoff_threshold_tau")

    @property
    def error_bound(self):
        return None

    @property
    def failure_probability(self):
        return None

    @property
    def roundoff_accounted(self) -> bool:
        return True

    @property
    def scope(self) -> str:
        return "pod_orthogonality_normal_equations_and_schur_stability"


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


@dataclass(frozen=True)
class BirkhoffResult:
    """Regularity class of an observation series (``dynamics.birkhoff_probe``).

    ``orbit_class``      'periodic' | 'quasi_periodic' | 'chaotic' | 'undetermined' | 'constant'
    ``drift_rel``        max over the deciding features of |WB(first half) − WB(second half)| / std: the
                         disagreement of the two half-window weighted Birkhoff averages in units of
                         the series' own spread (dimensionless)
    ``period``           least p ≤ max_period with max_t |x_{t+p} − x_t| ≤ rtol_effective·std
                         for every feature, or None
    ``rotation_number``  dominant frequency of the most spread feature in cycles per sample (in
                         [0, 1/2] for real series, [0, 1) for complex ones) for a periodic or
                         quasi-periodic class, else None
    ``average``          weighted Birkhoff average of each feature over the whole series
    ``half_averages``    (WB of the first half, WB of the second half), per feature
    ``scale``            std of each feature (the unit of ``drift_rel``)
    ``rtol_effective``   max over the deciding features of max(rtol, 16·eps·max|x_i|/std_i): the
                         tolerance after each feature's own data-precision floor; features whose
                         floor reaches 1e-3 do not take part in the decision
    ``T_min``            shortest admissible series (256 samples)
    ``n_times``          length of the series

    Rule: drift_rel ≤ rtol_effective → 'periodic' (a period was found) or
    'quasi_periodic'; drift_rel ≥ √rtol_effective → 'chaotic'; in between
    'undetermined' (also when no feature has a precision floor below 1e-3). Each feature is judged
    with its own tolerance; any chaotic feature makes the series chaotic.
    """

    orbit_class: str
    drift_rel: float
    period: Optional[int]
    rotation_number: Optional[float]
    average: Any
    half_averages: Any
    scale: Any
    rtol_effective: float
    T_min: int = 256
    n_times: int = 0

    @property
    def regular(self) -> bool:
        """True for a periodic or quasi-periodic class."""
        return self.orbit_class in ("periodic", "quasi_periodic")


@dataclass(frozen=True)
class DuhamelCertificate:
    """Certificate of a reverse-mode gradient (``DuhamelGradResult.certificate``).

    ``peak_vectors``     largest number of state vectors held at once (n+1 for memory='full',
                         at most 2⌈√n⌉+1 for memory='checkpoint')
    ``replay_ok``        every checkpoint segment replayed to the stored state bit for bit
                         (checkpoint only, else None)
    ``orders_observed``  log2 of successive defect ratios of the gradients at n, 2n, 4n, …
                         (Richardson only, else empty)
    ``defects``          ‖g_n − g_2n‖, ‖g_2n − g_4n‖, … (Richardson only)
    ``converged``        the first observed order is within 0.5 of nominal_order (Richardson only,
                         else None)
    ``dir_check``        |Re⟨g, r⟩ − FD| / max(|FD|, ‖g‖, 3·err/1e-6) for one random unit direction r,
                         the central difference FD of the loss and its own error estimate err
                         (from a second difference at 2h), so an exact zero gradient passes
                         (certify only, 4 extra forward passes, else None)
    ``accept``           dir_check ≤ 1e-6 (certify only, else None)
    """

    peak_vectors: int
    replay_ok: Optional[bool] = None
    orders_observed: tuple = ()
    defects: tuple = ()
    converged: Optional[bool] = None
    dir_check: Optional[float] = None
    accept: Optional[bool] = None


@dataclass(frozen=True)
class DuhamelGradResult:
    """Gradient of a loss of the final state of an n-step map (``dynamics.duhamel_grad``).

    ``grad``         dL/dθ of L(θ) = Re⟨cotangent, u_n(θ)⟩ (the Richardson-extrapolated
                     gradient when richardson_levels ≥ 1)
    ``u_final``      the final state u_n of the n-step run
    ``loss``         Re⟨cotangent, u_n⟩
    ``n_steps``      steps of the base run
    ``memory``       'full' | 'checkpoint'
    ``certificate``  ``DuhamelCertificate``
    """

    grad: Any
    u_final: Any
    loss: float
    n_steps: int
    memory: str
    certificate: DuhamelCertificate


@dataclass(frozen=True)
class ExactEPCertificate:
    """Zero-bit-loss algebraic certificate for ``ExactEPAtlasResult`` (``dynamics.exceptional_points_exact``).

    Certifies that the bivariate characteristic polynomial ``P(lambda, mu)``, discriminant
    ``Delta(mu) = Res_lambda(P, dP/dlambda)``, Yun square-free decomposition, Weyr/Jordan
    nullity sequence, and Arnold jet transversality derivative ``dP/dmu`` were decided in
    exact arithmetic over ``Q`` / ``Q(sqrt(d))`` / ``Q[mu]/(h(mu))`` with zero rounding error.
    """

    accept: bool = True
    kind: str = "exact_algebraic_arnold_yun_faddeev"
    roundoff_accounted: bool = True
    error_bound: float = 0.0
    failure_probability: float = 0.0
    check_node_verified: bool = True

    def __bool__(self) -> bool:
        return bool(self.accept)

    @property
    def certified(self) -> bool:
        return bool(self.accept)

    @property
    def tier(self) -> str:
        return "exact_algebraic"

    @property
    def assumptions(self) -> tuple[str, ...]:
        return ("inputs_interpreted_as_exact_rationals",)

    @property
    def scope(self) -> str:
        return "bivariate_charpoly_yun_discriminant_jordan_weyr_and_arnold_jet"

    def _as_dict(self) -> dict[str, Any]:
        return {
            "accept": self.accept,
            "certified": self.certified,
            "tier": self.tier,
            "kind": self.kind,
            "roundoff_accounted": self.roundoff_accounted,
            "error_bound": self.error_bound,
            "failure_probability": self.failure_probability,
            "check_node_verified": self.check_node_verified,
            "assumptions": self.assumptions,
            "scope": self.scope,
        }

    def __getitem__(self, key: str) -> Any:
        return self._as_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._as_dict().get(key, default)

    def keys(self):
        return self._as_dict().keys()


@dataclass(frozen=True)
class ExactEPPoint:
    """One exact eigenvalue collision point ``(mu*, lambda*)`` of the linear pencil ``A0 + mu * A1``."""

    mu: Union[float, complex]
    lambda_ep: Union[float, complex]
    kind: str
    order: int
    geometric_multiplicity: int
    nullity_profile: tuple[int, ...]
    jordan_blocks: tuple[int, ...]
    discriminant_multiplicity: int
    field: str
    mu_exact: str
    lambda_exact: str
    minimal_polynomial: tuple[Fraction, ...]
    arnold_dP_dmu_nonzero: bool
    milnor_number: int

    @property
    def is_ep(self) -> bool:
        """True iff the collision is defective (at least one Jordan block of size >= 2)."""
        return self.geometric_multiplicity < self.order

    @property
    def is_dp(self) -> bool:
        """True iff the collision is diagonalizable / semisimple (no Jordan defect)."""
        return self.geometric_multiplicity == self.order


@dataclass(frozen=True)
class ExactEPAtlasResult:
    """Complete zero-bit-loss algebraic EP/DP atlas of a matrix pencil ``A0 + mu * A1``."""

    points: tuple[ExactEPPoint, ...]
    discriminant_degree: int
    yun_factors: tuple[tuple[tuple[Fraction, ...], int], ...]
    identically_degenerate: bool
    certificate: ExactEPCertificate = field(default_factory=ExactEPCertificate)

    @property
    def ep_points(self) -> tuple[ExactEPPoint, ...]:
        """All defective Exceptional Points (``geometric_multiplicity < order``)."""
        return tuple(p for p in self.points if p.geometric_multiplicity < p.order)

    @property
    def dp_points(self) -> tuple[ExactEPPoint, ...]:
        """All semisimple / diagonalizable degeneracy points (``geometric_multiplicity == order``)."""
        return tuple(p for p in self.points if p.geometric_multiplicity == p.order)

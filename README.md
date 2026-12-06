# resona — spectral algebra of operators and data, matrix-free

<p align="center"><img src="https://raw.githubusercontent.com/dimaq12/resona/main/docs/assets/hero.png" alt="resona — matrix-free operator spectroscopy: probe, compose, read" width="820"></p>

<p align="center">
  <a href="https://pypi.org/project/resona/"><img src="https://img.shields.io/pypi/v/resona?color=007ec6&label=PyPI" alt="PyPI version"></a>
  <a href="https://github.com/dimaq12/resona/actions/workflows/wheels.yml"><img src="https://github.com/dimaq12/resona/actions/workflows/wheels.yml/badge.svg" alt="Wheels CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24735154"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24735154.svg" alt="Zenodo DOI"></a>
  <a href="https://github.com/dimaq12/resona/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/dependencies-numpy%20only-2ea44f" alt="Dependencies: NumPy only"></a>
  <a href="https://github.com/dimaq12/resona"><img src="https://img.shields.io/badge/GPU-CuPy%20%7C%20PyTorch-76b900" alt="GPU: CuPy | PyTorch"></a>
  <a href="https://github.com/dimaq12/resona/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/resona" alt="License: MIT"></a>
</p>

resona reads the spectrum of an operator from its action `v ↦ Av` alone. It composes
spectra without forming the operators (free probability) and cleans random-matrix noise
out of data. It also computes certified factorisations, roots and minimisers. The only
runtime dependency is NumPy. Arrays from CuPy, PyTorch or any array-API library stay on
their device.

```bash
pip install resona            # numpy only; an optional C99 kernel builds when a compiler is present
pip install "resona[exact]"   # + mpmath, for certified complex polynomial roots
```

## 60 seconds

```python
import numpy as np, resona
from resona import free, rmt, algebra, solve

A = np.random.default_rng(0).standard_normal((1000, 1000)); A = A @ A.T / 1000

s = resona.probe(lambda v: A @ v, 1000)    # stochastic Lanczos quadrature; only matvecs
s.extreme()                                # smallest and largest eigenvalue
s.trace(np.log, with_err=True)             # log-determinant with its own error bar
s.krylov_cert.certified                    # the Lanczos relation held to rounding

t = resona.probe(lambda v: A @ (A @ v), 1000)
(s + t).extreme()                          # spectrum of A + A², never formed
free.boxplus(s, t)                         # A ⊞ B: the free sum from the two spectra

X = np.random.default_rng(1).standard_normal((200, 50))
p = algebra.polar(X)                       # X = Q·P, with a Freivalds certificate
p.certificate.accept                       # True: checked in O(mn) by random projections

C = np.cov(np.random.default_rng(2).standard_normal((100, 300)))
rmt.clean_covariance(C, 100 / 300, inverse=True).matrix   # cleaned precision matrix

r = solve.polynomial_roots_exact([1, -6, 11, -6])         # exact integer arithmetic
r.roots, r.certifies([1, 2, 3])                           # isolating intervals → True
```

## The shape of the library

resona has seven subsystems around one shared kernel. A subsystem imports only
`resona._core`, never another subsystem. A test walks the import graph and fails if one
subsystem imports another.

```
                    operator ─┐        ┌─ free
                    rmt ──────┤        ├─ algebra
                              ├─ _core ┤
                    dynamics ─┤        ├─ defect
                              └─ solve ┘
```

| subsystem | what it does | main entry points |
|-----------|--------------|-------------------|
| `operator` | probe an operator: spectral measures, f(A)·v, quadratic forms, inverse spectral problem | `probe`, `apply`, `quadform`, `HermitianSpectrum`, `NonHermitianSpectrum`, `from_measure`, `from_eigenbasis`, `local_density`, `local_spectrum`, `grad_trace`, `thermal_state`, `thermal_expectation` |
| `free` | free probability: Cauchy / R / S transforms, ⊞, subordination, free heat flow, Brown measure | `cauchy`, `r_transform`, `s_transform`, `cumulants`, `boxplus`, `freeness_defect`, `pastur_subordination`, `averaged_density`, `burgers_flow`, `shock_time`, `caustic_time`, `brown_measure`, `brown_boxplus` |
| `rmt` | random matrices: Marchenko–Pastur, spikes, shrinkage, covariance cleaning, universality classes | `marchenko_pastur`, `spikes`, `mp_rank`, `shrink_singular`, `clean_covariance`, `conditional_covariance_spikes`, `level_spacing_ratio`, `classify_ensemble`, `weyl_exponent`, `beta_levels`, `fit_beta_levels`, `levels`, `dyson_ensemble` |
| `algebra` | certified factorisations and subspace geometry | `polar`, `joint_diag`, `procrustes`, `streaming_svd`, `subspace_angles`, `orthogonal_projector`, `hermitian_dilation`, `cross_similarity` |
| `dynamics` | Koopman / Carleman linearisation, reduced models, spectral response and branch tracking, exceptional points | `koopman`, `carleman`, `conserved_quantities`, `reduced_order_model`, `response_kernel`, `spectral_hessian`, `design_perturbation`, `track_branches`, `exceptional_point`, `thermal_correlator` |
| `defect` | error as information: discretisation defects, Richardson, pseudospectra, non-normality | `discretization_defect`, `richardson_extrapolate`, `generator_symbol`, `dispersion_phase`, `band_barycentres`, `smallest_singular_value`, `pseudospectrum`, `pseudospectral_radius`, `normality_defect`, `hard_points` |
| `solve` | Krylov solvers, eigenvalue polish, certified polynomial roots, nonsmooth minimisation, extraction cost | `minres`, `gmres`, `block_cg`, `eigsh`, `shift_invert_eigs`, `rayleigh_polish`, `polynomial_roots_exact`, `exact_polynomial`, `nonsmooth_ravine`, `extraction_cost` |

`resona.probe`, `resona.apply`, `resona.quadform` and `resona.ResonaError` are also
available at the top level.

### The core (`resona._core`)

Everything the subsystems share lives in one place and is implemented once:

- **array backend**: `namespace(x)` and `asarray(x)`. `asarray` makes no copy: an
  existing ndarray or device tensor is returned as is. Every entry point keeps the
  caller's namespace, device and dtype (float32 stays float32).
- **Lanczos / Arnoldi**: two-pass classical Gram–Schmidt (`cgs2`) and breakdown
  thresholds relative to the operator's scale.
- **certificates**: `freivalds`, `FreivaldsCertificate`, `KrylovCert`.
- **small exact kernels**: `brentq`, `hessenberg`, `linear_sum_assignment`, `stieltjes`,
  `shrink_weights`.
- **the error taxonomy** (see Errors below).

### Batches and devices

`algebra.polar`, `algebra.joint_diag`, `rmt.shrink_singular` and
`rmt.clean_covariance` accept stacks `(..., m, n)`. Each batch member gives the same
result as the unbatched call. Fields such as `rank`, `off_F` and `converged` become
arrays of the batch shape.

A torch, CuPy or array-API input comes back in its own namespace and on its own
device. The Krylov reads (`operator.probe`, `apply`, `quadform`, `solve.eigsh`) run the
recurrence on the device and move only k-sized projections to the host.

## Certificates

A result that claims more than a floating-point estimate carries a check that the
caller can rerun independently:

| result | certificate | what is checked |
|--------|-------------|-----------------|
| `algebra.polar` → `PolarResult.certificate` | Freivalds with eigen-witness `(V, s)` | Random projections check ‖X − Q·V diag(s) Vᴴ‖, ‖QᴴQ − I‖ and s ≥ 0 in O(mn·k), against a rounding bound taken from the operands' dtype. A sign-flipped factor that reproduces X exactly is rejected by the witness. |
| `algebra.joint_diag` → `JointDiagResult.certificate` | the same, for the joint basis | orthogonality or unitarity of the basis, and the off-diagonal residual |
| `operator.probe(..., certify=True)` → `krylov_cert` | Frobenius–Paige | ‖AV − VT − βv eᵀ‖_F / ‖T‖₂, ‖VᴴV − I‖_F, and a hidden-spike alert (Kaniel–Paige–Saad) |
| `NonHermitianSpectrum.certify(tol)` | free Arnoldi residual | ‖(A − θ)u‖ from the stored Hessenberg data, with no extra matvecs. It drops Ritz ghosts and keeps ε-pseudospectral members. |
| `operator.quadform(..., certified=True)` | Gauss–Radau brackets | vᴴf(A)v provably lies inside [lower, upper] |
| `solve.polynomial_roots_exact` → `RootsResult.certifies(claimed, multiplicity)` | exact Yun square-free factorisation + Sturm / Krawczyk | isolating intervals or discs, and exact multiplicities. A moved root or a wrong multiplicity is rejected. |
| `solve.nonsmooth_ravine(..., verify_quasidiff=True)` | Demyanov–Rubinov stationarity | A Clarke point that is not a minimum is refuted by a descent direction with its exact rate, and the run continues. |

## Migrating from 5.x

Every 5.2.1 name still works with unchanged behaviour. Each one emits a
`DeprecationWarning` that names its 6.0 replacement. The translation is mechanical:
each old call maps to exactly one new call. The argument and result maps are listed in
`resona._legacy._functor.MIGRATIONS`, and `translate(old_name, args, kwargs)` performs
the translation.

| 5.x | 6.0 |
|-----|-----|
| `resona.of(A, N)`, `Spectral.of` | `resona.probe(A, N)` → `operator.HermitianSpectrum` |
| `resona.cloud(A, N)`, `Cloud` | `operator.probe(A, N, hermitian=False)` → `operator.NonHermitianSpectrum` |
| `resona.apply`, `quadform`, `from_measure`, `from_eigenbasis`, `local_density`, `local_spectrum`, `grad_trace` | `operator.<same name>` (`synthesize` → `operator.from_measure`) |
| `Spectral.trace_certified(f)` | `HermitianSpectrum.trace(f, ...)` |
| `s.cauchy`, `s.r`, `s.s`, `s.cumulants`, `s.boxplus`, `s.flow` | `free.cauchy`, `free.r_transform`, `free.s_transform`, `free.cumulants`, `free.boxplus`, `free.burgers_flow` |
| `lift.cauchy`, `lift.r_transform`, `lift.s_transform`, `lift.free_convolution` | `free.cauchy`, `free.r_transform`, `free.s_transform`, `free.boxplus` |
| `flow.shock_time(s)` / `flow.shock_time(s, caustic=True)` | `free.shock_time(s)` / `free.caustic_time(s)` (the old default `t_max=4.0` is injected) |
| `subordination.pastur`, `pastur_grid`, `averaged_dos`, `contraction` | `free.pastur_subordination`, `free.pastur_subordination_grid`, `free.averaged_density`, `free.subordination_contraction` |
| `brown.brown_measure`, `brown_boxplus`, `log_potential` | `free.<same name>` |
| `free.rie_clean`, `free.rie_clean_additive` | `rmt.clean_covariance` |
| `free.order_matrix` | `algebra.cross_similarity` |
| `cost.mp_spikes`, `MPSpikes` | `rmt.spikes`, `rmt.SpikeModel` |
| `cost.mp_shrink` | `rmt.shrink_singular` |
| `cost.mp_rank`, `level_spacing_ratio`, `weyl_exponent`, `rmt_class` | `rmt.mp_rank`, `rmt.level_spacing_ratio`, `rmt.weyl_exponent`, `rmt.classify_ensemble` |
| `cost.extraction_cost`, `is_extractable`, `lift_rank`, `fit_law` | `solve.extraction_cost`, `solve.is_extractable`, `solve.lift_rank`, `solve.fit_cost_law` |
| `beta.beta_spectrum`, `beta_from` | `rmt.beta_levels`, `rmt.fit_beta_levels` |
| `solve.polar`, `solve.joint_diag` | `algebra.polar`, `algebra.joint_diag` |
| `solve.catastrophe_solve`, `exact_poly` | `solve.polynomial_roots_exact`, `solve.exact_polynomial` |
| `lift.koopman`, `shadow_rom`, `carleman_scalar`, `carleman_gf`, `conserved_charge` | `dynamics.koopman`, `reduced_order_model`, `carleman`, `carleman_generating_function`, `conserved_quantities` |
| `wkernel.wkernel`, `track`, `hessian`, `design`, `kappa_w` | `dynamics.response_kernel_from_eigenbasis`, `track_branches`, `spectral_hessian`, `design_perturbation`, `kernel_condition` |
| `cloud_flow.cloud_wkernel`, `cloud_track`, `exceptional_point`, `biorthogonal_eigs`, `phase_rigidity` | `dynamics.response_kernel`, `track_branches`, `exceptional_point`, `biorthogonal_eigs`, `phase_rigidity` |
| `thermal.state`, `expect`, `correlator` | `operator.thermal_state`, `operator.thermal_expectation`, `dynamics.thermal_correlator` |
| `defect.defect`, `richardson`, `defect_jump`, `generator_read`, `defect_phase`, `defect_barycentres`, `sigma_min`, `normality`, `pseudospectrum_radius` | `defect.discretization_defect`, `richardson_extrapolate`, `convergence_order_jumps`, `generator_symbol`, `dispersion_phase`, `band_barycentres`, `smallest_singular_value`, `normality_defect`, `pseudospectral_radius` |
| `_krylov.minres`, `gmres`, `block_cg`, `eigsh`, `eigs_shift_invert` | `solve.minres`, `gmres`, `block_cg`, `eigsh`, `shift_invert_eigs` |

What changes besides the names:

- Deliberate failures raise a `ResonaError` subclass. These are still `ValueError`,
  and also `TypeError` or `ArithmeticError` where 5.x raised those, so existing `except`
  clauses keep working.
- `rmt.clean_covariance(inverse=True)` defaults to `precision='reciprocal'`: the
  reciprocal of the cleaned covariance, with its trace preserved. The 5.x inverse-RIE
  estimator is `precision='zeta'`.
- `algebra.polar` and `algebra.joint_diag` return certificates. The legacy
  `solve.polar` and `solve.joint_diag` return the 5.2.1 results.

## Errors

Every exception raised on purpose is a `resona.ResonaError` with exactly one of eleven
codes. Each code is available both as a subclass (`resona._core.errors.ShapeError`,
and so on) and as `err.code`:

| code | raised when |
|------|-------------|
| `NonFiniteInput` | an operand, operator output or coefficient is NaN or ±inf |
| `InvalidArgument` | a parameter value is outside its documented domain, or a combination is forbidden |
| `ShapeError` | array rank, shape or length is incompatible |
| `OperatorAccessError` | the operator cannot be applied as declared (no entries for a dense-only routine, no `rmatvec`, unknown dimension) |
| `BackendMismatch` | operands live on different array namespaces or devices |
| `PrecisionLoss` | the working precision cannot represent the requested result (also an `ArithmeticError`) |
| `UnsupportedType` | an operand type or dtype the routine does not accept (also a `TypeError`) |
| `DomainError` | a well-formed input lies outside the mathematical domain of the map |
| `ModeNotSupported` | a valid mode that the routine does not implement for that input |
| `NotHermitian` | a dense operand declared Hermitian is not Hermitian to rounding |
| `DemandViolated` | a matrix-free operator broke a documented demand, such as symmetry |

Iterative non-convergence is not an error: results report `converged`, `stop_reason`
and `stalled`.

One exception is documented. With `matrix_free=True`, `dynamics.biorthogonal_eigs` and
the functions built on it (`response_kernel`, `track_branches`, `phase_rigidity`,
`exceptional_point`) use a banded shift-invert solve. That solve raises
`numpy.linalg.LinAlgError` when M − σI is exactly singular. This is a numerical event
during the iteration, not a bad input, so it keeps the type NumPy users already catch.

## Numerical notes

- `HermitianSpectrum.condition()` is a lower bound read from the Krylov nodes.
- `free.boxplus` assumes freeness; `free.freeness_defect` measures it.
- Stochastic reads carry an error bar (`with_err=True`), typically 2–4 digits.
  `solve.rayleigh_polish` refines individual eigenvalues to machine precision.
- `solve.nonsmooth_ravine` stops on stagnation when the progress over a window falls
  below `stagnation_tol` times the remaining gap. The gap is measured to a known lower
  bound (the objective's `lower_bound` attribute), or to |f| when there is none.

## Documentation

- The tour and the cookbook: [`docs/`](https://github.com/dimaq12/resona/blob/main/docs/README.md).
- The theory: [`THEORY.md`](https://github.com/dimaq12/resona/blob/main/THEORY.md).
- Open problems: [`FRONTIER.md`](https://github.com/dimaq12/resona/blob/main/FRONTIER.md).
- Costs: [`COMPLEXITY.md`](https://github.com/dimaq12/resona/blob/main/COMPLEXITY.md).
- Release history: [`CHANGELOG.md`](https://github.com/dimaq12/resona/blob/main/CHANGELOG.md).

Some of these pages still use the 5.x names; the table above translates them.

## License

MIT © 2026 Dmitry Sierikov. To cite resona, see [`CITATION.cff`](https://github.com/dimaq12/resona/blob/main/CITATION.cff).

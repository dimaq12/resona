# resona: spectral algebra of operators and data, matrix-free

<p align="center"><img src="https://raw.githubusercontent.com/dimaq12/resona/main/docs/assets/hero.png" alt="resona: matrix-free operator spectroscopy, free probability, and random-matrix denoising" width="820"></p>

<p align="center">
  <a href="https://pypi.org/project/resona/"><img src="https://img.shields.io/pypi/v/resona?color=007ec6&label=PyPI" alt="PyPI version"></a>
  <a href="https://github.com/dimaq12/resona/actions/workflows/wheels.yml"><img src="https://github.com/dimaq12/resona/actions/workflows/wheels.yml/badge.svg" alt="Wheels CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24735154"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24735154.svg" alt="Zenodo DOI"></a>
  <a href="https://github.com/dimaq12/resona/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/dependencies-numpy%20only-2ea44f" alt="Dependencies: NumPy only"></a>
  <a href="https://github.com/dimaq12/resona"><img src="https://img.shields.io/badge/GPU-CuPy%20%7C%20PyTorch-76b900" alt="GPU: CuPy | PyTorch"></a>
  <a href="https://github.com/dimaq12/resona/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/resona" alt="License: MIT"></a>
</p>

At a million variables, storing an `N x N` matrix demands terabytes of RAM (`O(N^2)`) and dense diagonalization demands weeks of compute (`O(N^3)`), yet applying `v -> A @ v` often takes milliseconds: a Hessian-vector product is a single reverse-mode pass, a PDE stencil or graph Laplacian is one sparse sweep, and a stationary kernel is one fast transform.

`resona` turns that lone matrix-vector product into a spectral laboratory. From `v -> A @ v` alone, it reads global spectral densities and log-determinants, traps quadratic forms `v^H f(A) v` inside deterministic Gauss-Radau brackets, evaluates Krylov and inner-product-free Chebyshev operator actions `f(A)v`, certified fractional powers `A^beta v`, and time-stepper resolvents `(zI - L)^{-1} b`, and polishes eigenvalues to machine precision. Beyond single operators, it predicts composite and block-structured spectra via Voiculescu's scalar and operator-valued free probability (including non-monotone Pearcey caustics), strips finite-sample Marchenko-Pastur noise from empirical covariances and singular values, classifies KAM quasi-periodicity versus chaos via weighted Birkhoff averages, differentiates nonlinear trajectories in `O(sqrt(n))` checkpointed memory, audits PDE time-steppers against generator consistency, and computes self-certifying matrix factorizations, exact polynomial roots, and nonsmooth ravine minimizers.

NumPy is the only required runtime dependency. When a C compiler is present at install time, an optional ISO C99 extension (`resona._core._accel`) accelerates the inner quadrature, free-cumulant, Hessenberg determinant, and Beta quantile loops; without a compiler, pure NumPy fallbacks produce identical results. Tensors from PyTorch, CuPy, or any array-API library stay in their native namespace and on their own device.

```bash
pip install resona            # NumPy only; compiles optional C99 kernels when a compiler is available
pip install "resona[exact]"   # adds mpmath for arbitrary-precision complex polynomial root discs
```

## Quickstart: 60 seconds

Five self-contained calls span the library: matrix-free Lanczos spectroscopy with a recurrence audit, free spectral addition without forming `A + B`, Freivalds-certified polar factorization, Marchenko-Pastur precision cleaning, and exact multiplicity-certified polynomial roots.

```python
import numpy as np
import resona
from resona import free, rmt, algebra, solve

rng = np.random.default_rng(0)
G = rng.standard_normal((600, 600))
A = (G @ G.T) / 600 + 0.25 * np.eye(600)
H = rng.standard_normal((600, 600))
B = (H @ H.T) / 600

# 1. Probe an operator from matvecs alone (stochastic Lanczos quadrature)
s = resona.probe(lambda v: A @ v, 600)
s.extreme()                                    # (0.2505, 4.1783) inner Ritz bounds
s.trace(np.log, with_err=True)                 # (-64.52, 10.99) vs exact slogdet -67.81
s.krylov_cert.certified                        # True: Frobenius-Paige recurrence check

# 2. Compose operators through matvecs, or combine free spectra without forming A + B
u = resona.probe(lambda v: B @ v, 600)
(s + u).extreme()                              # (0.4305, 6.0176), A + B never formed
free.boxplus(s, u, order=4)                    # [2.248, 7.079, 27.074, 115.729] free-sum moments

# 3. Compute a polar factorization with an O(mn) Freivalds eigen-witness check
X = np.random.default_rng(1).standard_normal((200, 50))
p = algebra.polar(X)
p.certificate.accept                           # True

# 4. Clean finite-sample noise out of an empirical precision matrix (N/T = 100/300)
C = np.cov(np.random.default_rng(2).standard_normal((100, 300)))
prec = rmt.clean_covariance(C, 100 / 300, inverse=True)
prec.matrix.shape                              # (100, 100) rotation-invariant precision estimate

# 5. Isolate and certify polynomial roots with exact multiplicities in integer arithmetic
r = solve.polynomial_roots_exact([1, -7, 16, -12])
r.roots, r.multiplicity, r.certifies([2, 2, 3])   # (array([2., 3.]), array([2, 1]), True)
```

## Seven subsystems around one core

Scientific libraries rot from the inside when optimization routines quietly import statistics helpers that import dynamics solvers, pulling half the package into every call. `resona` enforces a strict star topology around `resona._core`: every subsystem imports only `resona._core` and never imports a sibling subsystem, an architectural invariant verified automatically in the test suite so `resona.rmt` or `resona.solve` always carries an isolated, predictable footprint.

```
                    operator ─┐        ┌─ free
                    rmt ──────┤        ├─ algebra
                              ├─ _core ┤
                    dynamics ─┤        ├─ defect
                              └─ solve ┘
```

| Subsystem | Focus and mathematical scope | Main entry points |
|-----------|------------------------------|-------------------|
| `operator` | Matrix-free spectroscopy: empirical spectral measures via stochastic Lanczos quadrature and KPM, Krylov and Chebyshev `f(A)v`, Balakrishnan `A^beta v`, stepper resolvents, certified quadratic forms, local density of states, Jacobi reconstruction, quantum typicality | `probe`, `apply`, `fractional_power`, `z_resolvent`, `quadform`, `HermitianSpectrum`, `NonHermitianSpectrum`, `from_measure`, `from_eigenbasis`, `local_density`, `local_spectrum`, `grad_trace`, `thermal_state`, `thermal_expectation` |
| `free` | Free probability and non-normal spectral laws: Cauchy, R-, and S-transforms, free cumulants, additive free convolution, scalar and block-profile subordination, Biane and Pearcey free heat-flow caustics, and 2-D Brown measures | `cauchy`, `r_transform`, `s_transform`, `cumulants`, `boxplus`, `freeness_defect`, `pastur_subordination`, `averaged_density`, `burgers_flow`, `shock_time`, `caustic_time`, `block_subordination`, `block_caustic`, `brown_measure`, `brown_boxplus` |
| `rmt` | Random-matrix denoising and universality: Marchenko-Pastur bulk fitting, outlier spike counting, singular-value shrinkage, rotation-invariant covariance and precision cleaning, `SAVE` conditional spikes, Dyson ensembles | `marchenko_pastur`, `spikes`, `mp_rank`, `shrink_singular`, `clean_covariance`, `conditional_covariance_spikes`, `level_spacing_ratio`, `classify_ensemble`, `weyl_exponent`, `beta_levels`, `fit_beta_levels`, `levels`, `dyson_ensemble` |
| `algebra` | Certified matrix factorizations and subspace geometry: polar decomposition with optional RMT shrinkage, approximate joint diagonalization, Procrustes alignment, streaming SVD, commutator order matrices | `polar`, `joint_diag`, `procrustes`, `streaming_svd`, `subspace_angles`, `orthogonal_projector`, `hermitian_dilation`, `cross_similarity` |
| `dynamics` | Linearizing nonlinear and parametric systems: shift-invariant and denoised Koopman / DMD, weighted Birkhoff regularity, checkpointed Duhamel adjoints, Carleman lifts, modulus-phase reduced models, Hellmann-Feynman branch tracking, exceptional points | `koopman`, `birkhoff_probe`, `duhamel_grad`, `carleman`, `conserved_quantities`, `reduced_order_model`, `response_kernel`, `spectral_hessian`, `design_perturbation`, `track_branches`, `exceptional_point`, `exceptional_points_exact`, `thermal_correlator` |
| `defect` | Truncation error and non-normality as observables: discretization defects, Richardson extrapolation, Lax-Richtmyer semigroup certificates, backward-Euler generator symbols, pseudospectra, departure from normality, avoided-crossing scans | `discretization_defect`, `richardson_extrapolate`, `semigroup_certificate`, `generator_symbol`, `dispersion_phase`, `band_barycentres`, `smallest_singular_value`, `pseudospectrum`, `pseudospectral_radius`, `normality_defect`, `hard_points`, `spectral_mismatch` |
| `solve` | Matrix-free Krylov solvers, Rayleigh eigenvalue polishing, exact integer/rational polynomial root isolation, limited-memory space-dilation nonsmooth minimization, extraction-cost scaling | `minres`, `gmres`, `block_cg`, `eigsh`, `shift_invert_eigs`, `rayleigh_polish`, `polynomial_roots_exact`, `exact_polynomial`, `nonsmooth_ravine`, `extraction_cost`, `spectral_complexity` |

For convenience in interactive work, `resona.probe`, `resona.apply`, `resona.quadform`, and `resona.ResonaError` are also exposed directly at the top level.

### What lives in `resona._core`

Instead of duplicating Lanczos reorthogonalization or root-finding across seven domains, every shared numerical engine lives once in `resona._core` and is tested in one place:

- **Zero-copy array dispatch** (`namespace`, `asarray`, `is_numpy`): inspects operands and preserves their array library, device, and floating-point precision (`float32` stays `float32`).
- **Orthogonalization, Krylov, and Chebyshev recurrences**: two-pass classical Gram-Schmidt (`cgs2`), scale-covariant Lanczos and Arnoldi engines, inner-product-free Jacobi-Anger Chebyshev propagation (`ChebyshevCert`), Neville-Richardson extrapolation tables, and Golub-Meurant Gauss-Radau bracketing rules.
- **Randomized and structural certificates**: `freivalds`, `freivalds_identity`, `FreivaldsCertificate`, `KrylovCert`, and sequential Shiryaev-Roberts stall detection.
- **Self-contained dense and scalar kernels**: Brent root-finding (`brentq`), Householder reduction (`hessenberg`), Jonker-Volgenant assignment (`linear_sum_assignment`), scalar and block Stieltjes evaluation (`stieltjes`, `_block_stieltjes`), shrinkage weight laws (`shrink_weights`), and optional C99 loops (`_accel`).
- **Typed error hierarchy**: `ResonaError` and its eleven failure codes.

## Batches and GPU / array-API devices

Writing Python `for` loops over sliding covariance windows or multi-head weight blocks forfeits vectorized throughput and scatters convergence flags across ad-hoc lists. Matrix routines that naturally process collections of blocks accept leading batch dimensions `(..., m, n)` out of the box: `algebra.polar`, `algebra.joint_diag`, `rmt.shrink_singular`, `rmt.clean_covariance`, `algebra.procrustes`, `algebra.orthogonal_projector`, and `algebra.hermitian_dilation`. Each slice in a batch produces the exact same numerical result as an unbatched call, scalar diagnostics such as `rank`, `off_F`, `converged`, and `stalled` become arrays matching the batch shape, and batch certificates accept if and only if every slice passes.

When you pass a PyTorch tensor, a CuPy array, or a matvec callable acting on device tensors, `resona` preserves the caller's array namespace and device on the returned tensors. In Krylov routines (`operator.probe`, `operator.apply`, `operator.quadform`, `solve.eigsh`), all basis vectors and matrix-vector products remain on the accelerator; only the small `k x k` tridiagonal or Hessenberg projections travel to the host, and the `certify=True` audit keeps its `(n, k + 1)` basis on the device as well (locked by `tests/test_v601_external_audit_regressions.py` and `tools/cuda_zero_copy_check.py`). Dense tensor routines (`algebra.polar`, `algebra.orthogonal_projector`, `algebra.subspace_angles`, and `rmt.clean_covariance` eigendecomposition and reconstruction) also execute their `O(n^2)` and `O(n^3)` linear algebra on the device, copying only `O(n)` scalar spectra or small Freivalds witness probes when a scalar root-finder or randomized audit runs on the host; `algebra.streaming_svd` streams bounded `m x b` chunks through its host Brand core and returns the truncated basis on the input device, while exact rational routines (`solve.polynomial_roots_exact`) and host-only optimizers (`solve.nonsmooth_ravine`) explicitly guard device inputs. One practical precision detail is worth keeping in mind: PyTorch defaults to `float32`, which limits stochastic Lanczos quadrature to roughly 2 to 3 significant digits on stiff functions. Use `float64` tensors when you want double-precision agreement with NumPy.

## Self-certifying results

Floating-point algorithms fail most dangerously when they fail without raising an exception: finite-precision Lanczos loses orthogonality and clones ghost Ritz values, Arnoldi clouds trace non-normal pseudospectra instead of eigenvalues, companion-matrix solvers shatter multiple roots into complex rings, and smooth optimizers halt on nonconvex kinks reporting convergence. Whenever a `resona` routine claims a structural property beyond a bare point estimate, its return record carries an explicit verification certificate exposing uniform epistemic metadata (`kind`, `assumptions`, `error_bound`, `failure_probability`, `roundoff_accounted`, `scope`, and `accept` / `certified`):

| Routine and field | Certificate mechanism | What is verified |
|-------------------|-----------------------|------------------|
| `algebra.polar` -> `PolarResult.certificate` | Randomized Freivalds check with eigen-witness `(V, s)` | Checks `s >= -tau`, `V^H V = I`, and `X_hat (V r) = U_hat (V (s * r))` on `k = 30` Gaussian probes against a dtype-aware rounding bound in `O(mn * k)` work. Rejects sign-flipped factors. |
| `algebra.joint_diag` -> `JointDiagResult.certificate` | Freivalds + Jacobi stationarity + Hutchinson band | Verifies basis orthogonality `U^H U = I`, first-order commutator stationarity `sum_m [D_m, M_m] = 0`, and consistency of the claimed `off_F` residual. |
| `dynamics.koopman` -> `KoopmanResult.certificate` | Subspace normal-equation probes + exact Schur-Cohn | Verifies `U^H U = I` and normal-equation orthogonality on random probes, and decides discrete-time asymptotic stability (`|lambda| < 1`) in exact rational arithmetic for reduced rank `<= 24`. |
| `operator.probe(..., certify=True)` -> `krylov_cert` | Frobenius-Paige Lanczos audit (`KrylovCert`) | Measures `\|\|AV - VT - beta v e^T\|\|_F / \|\|T\|\|_2`, basis orthogonality loss `\|\|V^H V - I\|\|_F`, and Kaniel-Paige-Saad `hidden_spike_alert` near spectral edges. |
| `NonHermitianSpectrum.certify(tol)` | Zero-matvec Hessenberg audit | Filters Arnoldi Ritz values by relative residual, isolated Bauer-Fike perturbation discs, and cross-probe stability to discard numerical-range ghosts. |
| `operator.quadform(..., certified=True)` and `s.trace(f, certified=True)` | Golub-Meurant Gauss-Radau brackets with roundoff enclosure | Encloses `v^H f(A) v` (or per-probe Krylov truncation of `Tr f(A)`) inside outward-rounded `[lower, upper]` bounds for `f` in `{'log', 'inv', 'sqrt', 'exp'}` accounting for Lanczos and tridiagonal roundoff, and raises `PrecisionLoss` when `float64` cannot separate the support bound from a singularity. |
| `operator.apply(..., engine='chebyshev')`, `fractional_power`, and `z_resolvent` | Bessel factorial tail + `\|\|T_K v\|\|`, widened-window sinc rule, and Richardson order check | Bounds Chebyshev truncation and checks interval containment without loop inner products; certifies `A^beta v` against `h/2` on a `ln(10^4)`-widened window; verifies observed Richardson order of `(zI - L)^{-1} rhs`. |
| `free.block_subordination` -> `BlockCert` and `defect.semigroup_certificate` | Recomputed vector Dyson residual + Herglotz check; 3-grid order + Neville generator limit | Audits hyperbolic contraction and physical half-plane branch per `z`; separates `'accept'`, `'pre_asymptotic'`, `'unstable'`, and `'inconsistent'` time-steppers (catching schemes converging to the wrong generator). |
| `dynamics.duhamel_grad` -> `DuhamelCertificate` | Bit-exact `O(sqrt(n))` checkpoint replay + directional VJP check | Verifies deterministic segment replay (`memory='checkpoint'`), checks `<grad, r>` against a directional finite difference (`certify=True`), and tracks Richardson adjoint convergence. |
| `solve.polynomial_roots_exact` -> `RootsResult.certifies(...)` | Exact integer Yun + Sturm + Krawczyk / Weierstrass discs | Isolates distinct roots in disjoint outward-rounded intervals or complex discs with exact multiplicities; rejects shifted roots or wrong multiplicities. |
| `solve.nonsmooth_ravine(..., verify_quasidiff=True)` | Demyanov-Rubinov stationarity (`-d_upper f <= d_lower f`) | Certifies true stationarity when given an exact DC zonotope or quasidifferential oracle, or refutes false Clarke points along a computed descent witness and continues minimizing. |

## Migrating from 5.x

Upgrading an existing `5.x` codebase to `6.0.0` breaks zero working scripts: every public `5.2.1` module, function, method, and default continues to run with unchanged numerical behavior, emitting a one-time `DeprecationWarning` that names its `6.0` replacement. The full mapping is formalized in `resona._legacy._functor.MIGRATIONS`, and `resona._legacy._functor.translate(old_name, *args, **kwargs)` rewrites any `5.x` call into its exact `6.0` equivalent programmatically.

| 5.x spelling | 6.0 replacement |
|--------------|-----------------|
| `resona.of(A, N)`, `Spectral.of` | `resona.probe(A, N)` -> `operator.HermitianSpectrum` |
| `resona.cloud(A, N)`, `Cloud` | `operator.probe(A, N, hermitian=False)` -> `operator.NonHermitianSpectrum` |
| `resona.apply`, `quadform`, `from_measure`, `from_eigenbasis`, `local_density`, `local_spectrum`, `grad_trace` | `operator.<same name>` (`synthesize` -> `operator.from_measure`) |
| `Spectral.trace_certified(f)` | `HermitianSpectrum.trace(f, certified=True, ...)` |
| `s.cauchy`, `s.r`, `s.s`, `s.cumulants`, `s.boxplus`, `s.flow` | `free.cauchy`, `free.r_transform`, `free.s_transform`, `free.cumulants`, `free.boxplus`, `free.burgers_flow` |
| `lift.cauchy`, `lift.r_transform`, `lift.s_transform`, `lift.free_convolution` | `free.cauchy`, `free.r_transform`, `free.s_transform`, `free.boxplus` |
| `flow.shock_time(s)` / `flow.shock_time(s, caustic=True)` | `free.shock_time(s)` / `free.caustic_time(s)` |
| `subordination.pastur`, `pastur_grid`, `averaged_dos`, `contraction` | `free.pastur_subordination`, `free.pastur_subordination_grid`, `free.averaged_density`, `free.subordination_contraction` |
| `brown.brown_measure`, `brown_boxplus`, `log_potential` | `free.brown_measure`, `free.brown_boxplus`, `free.log_potential` |
| `free.rie_clean`, `free.rie_clean_additive` | `rmt.clean_covariance` (`mode='multiplicative'` or `mode='additive'`) |
| `free.order_matrix` | `algebra.cross_similarity` |
| `cost.mp_spikes`, `MPSpikes`, `cost.mp_shrink` | `rmt.spikes`, `rmt.SpikeModel`, `rmt.shrink_singular` |
| `cost.mp_rank`, `level_spacing_ratio`, `weyl_exponent`, `rmt_class` | `rmt.mp_rank`, `rmt.level_spacing_ratio`, `rmt.weyl_exponent`, `rmt.classify_ensemble` |
| `cost.extraction_cost`, `is_extractable`, `lift_rank`, `fit_law` | `solve.extraction_cost`, `solve.is_extractable`, `solve.lift_rank`, `solve.fit_cost_law` |
| `beta.beta_spectrum`, `beta_from` | `rmt.beta_levels`, `rmt.fit_beta_levels` |
| `solve.polar`, `solve.joint_diag` | `algebra.polar`, `algebra.joint_diag` |
| `solve.catastrophe_solve`, `exact_poly` | `solve.polynomial_roots_exact`, `solve.exact_polynomial` |
| `lift.koopman`, `shadow_rom`, `carleman_scalar`, `carleman_gf`, `conserved_charge` | `dynamics.koopman`, `reduced_order_model`, `carleman`, `carleman_generating_function`, `conserved_quantities` |
| `wkernel.wkernel`, `track`, `hessian`, `design`, `kappa_w` | `dynamics.response_kernel_from_eigenbasis`, `track_branches`, `spectral_hessian`, `design_perturbation`, `kernel_condition` |
| `cloud_flow.cloud_wkernel`, `cloud_track`, `exceptional_point`, `biorthogonal_eigs`, `phase_rigidity` | `dynamics.response_kernel`, `track_branches(..., hermitian=False)`, `exceptional_point`, `biorthogonal_eigs`, `phase_rigidity` |
| `thermal.state`, `expect`, `correlator` | `operator.thermal_state`, `operator.thermal_expectation`, `dynamics.thermal_correlator` |
| `defect.defect`, `richardson`, `defect_jump`, `generator_read`, `defect_phase`, `defect_barycentres`, `sigma_min`, `normality`, `pseudospectrum_radius` | `defect.discretization_defect`, `richardson_extrapolate`, `convergence_order_jumps`, `generator_symbol`, `dispersion_phase`, `band_barycentres`, `smallest_singular_value`, `normality_defect`, `pseudospectral_radius` |
| `_krylov.minres`, `gmres`, `block_cg`, `eigsh`, `eigs_shift_invert` | `solve.minres`, `gmres`, `block_cg`, `eigsh`, `shift_invert_eigs` |

Three deliberate improvements distinguish the new 6.0 entry points from the legacy shims: `rmt.clean_covariance(..., inverse=True)` defaults to `precision='reciprocal'` (trace-preserving reciprocal of cleaned eigenvalues, which significantly reduces precision MSE for `N/T >= 0.5`; pass `precision='zeta'` for the 5.x formula); `dynamics.koopman` defaults to `affine=True` so constant trajectory offsets do not introduce spurious unit eigenvalues; and `algebra.polar` and `algebra.joint_diag` return structured records carrying Freivalds certificates rather than bare arrays.

## Errors

Catching a generic `ValueError` tells you a call rejected its input, not whether an operator failed a randomized self-adjointness probe, an aspect ratio crossed `N / T = 1`, or a device tensor hit a host-only solver. Every intentional input or domain failure in `resona` raises a `resona.ResonaError` carrying one of eleven mutually exclusive codes, inspectable either by catching the specific subclass from `resona._core.errors` or by reading `err.code`. Because `ResonaError` inherits from `ValueError` (and `UnsupportedType` also inherits from `TypeError`, while `PrecisionLoss` also inherits from `ArithmeticError`), existing `except ValueError:` blocks continue to work without modification.

| Code | Raised when |
|------|-------------|
| `NonFiniteInput` | An input array, polynomial coefficient, or operator matvec output contains `NaN` or `+-inf`. |
| `InvalidArgument` | A keyword or tuning parameter lies outside its documented domain, or an incompatible option pair is passed. |
| `ShapeError` | Array rank, matrix dimensions, or sequence lengths do not match the routine's contract. |
| `OperatorAccessError` | An operator lacks required access: a callable passed without `N`, a matrix-free operator passed to a dense-only routine, or a missing adjoint `rmatvec`. |
| `BackendMismatch` | Operands belong to different array libraries or reside on different devices, or a host-only solver receives a device tensor. |
| `PrecisionLoss` | Working precision cannot enclose the requested result, such as complex polynomial roots without `mpmath` (also an `ArithmeticError`). |
| `UnsupportedType` | An operand has a non-numeric or unsupported dtype (also a `TypeError`). |
| `DomainError` | Well-formed numeric data falls outside the mathematical domain of the map (for example, `inverse=True` covariance cleaning when `aspect_ratio >= 1`). |
| `ModeNotSupported` | A valid mode is requested on an input class for which that combination is not defined. |
| `NotHermitian` | A dense square matrix passed to `probe(..., hermitian=True)` violates `A = A^H` beyond rounding tolerance. |
| `DemandViolated` | A matrix-free operator violates a documented structural demand such as self-adjointness on randomized inner-product probes. |

Iterative non-convergence is treated as a diagnostic outcome rather than an exception: iterative records report `converged`, `stop_reason`, and `stalled` directly. One numerical event intentionally stays outside `ResonaError`: when `dynamics.biorthogonal_eigs(..., matrix_free=True)` (or a tracker built on it) hits an exact zero pivot in `M - sigma * I` during banded LU factorization, it raises `numpy.linalg.LinAlgError`, matching standard NumPy solver conventions.

## Numerical scope and limits

Every `O(N)` or `O(N^2)` spectral shortcut trades brute-force `O(N^3)` diagonalization for an explicit mathematical hypothesis; knowing where those hypotheses bend prevents silent misinterpretation:

- **Inner Ritz bounds on conditioning**: `HermitianSpectrum.condition()` reads extreme Ritz values from the Krylov hull, so it is always a lower bound on the true condition number. Isolated edges converge rapidly, whereas a dense near-zero tail can hide behind finite `krylov_dim`.
- **Freeness is a testable hypothesis**: `free.boxplus` predicts the spectrum of `A + B` under asymptotic freeness (for instance, independent random bases). When two operators share eigenvector structure, check `free.freeness_defect(Amv, Bmv, N)` first; an `O(1)` value warns that cross-moments cannot be ignored. The reading is a necessary condition tested on a finite set of centered words, so an `O(1)` value disproves freeness while a small one does not prove it.
- **Composition of two Hermitian reads**: `sA + sB` is always Hermitian, but `sA @ sB` is self-adjoint only when `A B = B A`, because `(AB)^H = B A`. A non-commuting product is refused with `DemandViolated`; read it with `probe(..., hermitian=False)`, or symmetrize it as `A^(1/2) B A^(1/2)` with `operator.fractional_power`.
- **Stochastic traces vs machine-precision eigenvalues**: stochastic Lanczos quadrature (`with_err=True`) typically yields 2 to 4 digits on global spectral traces at modest probe budgets. When you need 15-digit accuracy on specific eigenvalues, feed Ritz candidates into `solve.rayleigh_polish`.
- **Gap-relative stagnation in nonsmooth optimization**: `solve.nonsmooth_ravine` measures progress relative to `f_best - func.lower_bound` (or `|f_best|` when no lower bound is known), reporting stagnation cleanly with `converged=False` rather than masquerading as a stationary point.

## Documentation

- [Documentation Overview](docs/README.md) and [Guided Tour](docs/tour.md): conceptual map and step-by-step introduction to the library.
- [Cookbook](COOKBOOK.md): practical, self-contained recipes across all seven subsystems with live numerical outputs.
- [Examples Gallery](examples/README.md): full comparative benchmarks and domain scripts, starting with [`examples/showcase.py`](examples/showcase.py).
- [Mathematical Theory](THEORY.md): derivations, operator algebras, subordination fixed points, and exact assumptions.
- [Asymptotic Complexity & Accelerators](COMPLEXITY.md): matvec counts, memory footprints, C99 `_accel` kernels, and GPU behavior.
- [Open Problems & Frontier](FRONTIER.md): known mathematical boundaries and active research questions.
- [Release Notes for 6.0.0](RELEASE_NOTES_6.0.0.md) and [Changelog](CHANGELOG.md): full summary of the 6.0.0 architecture and version history.

## License

MIT License. Copyright (c) 2026 Dmitry Sierikov. See [`LICENSE`](LICENSE) for terms and [`CITATION.cff`](CITATION.cff) for bibliographic metadata.

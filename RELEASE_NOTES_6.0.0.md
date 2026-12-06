# resona 6.0.0 — release notes

`resona 6.0.0` reorganizes the library into seven independent subsystems around a single shared kernel (`resona._core`), introduces self-certifying return records across factorizations, Krylov probes, Koopman fits, polynomial root isolation, and nonsmooth optimization, adds batched and device-preserving matrix operations, and unifies error handling under a typed `ResonaError` taxonomy while keeping 100% backward compatibility with `5.x` code through deprecation shims.

---

## Highlights

- **Seven subsystems, zero cross-imports**: Every public routine now lives in a clear mathematical home (`operator`, `free`, `rmt`, `algebra`, `dynamics`, `defect`, `solve`). Each subsystem imports only `resona._core`, never another subsystem, an invariant locked by automated import-graph tests.
- **Self-certifying numerical results**: Factorizations (`algebra.polar`, `algebra.joint_diag`), operator probes (`operator.probe`, `NonHermitianSpectrum.certify`), dynamical fits (`dynamics.koopman`), algebraic root solvers (`solve.polynomial_roots_exact`), and nonsmooth minimizers (`solve.nonsmooth_ravine`) attach verifiable mathematical or randomized certificates to their results.
- **Sharper algorithms and new primitives**: Trace-preserving reciprocal precision cleaning in `rmt.clean_covariance(..., inverse=True)` cuts precision-matrix Frobenius MSE across moderate and high sample aspect ratios; gap-relative stagnation and Demyanov-Rubinov quasidifferential verification strengthen `solve.nonsmooth_ravine`; and new routines cover Procrustes alignment, subspace angles, streaming SVD, conditional covariance spikes (`SAVE`), Dyson ensembles, and Wasserstein spectral mismatch.
- **Batched `(..., m, n)` stacks and zero-copy GPU pass-through**: Core matrix factorizations and random-matrix cleaners process arbitrary leading batch axes and preserve PyTorch, CuPy, and array-API namespaces, devices, and dtypes (`float32` stays `float32`, with dtype-calibrated rounding bounds).
- **Typed `ResonaError` hierarchy**: Every deliberate input, shape, domain, or operator-access error raises `resona.ResonaError` with one of eleven mutually exclusive error codes while remaining a `ValueError` (and `TypeError` or `ArithmeticError` where applicable).
- **Zero-breakage `5.x` compatibility**: Every `5.2.1` module, function, method, and default continues to run with unchanged numerical behavior, emitting a single `DeprecationWarning` naming its `6.0.0` counterpart.

---

## 1. Architecture: seven subsystems around `resona._core`

As `resona` grew from matrix-free Lanczos quadrature into free probability, random-matrix denoising, nonlinear dynamics, pseudospectra, and nonsmooth optimization, top-level modules accumulated overlapping dependencies. Version `6.0.0` establishes a clean star topology:

- **`resona._core`**: Zero-copy backend dispatch (`namespace`, `asarray`), two-pass classical Gram-Schmidt (`cgs2`), scale-covariant Lanczos and Arnoldi recurrences, Golub-Meurant Gauss-Radau brackets, Freivalds identity and eigen-witness checks, small dense solvers (`brentq`, `hessenberg`, `linear_sum_assignment`, `stieltjes`, `shrink_weights`), optional `ISO` `C99` accelerators (`_accel`), and `ResonaError`.
- **`resona.operator`**: Probing operators (`probe` for both Hermitian and non-Hermitian operators), `apply`, `quadform`, `local_spectrum`, `local_density`, `grad_trace`, `from_measure`, `from_eigenbasis`, `thermal_state`, and `thermal_expectation`.
- **`resona.free`**: Cauchy, R-, and S-transforms, free cumulants, `boxplus`, `freeness_defect`, `cross_moment`, Pastur subordination, `averaged_density`, `burgers_flow`, `shock_time`, exact `caustic_time`, and 2-D `brown_measure` / `brown_boxplus`.
- **`resona.rmt`**: `marchenko_pastur`, `spikes`, `mp_rank`, `shrink_singular`, `clean_covariance`, `conditional_covariance_spikes`, `level_spacing_ratio`, `classify_ensemble`, `weyl_exponent`, `beta_levels`, `fit_beta_levels`, `levels`, and `dyson_ensemble`.
- **`resona.algebra`**: `polar`, `joint_diag`, `procrustes`, `subspace_angles`, `orthogonal_projector`, `hermitian_dilation`, `streaming_svd`, and `cross_similarity`.
- **`resona.dynamics`**: `koopman`, `reduced_order_model`, `carleman`, `carleman_generating_function`, `conserved_quantities`, `response_kernel`, `response_kernel_from_eigenbasis`, `spectral_hessian`, `design_perturbation`, `kernel_condition`, `track_branches`, `biorthogonal_eigs`, `phase_rigidity`, `exceptional_point`, and `thermal_correlator`.
- **`resona.defect`**: `discretization_defect`, `richardson_extrapolate`, `richardson_limit`, `convergence_order_jumps`, `generator_symbol`, `dispersion_phase`, `band_barycentres`, `smallest_singular_value`, `pseudospectrum`, `pseudospectral_radius`, `normality_defect`, `hard_points`, and `spectral_mismatch`.
- **`resona.solve`**: `minres`, `gmres`, `block_cg`, `eigsh`, `shift_invert_eigs`, `rayleigh_polish`, `polynomial_roots_exact`, `exact_polynomial`, `nonsmooth_ravine`, `spectral_complexity`, `lift_rank`, `is_extractable`, `extraction_cost`, and `fit_cost_law`.

`resona.probe`, `resona.apply`, `resona.quadform`, and `resona.ResonaError` are re-exported at the package root for concise everyday scripts.

---

## 2. Self-certifying routines

In `6.0.0`, routines whose outputs depend on delicate structural or numerical hypotheses return immutable dataclass records carrying independent checks:

- **Polar factorization (`algebra.polar`)**: Returns `PolarResult` with an eigen-witness `(V, s)` of the positive factor `P` and a `FreivaldsCertificate` (`k = 30` Gaussian projections). It verifies `s >= -tau`, `V^H V = I`, and `X_hat (V r) = U_hat (V (s * r))` in `O(mn)` operations against a backward-error bound derived from the input dtype (`float32` factors pass cleanly at `float32` roundoff, while a sign-flipped isometric factor is rejected).
- **Approximate joint diagonalization (`algebra.joint_diag`)**: Returns `JointDiagResult` checking basis orthogonality, first-order Jacobi commutator stationarity `sum_m [D_m, U^H H_m U] = 0`, and Hutchinson consistency of `off_F`, alongside a Shiryaev-Roberts `stalled` diagnostic when matrices fail to commute.
- **Krylov operator reads (`operator.probe`)**: Attaches `KrylovCert` (`s.krylov_cert`) measuring the Frobenius-Paige Lanczos residual, basis orthogonality loss, invariant-subspace breakdown, and a Kaniel-Paige-Saad `hidden_spike_alert`. On non-Hermitian operators, `NonHermitianSpectrum.certify(tol)` records its filter verdict (`kept`, `rejected`, `checks`) with zero extra matvecs.
- **Reduced Koopman operators (`dynamics.koopman`)**: Returns `KoopmanResult` with `KoopmanCertificate`, checking `U^H U = I` and normal-equation orthogonality on random probes, and deciding discrete-time asymptotic stability (`|lambda| < 1`) via exact rational Schur-Cohn recursion on the characteristic polynomial of `M` for reduced rank `<= 24`.
- **Exact polynomial root isolation (`solve.polynomial_roots_exact`)**: Returns `RootsResult` with outward-rounded Sturm/Krawczyk real intervals and Gerschgorin-Weierstrass complex discs, exact multiplicities from integer Yun square-free factorization, parameter-free Mirkin/Pellet cluster-order detection `q`, and `.certifies(claimed, multiplicity)`.
- **Nonsmooth ravine minimization (`solve.nonsmooth_ravine`)**: With `verify_quasidiff=True`, checks Demyanov-Rubinov stationarity (`-d_upper f <= d_lower f`) at candidate stops. False Clarke stationary points (`0 in partial_C f` that are not minima) are refuted along an explicit descent witness direction, escaped via step doubling, and re-minimized.

---

## 3. New algorithms and numerical improvements

- **Precision-matrix cleaning (`rmt.clean_covariance`)**: Added `inverse=True` with `precision='reciprocal' | 'zeta'` (default `'reciprocal'`, the trace-preserved reciprocal of leave-one-out cleaned eigenvalues floored at `lambda_min`). On spiked Wishart benchmarks, `'reciprocal'` substantially lowers precision Frobenius MSE compared to both `'zeta'` and naive `C^{-1}` at moderate and high aspect ratios (`N/T = 1/2`: `0.020` vs `0.042`; `N/T = 2/3`: `0.025` vs `0.125`; `N/T = 0.91`: `0.058` vs `3.2`), while `'zeta'` remains available for small `N/T <= 0.25`. Complex Hermitian covariances are now supported directly.
- **Gap-relative nonsmooth stopping (`solve.nonsmooth_ravine`)**: Stagnation is now judged against the remaining optimality gap `f_best - f_lower` (reading `func.lower_bound` when present, or `|f_best|` plus window progress) rather than `f(x_0)`. On a 2000-dimensional exact-$L_1$ ravine with `kappa = 10^5` and 25 kink walls, default settings reach `f - f_* ~ 2.5e-10` in roughly one second without manual tolerance tuning.
- **New `algebra`, `rmt`, `defect`, and `solve` entry points**:
  - `algebra.polar(..., denoise='optshrink', solver='randomized')` and `denoise='bulk_filter', solver='polynomial'` (Newton-Schulz).
  - `algebra.procrustes(..., scaling=...)`, `algebra.subspace_angles`, `algebra.orthogonal_projector`, `algebra.hermitian_dilation`, and single-pass `algebra.streaming_svd` with certified truncation bounds.
  - `rmt.conditional_covariance_spikes` (`SAVE` second-moment dimension reduction with permutation thresholding) and `rmt.dyson_ensemble` (exact GOE/GUE/GSE and continuous-`beta` Dumitriu-Edelman spectra).
  - `defect.spectral_mismatch` (`L_infty`, `L_1`, and `L_2` Wasserstein distances on quantile functions) and rectangular operator support in `defect.smallest_singular_value`.
  - `solve.spectral_complexity` (effective rank, distinct levels, conditioning, and CG/MINRES step bounds).
- **Scale invariance and extreme-exponent fixes**: Power-of-two rescaling in `solve.polynomial_roots_exact` makes complex root discs exact at scale `10^{-30}`; `solve.rayleigh_polish` measures residuals relative to operator scale down to `10^{-31}` or zero matrices; and `algebra.joint_diag` handles `1 x 1` and zero stacks cleanly.

---

## 4. Batches, GPUs, and typed errors

- **Batched `(..., m, n)` inputs**: `algebra.polar`, `algebra.joint_diag`, `rmt.shrink_singular`, `rmt.clean_covariance`, `algebra.procrustes`, `algebra.orthogonal_projector`, and `algebra.hermitian_dilation` accept arbitrary leading batch dimensions, matching unbatched calls slice for slice.
- **Device and dtype preservation**: Tensors from PyTorch and CuPy stay in their own namespace, on their own device, and in their original floating-point precision (`tools/cuda_zero_copy_check.py` verifies zero-copy device residency across `probe`, `polar`, and `clean_covariance`).
- **Eleven `ResonaError` codes**: Deliberate exceptions raise `NonFiniteInput`, `InvalidArgument`, `ShapeError`, `OperatorAccessError`, `BackendMismatch`, `PrecisionLoss`, `UnsupportedType`, `DomainError`, `ModeNotSupported`, `NotHermitian`, or `DemandViolated` (all subclasses of `resona.ResonaError` and `ValueError`). Iterative exhaustion or stagnation never raises: check `.converged`, `.stop_reason`, and `.stalled` on the returned record.

---

## 5. Migrating from 5.x

All `124` public `5.2.1` symbols remain active via lazy shim modules (`resona._legacy`) with exact `5.2.1` defaults (`solve.polar` keeps `rtol=1e-12` and `denoise=True` mapped to `'gavish_donoho'`; `lift.koopman` keeps `affine=False`; `free.rie_clean` keeps `preserve_trace=True`). Each deprecated symbol emits one `DeprecationWarning` pointing to its `6.0.0` replacement, and `resona._legacy._functor.translate(old_name, *args, **kwargs)` translates calls programmatically.

| 5.x module or call | 6.0.0 replacement |
|--------------------|-------------------|
| `resona.of`, `Spectral.of` | `resona.probe` / `operator.probe(..., hermitian=True)` |
| `resona.cloud`, `Cloud` | `operator.probe(..., hermitian=False)`, `operator.NonHermitianSpectrum` |
| `resona.spectral.*` (`apply`, `quadform`, `local_density`, `from_measure`, ...) | `resona.operator.*` (`synthesize` -> `operator.from_measure`) |
| `Spectral.cauchy`, `.r`, `.s`, `.cumulants`, `.boxplus`, `.flow`, `resona.lift.*` transforms | `free.cauchy`, `free.r_transform`, `free.s_transform`, `free.cumulants`, `free.boxplus`, `free.burgers_flow` |
| `flow.shock_time(s)` / `flow.shock_time(s, caustic=True)` | `free.shock_time(s)` / `free.caustic_time(s)` |
| `resona.subordination.*`, `resona.brown.*` | `free.pastur_subordination*`, `free.averaged_density`, `free.subordination_contraction`, `free.brown_*`, `free.log_potential` |
| `free.rie_clean`, `free.rie_clean_additive` | `rmt.clean_covariance` |
| `free.order_matrix` | `algebra.cross_similarity` |
| `cost.mp_spikes`, `cost.mp_shrink`, `cost.mp_rank`, `cost.rmt_class`, `resona.beta.*` | `rmt.spikes`, `rmt.shrink_singular`, `rmt.mp_rank`, `rmt.classify_ensemble`, `rmt.beta_levels`, `rmt.fit_beta_levels` |
| `solve.polar`, `solve.joint_diag` | `algebra.polar`, `algebra.joint_diag` |
| `solve.catastrophe_solve`, `solve.exact_poly`, `resona._krylov.*` | `solve.polynomial_roots_exact`, `solve.exact_polynomial`, `solve.{minres,gmres,block_cg,eigsh,shift_invert_eigs}` |
| `lift.koopman`, `lift.shadow_rom`, `lift.carleman*`, `lift.conserved_charge` | `dynamics.koopman`, `dynamics.reduced_order_model`, `dynamics.carleman*`, `dynamics.conserved_quantities` |
| `resona.wkernel.*`, `resona.cloud_flow.*`, `resona.thermal.*` | `dynamics.*` (`thermal.state` / `expect` -> `operator.thermal_state` / `thermal_expectation`) |
| `defect.defect`, `richardson`, `sigma_min`, `normality`, `pseudospectrum_radius`, `generator_read*`, `defect_phase`, `defect_barycentres` | `defect.discretization_defect`, `richardson_extrapolate`, `smallest_singular_value`, `normality_defect`, `pseudospectral_radius`, `generator_symbol`, `dispersion_phase`, `band_barycentres` |

For complete walkthroughs, recipes, and benchmark tables, see [`README.md`](README.md), [`COOKBOOK.md`](COOKBOOK.md), [`COMPLEXITY.md`](COMPLEXITY.md), and [`CHANGELOG.md`](CHANGELOG.md).

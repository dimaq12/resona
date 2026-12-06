# Documentation Index (`resona 6.0.0`)

`resona` studies linear operators, random matrices, and nonlinear dynamics through spectral measures and Krylov subspaces. In almost every forward problem you never need to store a dense matrix: a function `v -> A v` (a `matvec`), a sparse matrix, or a `scipy.sparse.linalg.LinearOperator` is enough.

If you are new to the library, start with the **[guided tour](tour.md)**, which walks through all seven subsystems (`operator`, `free`, `rmt`, `algebra`, `dynamics`, `defect`, and `solve`) in eight runnable stops.

If you already know your domain problem, open the short entry guide written for your field:
- **[Machine learning](personas/ml.md):** Hessian spectra, Gaussian-process log-determinants, singular-value shrinkage, and certified polar factors.
- **[Quantitative finance and statistics](personas/quant.md):** Marchenko-Pastur spike detection and rotation-invariant covariance or precision cleaning.
- **[Physics](personas/physicist.md):** many-body densities of states, typicality thermodynamics, localization, and level statistics.
- **[Dynamical systems](personas/dynamics.md):** affine Koopman operators, modulus-phase reduced-order models, and Carleman lifts.
- **[Numerical analysis](personas/numerical-analyst.md):** Gauss-Radau brackets, pseudospectra, discretization defects, and certified polynomial roots.

For side-by-side code recipes with measured tolerances and operating limits, read **[`COOKBOOK.md`](../COOKBOOK.md)** and run **[`examples/showcase.py`](../examples/showcase.py)**.

## Quick start

```python
import numpy as np
import resona

rng = np.random.default_rng(7)
N = 400
X = rng.standard_normal((N, N))
A = X @ X.T / N + 0.25 * np.eye(N)
mv = lambda v: A @ v

s = resona.probe(mv, N, seed=1)
lo, hi = s.extreme()
val, err = s.trace(np.log, with_err=True)
print(f"support=[{lo:.3f}, {hi:.3f}]  logdet={val:.2f} +/- {err:.2f}  eff_rank={s.effective_rank():.1f}")
```

## Task directory

Every row maps a concrete task to its `6.0.0` entry point, the topic guide that explains the method and its failure modes, and a runnable script in [`examples/`](../examples/README.md).

| Task | `resona 6.0.0` call | Topic guide | Example script |
|---|---|---|---|
| Estimate `log det A`, `Tr A⁻¹`, or `Tr f(A)` matrix-free | `operator.probe(mv, N).trace(f, with_err=True)` | [reading-spectra](reading-spectra.md) | [`killer_tasks.py`](../examples/killer_tasks.py) |
| Compute a smoothed density of states or spectral edges | `s.density(xs)` and `s.extreme()` | [reading-spectra](reading-spectra.md) | [`signals.py`](../examples/signals.py) |
| Cut stochastic trace variance on a spiked operator | `operator.probe(mv, N, deflate=K)` | [reading-spectra](reading-spectra.md) | [`data/hessian_spectrum.py`](../examples/data/hessian_spectrum.py) |
| High-degree spectral density without storing Krylov vectors | `operator.probe(mv, N, krylov_dim=256, engine="kpm")` | [reading-spectra](reading-spectra.md) | [`anderson_localization.py`](../examples/anderson_localization.py) |
| Certify Lanczos orthogonality and residual bounds | `operator.probe(mv, N, certify=True).krylov_cert` | [reading-spectra](reading-spectra.md) | [`showcase.py`](../examples/showcase.py) |
| Resolve interior eigenvalues in `[a, b]` | `s.zoom(a, b)` | [reading-spectra](reading-spectra.md) | [`spectra_to_machine_precision.py`](../examples/spectra_to_machine_precision.py) |
| Probe non-Hermitian eigenvalues and drop Arnoldi ghosts | `operator.probe(A, hermitian=False).certify(tol)` | [reading-spectra](reading-spectra.md) | [`showcase.py`](../examples/showcase.py) |
| Compute typical local density of states on lattice sites | `operator.local_density(H, V, xs, typical=True)` | [reading-spectra](reading-spectra.md) | [`anderson_localization.py`](../examples/anderson_localization.py) |
| Differentiate `Tr f(A(θ))` with respect to parameters | `operator.grad_trace(mv, dmvs, fprime, N)` | [reading-spectra](reading-spectra.md) | [`killer_tasks.py`](../examples/killer_tasks.py) |
| Bracket `vᵀ f(A) v` with deterministic Gauss-Radau bounds | `operator.quadform(mv, "inv", v, certified=True, support=(a, None))` | [precision-and-defects](precision-and-defects.md) | [`certified_logdet.py`](../examples/certified_logdet.py) |
| Apply `f(A) v` to solve, diffuse, or propagate waves | `operator.apply(mv, f, v)` | [solving-and-evolving](solving-and-evolving.md) | [`spectral_phenomena/universal_solver.py`](../examples/spectral_phenomena/universal_solver.py) |
| Propagate `exp(s A) v` with zero inner products inside the loop | `operator.apply(mv, ("exp", s), v, engine="chebyshev")` | [solving-and-evolving](solving-and-evolving.md) | [`chebyshev_and_fractional.py`](../examples/chebyshev_and_fractional.py) |
| Evaluate certified fractional powers `A^β v` (`0 < β < 1`) | `operator.fractional_power(mv, beta, v, certify=True)` | [solving-and-evolving](solving-and-evolving.md) | [`chebyshev_and_fractional.py`](../examples/chebyshev_and_fractional.py) |
| Compute `(z I - L)⁻¹ rhs` from a black-box time stepper `step(u, dt)` | `operator.z_resolvent(step, z, rhs, dt)` | [solving-and-evolving](solving-and-evolving.md) | [`chebyshev_and_fractional.py`](../examples/chebyshev_and_fractional.py) |
| Compute finite-temperature expectations and correlators | `operator.thermal_expectation` and `dynamics.thermal_correlator` | [solving-and-evolving](solving-and-evolving.md) | [`quantum/thermal_response.py`](../examples/quantum/thermal_response.py) |
| Add two operators exactly or via free additive convolution | `sA + sB` or `free.boxplus(sA, sB)` | [composing-operators](composing-operators.md) | [`spectral_phenomena/free_probability.py`](../examples/spectral_phenomena/free_probability.py) |
| Test whether two operators are asymptotically free | `free.freeness_defect(mvA, mvB, N)` | [composing-operators](composing-operators.md) | [`spectral_phenomena/free_probability.py`](../examples/spectral_phenomena/free_probability.py) |
| Disorder-average `A + σ W` without Monte Carlo realizations | `free.averaged_density(sA, sigma, xs)` | [composing-operators](composing-operators.md) | [`spectral_phenomena/free_convolution_flow.py`](../examples/spectral_phenomena/free_convolution_flow.py) |
| Find the exact band-merger time under free heat flow | `free.caustic_time(s)` | [composing-operators](composing-operators.md) | [`showcase.py`](../examples/showcase.py) |
| Solve vector Dyson subordination and Pearcey caustics under block noise | `free.block_subordination` and `free.block_caustic` | [composing-operators](composing-operators.md) | [`block_free_pearcey_caustic.py`](../examples/block_free_pearcey_caustic.py) |
| Compute the Brown measure of a non-normal operator | `free.brown_measure(A, grid=...)` | [composing-operators](composing-operators.md) | [`spectral_phenomena/spectrum_that_lies.py`](../examples/spectral_phenomena/spectrum_that_lies.py) |
| Count signal spikes and shrink noisy singular values | `rmt.spikes(X)` and `rmt.shrink_singular(X)` | [measuring-difficulty](measuring-difficulty.md) | [`spike_detection.py`](../examples/spike_detection.py) |
| Discover quadratic feature spikes (`SAVE`) and sample Dyson ensembles | `rmt.conditional_covariance_spikes(X, y)` and `rmt.dyson_ensemble` | [measuring-difficulty](measuring-difficulty.md) | [`dyson_and_save_spikes.py`](../examples/dyson_and_save_spikes.py) |
| Clean a sample covariance or precision matrix (`N/T < 1`) | `rmt.clean_covariance(C, N / T, inverse=True)` | [composing-operators](composing-operators.md) | [`covariance_cleaning.py`](../examples/covariance_cleaning.py) |
| Estimate rank and participation ratio from random sketches | `rmt.mp_rank(A, probes=128)` | [measuring-difficulty](measuring-difficulty.md) | [`showcase.py`](../examples/showcase.py) |
| Detect integrability or universality class from levels | `rmt.level_spacing_ratio(ev)` and `rmt.classify_ensemble(ev)` | [measuring-difficulty](measuring-difficulty.md) | [`quantum/integrability_detector.py`](../examples/quantum/integrability_detector.py) |
| Read a Weyl growth exponent invariant under Mobius maps | `rmt.weyl_exponent(ev)` | [measuring-difficulty](measuring-difficulty.md) | [`showcase.py`](../examples/showcase.py) |
| Compute a polar factor with a Freivalds `(V, s)` certificate | `algebra.polar(X)` | [precision-and-defects](precision-and-defects.md) | [`showcase.py`](../examples/showcase.py) |
| Jointly diagonalize a family of operators or stream an `SVD` | `algebra.joint_diag(ops)` and `algebra.streaming_svd(blocks, rank)` | [precision-and-defects](precision-and-defects.md) | [`joint_diag_and_streaming_svd.py`](../examples/joint_diag_and_streaming_svd.py) |
| Measure commutator error of a non-commuting gate schedule | `algebra.cross_similarity(seq, whiten=False)` | [lifting-nonlinear](lifting-nonlinear.md) | [`showcase.py`](../examples/showcase.py) |
| Fit an affine Koopman propagator with Schur-Cohn check | `dynamics.koopman(snapshots, affine=True)` | [lifting-nonlinear](lifting-nonlinear.md) | [`science/koopman_dynamics.py`](../examples/science/koopman_dynamics.py) |
| Classify orbits into periodic, KAM quasi-periodic, or chaotic | `dynamics.birkhoff_probe(trajectory)` | [lifting-nonlinear](lifting-nonlinear.md) | [`birkhoff_kam_torus.py`](../examples/birkhoff_kam_torus.py) |
| Backpropagate exact Duhamel gradients in `O(sqrt(n))` state memory | `dynamics.duhamel_grad(step, vjp_step, u0, cot, t, n, theta=..., memory="checkpoint")` | [solving-and-evolving](solving-and-evolving.md) | [`semigroup_cert_and_duhamel.py`](../examples/semigroup_cert_and_duhamel.py) |
| Compress and forecast travelling waves without mode proliferation | `dynamics.reduced_order_model(U, rank=2)` | [lifting-nonlinear](lifting-nonlinear.md) | [`showcase.py`](../examples/showcase.py) |
| Linearize polynomial ODEs or finite-field logic maps | `dynamics.carleman` and `dynamics.carleman_generating_function` | [lifting-nonlinear](lifting-nonlinear.md) | [`logic/boolean_carleman.py`](../examples/logic/boolean_carleman.py) |
| Search a candidate operator basis for conserved quantities | `dynamics.conserved_quantities(H, basis)` | [lifting-nonlinear](lifting-nonlinear.md) | [`quantum/integrability_detector.py`](../examples/quantum/integrability_detector.py) |
| Reconstruct a Jacobi operator from a spectral measure or basis | `operator.from_measure` and `operator.from_eigenbasis` | [inverse-problems](inverse-problems.md) | [`inverse_spectral.py`](../examples/inverse_spectral.py) |
| Perturb parameters to hit target eigenvalues or track crossings | `dynamics.design_perturbation` and `dynamics.track_branches` | [inverse-problems](inverse-problems.md) | [`graphs/inverse_graph_design.py`](../examples/graphs/inverse_graph_design.py) |
| Locate an exceptional point along a non-Hermitian scan | `dynamics.exceptional_point(A0, Bs, bracket, pair)` | [inverse-problems](inverse-problems.md) | [`showcase.py`](../examples/showcase.py) |
| Measure non-normality and pseudospectral bloom | `defect.pseudospectral_radius(A, eps)` and `defect.smallest_singular_value` | [precision-and-defects](precision-and-defects.md) | [`spectral_phenomena/nonnormal_convergence.py`](../examples/spectral_phenomena/nonnormal_convergence.py) |
| Extrapolate grid errors and read generator symbols from defects | `defect.richardson_extrapolate` and `defect.generator_symbol` | [precision-and-defects](precision-and-defects.md) | [`defect_spectroscopy.py`](../examples/defect_spectroscopy.py) |
| Certify time-stepper error and Lax generator consistency | `defect.semigroup_certificate(step, u0, t, n_steps, nominal_order=p, generator=L)` | [precision-and-defects](precision-and-defects.md) | [`semigroup_cert_and_duhamel.py`](../examples/semigroup_cert_and_duhamel.py) |
| Solve linear systems and eigenproblems matrix-free | `solve.minres`, `solve.gmres`, `solve.block_cg`, `solve.eigsh` | [solving-and-evolving](solving-and-evolving.md) | [`spectral_phenomena/universal_solver.py`](../examples/spectral_phenomena/universal_solver.py) |
| Polish one eigenvalue or certify clustered polynomial roots | `solve.rayleigh_polish` and `solve.polynomial_roots_exact` | [precision-and-defects](precision-and-defects.md) | [`spectra_to_machine_precision.py`](../examples/spectra_to_machine_precision.py) |
| Minimize nonsmooth functions and escape Clarke saddles | `solve.nonsmooth_ravine(f, x0, verify_quasidiff=True)` | [solving-and-evolving](solving-and-evolving.md) | [`showcase.py`](../examples/showcase.py) |
| Test whether a time series has a finite linear lift | `solve.is_extractable(signal)` and `solve.spectral_complexity(s)` | [measuring-difficulty](measuring-difficulty.md) | [`spectral_phenomena/extraction_law.py`](../examples/spectral_phenomena/extraction_law.py) |

## Seven subsystems, one kernel

`resona 6.0.0` is organized into seven peer packages around a shared numerical core (`resona._core`). No subsystem imports another, so you can read and use each one independently:

1. **`resona.operator`** ([reading-spectra](reading-spectra.md), [solving-and-evolving](solving-and-evolving.md), [inverse-problems](inverse-problems.md)): stochastic Lanczos and Chebyshev spectral probing, `apply` (Krylov and inner-product-free Chebyshev), `fractional_power`, `z_resolvent`, `quadform`, local densities, trace gradients, typicality states, and Jacobi reconstruction.
2. **`resona.free`** ([composing-operators](composing-operators.md), [inverse-problems](inverse-problems.md)): Cauchy, R-, and S-transforms (with inverses), free cumulants, `boxplus`, scalar and block-profile subordination (`block_subordination`), Burgers heat flow, Biane and Pearcey caustics (`caustic_time`, `block_caustic`), and Brown measures.
3. **`resona.rmt`** ([measuring-difficulty](measuring-difficulty.md), [composing-operators](composing-operators.md)): Marchenko-Pastur bulk edges, spike counting, singular-value shrinkage, rotation-invariant covariance and precision cleaning, conditional covariance spikes (`SAVE`), Dyson ensembles, level-spacing statistics, and Weyl exponents.
4. **`resona.algebra`** ([precision-and-defects](precision-and-defects.md), [lifting-nonlinear](lifting-nonlinear.md)): polar decomposition and joint diagonalization with randomized certificates, Procrustes alignment, subspace angles, streaming SVD, and sequence cross-similarity.
5. **`resona.dynamics`** ([lifting-nonlinear](lifting-nonlinear.md), [solving-and-evolving](solving-and-evolving.md), [inverse-problems](inverse-problems.md)): affine Koopman fitting, weighted Birkhoff orbit classification (`birkhoff_probe`), checkpointed Duhamel adjoints (`duhamel_grad`), modulus-phase reduced-order models, Carleman linearization, conserved quantities, perturbation kernels, branch tracking, and exceptional points.
6. **`resona.defect`** ([precision-and-defects](precision-and-defects.md)): Richardson extrapolation, Lax-Richtmyer semigroup certificates (`semigroup_certificate`), generator symbols and dispersion phases from solver defects, normality defects, and pseudospectra.
7. **`resona.solve`** ([solving-and-evolving](solving-and-evolving.md), [precision-and-defects](precision-and-defects.md), [measuring-difficulty](measuring-difficulty.md)): matrix-free Krylov solvers (`minres`, `gmres`, `block_cg`, `eigsh`, `shift_invert_eigs`), Rayleigh polishing, exact polynomial root isolation, limited-memory space dilation (`nonsmooth_ravine`), and complexity estimates.

## Conventions worth knowing upfront

- **Matrix-free by default:** anywhere an operator is expected, pass a callable `mv(v)` alongside dimension `N`, or pass a dense array, SciPy sparse matrix, or `LinearOperator` (whose shape supplies `N` automatically).
- **Symmetry belongs to the operator, not the scalar function:** in `operator.apply(H, f, v, hermitian=True)`, a Hermitian operator `H` uses the symmetric Lanczos recurrence even when `f` is complex-valued, such as `lambda e: np.exp(-1j * t * e)`. Reserve `hermitian=False` for genuinely non-Hermitian operators.
- **Typed errors vs iterative diagnostics:** invalid inputs or violated operator assumptions raise `resona.ResonaError` (a `ValueError` subclass with eleven specific error codes; see [precision-and-defects](precision-and-defects.md)). Iterative routines that hit a step budget do not raise; they report `.converged`, `.stop_reason`, or an `info` status code on the returned object.
- **Background reading:** mathematical derivations live in [`THEORY.md`](../THEORY.md), asymptotic costs in [`COMPLEXITY.md`](../COMPLEXITY.md), and open research questions in [`FRONTIER.md`](../FRONTIER.md).

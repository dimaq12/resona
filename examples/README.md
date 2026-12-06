# Examples catalog

Every script in `examples/` is self-contained (requiring `numpy`, `scipy`, and `resona`), runs from the repository root in a single command, and prints measured errors or diagnostics against a reference calculation. Scope limits and caveats are stated in each script's docstring and output.

```bash
python3 examples/showcase.py
python3 examples/<subdir>/<name>.py
```

## Core and flagship scripts (root)

| Script | Problem and resona entry points | Measured output |
|---|---|---|
| [`showcase.py`](showcase.py) | Thirteen head-to-heads across all seven subsystems (`dynamics`, `operator`, `rmt`, `free`, `algebra`, `defect`, `solve`) against standard first-choice baselines | `reduced_order_model` rank-2 error ~5e-15 vs POD 87%; Thue-Morse Trotter error ~3000x smaller than alternating `ABAB`; exact Burgers `caustic_time`; Demyanov-Rubinov escape from a Clarke saddle |
| [`nonsmooth_ravine_eremin.py`](nonsmooth_ravine_eremin.py) | Exact $L_1$ Eremin-Zangwill penalty ($d = 2000$, 25 kink walls, $\kappa = 10^5$) and Clarke-saddle refutation via `solve.nonsmooth_ravine(..., verify_quasidiff=True)` | Reaches $f = 2.5 \times 10^{-10}$ (`max|A(x - x*)| = 1.3e-16`) where L-BFGS-B stops at $1.0 \times 10^3$; escapes $f = 0$ Clarke point to true minimum $f^* = -0.5$ |
| [`certified_polar_and_roots.py`](certified_polar_and_roots.py) | Batched polar decomposition with `(V, s)` Freivalds witness (`algebra.polar`) and exact integer/rational polynomial roots (`solve.polynomial_roots_exact`) | $8 \times 300 \times 120$ stack ($\kappa = 10^6$) matches SVD to $6.8 \times 10^{-11}$ and rejects forged sign-flipped factors; Wilkinson degree-20 max error $0.0$ vs `np.roots` $8.5 \times 10^{-2}$; triple root at $1/3$ certified with multiplicity 3 |
| [`precision_matrix_cleaning.py`](precision_matrix_cleaning.py) | Sample precision matrix cleaning (`rmt.clean_covariance(..., inverse=True)`) comparing `precision="reciprocal"` vs `"zeta"` at $q = 0.125, 0.5, 0.909$ | At $q = 0.909$ ($N = 300, T = 330$), relative Frobenius error drops from $33.2$ (sample inverse, $161\times$ underestimated portfolio risk) to $0.568$ (`reciprocal`, realised/predicted risk $1.26$) |
| [`chebyshev_and_fractional.py`](chebyshev_and_fractional.py) | Inner-product-free Chebyshev unitary propagation, Balakrishnan sinc fractional powers $(-\Delta + m^2)^{0.40} v$ with widened-window certificate, and Strang time-stepper resolvent (`operator.apply(..., engine="chebyshev")`, `fractional_power`, `z_resolvent`) | $K = 70$ Chebyshev propagation to $2.9 \times 10^{-15}$ (`0` inner products, escaped interval caught); `fractional_power` rel error $1.7 \times 10^{-10}$; `z_resolvent` residual $2.4 \times 10^{-14}$ vs $5.9 \times 10^{-3}$ FD Jacobian (~1.08 s, $268\times$ less RAM) |
| [`block_free_pearcey_caustic.py`](block_free_pearcey_caustic.py) | Vector Dyson subordination (`free.block_subordination`) and pseudo-arclength Pearcey caustic continuation (`free.block_caustic`) under heteroscedastic block Wigner noise $H(t) = \operatorname{diag}(A_1, \dots, A_b) + \sqrt{t}\,X$ | Matches $N = 1200$ block Wigner Monte Carlo to $\text{MAE} = 5.9 \times 10^{-4}$ ($122\times$ sharper than scalar Pastur); nails non-monotone re-entrant gap closing $t_c = 0.031550262717$ ($5.15\times$ scalar miss), fold $1/2 \to$ Pearcey cusp $1/3$ (~626 ms) |
| [`dyson_and_save_spikes.py`](dyson_and_save_spikes.py) | Second-order quadratic feature discovery (`SAVE`, blind to `PCA` and linear `SIR`), continuous-$\beta$ Dumitriu-Edelman ensembles, and matrix-free Beta quantile closure (`rmt.conditional_covariance_spikes`, `dyson_ensemble`, `levels`, `fit_beta_levels`) | Recovers $\operatorname{span}(e_0, e_1)$ to $7.28^\circ$ (`spikes = 2` via permutation threshold) vs $89.7^\circ$ first-moment miss; reconstructs $N = 1800$ Dyson $\beta = 1.5$ levels in ~139 ms ($1.9\times$ faster, $32\times$ less RAM) |
| [`joint_diag_and_streaming_svd.py`](joint_diag_and_streaming_svd.py) | Constant-memory streaming `SVD`, cancellation-free $10^{-9}\text{ rad}$ subspace angles, scaled batched Procrustes, simultaneous Jacobi diagonalization with stall detection, Hermitian dilation, and order matrix (`algebra.streaming_svd`, `subspace_angles`, `procrustes`, `joint_diag`, `hermitian_dilation`, `cross_similarity`) | `streaming_svd` across $8000$ columns in $3.55\text{ MB}$ ($7\times$ less RAM); $10^{-9}\text{ rad}$ drift to $5.3 \times 10^{-9}$ rel error vs $32.3\times$ `arccos` loss; `joint_diag` cuts degenerate stack `off_F` $67\times$ ($4.64 \to 0.069$, ~265 ms) |
| [`birkhoff_kam_torus.py`](birkhoff_kam_torus.py) | Chirikov standard map classification across elliptic islands, hyperbolic saddles, Diophantine KAM tori, sticky cantori, and homoclinic chaos via $C^\infty$ bump-weighted Birkhoff averages (`dynamics.birkhoff_probe`) | At $T = 1024$ (~51 ms, $25.9\times$ faster and $142\times$ less RAM than $131{,}072$ Cesaro steps), KAM torus `drift_rel` drops to $6.6 \times 10^{-14}$ vs $2.1 \times 10^{-5}$ unweighted; separates elliptic period-3 ($1.2 \times 10^{-16}$) from hyperbolic saddle (`chaotic`) |
| [`semigroup_cert_and_duhamel.py`](semigroup_cert_and_duhamel.py) | Lax-Richtmyer 3-grid convergence plus Neville generator consistency (`defect.semigroup_certificate`) and $O(\sqrt{n})$ checkpointed discrete Duhamel reverse-mode PDE control gradients (`dynamics.duhamel_grad`) | Catches unsymmetrized order drop (`'pre_asymptotic'`) and stealth $0.5\,\Delta t\,V$ wrong-PDE bug (`p_obs = 2.0002` yet `'inconsistent'`, true error $0.694$); $2500$-step adjoint holds $101$ vs $2501$ vectors with bitwise replay parity (~594 ms, $20.7\times$ faster than FD) |
| [`grand_tour.py`](grand_tour.py) | Chained end-to-end pipeline connecting operator probing, free convolution, Beta level closure, Burgers flow, and inverse perturbation design | Moment match $\Delta m \approx 0.01$, Beta transfer ~0.6%, $t_c \approx 1$, perturbation design residual ~3e-15 |
| [`killer_tasks.py`](killer_tasks.py) | Five matrix-free tasks: GP log-determinant, Hessian sharpness, spectral sum $A + B$, Jacobian conditioning, and participation ratio | Sub-percent matrix-free GP log-det and exact extremal Ritz values against dense references |
| [`spectra_to_machine_precision.py`](spectra_to_machine_precision.py) | Ritz seeding followed by `solve.rayleigh_polish` across 35 test operators | Eigenvalue residuals at ~1e-16 across symmetric structured families |
| [`certified_logdet.py`](certified_logdet.py) | Provable Gauss-Radau enclosures (`operator.quadform(..., certified=True)` and `trace_certified`) separating Krylov truncation error from stochastic scatter | Exact quadratic form guaranteed inside `[lo, hi]`, bracket width shrinking to ~3.8e-4 |
| [`covariance_cleaning.py`](covariance_cleaning.py) | Rotation-invariant sample covariance cleaning (`rmt.clean_covariance`) vs raw sample covariance and linear shrinkage | 1.84x closer in Frobenius norm (96% of oracle); out-of-sample risk ratio brought from 4.15x to 0.93x |
| [`spike_detection.py`](spike_detection.py) | Baik-Ben Arous-Peche phase transition for low-rank signal spikes emerging from a Marchenko-Pastur bulk (`rmt.spikes`) | Empirical outlier location $\lambda = \theta + 1/\theta$ tracked above threshold $\theta_c = 1$ |
| [`defect_spectroscopy.py`](defect_spectroscopy.py) | Extracting generator action and band barycentres from solver discretization error (`defect.discretization_defect`, `generator_symbol`, `band_barycentres`) | Generator observable recovered to 4.2e-5; band barycentres stable under 5% noise |
| [`nonlinear_pde.py`](nonlinear_pde.py) | Viscous Burgers PDE integrated via the Cole-Hopf transformation and matrix-free `operator.apply` | Relative PDE trajectory residual 4.8e-9 |
| [`anderson_localization.py`](anderson_localization.py) | Metal-to-insulator transition in 3D tight-binding disorder via matrix-free local density (`operator.local_density`) | Typical-to-mean LDOS ratio drops from 0.97 to 0.15 across disorder strength |
| [`tracy_widom_edge.py`](tracy_widom_edge.py) | Tracy-Widom $N^{-2/3}$ edge fluctuation scaling measured with `operator.probe(...).extreme()` | Scaled standard deviation $\text{std} \cdot N^{2/3} \to 1.27$, fitted exponent $-0.65$ |
| [`inverse_spectral.py`](inverse_spectral.py) | Reconstructing a Jacobi tridiagonal operator from its spectral measure (`operator.from_measure`) | Operator entries recovered to 3e-7 when quadrature weights accompany eigenvalues |
| [`signals.py`](signals.py) | Spectral filtering and Hankel/Koopman frequency analysis of 1D time series | Resolves closely spaced damped harmonics from short windows |
| [`image_anomaly.py`](image_anomaly.py) | Patch-graph Laplacian spectral filtering for texture anomaly localization | Separates structural defects without dense Laplacian eigendecomposition |

## Quantum many-body physics (`quantum/`, [detailed guide](quantum/README.md))

| Script | Problem and resona entry points | Measured output |
|---|---|---|
| [`quantum/many_body_spectrum.py`](quantum/many_body_spectrum.py) | Transverse-field Ising $2^n$ level reconstruction from support and two moments (`rmt.beta_levels`) | Mean absolute error 0.48% of spectral span at $n = 12$ |
| [`quantum/laptop_quantum.py`](quantum/laptop_quantum.py) | $J_1$-$J_2$ Heisenberg chain ground energy and moments up to $L = 16$ ($D = 65536$) | Matches exact small-$L$ benchmarks; runs $L = 16$ in ~2 s without forming dense $H$ |
| [`quantum/heisenberg_gap.py`](quantum/heisenberg_gap.py) | Specific-heat crossover scale as a coarse gap indicator (`HermitianSpectrum.trace`) | $1/\beta^*$ within $0.86\times$ to $1.29\times$ of exact gap (scale indicator only) |
| [`quantum/heisenberg_thermo.py`](quantum/heisenberg_thermo.py) | Full finite-temperature $Z, F, E, S, C_v$ up to $L = 20$ ($D = 10^6$) by deflating $-H$ | Energy error < 0.6% against exact `eigvalsh` at $L \le 12$; runs $L = 20$ in seconds |
| [`quantum/hubbard_mott.py`](quantum/hubbard_mott.py) | 1D Hubbard Mott crossover seen as mid-spectrum DOS depletion (`probe(...).density`) | Mid-band density drops 79% ($0.114 \to 0.024$) with increasing $U/t$ |
| [`quantum/thermal_response.py`](quantum/thermal_response.py) | Dynamical structure factor $S(\omega)$ by typicality (`dynamics.thermal_correlator`) | Matches dense $L = 8$ reference and satisfies sum rule $C(0) = \langle O^2 \rangle_\beta$ at $L = 13$ |
| [`quantum/phase_transition.py`](quantum/phase_transition.py) | Locating the Ising critical field $h_c = 1$ via resolvent susceptibility (`defect.hard_points`) | Steepest rise at $h = 0.85$, susceptibility peak near $h = 1.10$ ($n = 12$) |
| [`quantum/entanglement_transition.py`](quantum/entanglement_transition.py) | Measurement-induced entanglement transition in random Clifford circuits (GF(2) stabilizer baseline) | Volume-law scaling up to $p = 0.16$, area-law plateau above $p = 0.30$ |
| [`quantum/integrability_detector.py`](quantum/integrability_detector.py) | Spin-chain integrability via `rmt.level_spacing_ratio`, `classify_ensemble`, and `dynamics.conserved_quantities` | $\langle r \rangle = 0.392$ (integrable, 4 local charges) vs $0.532$ (chaotic GOE, 1 charge) |
| [`quantum/syk_chaos.py`](quantum/syk_chaos.py) | Sample-to-sample self-averaging and moment kurtosis in $\text{SYK}_2$ vs chaotic $\text{SYK}_4$ | Reproduces reduced spectral kurtosis and stronger self-averaging in $\text{SYK}_4$ |
| [`quantum/chern_from_noise.py`](quantum/chern_from_noise.py) | Real-space Haldane Chern marker from Chebyshev polynomial projectors | Trivial phase $0.0000$; topological phases converge toward $\pm 1$ ($\pm 0.97$ at larger $L$) |
| [`quantum/golden_quantum_scars.py`](quantum/golden_quantum_scars.py) | PXP Rydberg scar revivals and Harper chain band edges (`local_spectrum`, `apply`, `engine="kpm"`) | Exact $k$-sector $E^2 = 1, 3, 7$; Neel revival $F = 0.776$ at $t = 4.8$; Harper edges to 9e-16 |
| [`quantum/dequantize.py`](quantum/dequantize.py) | Length-squared row sampling on low-effective-rank matrices (`effective_rank`) | Subspace overlap 1.0000 while reading 0.006% of rows at $n = 10^6$ |
| [`quantum/shor_wall.py`](quantum/shor_wall.py) | Lift-rank growth on modular exponentiation $a^x \bmod N$ (`solve.lift_rank`, `is_extractable`) | Rank grows unchecked with window size (1.5 to 40.3) vs 2.0 for a periodic control |

## Graphs (`graphs/`)

| Script | Problem and resona entry points | Measured output |
|---|---|---|
| [`graphs/spectral_sort.py`](graphs/spectral_sort.py) | Exact sorting recast through a cumulative-rank response operator | 0 ordering mismatches vs `numpy.sort` at $N = 200{,}000$ |
| [`graphs/graph_structure.py`](graphs/graph_structure.py) | Bridges, articulation points, algebraic connectivity, and $k$-core decomposition | Precompute in ~65 ms at $V = 5000$; algebraic connectivity $\lambda_2 = 0.876$ |
| [`graphs/inverse_graph_design.py`](graphs/inverse_graph_design.py) | Tuning edge weights to hit target Laplacian eigenvalues (`dynamics.response_kernel_from_eigenbasis`, `design_perturbation`) | Hits target spectrum in ~60x fewer eigensolves than finite-difference optimization |
| [`graphs/edge_weight_recovery.py`](graphs/edge_weight_recovery.py) | Recovering hidden graph edge weights from spectral measurements | ~292x smaller reconstruction error than finite-difference Jacobians |

## Discrete logic (`logic/`)

| Script | Problem and resona entry points | Measured output |
|---|---|---|
| [`logic/ternary_carleman.py`](logic/ternary_carleman.py) | Exact $\mathrm{GF}(3)$ logic lifted to a linear polynomial operator (`dynamics.carleman_generating_function`) | 0 errors across all $3^n$ truth-table assignments |
| [`logic/boolean_carleman.py`](logic/boolean_carleman.py) | Boolean circuit evaluation and satisfiability queries via $\mathrm{GF}(2)$ Carleman lift | 0 mismatches against exhaustive evaluation |
| [`logic/ternary_graph.py`](logic/ternary_graph.py) | Spectral fingerprinting of signed/ternary-weighted graphs | Planted 4.00x edge-weight ratio recovered from moments |

## Spectral phenomena (`spectral_phenomena/`)

| Script | Problem and resona entry points | Measured output |
|---|---|---|
| [`spectral_phenomena/defect_sort.py`](spectral_phenomena/defect_sort.py) | Sorting via discretization defect plus $\varepsilon^{1/q}$ pseudospectral bloom (`defect.pseudospectral_radius`) | 0 sorting mismatches; matches exact $\varepsilon^{1/q}$ Jordan radius |
| [`spectral_phenomena/nonnormal_convergence.py`](spectral_phenomena/nonnormal_convergence.py) | Why `solve.gmres` tracks the pseudospectrum rather than eigenvalues on non-normal matrices | Normal matrix converges in 14 steps; isospectral skewed matrix stalls ($\sigma_{\min} \approx 10^{-9}$) |
| [`spectral_phenomena/spectrum_that_lies.py`](spectral_phenomena/spectrum_that_lies.py) | Transient growth $\|e^{tA}\| > 1$ on an eigenvalue-stable convection operator (`normality_defect`, `smallest_singular_value`, `probe(..., hermitian=False)`) | Resolvent norm $\sim 10^{24}$ at $z = 0$ and $\|e^{3A}\| \approx 17$ despite all $\operatorname{Re} \lambda \le -1$ |
| [`spectral_phenomena/matrix_free_kernel.py`](spectral_phenomena/matrix_free_kernel.py) | Sparse shift-invert sensitivity kernels and Lipschitz slope $\kappa_W$ (`dynamics.kernel_condition`, `track_branches`) | Matches dense $O(N^3)$ reference to ~1e-10 while scaling via sparse solves |
| [`spectral_phenomena/rmt_universality.py`](spectral_phenomena/rmt_universality.py) | Classifying Poisson, GOE, GUE, and GSE spectra from unfolded tail rigidity (`rmt.classify_ensemble`, `level_spacing_ratio`) | Reproduces $\langle r \rangle$ and $R_4$ ordering across all four ensembles; shows single-draw spread honestly |
| [`spectral_phenomena/operator_synthesis.py`](spectral_phenomena/operator_synthesis.py) | Designing spectral measures (`free.boxplus`, `burgers_flow`) and realizing tridiagonal operators (`operator.from_measure`) | Reconstructed operator spectrum matches target moments to 5.6e-15 |
| [`spectral_phenomena/isospectral_drums.py`](spectral_phenomena/isospectral_drums.py) | Isospectral operators distinguished by vector-resolved `operator.local_spectrum` | Global eigenvalues agree to 1e-15 while local spectral profiles separate |
| [`spectral_phenomena/universal_solver.py`](spectral_phenomena/universal_solver.py) | Multi-shift / multi-function Krylov reuse from one tridiagonal decomposition | 10,000 shifted evaluations at 2.6e-15 residual |
| [`spectral_phenomena/arithmetic_manifold.py`](spectral_phenomena/arithmetic_manifold.py) | Clustering 12 bitwise operations by their transition-operator spectra | Partial clustering (silhouette 0.40, reported with caveats) |
| [`spectral_phenomena/affine_flow.py`](spectral_phenomena/affine_flow.py) | Exponential integrator `operator.apply(..., np.exp, v)` on stiff non-normal linear ODEs | 38x to 141x smaller trajectory error than backward Euler at matched steps |
| [`spectral_phenomena/free_probability.py`](spectral_phenomena/free_probability.py) | Free cumulants, R-transform additivity, and alternating-word freeness test (`free.cumulants`, `r_transform`, `freeness_defect`) | R-transform additivity to 9e-4; freeness defect 1e-4 (free) vs 3.0 (aligned) |
| [`spectral_phenomena/free_convolution_flow.py`](spectral_phenomena/free_convolution_flow.py) | Free additive convolution (`free.boxplus`), Pastur subordination (`averaged_density`), and Burgers flow (`shock_time`) | Moment agreement $\Delta m \approx 0.01$ against Monte Carlo sums |
| [`spectral_phenomena/extraction_law.py`](spectral_phenomena/extraction_law.py) | Distinguishing finite-rank dynamics from cryptographic sequences (`solve.is_extractable`, `fit_cost_law`) | Periodic/quasiperiodic series saturate in lift rank; modular powers grow with window length |

## Physics and mathematical models (`science/`)

| Script | Problem and resona entry points | Measured output |
|---|---|---|
| [`science/koopman_dynamics.py`](science/koopman_dynamics.py) | Delay-embedded Koopman frequency extraction on Van der Pol limit cycles vs Lorenz chaos (`dynamics.koopman`) | Limit-cycle harmonics recovered to 7e-4 Hz; chaotic trajectory rank grows without closing |
| [`science/lorenz_control.py`](science/lorenz_control.py) | Parametric eigenvalue sensitivity of linearized Lorenz equilibria | Identifies dominant control parameter and stabilizes target point |
| [`science/kepler_spectrum.py`](science/kepler_spectrum.py) | Orbital time series mapped to Koopman frequencies to test Kepler's third law | Fitted log-log period-radius exponent $-1.49986$ (exact $-3/2$) |
| [`science/riemann_prime_wave.py`](science/riemann_prime_wave.py) | Explicit-formula prime wave Fourier peaks compared against low-lying Riemann zeta zeros | Locates 25 of the first 30 zeros ($r = 0.994$, illustrative signal demo) |
| [`science/hilbert_polya.py`](science/hilbert_polya.py) | Inverse-reconstructed Hermitian operator matching tabulated zeta zeros (`operator.from_measure`, `rmt.level_spacing_ratio`) | Eigenvalues match input zeros to 2.8e-13; $\langle r \rangle = 0.615$ vs GUE reference $0.600$ |
| [`science/zeta_ascent.py`](science/zeta_ascent.py) | Level-spacing and rigidity statistics of Odlyzko's high-lying zeta zero tables (`rmt.level_spacing_ratio`, `weyl_exponent`) | $\langle r \rangle = 0.6000$ near zero $10^{12}$; finite-height rigidity excess decays from 1.42x to 1.06x |
| [`science/maxwell_4_3.py`](science/maxwell_4_3.py) | Classical electromagnetic longitudinal-to-transverse field stress ratio | Recovers geometric factor 1.333333 (4/3) |
| [`science/dark_matter_rotation.py`](science/dark_matter_rotation.py) | Galactic rotation curve fit on NGC 3198 comparing Newtonian disk, halo, and MOND acceleration scale | Fitted $a_0 = 1.15 \times 10^{-10}\text{ m/s}^2$ (literature $1.2 \times 10^{-10}$) |

## Exploratory end-to-end studies (`wild/`)

| Script | Problem and resona entry points | Measured output |
|---|---|---|
| [`wild/free_probability_calculator.py`](wild/free_probability_calculator.py) | Predicting full spectra of $A \boxplus B$ and $A \boxtimes B$ from marginal spectra alone, guarded by `free.freeness_defect` | ~1% density match when asymptotically free; `freeness_defect` flags non-free pairs |
| [`wild/sculpting_eigenvalues.py`](wild/sculpting_eigenvalues.py) | Sparse matrix-free inverse eigenvalue design $A(k) = A_0 + \sum_e k_e B_e$ (`solve.eigsh`, `dynamics.design_perturbation`) | Drives $m$ selected interior/extreme eigenvalues onto prescribed targets without dense `eigh` |
| [`wild/certifying_catastrophe.py`](wild/certifying_catastrophe.py) | Predicting transient amplification and GMRES stagnation ahead of solve (`defect.normality_defect`, `hard_points`) | Pinpoints deepest pseudospectral bloom; normal control with identical spectrum converges rapidly |
| [`wild/two_numbers_whole_spectrum.py`](wild/two_numbers_whole_spectrum.py) | Reconstructing an $N$-level spectrum from support and two moments (`rmt.beta_levels`) plus Gauss-Radau log-det bounds | < 2% spectral span error; exact log-det inside certified interval |
| [`wild/kesten_mckay_at_scale.py`](wild/kesten_mckay_at_scale.py) | Matrix-free spectral density of a million-vertex $d$-regular random graph vs analytic Kesten-McKay law | Bulk density within 1% of Kesten-McKay formula |
| [`wild/impossible_structures.py`](wild/impossible_structures.py) | Algebraic demonstrations: single-pass spectral rank sort and orthogonal subspace projection | Exact permutation recovery and zero bit errors on toy constructions |
| [`wild/sacred_constants.py`](wild/sacred_constants.py) | Toy Hankel/participating-dimension experiment on mathematical constants | Effective rank 20.5 / 115 in log-transformed coordinates |

## Machine learning (`data/`)

| Script | Problem and resona entry points | Measured output |
|---|---|---|
| [`data/hessian_spectrum.py`](data/hessian_spectrum.py) | Loss Hessian spectral density, sharpness $\lambda_{\max}$, and `effective_rank` from autograd-style HVPs (`operator.probe`) | Bulk plus outlier spikes matched against dense reference without forming $d \times d$ Hessian |
| [`data/effective_dof.py`](data/effective_dof.py) | Effective degrees of freedom $\operatorname{Tr}(K(K + \lambda I)^{-1})$ swept across ridge regularization $\lambda$ from one Lanczos harvest | Matches exact $\sum_i \sigma_i / (\sigma_i + \lambda)$ curve across orders of magnitude in $\lambda$ |

## Design notes and scope

The examples call the seven public subsystems (`operator`, `free`, `rmt`, `algebra`, `dynamics`, `defect`, `solve`) rather than re-implementing algorithms inline. The underlying numerical methods (stochastic Lanczos quadrature, Hutchinson/Hutch++ trace estimation, Chebyshev KPM, Pastur subordination, Ledoit-Peche RIE, Brand streaming SVD, Yun-Sturm-Krawczyk root isolation, Shor's r-algorithm) are classical published algorithms documented with citations in [`THEORY.md`](../THEORY.md). Where an exploratory script illustrates a structural analogy rather than a theorem (such as `riemann_prime_wave.py`, `hilbert_polya.py`, `maxwell_4_3.py`, or `sacred_constants.py`), the script states that boundary explicitly and prints the unedited numerical output.

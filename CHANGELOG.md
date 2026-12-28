# Changelog

All notable changes to resona.  The discipline throughout: every number below
is printed by a test or a gallery stand, not asserted by hand.

## [6.0.6] - 2026-12-28
Mathematical identity, strict fail-closed self-certification, exact arithmetic,
and extreme-scale covariance fixes closing all 50 reproducible counterexamples
(`R01..R50`: 12 P0, 26 P1, 12 P2) from the Round-5 external audit of 6.0.5
(`c283af5`) across both pure NumPy and compiled ISO C99 backends, locked by
`tests/test_v606_external_audit_round5.py` with zero CPU or peak-heap regression.

### Fixed
- **Defect doubling identity, exact rational Wasserstein mismatch, and Richardson limits (`resona.defect`, `resona._core`, `THEORY.md`, `COOKBOOK.md`).**
  - Fixed `defect.convergence_order_jumps` (`defect_jump`), `THEORY.md`, `COOKBOOK.md`, and `tests/test_theory.py` to propagate the true geometric doubling factor $D_{2n} = x_{2n} - x_{4n} = J^n(I + J^n)D_n$ (`R01`).
  - `defect.spectral_mismatch` eliminates `int64`/`float64` precision loss, CDF jump quantization, extreme weight ratios (`1 : 1e-18`), and weight/node overflow via exact `Fraction` Wasserstein $W_1, W_2, W_\infty$ evaluation and power-of-two `ldexp` rescaling (`R20, R21, R22, R47, R48`).
  - `defect.discretization_defect`, `defect.normality_defect`, `defect.generator_symbol(..., converged=True)`, `_core.richardson_step`, `_core.richardson_tableau`, and `_core.neville_limit` preserve narrow integer types without wrap-around, return observed 3-grid convergence orders, eliminate $O(10^{308})$ constant-sequence subtraction overflow, and enforce grid monotonicity (`R30, R31, R33, R42, R49`).
- **Exact polynomial root isolation, Yun factor verification, and quasi-differential optimization (`resona.solve`).**
  - Canonicalized `Fraction` numerators/denominators to arbitrary-precision Python `int` (eliminating `Fraction(np.int8)` 8-bit overflow), lossless extended-precision `np.longdouble` mantissa conversion, and exact $\prod_j \operatorname{monic}(Q_j)^{m_j} \equiv \operatorname{monic}(P)$ Yun factor verification before certification (`R02, R03, R46`).
  - `solve.polynomial_roots_exact` extracts $\gcd_{\mathbb{Q}[x]}(P_{\mathrm{re}}, P_{\mathrm{im}})$ on complex polynomials to isolate exact real roots into real `(lo, hi)` intervals disjoint from non-real discs, and freezes `RootsResult` isolating snapshots against post-return mutation (`R40, R41`).
  - `solve.nonsmooth_ravine(..., verify_quasidiff=True)` and `solve.lift_rank` use common power-of-two `frexp`/`ldexp` scaling so extreme $10^{-200}$ objectives and series remain scale-invariant (`R10, R32`).
- **Chebyshev enclosures, Gauss-Radau subnormal/dtype rounding, Henrici pseudospectral disks, and Krylov true-residual contracts (`resona._core`, `resona.operator`, `resona.dynamics`).**
  - Accounted for the $O(\|A\| / b)$ shift-and-scale rounding recurrence error in Chebyshev enclosures (`R04`), outward-rounded Gauss-Radau brackets across `float32`/subnormal `exp` outputs (`R05, R06`), and replaced 1D eigenvector-condition disks with Henrici's (1962) rigorous Schur departure-from-normality disk $\sum_{j=0}^{n-1} \nu^j d^{n-1-j} = d^n / r$ plus 0-extra-matvec joint Rayleigh-Ritz `NonHermitianSpectrum.radius` (`R08, R38`).
  - Fixed `eigsh` cyclic breakdown recovery via orthogonal restart (`R19`), unclamped user `rtol`/`atol` true-residual checks in `gmres`/`minres` (`R29`), sign-only `brentq` root bracketing at `1e-200` (`R28`), scale-covariant `stieltjes` & MP shrinkage (`R27, R34`), defective/non-accretive `DomainError` guards in `fractional_power` (`R36`), and shift-normalized `dynamics.thermal_correlator` at $\pm 800 I$ (`R14`).
- **Jaynes MaxEnt boundary quadrature, C99/NumPy small-parameter Beta inversion, and subtracted Voiculescu transforms (`resona.rmt`, `resona.free`, `resona._core._accel`).**
  - Replaced single-panel GL32 with a 36-panel boundary-graded GL16 mesh and moment-closure verification in `rmt.beta_levels(..., family="maxent")` (`R13`), and removed the `1e-3` parameter floor in `beta_spectrum` via log-space incomplete-beta inversion across both pure NumPy and ISO C99 `_accel.c` down to $a, b = 10^{-14}$ (`R16`).
  - Eliminated $\lambda_{\max} - \delta$ cancellation and tiny-atom pole clipping in `free.r_transform`, anchored `r_inverse`/`s_inverse` at exact $w \to 0^+$ analytical limits, and added narrow-integer upcasting and power-of-two scale covariance across `free.block_spectrum`, `free.cauchy`, `free.shock_time`, `rmt.mp_spikes`, `rmt.save`, and `rmt.clean_covariance` (`R07, R17, R18, R23, R24, R25, R26, R28, R35, R37, R43, R44`).
- **Fail-closed Duhamel & Polar certificates, lossless `longdouble`/`Q(i)` exact EP atlas, and Procrustes scale safety (`resona.algebra`, `resona.dynamics`).**
  - Enforced strict fail-closed certification on overflow/non-finite outputs in `dynamics.duhamel_grad` and `algebra.polar`, slice-invariant randomized sketch seeding in batched `polar`, true-output scaled residual evaluation and rank-deficient equivariance specification in `algebra.procrustes`, and lossless `np.longdouble` + $\mathbb{Q}(i)$ minimal-polynomial extraction in `dynamics.exceptional_points_exact` (`R09, R11, R12, R15, R39, R45, R50`).

## [6.0.5] - 2026-12-28
Operator-theoretic mathematical upgrades and sixty-eight numerical, certification,
scale-invariance, and Array-API portability fixes closing all 88 parameterized
checks from the Round-4 external audit of 6.0.4 (`2f924d2`) across both pure
NumPy and compiled C99 backends, plus exact algebraic and holomorphic
Schur-Riesz exceptional-point locators, locked by
`tests/test_v605_external_audit_round4.py` and
`tests/test_v605_exceptional_points_exact_and_schur.py` with zero CPU or memory
regression.

### Added
- **Exact algebraic exceptional-point atlas and holomorphic Schur-Riesz polisher (`resona.dynamics`).**
  - `dynamics.exceptional_points_exact(A0, A1)` builds the exact bivariate characteristic polynomial `P(lambda, mu) = det(lambda * I - (A0 + mu * A1))` via denominator-cleared Faddeev-LeVerrier interpolation, extracts its Sylvester discriminant `Delta(mu) = Res_lambda(P, dP/dlambda)` and Yun square-free decomposition, and classifies every rational, quadratic-radical `Q(sqrt(d))`, and higher-degree quotient-field `Q[mu]/(h(mu))` collision (`EP_q`, `DP_q`, `mixed_EP`) with zero bit loss via exact Weyr/Jordan nullity sequences and Arnold jet transversality (`dP/dmu != 0`), returning an `ExactEPAtlasResult`.
  - `dynamics.exceptional_point(..., refine=True)` upgrades refinement under the hood to damped Newton/Gauss-Newton over single-valued holomorphic Riesz-Schur trace invariants `tau_2, ..., tau_q` in an orthonormal reordered complex Schur subspace (`kappa_2(U_q) == 1.0`, zero external dependencies), converging past the `eps_mach^{1/q}` Puiseux eigenvalue barrier to `1e-14` (`1e-12` on embedded `EP_3`), supporting multi-parameter `k0` and `order >= 2`, distinguishing defective Jordan blocks from semisimple crossings (`DP`), and delegating `engine="exact"` to `exceptional_points_exact`.
- **Jaynes maximum-entropy spectral closure (`resona.rmt`).**
  - `rmt.beta_levels(..., family="maxent")` computes true Jaynes algebraic-moment maximum-entropy quantiles `p(x) = exp(lambda_0 + lambda_1 x + lambda_2 x^2)` on `[E_0, E_max]` via convex Newton-Legendre solve alongside the default Pearson Type-I (`family="beta"`) closure and exact Markov-Krein Bernoulli boundary quantiles.

### Fixed
- **Operator functions, fractional powers, Chebyshev enclosures, and Laplace resolvents (`resona.operator`, `resona._core`).**
  - `fractional_power` eliminates `sin(pi * beta)` cancellation near `beta -> 1^-` via `sin(pi * (1 - beta))` and closed-form sinc-lattice geometric tails (`< 2e-14` up to `nextafter(1.0, 0.0)`).
  - Base-2 exponent separation (`(mantissa, 2^k)` via Cody-Waite `ln(2)` and `ldexp`) in `chebyshev_propagate`, `apply(..., exp)`, and `_funm.expm_pade13_scaled` preserves sub-`10^{-240}` and super-`10^{290}` products without premature underflow or overflow, and switches wide-spread non-normal matrices (`[[0, 0], [1, -1600]]`) to `max(Re(diag(T)))`-shifted Schur-Parlett block Sylvester evaluation.
  - `z_resolvent` dynamically rescales growing semigroup states `(u, 2^{u_exp2})` (`0.76x` faster than 6.0.4) and tests cubic Lagrange consistency at three algebraically independent irrationals to reject dyadic and Fibonacci phase aliasing.
  - `quadform(..., certified=True)` enforces Hermiticity on explicit matrices in `20 KB` chunked workspaces and rounds rescaled `nv^2` brackets strictly outward via `math.nextafter`; `apply` validates operator/vector shapes before zero-vector shortcuts and tightens Lanczos breakdown to `4 * eps` with conditional DGKS reorthogonalisation; `from_measure`, `from_eigenbasis`, `NonHermitianSpectrum.certify`, and `Spectrum` preserve integer/complex precision and reject non-numeric or complex-weight inputs.
- **Operator-valued Brown free convolution, caustics, and R-transform (`resona.free`, `resona._core._accel`).**
  - `free.brown_boxplus` implements true Belinschi-Sniady-Speicher `M_2(C)`-amalgamated Feinberg-Zee subordination in `H_+(M_2(C))` with two-moment subtracted `O(u^{-5})` Gauss-Legendre `eta`-quadrature and full scale covariance, preserving off-diagonal complex operator phases (`4.0e-5` error on `I_2 + I_2` and `9.4e-10` on `diag(-1, 1) + diag(-1, 1)`).
  - Overflow-free pre-scaled complex division in C99 `hessenberg_logabsdet`, per-query outlier rescaling in `log_potential`, positive cell-area orientation and singular-vertex Laplacian regularisation in `brown_measure`, gap-normalised `ldexp` scaling in `caustic_time`, cancellation-free shifted `delta = lambda_max - R(w)` Newton inversion in `r_transform` accurate down to `w = 1e-300`, and alternating-word validation plus accurate Haar-invariance hypotheses in `freeness_defect`.
- **Quasidifferential stationarity, exact complex/longdouble roots, and Krylov solvers (`resona.solve`, `resona._core`).**
  - `quasidiff.dr_inclusion` scales inclusion tolerances directionally along each candidate witness and forbids `stationary=True` whenever `rate < 0`; `nonsmooth_ravine` (`0.94x` faster) and `shift_invert_eigs` use underflow-safe norms down to `1e-200`.
  - `polynomial_roots_exact` extracts exact `as_integer_ratio()` from `np.longdouble`, unifies `_GaussQ` rational arithmetic for complex polynomials (`x^2 + i`) with a pure-stdlib `Decimal` Aberth-Ehrlich fallback when `mpmath` is absent, isolates deflated `x = 0` factors (`x^3 + x`), uses local subnormal ULP radii in `RootsResult.certifies`, and applies zero float64 ULP slack to exact `int`/`Fraction` root claims.
  - `spectral_complexity` normalises scales invariantly, honours probed operator dimension `N`, accounts for two-step symmetric indefinite MINRES (`[-1, 1]`) and Kantorovich Euclidean CG residual bounds, and `block_cg` runs `1.8x` faster with `-19.6 KB` lower peak heap.
- **RMT Beta quantiles, matrix-free `sigma_min`, dynamics immutability, Array-API strictness, and lazy imports (`resona.rmt`, `resona.defect`, `resona.algebra`, `resona.dynamics`, `resona`).**
  - Both C99 `_accel.beta_ppf` and NumPy `_beta_ppf_np` eliminate `lgamma` cancellation and `O(sqrt(a+b))` continued-fraction stalls via Stirling-Binet-Temme `log1p` deviance and multi-panel Gauss-Legendre integration around the mode (`0.0` C99/NumPy difference at `a = b = 1.25e9`), with median-split reflection preserving skewed tail quantiles down to `1e-300`.
  - `defect.smallest_singular_value` polishes Ritz singular vectors via projected matrix-free CGLS and evaluates direct unsquared `||(A - z I) v||_2 / ||v||_2` (`< 1 ULP` at `1e-10`); `spectral_mismatch` handles `1e200` weights, `1e308` means, cross-measure CDF collisions, and exact integers above `2^{53}`; `semigroup_certificate` and `duhamel_grad` copy states defensively against in-place `u *= ...` steppers and sample non-dyadic/irrational generator phases.
  - Clamped `frexp`/`ldexp` scaling avoids `2^{1024}` overflow at `1e308` across `polar`, `streaming_svd`, `smallest_singular_value`, and `birkhoff_probe`; `rmt._precision` excludes zero diagonals before `eta = 1e-200` division; `procrustes` scales `float32` safely; `design_perturbation` preserves 2-D target columns; `birkhoff_probe` enforces resolution ceilings (`"undetermined"`); `koopman` promotes `float16` cleanly.
  - Full `array-api-strict` compliance across `fractional_power`, `gmres`, `minres`, `block_cg`, `polar` (with on-device Freivalds probe matmuls avoiding 2-D host copies), and `clean_covariance`, namespace-keyed `_realified_AHA` caching under simultaneous `PyTorch + CuPy` sessions, PEP 562 lazy subsystem imports in `resona.__init__`, and strict `gallery-smoke` verification in `.github/workflows/test.yml`.

## [6.0.4] - 2026-12-28
Sixty mathematical, certification, scale-invariance, and domain-validation fixes
closing all 70 parameterized counterexamples from the Round-3 external numerical
audit of 6.0.3 (`3f201b5`) across every subsystem, locked by
`tests/test_v604_external_audit_round3.py` with zero CPU or memory regression.

### Fixed
- **Operator functions, certified quadratures, and thermal spectroscopy (`resona.operator`, `resona._core`).**
  - Scale-covariant Schur-Parlett clustering (`0.05 * ||T||_F`) and full Laurent-harmonic Cauchy contour checks in `_funm` accurately evaluate `f(J)` on small-scale Jordan blocks (`0.01 * I_2 + 0.01 * N_2`) and split or fail closed (`PrecisionLoss`) when a pole or branch cut separates clustered eigenvalues.
  - Exact rational midpoint widening and arbitrary-precision stdlib `Decimal` quadrant reduction in `chebyshev_propagate` prevent catastrophic phase drift when `|s * c| >> 1` (`c = 2^{50} + 1`).
  - `quadform(..., certified=True)` bounds operator matvec cancellation roundoff in `O(N)` chunked storage, evaluates `"exp"` brackets in Cody-Waite split-`ln(2)` log-space across extreme vector scales (`||v|| = 1e174`, `A = -800`), and `trace(..., certified=True)` propagates measured per-probe Lanczos residuals while refusing brackets when `KrylovCert` fails.
  - Scale-safe `_unit_and_norm` normalisation in block Lanczos, Nyquist and golden-ratio aliasing gates in `z_resolvent`, unified `.dot()` / matvec adaptation and exact power-of-two scaling (`1e-300` to `1e300`) in `fractional_power`, shift-invariant log-sum-exp Boltzmann weights in `thermal_state` and `thermal_expectation` (with documented `Z = E_r[weight]` convention), and conjugated Hermitian inner products in `grad_trace`.
- **Exact polynomial root isolation, Krylov solvers, and nonsmooth ravine (`resona.solve`, `resona._core`).**
  - `polynomial_roots_exact` enforces pairwise strict disjointness across distinct Yun square-free factors (refining real intervals via exact integer Horner bisection and complex Weierstrass discs via adaptive `dps`), verifies unrounded Gaussian-rational disc inclusion in `RootsResult.certifies()` when `float64` ULP margins overlap, and preserves exact `Fraction` roots outside IEEE 754 `float64` range (`10^{400}`).
  - Power-of-two rescaling and underflow-safe norms keep `rayleigh_polish` and `eigsh` accurate at `1e-200` and `1e200`; `gmres` and `block_cg` re-verify finiteness and the true unscaled residual `||b - A x||` after restoring RHS scale, promote `block_cg` workspaces when a complex HPD operator acts on a real RHS, and validate tolerances, `NaN`/`Inf` inputs, `restart`/`maxiter` bounds, and `eigsh` arguments at entry.
  - Corrected the sign of the Demyanov-Rubinov steepest-descent witness in `quasidiff.dr_inclusion` and enforced strict oracle evaluation caps (`calls <= max_calls`) across initial and escape probes in `nonsmooth_ravine`.
- **Certified factorisations, batch slice isolation, and Freivalds scope (`resona.algebra`, `resona._core`).**
  - Randomized batched `polar` determines effective basis width per slice so zero or low-rank neighbours never truncate independent slices; explicit `rtol` is honoured on well-conditioned Gram paths; power-of-two slice pre-scaling preserves `rank`, `weights`, and `retained_energy` at `1e-200`; `streaming_svd`, `procrustes`, and `joint_diag` preserve scale invariance across extreme magnitudes.
  - `freivalds` verifies full-domain partial isometry (`Q Q^H Q = Q` or `Q^H Q = V diag(w^2) V^H`) to catch defects inside `ker(X)`, avoids `1e-300` denominator clamping on underflowed operators, and sets `scope="joint_diagonalization_orthogonality_and_stationarity"` on `joint_diag` certificates.
- **Branch tracking, Birkhoff regularity, and Duhamel adjoints (`resona.dynamics`).**
  - `track_branches` slices `[-m:]` consistently for top modes (`modes < 0`) with `guard=True`, preserves `complex128` Hermitian families without `ComplexWarning`, and refreshes endpoint eigenvectors at `path[-1]`.
  - `conserved_quantities` orthonormalises scale-normalised candidate operators and reports true commutator norms on the returned unit operators; `birkhoff_probe` scales features invariantly, restricts period detection to resolved features, and prioritises verified multi-cycle recurrence (`T >= 2 * period`) as `"periodic"`.
  - `duhamel_grad(..., certify=True)` verifies Richardson-extrapolated directional derivatives across the refined step ladder, `design_perturbation` returns the minimum-norm zero perturbation when `W = 0`, and `thermal_correlator` handles zero observables cleanly.
- **Free probability, Wasserstein distances, semigroup consistency, and RMT cleaning (`resona.free`, `resona.defect`, `resona.rmt`).**
  - Rank-revealing Hankel-Jacobi quadrature in `_gauss_from_moments` preserves finite-support measures under `boxplus(..., level="spectrum")` (`mu ⊞ delta_0 = mu`), `cross_moment` retains complex mixed traces and modulus-squared standard errors, `s_transform` validates non-negative positive-mean domains up front and solves a pole-free concave Newton equation accurate down to `w = 1e-300` (`9x` faster), `cumulants(..., with_err=True)` handles complete deflation (`deflate == N`), and `log_potential` preserves arbitrary `z` grid shapes while using `log(hypot(sigma, |eta|))` against overflow.
  - `defect.spectral_mismatch` merges duplicate atoms, uses exact cross-multiplied integer / `Fraction` quantile couplings when tiny tail masses collapse in `float64`, and scales `W_2` without underflow or overflow; `semigroup_certificate` checks generator consistency at interior trajectory snapshots `(t/4, t/2)` in addition to endpoints; `smallest_singular_value` pre-scales matrix-free `(A - z I)` before normal-equation composition.
  - `rmt.clean_covariance` rejects singular `q = 1` zero-eigenvalue denominators and impossible ranks `r > floor(N / q)` for all `q > 1` with `DomainError`, reports the actual `preserve_trace_applied` flag from the structural-zero branch, and validates finite non-negative `noise_sigma`.

## [6.0.3] - 2026-12-22
Ten structural laws and differential verification stands closing every counterexample
from the Round-2 mathematical audit of 6.0.2 (`a52a16b`), locked by
`tests/test_v603_external_audit_round2_and_differential.py`.

### Fixed
- **Full-multiplicity deflation and measure-mass preservation.**
  `_topk_pairs` previously terminated its Krylov basis early whenever Lanczos hit an
  invariant-subspace breakdown before `K` directions were collected (`np.eye(5)` with
  `deflate=2` returned 1 vector while `_slq_harvest` scaled the complement by `(5 - 2)/5`,
  leaving total mass `0.8` and certifying `Tr(I_5^{-1}) = 4.0`).  Early breakdowns with
  `j + 1 < K` now continue with orthogonal probes in the complement, multiplicity
  completion runs for all `1 < K < N`, `K == N` solves the exact finite-dimensional
  projection, complement mass uses the actual deflated rank `(N - r_act)/N`, and
  `trace_certified` brackets deflated atoms alongside complement probes.
- **Fail-closed Freivalds verification and partial-isometry check.**
  `freivalds` and `freivalds_identity` now fail closed (`inf` ratios, `accept=False`)
  on any `NaN` or `inf` input or intermediate vector, evaluate the factorisation
  identity across the full domain `R^n` in one BLAS-3 block (rejecting incomplete
  rank-deficient witnesses such as a 1-column `V` on `I_2`, while running 2.6x faster),
  and verify `Q^H X_hat = V diag(w^2 * s) V^H` plus `||Q y||_2 <= max(1, max|w|) ||y||_2`
  so scaled non-isometric factors (`2 * I_2` with `0.5 * I_2`) are rejected.
- **Mandatory true-residual verification and IEEE 754 scale invariance in GMRES and CG.**
  `solve.gmres` and `solve.block_cg` rescale right-hand sides by exact powers of two
  outside normal range (accurate across `10^{-250}` to `10^{250}`), fail closed on
  `NaN` or non-positive curvature, and verify the true residual `||b - A x||` before
  returning `info = 0` or `n_unconverged = 0` (reporting `info = 2` when stagnated at
  the Rigal-Gaches backward-error floor).
- **Sterbenz diagonal pre-shift and shift-cancellation bound in Chebyshev propagation.**
  For explicit dense, sparse, and device matrices with `|c| > 2*r`, `chebyshev_propagate`
  shifts `B = A - c*I` prior to matrix-vector products (0-ulp exact by Sterbenz's lemma
  when `|c| >= 3*r`, reducing error on `1e12 * I_2 + sigma_x` from `2.3e-5` to `3.2e-16`);
  for black-box callables where pre-shifting is impossible, `rounding_bound` includes
  the `( |c| + r ) / r` cancellation factor and refuses default acceptance when
  cancellation exceeds `sqrt(eps)`.
- **Non-dyadic golden-ratio semigroup anti-aliasing.**
  `defect.semigroup_certificate` supplements `{n, 2n, 4n}` Richardson differences with
  an irrational golden-ratio split `S((1 - phi) h_4) S(phi h_4) u` versus `S(h_4) u`,
  rejecting step functions whose truncation error vanishes on the dyadic grid.
- **Bhatia-Davis trace/Frobenius envelope and breakdown honesty in KrylovCert.**
  `hidden_spike_probability` treats Lanczos breakdown as closing the ambient space only
  when `m >= N`; for explicit matrices, `probe` attaches `(Re Tr(A), ||A||_F)` on device
  and `krylov_certificate` verifies `||A||_F^2 <= (a + b) Tr(A) - N a b`, catching spikes
  orthogonal to every fixed probe (`I + c q q^T`).
- **Exact rational polynomial roots and intervals beyond `2^53`.**
  When distinct roots lie closer than 1 `float64` ulp (such as `2^53` and `2^53 + 1`),
  `solve.polynomial_roots_exact` preserves exact `Fraction` roots and strictly disjoint
  `Fraction` isolating intervals (`r.certifies(r.roots) == True`) while rejecting
  collapsed duplicate `float64` claims.
- **Search-box-invariant local pseudospectral component radius.**
  `defect.pseudospectral_radius` computes the connected-component exit radius around `z0`
  via Byers' `2N x 2N` level-set pencil for explicit matrices and Weyl's 1-Lipschitz
  outward march for matrix-free operators, eliminating dependence on `r_max`.
- **Four-tier epistemic metadata.**
  Certificates expose an explicit `tier` (`proven_enclosure` vs `a_posteriori_estimate`)
  and drop fixed-seed `2^{-k}` / partial-breakdown `0.0` `failure_probability` claims.

## [6.0.2] - 2026-12-22
Nine structural laws closing every defect reproduced by the external technical audit
of 6.0.1 (`e0d166f`), locked by `tests/test_v602_external_audit_regressions.py`
(39 parametrized checks plus randomized invariant sweeps).

### Fixed
- **Centralised working-dtype promotion before norms and inner products.**
  `_lanczos_at`, `operator.quadform`, and `operator.apply` promoted vectors only
  after calling `np.vdot(v, v)` or `np.linalg.norm(v)`, so narrow integer inputs
  overflowed in their native dtype (`v = np.full(3, 10, dtype=np.int8)` turned
  `||v||^2 = 300` into `44` and certified `(25.67, 27.16)` for `v^T A^{-1} v = 175`).
  A shared `_promote_vec` gate in `resona._core._backend` now validates numeric
  types (`UnsupportedType` on non-numeric objects, `NonFiniteInput` on `NaN`/`inf`)
  and promotes integer, boolean, and `float16` vectors to `float64` / `complex128`
  before any reduction; `_safe_host_norm` and `_unit_and_norm` evaluate norms via
  power-of-two `ldexp` scaling outside `(1e-145, 1e145)` so vectors from `1e-200` to
  `1e250` neither underflow to zero nor overflow in `dot`.
- **Roundoff-enclosed Gauss-Radau brackets, exact support endpoints, and early
  invariant-subspace breakdown.** `operator.quadform(..., certified=True)` and
  `HermitianSpectrum.trace(..., certified=True)` previously evaluated Gauss and
  Radau rules on the floating-point Jacobi projection without accounting for
  Lanczos recurrence residual or tridiagonal `eigh` roundoff, rejected exact
  support boundaries `a == lambda_min` and `b == lambda_max`, and raised `ShapeError`
  whenever Lanczos converged in fewer than 3 steps (such as on `np.eye(4)`).
  `_bracket` now bounds the backward operator perturbation `||delta A||_2 <= delta`,
  shifts the spectrum outward by Lowner operator monotonicity (`inv`, `log`, `sqrt`)
  or Duhamel's bound (`exp`) using a single tridiagonal eigendecomposition, handles
  any `m >= 1` including early invariant-subspace breakdown, accepts exact support
  endpoints `a <= lambda_min` and `b >= lambda_max`, and raises `PrecisionLoss` when
  `float64` cannot separate `a` from `0`.
- **Defective / Jordan-block evaluation and aliasing protection in non-Hermitian
  `operator.apply(..., hermitian=False)`.** Diagonalising the projected Hessenberg
  matrix `H_m` via `np.linalg.eig` lost derivative terms on defective operators
  (returning `[0, 1]` instead of `[1, 1]` for `f(x) = x` on a `2 x 2` Jordan block),
  and `np.asarray(matvec(Q[:, j]), complex)` aliased `Q[:, j]` when `matvec` returned
  its argument without copying (`lambda x: x`), zeroing out the Krylov basis during
  Gram-Schmidt. `resona._core._funm` now evaluates exponentials (`np.exp`, `math.exp`,
  `('exp', s)`) via shifted `[13/13]` Pade scaling-and-squaring (`32%` faster on
  `200 x 200` Jordan blocks) and evaluates general callables on ill-conditioned `H_m`
  via unitary complex Hessenberg QR reduction to Schur form, cluster reordering,
  Cauchy-FFT Taylor jets on quasi-nilpotent blocks, and the block Parlett Sylvester
  recurrence; `matvec` outputs are copied into independent buffers before two-pass
  BLAS-2 Gram-Schmidt.
- **Strict integer multiplicity verification in `RootsResult.certifies`.**
  `np.asarray(multiplicity, dtype=int)` truncated floats and coerced booleans, so
  `r.certifies([2, 3], [2.9, 1.1])` returned `True` on `(x - 2)^2 (x - 3)`.
  `certifies` now accepts only positive integer multiplicities (`int` / `np.integer`,
  excluding `bool`) and returns `False` on fractional, boolean, or non-positive
  claims.
- **Complex scalar preservation in `quadform` and `HermitianSpectrum.trace`, and
  scale-invariant `effective_rank`.** Complex-valued callables (`lambda x: 1j * x`)
  no longer emit `ComplexWarning` or discard their imaginary part (`7j` is returned
  intact). `HermitianSpectrum.effective_rank` rescales spectral nodes by an exact
  power of two (`np.ldexp`) so `effective_rank(c * I_4) == 4.0` across
  `c in [1e-250, 1e250]`, and returns `0.0` on the zero operator.
- **Overflow-free `operator.fractional_power` near `beta -> 1` and `beta -> 0`.**
  Exponents such as `0.98`, `0.99`, `0.999`, or `0.002` previously pushed the
  Balakrishnan log-shift window past `exp(709.78)` and raised `OverflowError`.
  Lattice nodes past `|y| = 650` are now summed in closed form as finite geometric
  series on the exact sinc grid (`-math.expm1`), keeping `O(1)` solves without
  altering interior `beta` trajectories bit for bit.
- **Batch slice independence in `rmt.clean_covariance`, bounded-chunk memory in
  `algebra.streaming_svd`, and device-resident `subspace_angles` / `clean_covariance`.**
  `clean_covariance` checks Hermiticity against each matrix slice's own norm rather
  than the batch maximum, and executes `eigh` and matrix reconstruction on the
  input device when given PyTorch or CuPy matrices. `subspace_angles` keeps its SVDs
  on the input device, and `streaming_svd` automatically slices wide matrices and
  blocks into chunks of at most `max(2 * (rank + oversample), 64)` columns (`13%`
  faster on `200 x 2000` matrices while enforcing `O(m * (rank + oversample))`
  working memory).
- **`HermitianSpectrum.condition(polish=True)`, linearity at zero and sub-`1e-15`
  vector scales, `probe` option aliases, and uniform certificate metadata.**
  Moving `_rayleigh_run` into `resona._core._krylov` restores
  `s.condition(polish=True)` while preserving the strict `K_{1,7}` star topology.
  `operator.apply` and `operator.quadform` satisfy `f(A) * 0 = 0` (including zero
  columns inside right-hand-side blocks) and `f(A)(alpha v) = alpha f(A)v` without
  an arbitrary `1e-15` norm cutoff. `operator.probe` accepts `k` and `certified`
  aliases and raises `InvalidArgument` (`ResonaError`) on conflicting or unknown
  options, and certificate records expose uniform epistemic properties (`kind`,
  `assumptions`, `error_bound`, `failure_probability`, `roundoff_accounted`,
  `scope`, `accept`, `certified`) alongside `.value` on result records.

## [6.0.1] — 2026-12-13
Three defects an independent external audit of 6.0.0 (`1b84830b`) reproduced, each
closed together with the structural law it broke
(`tests/test_v601_external_audit_regressions.py`, 16 tests).

### Fixed
- **The self-adjointness gate of `operator.probe` could be walked around.**
  `HermitianSpectrum.__matmul__` and `.reprobe()` called `of()` directly, so the
  product of two Hermitian reads was harvested by a three-term Lanczos recurrence
  even when `[A, B] != 0`, where `(AB)^H = BA` is not `AB`. On the anticommuting
  Pauli pair `(sigma_z, sigma_x)` the read returned `extreme = (-1, 1)` and
  `moment(2) = +2.0` for an operator whose eigenvalues are `+-i` and whose
  `Tr((AB)^2)` is `-2.0`; on the non-commuting SPD pair `diag(1, 2)` and
  `[[2, 1], [1, 2]]` it returned the edges `(0.711, 5.289)` for the true spectrum
  `(1.2679, 4.7321)`. Both now raise `DemandViolated`, with the two ways out named
  in the message (`probe(..., hermitian=False)`, or `A^(1/2) B A^(1/2)` via
  `operator.fractional_power`). A commuting pair still composes and is now
  certified: on `A = Q diag(d1) Q^T`, `B = Q diag(d2) Q^T` (N = 48) the edges read
  `(-4.5380873623973, 5.3503201339886)` against `diag(d1*d2)`'s
  `(-4.5380873623973, 5.3503201339886)`. The gate — dense `NotHermitian`, matvec
  `DemandViolated` — is now one shared primitive used by `probe`, `+`, `@` and
  `reprobe`, so a fourth derived read cannot bypass it either; `+` and `@` also
  check the operator fingerprint of BOTH operands, so an operator mutated in place
  raises `OperatorAccessError` there and not only in `reprobe`.
- **`free.freeness_defect` read a false zero on pairs with orthogonal supports.**
  The docstring claimed an equivalence (`~0 <=> free`), while a finite set of words
  can only be a necessary condition; and the default word `ABAB` is multilinear, so
  it is identically `0.0` for `A = diag(1,-1,0,0)`, `B = diag(0,0,1,-1)` with
  `AB = BA = 0` — a pair that is not free (`tau(A2* B2*) = -0.25` exactly, with
  `A2*` the centered square). The default (`word=None`) now maximizes over the
  degree-<=2 alternating words `ABAB`, `A2B2`, `A2BAB`, `AB2AB` and reads `0.25`
  on that countermodel; `word="ABAB"` still reads `0.0`, unchanged. The three
  chambers stay separated on one default call (N = 300): Haar-free pair `0.0072`,
  `A` against itself `0.5160`, a binary `+-1` pair against itself (where the
  centered square vanishes) `1.0022`. The `with_err=True` invariant holds: the
  value is bit-identical to the plain read (`0.007236643784287564`), reported with
  the dominating word's stderr `0.0037`. The one-sided statement is now in the
  docstring, `README.md` and `docs/composing-operators.md`.
- **`probe(..., certify=True)` broke the device contract.** `_paige_run` ran on the
  host: it allocated the basis `V` and a second `(N, m)` buffer `AV` in host RAM and
  copied a length-N vector back from the accelerator at every one of its `k` steps.
  With a `krylov_dim = 32` read of an `N = 256` array-API operator, 34 arrays of
  length `N` crossed to the host (32 inside the certificate, 2 in the adjoint test);
  it is now **0** — the basis, the two-pass Gram-Schmidt and the residual all run
  on the operator's device, and only scalars and the `(k+1)x(k+1)` Gram matrix come
  back (the adjoint test of `probe` likewise reduces its vectors on-device). The
  `AV` buffer is gone: `||R||_F^2 = sum_j ||r_j||^2` is accumulated column by
  column, which drops the certificate's peak host allocation at `N = 4096, k = 48`
  from `6444272` to `1839536` bytes (`3.50x`, `tracemalloc`) and leaves the numbers
  where they were — against the stored-`AV` formula, kept as a reference
  implementation in the test, `||R||_F/||T||_2` agrees to `7.4e-17` absolute (both
  at their `1e-15` rounding floor) and `||V^H V - I||_F` is identical to the last
  bit. The device and host certificates agree: `residual_bound` `6.58e-16` (shim)
  against `5.97e-16` (numpy), `n_matvecs` identical at `164`.

- **MINRES ran 150× past the point where it had already solved the system, and
  destroyed the answer.** No iterate can push ‖b − M x‖ below the Rigal–Gaches
  backward-error limit `10·eps·(||M|| ||x|| + ||b||)` (Rigal & Gaches 1967;
  Paige & Saunders 1975; Higham Thm 7.1), but `_minres_run` only ever stopped on
  the requested tolerance or on `maxiter` — the floor was known to its caller
  alone.  On a shift sitting ON an eigenvalue, where ‖x‖ grows like 1/dist and
  that tolerance is unreachable, the recurrence reached the floor at step 40 with
  `x/||x||` already the eigenvector (Rayleigh quotient 1e-6 to 5.1e-18, residual
  1.1e-15) and then ran 5960 further steps in which the loss of Lanczos
  orthogonality rebuilt the bulk as ghosts of amplitude 1e14 and dragged the
  quotient to 0.0130 (|<y, u0>| 0.9948) or 0.5393 (0.7517).  The floor is now
  tested inside the recurrence — one ‖x‖ every eighth step after the 15th, plus
  one whenever a single step moves x by more than 1e7·‖b‖/‖M‖, so a
  well-conditioned solve pays nothing and keeps its iterates bit for bit — and
  `minres` verifies the TRUE residual before reporting it, whichever way the
  recurrence stopped (its estimate can run ahead of ‖b − M x‖ on a stiff
  operator; the existing refinement rounds still run in that case).  Measured on
  a 1500×1500 operator with spectrum {1e-6} ∪ linspace(0.5, 2.0, 1499), shift
  1e-6 + 2.6078e-18: MINRES returns the eigenvector with |<y, u0>| = 1 to 1e-12
  and the quotient to 7.1e-18 in 0.002 s, against 0.204 s for a quotient of
  0.0130 before (a 100× cut in work for the right answer instead of the wrong
  one).
- **`solve.rayleigh_polish` could switch its shift past its own certificate.**
  With the contaminated quotient in hand, the Rayleigh shift took over
  unconditionally for a symmetric operator, although the span of the iterates
  already certifies dist(sigma, spectrum) <= min ‖(A − sigma)w‖ for free (k×k
  Gram matrices, no matvec and no solve): the run then locked onto a bulk
  eigenvalue and warned, reading `lam = 1.2139519359145532` for the eigenvalue
  1e-6 it was asked for.  The switch is now refused whenever the certificate
  already proves the new shift is not the nearest eigenvalue, and the budget
  `solves <= iters` is untouched.  On the reproducer above, for every offset in
  {0, +2.6078e-18, -1e-16, +1e-12, +1e-8} of the shift from the eigenvalue,
  `rayleigh_polish` now returns 1e-6 to within 1.8e-17 with an eigenpair
  residual below 2.7e-15 in 0.003 s, with no warning under `-W error`
  (before: 1.21 off for the 2.6078e-18 offset, with a RuntimeWarning, in
  0.985 s).

### Added
- `tests/test_v601_external_audit_regressions.py` — the three locks: gate
  non-bypass on `+ / @ / reprobe` plus in-place mutation, the orthogonal-support
  countermodel of `freeness_defect` against its three chambers, and a strict
  `host_transfers_ge_N == 0` counter inside `probe(..., certify=True)` for a
  callable and a dense device operand (with the 6.0.0 behaviour reconstructed in
  the file, so the lock is shown to be able to fail).
- `tools/cuda_zero_copy_check.py` counts every device-to-host crossing of the
  library at its single funnel during `probe(..., certify=True)` and fails if any
  array with a dimension `>= N` is among them (real CUDA, `RTX 5090`).
- In the same file, the backward-error floor of MINRES on a singular shift and
  `rayleigh_polish` on a shift that IS the eigenvalue, for offsets
  {0, 2.6078e-18, -1e-16, 1e-12}.

## [6.0.0] — 2026-12-06
A redesign of the public surface: seven subsystems (`operator`, `free`, `rmt`,
`algebra`, `dynamics`, `defect`, `solve`) around one shared kernel
`resona._core`. Every 5.2.1 name keeps working, with unchanged behaviour, behind a
`DeprecationWarning` that names its replacement. See the migration table in the README.
The release also carries eight operator-level verbs that were first planned for 6.1
(listed under Added).

The full test suite runs with warnings promoted to errors (`pytest -W error`):
- torch 2.14 on CPU: 1847 passed, 237 skipped, 0 failed, 0 xfailed, 0 warnings;
- torch 2.14 with CUDA (RTX 5090, sm_120): 1926 passed, 157 skipped (CuPy not installed),
  0 failed, 0 xfailed, 0 warnings.

### Changed
- **Layout.** A subsystem imports only `_core`, never another subsystem; a test enforces
  the import star. Backend dispatch, Lanczos/Arnoldi, `cgs2`, the Freivalds certificate
  and the small exact kernels (`brentq`, `hessenberg`, `linear_sum_assignment`) are
  implemented once in `_core`.
- **Names.** Every entry point is a verb or a noun of its subsystem:
  - `of` → `operator.probe`, and `cloud` → `operator.probe(hermitian=False)`;
  - `rie_clean` / `rie_clean_additive` → `rmt.clean_covariance`;
  - `mp_spikes` → `rmt.spikes`, and `mp_shrink` → `rmt.shrink_singular`;
  - `polar` / `joint_diag` → `algebra`;
  - `catastrophe_solve` → `solve.polynomial_roots_exact`;
  - `lift.koopman` → `dynamics.koopman`, and `wkernel` / `cloud_flow` → `dynamics.*`;
  - `sigma_min` → `defect.smallest_singular_value`.
  The full map is in `resona._legacy._functor` and has 124 entries.
- **Errors.** Deliberate failures raise `ResonaError` (a `ValueError`) with one of eleven
  mutually exclusive codes. `UnsupportedType` is also a `TypeError`, and `PrecisionLoss`
  is also an `ArithmeticError`. There is one documented exception:
  `numpy.linalg.LinAlgError` from the banded shift-invert solve of
  `dynamics.biorthogonal_eigs(matrix_free=True)` on an exactly singular shift.
- **`rmt.clean_covariance(inverse=True)`** has a new keyword,
  `precision='reciprocal' | 'zeta'`, defaulting to `'reciprocal'`. The default is the
  reciprocal of the cleaned covariance, floored at λ_min, with its trace preserved.
  `'zeta'` is the 5.x inverse-RIE estimator. Frobenius MSE of the precision matrix,
  reciprocal / zeta / naive inverse:
  - N/T = 1/2: 0.020 / 0.042;
  - N/T = 2/3: 0.025 / 0.125;
  - N/T = 0.91: 0.058 / 3.2;
  - N/T = 1/4, where zeta stays slightly better: 0.0117 / 0.0105 / 0.284.
- **`solve.nonsmooth_ravine`**: the stagnation test is relative to the remaining gap,
  meaning progress below `stagnation_tol·(f_best − f_lower)`. Previously it was relative
  to f(x₀). `f_lower` is read from an optional `lower_bound` attribute of the objective;
  without one it is estimated from |f_best|, with the window's progress floored at
  `stagnation_tol·|f(x₀)|`. That floor stops a run that has stopped moving, and it
  separates a near-converged run from a stalled one even when f* is unknown.
  - With default settings, the Eremin max-type function (κ = 10⁵, r = 25, d = 2000) now
    reaches f − f* ≈ 2.5·10⁻¹⁰ in about 1 s; under the old rule it needed hand-tuned settings.
  - A zero subgradient at a point worse than the best one found no longer reports
    convergence.

### Added
- Eight operator-level verbs. Each one checks its own answer and reports whether it
  accepts it:
  - `operator.apply(..., engine="chebyshev", spectral_interval=...)` computes f(A)·v by a
    Chebyshev expansion. With the interval given it needs no inner products, and it returns
    `(y, ChebyshevCert)`. The Krylov engine is unchanged and still returns a bare array.
  - `operator.fractional_power(A, β, v)` computes A^β·v for accretive A and 0 < β < 1 by
    sinc quadrature over shifted solves. It works on dense, sparse, device and
    matrix-free operators.
  - `operator.z_resolvent(step, z, rhs, dt)` computes (zI − L)⁻¹·rhs from a time stepper
    alone, without forming L.
  - `free.block_subordination` returns the block Stieltjes transforms of A + X for a
    block variance profile.
  - `free.block_caustic` finds the first gap closing of the block free heat flow and says
    whether the closing edge is a fold or a cusp. Reduced to one block, it agrees bit for
    bit with `free.caustic_time`.
  - `dynamics.birkhoff_probe` classifies an observation series as periodic,
    quasi-periodic or chaotic.
  - `dynamics.duhamel_grad` computes the gradient of a scalar readout of a stepped
    trajectory with respect to a parameter, with an optional directional
    finite-difference check.
  - `defect.semigroup_certificate` bounds the error of n steps of a one-step method of
    known order. If an exact generator is supplied, it also checks the method against it.
  The results come with new record types: `FractionalPowerResult`, `ZResolventResult`,
  `BlockSubordinationResult`, `BlockCausticResult`, `BirkhoffResult`,
  `DuhamelGradResult`, `SemigroupCertificate` and `operator.NonHermitianSpectrum`.
  Richardson extrapolation (Neville tableau), block Stieltjes iteration and stall
  detection live once in `_core`, and `defect.richardson_*` uses the same kernel with
  identical results.
- Certificates on the new results:
  - `algebra.polar` and `algebra.joint_diag` carry a Freivalds certificate with
    eigen-witness `(V, s)`. Its rounding bound is taken from the operands' dtype, so a
    correct float32 factor is accepted at float32 roundoff.
  - `operator.probe(certify=True)` attaches a `KrylovCert`.
  - `solve.polynomial_roots_exact` returns `RootsResult.certifies`.
  - `solve.nonsmooth_ravine(verify_quasidiff=True)` refutes Clarke points that are not
    minima.
- Batched stacks `(..., m, n)` in `algebra.polar`, `algebra.joint_diag`,
  `rmt.shrink_singular` and `rmt.clean_covariance`; each member equals the unbatched call.
- `rmt.clean_covariance` accepts complex Hermitian matrices and returns device arrays for
  device input.
- `defect.smallest_singular_value` accepts rectangular operators: dense, or matrix-free
  with `rmatvec`.
- `rmt.ConditionalSpikes`, `algebra.ProcrustesResult` and `algebra.StreamingSVDResult`
  are exported.
- `tools/cuda_zero_copy_check.py`: a device pass-through check of polar, probe and
  clean_covariance on a torch tensor (CUDA or CPU torch).

### Fixed
- An independent review of the new verbs found eight defects before release. Three of
  them were certificates that accepted wrong answers. All eight are fixed, and each has
  a regression test that fails on the code before the fix:
  - `defect.semigroup_certificate` with `generator=` could accept a method whose real
    error was a million times larger than its estimate. For example, RK4 on L + 2·10⁻³·I
    was accepted with an estimate of 3.8·10⁻¹⁰ against a true error of 6.5·10⁻⁴. The
    generator check now uses a step ladder down to roundoff, requires the residuals to
    decrease, and adds the generator error to the estimate. Over a sweep of perturbed
    generators the count of underestimates went from 175 of 277 accepted runs to none
    accepted. With the exact generator, 121 runs are accepted with no underestimate.
  - `ChebyshevCert` with zero expansion terms never applied the operator, so a wrong
    spectral interval was accepted with a 94% error. It now spends one matvec to check
    the interval and raises `DomainError` when the check fails.
  - `operator.fractional_power` and `operator.z_resolvent` copied device arrays to the
    host and passed NumPy arrays to a matrix-free callable. They now stay on the input's
    device: dense paths use `torch.linalg`, and the matrix-free paths run the probes,
    Lanczos, MINRES and GMRES on the device. A solver that does not converge now lowers
    `accept` (or raises `PrecisionLoss` when not certifying) instead of being ignored.
  - `operator.z_resolvent` left of the growth bound used to run 2 000 000 steps
    (15–22 s) before giving up. It now estimates the convergence rate after 100 terms and
    raises `DomainError` within about 130 steps.
  - The Chebyshev engine no longer treats the nodes recorded by `operator.probe` as the
    hull of the spectrum unless that record is certified and has no hidden spike. It also
    probes conjugation with complex vectors, so `lambda z: conj(z)` is no longer accepted
    as Hermitian.
  - `free.block_caustic` with a block whose variance row is zero divided by zero and
    returned t_c = 0.666347 for the exact 2/3. Frozen blocks are now handled separately:
    t_c = 2/3 to 10⁻¹⁶, with no warnings and a passing certificate.
  - `dynamics.duhamel_grad` rejected a correct gradient at a stationary point, because
    the finite-difference check divided by a number of order h². It also dropped the
    imaginary part of a complex parameter. Both are fixed, and a wrong `vjp_step` is
    still caught.
  - `dynamics.birkhoff_probe` used one global precision floor, so a flat extra
    observable could turn a chaotic verdict into 'undetermined'. Floors and tolerances
    are now per component.
- `solve.rayleigh_polish`: the residual and stopping thresholds are relative to the
  operator's scale. A zero matrix or a shift of 10⁻³¹ is handled like the unit-scale
  case. The legacy path is unchanged.
- `solve.polynomial_roots_exact`: power-of-two rescaling before the extended-precision
  root finder, plus a tightness test on the isolating discs. Complex roots at scale 10⁻³⁰
  were off by 1.8·10⁻⁶ relative; they are now exact.
- `algebra.joint_diag`: a zero or 1×1 stack no longer divides by zero.
- Inputs that were previously accepted silently, or that crashed with a raw NumPy error,
  now raise typed errors:
  - batched input to `free.caustic_time` and to `defect.smallest_singular_value`
    (`ShapeError`);
  - a callable passed to a dense-only routine (`OperatorAccessError`);
  - a 1×1 covariance (`ShapeError`).

## [5.2.1] — 2026-12-05
Numerical and scale fixes; no API change (same names, signatures and return
types; new optional keywords only at the end: `minres(atol=0.0)` and the
private `_arnoldi_ritz(full=False)`).
Local suite: 812 passed / 155 skipped (no GPU); RTX 5090 (before the edge
pass below): 748 passed / 71 skipped, torch.cuda 33 / 33 entry points in
float64 and float32.  Timing against 5.2.0 (single-threaded BLAS, min of 28
runs): every entry point within 1.13×; `rayleigh_polish` at default iters
0.79×.

### Fixed
- `solve.catastrophe_solve`: exact Yun square-free factorisation over the
  integers / Gaussian rationals (pure Python `int` and `Fraction`, subresultant
  GCD) before root finding; each square-free factor solved separately
  (Aberth–Ehrlich fallback).  44 / 44 multiple-root test polynomials, including
  (x − 1/3)¹², (x − 1000)¹², Wilkinson W₃₀ and W₃₄ and (x² + 1)⁶, with exact
  multiplicities (25 raised `NoConvergence` before).  Complex coefficients are
  accepted.  `q` keeps its documented meaning (float64 cluster order).
- `solve.rayleigh_polish`: `iters` is a hard cap on linear solves; the first
  one or two steps keep the shift at `sigma`, Rayleigh steps that raise the
  residual more than 2× are rejected, and a run that provably ends farther
  from `sigma` than the certified distance warns.  Non-symmetric operators use
  the two-sided quotient when an adjoint is available and warn instead of
  silently returning `sigma` on pseudo-eigenvalues.  GOE seeds landing on a
  non-nearest eigenvalue: 5 / 30 silent → 1 / 30, warned.
- `solve.joint_diag`: stops after two stagnant sweeps; `RuntimeWarning` when
  `max_iter` is exhausted while the rotations are still moving.
- `cloud.cloud` validates `N`, `k`, `probes` ≥ 1 and finite input;
  `Cloud.certify` adds two checks read off the stored k×k Hessenberg
  projections (zero operator calls): a first-order error bound
  κ_j·(ρ_j + ε‖H‖) against `tol` and half the Ritz gap, and invariance across
  independent probes.  Kept far-from-spectrum nodes, 4 probes, tol 0.05:
  Jordan₁₆ 60 → 0, Hatano–Nelson (g = 1) 155 → 0, triangular 70×70 171 → 0;
  a normal control keeps 30 / 30 eigenvalues.
- `free.rie_clean(loo=False)` and `free.rie_clean_additive` with `eta=None`
  work in units of the spectrum's scale: f(cλ) = c·f(λ) to 1e-15 for
  c ∈ [1e-8, 1e8] (values at unit scale move by 2–3 % for `loo=False`,
  0.3–0.6 % additive; oracle error unchanged or lower).
- `subordination.pastur` / `pastur_grid`: relative convergence test (identical
  iteration counts for c·A, c = 1e-10 … 1e10) and early stop on stagnation
  (a stalled real-axis point stops after ~450 iterations instead of 2000).
- Lanczos / Arnoldi / `eigsh`: breakdown and convergence thresholds relative
  to the operator's scale.  `of`, `apply`, `eigsh` and `of(deflate=…)` agree
  to 3.5e-14 for c·A, c = 1e-15 … 1e13 (`of(1e-13·A)` returned 4 nodes
  instead of 160).
- `Spectral.of`, `apply`, `quadform`, `local_spectrum`, `local_density`,
  `eigsh`: `ValueError` on non-finite operator output.  `Spectral.zoom` and
  `reprobe` detect an operator mutated after `of` (e.g. `A *= 2` inside
  `lambda v: A @ v`) from a fingerprint taken on the existing probe call.
- `_krylov.eigsh` and `Spectral.of(deflate=K)` recover repeated eigenvalues
  by deflated continuation from fresh probes: all 3 / 6 copies on I₃ ⊗ C₁₀₀
  and I₆ ⊗ C₅₀₀, the start-vector blind zone ([8, 9, 10] → [10, 10, 10]), and
  three exact zeros below a dense bulk; `k = 1` with a user `v0` orthogonal to
  the extreme eigenvector.  Cost on a simple spectrum: eigsh(k=4) +10 %
  operator calls.
- `cost.mp_shrink` / `cost.mp_spikes` reject non-finite input before any
  factorisation (one reduced check, on the input's device);
  `mp_shrink(sigma=None)` on a single row or column raises instead of
  returning zeros (one singular value carries no bulk to read σ from).
- `cost.level_spacing_ratio`: the degeneracy cut `eps` is relative to the
  spectrum's extent — ⟨r⟩ is invariant under λ → c·λ (NaN for c ≤ 1e-9 before).
- `flow.shock_time` (caustic and grid reads): no absolute pads; exact law
  t_c(c·A) = c²·t_c(A) for c ∈ [1e-12, 1e12] (grid: with t_max → c²·t_max,
  eta → c·eta).
- `lift.r_transform`: bracket and residual relative to the spectral scale,
  R_{cA}(w) = c·R_A(c·w) (raised "out of achievable range" for c ≤ 1e-9);
  `beta.beta_spectrum`: covariant support tolerance.
- `defect.pseudospectrum_radius`: search box in units of the operator's RMS
  size (radius was clipped by 99 % at c = 1e9); `defect._adjoint` test purely
  relative; matrix-free `sigma_min` no longer pays for the multiplicity
  check of `eigsh` (its start vector is random).
- `_krylov.eigs_shift_invert`: relative orthogonality, restart and
  convergence thresholds (eigenvalue error 3e-6 → 3e-13 at c = 1e-13).
- `_krylov.minres` checks the true residual before reporting success, refines
  when the recurrence under-estimated it, and returns `info = 2` at the
  rounding floor (κ = 1e8: reported success at 14× the tolerance before).  New
  optional keyword `atol=0.0`.
- `of`, `Spectral.of`, `cloud`: arrays that are not 2-D square raise
  `ValueError("expected a 2-D square matrix, got shape …")`.
- `Spectral.density(eta=None)` (opt-in; the default stays `eta=0.1`) uses
  0.1 × the measure's standard deviation — covariant under A → c·A.
- `subordination.pastur_grid` iterates only unconverged points (compacted
  active set): the relative test and stall rule cost nothing extra.

## [5.2.0] — 2026-12-05
Three new spectral-algebra functions (batched, on the input's device), a
memoised `mp_spikes`, and fixes to edge cases found in 5.1.  Local suite: 464
passed / 152 skipped (no GPU); RTX 5090: 545 passed / 71 skipped, torch.cuda
33 / 33 entry points in float64 and float32.

### New
- `cost.mp_shrink(X, mode="optshrink" | "gavish_donoho" | "hard" | "soft",
  center=False, sigma=None)` — singular-value shrinkage of (m, n) or (..., m, n)
  input; σ estimated per matrix from the Marchenko–Pastur median.  One batched
  compact SVD on the input's device; same dtype and device out.  400×200 rank 10:
  raw 1.543, oracle 0.396, optshrink 0.396, Gavish–Donoho 0.397.
- `solve.joint_diag(ops, unitary=False, tol, max_iter)` — Cardoso–Souloumiac
  Jacobi rotations over disjoint pair rounds; real orthogonal or complex unitary
  U, monotone objective, lifts degeneracies of the individual matrices
  (common basis recovered to 2e-16).
- `solve.polar(X, denoise=False, rtol)` — polar factor UVᴴ, batched; Gram-eigh
  when well conditioned, compact SVD otherwise, per-slice scaling (no
  overflow at 1e20 or underflow at 1e-25 in float32); float32 κ = 1e7:
  orthogonality defect 1.9e-6 (CPU), 5.1e-6 (CUDA).  No Newton–Schulz.

### Faster
- `cost.mp_spikes`: Gauss–Legendre nodes at module level and a memoised MP
  median; 200 calls on 64×64 in 0.024–0.05 s (was 17 s), bitwise identical.

### Fixed
- `cost.mp_spikes`: noiseless low-rank input returned σ² < 0 and phantom
  spikes; the machine-zero floor was scaled by D twice; float32 input formed a
  Gram matrix that squared the condition number and lost the bulk (3200×2400
  with 3×1e4 + 177×1.6: 3 spikes → 180).  Single precision now goes through
  singular values.  1×n, m×1, empty and non-finite input handled.
- `solve.rayleigh_polish`: `symmetric=True` on a non-Hermitian operator raises
  (was a silent 0.0 on skew-symmetric input); a final residual above 1e-3
  warns; complex Hermitian matrices accepted; probes on the operator's device.
- `free.rie_clean`: `preserve_trace=True` (new default) keeps Tr for PSD
  spectra (leave-one-out leak was +5 … +67 %); q > 1 supported with structural
  zeros kept exactly; `preserve_trace=False` reproduces 5.1.
- `defect.sigma_min` / `normality`: the adjoint is taken from `.rmatvec` / `.H`;
  a non-Hermitian bare callable without `rmatvec` raises instead of silently
  using A as A*.
- `wkernel.wkernel(..., eigvals=None, gap_tol=1e-12)`: degenerate levels use the
  projected block (a doubly degenerate pair gives −1, +1, not 0, 0).
- `Spectral.of` keeps its own copy of a dense input, so a later in-place
  `A *= 2` does not change an existing object.
- Domain checks (ValueError) for negative or non-finite parameters across
  `spectral`, `defect`, `wkernel`, `subordination.pastur`, `Cloud.certify`.
  `flow` with t < 0 now raises (was clamped to 0).

## [5.1.0] — 2026-12-03
torch.cuda runs every public entry point; a memory-lean SLQ; exact deflation
atoms; `cost.mp_spikes`.  Device numbers are from one RTX 5090 shared with
another job (timings are indicative only); agreement numbers are pinned in tests.

### torch.cuda: 2 → 30 of 30 entry points (CuPy 26 → 30)
- `tests/test_gpu_dispatch.py` runs 30 public entry points on both CuPy and
  torch.cuda against numpy (1e-9; `hard_points` 1e-6, its CG tolerance).  On 5.0.4
  torch.cuda passed 2 (`apply`, `apply_block`), CuPy 26 (failing `grad_trace`,
  `pseudospectrum`, `log_potential` dense and matvec).  Now 30 / 30 on each.
- Root cause: the operator probe sent a numpy vector, then retried with
  `torch.asarray`, i.e. on the CPU, so every CUDA operator was taken for a complex
  host operator.  The probe now starts on the device of the array the operator is
  built from (tagged by `_as_operator`; found in closures, default arguments, module
  globals the function names, or behind a bound method), and opaque callables are
  retried on each torch device (cuda, mps, cpu), single precision first, so the
  operator's own output fixes the precision.
- `np.*`, `.astype`, `.copy` on device arrays (CuPy forgave them, torch does not)
  replaced in `minres`, `block_cg`, `eigsh`, the `cloud` Arnoldi, `sigma_min`,
  `normality`, `pseudospectrum`, `hard_points`, `brown.log_potential`,
  `wkernel.hessian` / `track`, `grad_trace`, `cost.mp_rank`, by a dozen helpers that
  take the exact numpy call for numpy input (the host path is unchanged).
- float32 device input runs all 30 (`test_device_entry_point_runs_in_float32`); the
  device solvers keep the input precision and clamp tolerances to 10·eps of it
  (float32: 1.2e-6) instead of iterating to unreachable 1e-12.
- `wkernel.track` no longer reports every exception as "eigsh failed to converge"
  (that message hid the torch `TypeError`; `eigsh` warns on non-convergence).

### `of(reorth=False)` and a memory-bounded harvest
- `reorth=False`: the bare three-term Lanczos recurrence, O(probes·N) memory and no
  O(N·k²) reorthogonalization.  Against exact per-probe quadratic forms on a stiff
  spectrum (N = 2000, λ₁ = 1e4, bulk in [0.1, 2], k = 80) the trace error is the
  reorthogonalized one: Tr √A 3.9e-13 (2.1e-13), Tr log A 1.8e-11 (3.4e-12),
  Tr e^{−A} 5.9e-13 (3.7e-13) (`tests/test_reorth.py`).  Each probe carries 18–19
  copies of the converged 1e4 (Paige); they are merged into one node (weights summed,
  zero-weight copies dropped), so the weights still sum to 1 to 1e-12 and
  `extreme()` reads λ_max to 3e-11.  Not certifiable.
- The default harvest stores each probe's k Krylov vectors; probes now go in chunks
  so the stored bases stay under 1 GiB (fixed: results never depend on free
  memory; same draws, same math — chunked equals unchunked to 1e-12).
- Device harvest, float32 diagonal operator, k = 36, 12 probes (peak allocation
  above the operator):
  | N, k, probes (float32) | 5.0.4 | 5.1 default (full reorth, chunked) | 5.1 `reorth=False` |
  |---|---|---|---|
  | 1e6, 36, 12 — CuPy | 7057 MB (promoted to float64) | 2033 MB | 233 MB |
  | 1e6, 36, 12 — torch.cuda | crash | 1108 MB | 234 MB |
  | 13 762 560, 24, 8 — torch.cuda | crash (basis alone: 21.1 GB float64) | 1585 MB | 424 MB |
  | 3e7, 36, 12 — torch.cuda | crash (basis alone: 51.8 GB float32) | — | 916 MB |

  Tr A and Tr e^{−A} against the closed form: 3.4e-5 (N = 13.8 M), 2.4e-6 (N = 3e7), the
  same with and without reorthogonalization.  CuPy's full-reorth peak is ~2× the 1 GiB budget:
  its batched matmul copies the non-contiguous basis slice.
- On the device the basis slab is no longer copied each step (`conj` of a real
  array) and the probes are drawn one vector at a time (no (probes, N) host array).

### `deflate=K`: exact atoms
- One unrestarted Lanczos left clustered or near-bulk top eigenpairs unconverged.
  When the free residual bound β_k·|S[−1, i]| exceeds 1e-8·scale, the restarted
  `eigsh` takes over (converged cases are unchanged).  Dense truth
  (`tests/test_deflate_topk.py`): 8 top eigenvalues within 7e-4 — Ritz residual
  0.73 → 8.9e-15, atom error 4.0 → 7.1e-15; four tops at 1.02…1.08 above a [0, 1]
  bulk — 4.1e-2 → 7.7e-11 and 4.5e-2 → 8.9e-16.

### `cost.mp_spikes(X, center=False)`
- The number of singular directions of a data matrix above the Marchenko–Pastur
  bulk, noise level unknown: σ̂² from the bulk median and the exact MP median
  (64-point Gauss–Legendre, matches 4000-dim Wisharts to 1e-3), refined to a fixed
  point that reads the bulk as the noise on the complement of the counted spikes;
  also the Gavish–Donoho hard-threshold rank.  One Gram + one `eigvalsh`, on the
  device of X.  Planted ranks (`tests/test_mp_spikes.py`): 120 in 1500×1000 reads
  120 / 120 / 120 (plain GD median 119 / 118 / 119; `mp_rank`'s sketch saturates at
  32); 180 incl. 3 giant and 177 near-edge spikes in 3200×2400 reads 180 / 180 / 180
  (plain median 142 / 141 / 141); pure noise reads 0.
- 8960×1536 float32 on the RTX 5090 (best of 5): `mp_spikes` 109 ms on
  torch (115 ms CuPy) against 703 ms (402 ms) for the singular values alone.

### Not added
- `free.rie_clean_matrix` (SVD + `rie_clean` on σ²): on signal-plus-noise matrices it
  is worse than the raw matrix (relative error to the planted signal 0.83 vs 0.78 on
  400×150 rank 10; Gavish–Donoho truncation 0.24) — RIE models a multiplicative
  covariance, where `rie_clean` on the Gram eigenvalues already applies.
- Batched host reorthogonalization in `_lanczos_block`: 1.04× / 1.44× / 1.08× faster
  (N = 4000 dense / 50 000 / 200 000 sparse), below the 1.5× bar for a pure-speed change.

## [5.0.4] — 2026-12-02
The macOS wheel.  Library code is the same as 5.0.1.
- Wheels for Linux (manylinux_2_17 x86_64), Windows (win_amd64) and macOS (arm64),
  one `cp311-abi3` wheel each.
- The macOS build had stopped on a test, not on the library: the device-vs-host
  comparisons for `deflate`, `engine="kpm"` and `zoom` checked node positions.
  Unconverged interior Ritz and KPM nodes amplify the different summation order
  (identical with OpenBLAS, ~1e-7 apart with Apple Accelerate), while the traces
  of log, sqrt, x² and exp agree to 1e-16.  The tests now compare traces and
  moments only; the deflated harvest also drops massless nodes, so node lists
  need not have the same length.

## [5.0.2], [5.0.3] — 2026-12-02 — tagged, not published
Each fixed only part of that test; the macOS build stopped on the rest.

## [5.0.1] — 2026-12-02
Binary wheels for Linux and Windows, and two solver fixes found by the Windows
wheel build (the macOS wheel followed in 5.0.2).
- `_krylov.gmres` on a singular operator: a zero operator raised `LinAlgError`,
  and `diag(2, 3, 0)` returned a vector of size 3e46 flagged as converged.  A
  Givens denominator below 1e-14·max|H| now ends the cycle with the best iterate
  from the non-singular part of the Krylov space and `info = -1`.
- `solve.rayleigh_polish` stops once the eigen-residual is at rounding level,
  before solving the singular shifted system (numpy 2.4.6 on Windows raised there).
- Wheels: one `cp311-abi3` wheel per platform (manylinux_2_17 x86_64, win_amd64)
  built and tested by `.github/workflows/wheels.yml`; the sdist builds the C
  kernel when a compiler is present.

## [5.0.0] — 2026-12-02
numpy is the only runtime dependency; an optional C99 kernel; every Krylov entry
point runs on a GPU operator; four bug classes closed.  Every timing below is a
best-of-N measurement on one machine (32-core x86, RTX 5090); agreement numbers
are pinned in `tests/`.

### Runtime: numpy only
- `resona/_krylov.py` replaces the 16 scipy imports in 10 modules: Brent root
  finding, Hungarian assignment, MINRES (Paige–Saunders, conjugated inner
  products), restarted GMRES, block CG, thick-restart Lanczos `eigsh`,
  shift-invert Arnoldi, Householder Hessenberg.  `tests/test_krylov_solvers.py`
  checks each against independent references: dense numpy eigenvalues (eigsh
  1e-10), exhaustive search plus a no-improving-cycle certificate (assignment),
  residuals (MINRES / GMRES / block CG 1e-10 / 1e-10 / 1e-9), singular values
  and log|det| (Hessenberg).
- Beta quantile `_beta_ppf`: Lentz continued fraction + Halley; exact on the
  closed forms (arcsine, uniform, Beta(a, 1), Beta(1, b)) to 1e-12 and on the
  round trip I_x(a, b) = p to 1e-12; 4.4e-13 from `scipy.stats.beta.ppf` for
  a, b ∈ [1e-3, 1e4] (measured once, outside the suite); scalars and any shape.
- `dependencies = ["numpy>=1.20"]`, `test = ["pytest>=7"]`: neither the library
  nor its test suite imports scipy.  The tests use `tests/_ref.py` (Padé expm, a
  coordinate-form sparse matrix, a LinearOperator stand-in).  scipy sparse
  matrices and LinearOperators are still accepted as operators.
- Shift-invert on sparse input without scipy: banded LU with partial pivoting in
  band storage (`cloud_flow`, O(n·bandwidth²), never dense).  A zero pivot (including
  the last one) raises `LinAlgError` instead of returning inf/nan.
- Solvers report non-convergence (`RuntimeWarning`) instead of returning a
  silently wrong number: `eigsh`, `eigs_shift_invert`, the Sternheimer MINRES.

### Optional C99 kernel `resona._accel`
- Built by `setup.py` when a compiler is present, skipped with a warning
  otherwise (the install never fails); results agree with the numpy path.
- Kernels: first-row Golub–Welsch (O(k²) per rule), free cumulants ↔ moments,
  Hessenberg log|det(H − zI)| for many z, Beta quantile.
- `brown` exact log-potential, N = 200, 41×41 grid: **4099 ms (4.0.1) → 173 ms
  (Hessenberg, numpy) → 64 ms (C)**.  `free_cumulants` N = 30: 0.09 → 0.01 ms.
  Beta quantile, 10⁷ points: **3.1 s vs 6.9 s for scipy**, 8e-15 apart; the
  numpy fallback evaluates large arrays on a logit grid + Halley polish (10⁶
  points 455 ms, 1.6e-13).
- Portable ISO C99: complex arithmetic on (re, im) double pairs — no
  `<complex.h>`, so MSVC builds it too.  On CPython ≥ 3.11 the extension uses
  the stable ABI: one `cp311-abi3` wheel per platform.
- Every error path releases its `Py_buffer`s; empty inputs are guarded.

### GPU / device operators
- CuPy operators (dense, or a matvec that speaks CuPy) now run every Krylov
  entry point on the device; only k-sized projections visit the host:
  `of` (lanczos, kpm, deflate), `zoom`, `apply` (vector and block), `quadform`,
  `local_spectrum`, `local_density`, `cost.mp_rank`, `defect.sigma_min`,
  `defect.normality`, `defect.hard_points` (resolvent and blind), `free.freeness_defect`,
  `cloud`, `wkernel.kappa_w` / `track` (`modes=k`), `wkernel.hessian(..., A0=)`.
  22 cases agree with numpy to 1e-9 on an RTX 5090 (`tests/test_gpu_dispatch.py`).
  The `spectral` reads also run on torch and array-API namespaces.
- Fixed: the device column norm was imaginary on complex blocks
  (`colnorms` squared without conjugation); complex Hermitian device operators
  now use the block harvest.
- Measured CPU (numpy, 32 cores) vs RTX 5090, dense N = 10⁴ … 3·10⁴:

| call (dense symmetric N×N) | N = 2 000 | N = 10 000 | N = 20 000 | N = 30 000 |
|---|---|---|---|---|
| `of` lanczos, k = 64, p = 16 | 0.9× | 4.4× (1433 → 329 ms) | 6.7× | 8.2× (20.0 → 2.45 s) |
| `of` kpm, k = 64, p = 16 | 0.6× | 4.4× | 6.5× | 7.5× (71.7 → 9.6 s) |
| `apply`, block of 8 | 0.4× | 3.8× | 6.7× | 7.9× (14.0 → 1.77 s) |
| `local_density`, 8 sites | 0.5× | 3.9× | 6.6× | 8.4× |
| `cost.mp_rank`, N × N/2 data | 0.7× | 2.4× | 3.8× | 3.8× (169 → 44 ms) |
| `defect.normality`, matvec | 1.0× | 3.3× | 4.6× | 5.7× |
| `wkernel.kappa_w`, modes = 4 | 0.7× | 19.5× | 28.0× | 31.3× (259 → 8.3 s) |
| `cloud`, k = 48, p = 4 | 0.5× | 19.5× | 28.6× | 30.5× (27.0 → 0.88 s) |

CPU: numpy/OpenBLAS on 32 cores; GPU: CuPy 14.2 on an RTX 5090; best of 2 (one run at
N = 30 000).  Below N ≈ 2 000 the per-step host synchronisation dominates and the CPU wins.

### From the 4.1 work (merged into 5.0)
- `defect.sigma_min(matvec)` uses the thick-restart `eigsh` (tol 1e-12, warns if it
  stops short) instead of one unrestarted Lanczos: on a 240×240 Ginibre matrix at
  z = 0.3 + 0.1j the default `k` read 0.0185 against the exact 0.002815 (6.6×);
  now 1.4e-14 relative, CPU and GPU 5e-15 apart.  `examples/wild/certifying_catastrophe.py`:
  matrix-free σ_min error 7e-5 … 3e-13 → 5e-14 … 2e-15.
- Bugs: `defect.sigma_min` on a complex callable returned 0 (now matches the SVD;
  half the matvecs via the shared realified operator);
  `cloud_flow.biorthogonal_eigs(matrix_free=True)` densified (1200 MB → 3.7 MB at
  N = 5000); `flow.shock_time(caustic=True)` followed the wrong gap.
- Speed (each kept only at ≥ 1.5×): `brown` exact 18–24×; KPM density by one FFT
  4.6–8.5×; `_eigh_tridiag` up to 4.6× (k ≥ 64); Golub–Meurant Radau recurrence
  2.0–7.4×; complex block Lanczos 1.6–3.9×; block Hutchinson in
  `free.freeness_defect` 5.6–8.1× and `defect.normality` 6.2–15.7×; batched GPU
  reorthogonalisation 2.15×; `cumulants(with_err=True)` 8.5×; `mp_rank` 2×.
  `zoom` uses exact Chebyshev coefficients of the window (a 2.6e-4 quadrature
  error at the jumps is gone).
- `wkernel.hessian(lam[:m], V[:, :m], Bs, A0=)`: Sternheimer solves from m
  eigenpairs — N = 4000, m = 2: 7385 → 52 ms (143×), 2e-12 vs the full sum.
- `cost.mp_rank(X, center=True)`: rank of the centred covariance without copying X.
- `solve.catastrophe_solve` calls `mpmath.polyroots(..., asc=True)` (no
  deprecation warning on mpmath ≥ 1.4).

### Repository
- Plain engineering tone in docstrings and docs; `## Numerical notes` in the
  README; `## References` in `THEORY.md`.  `LICENSE` is the canonical MIT text;
  `CITATION.cff` added.  Internal planning files removed from the root
  (`NOVELTY.md`, `EPIC*.md`, audit and porting notes, `MIGRATION.md`,
  `RELEASE_NOTES_4.0.0.md` — its content is the [4.0.0] entry below).

## [4.0.1] — 2026-12-01
`cost.mp_rank` reads data matrices and Gram matrices directly (found by the JWST
forensic study: a sub-patch covariance could not be passed in correctly).
- **Rectangular input** X (m×n, m ≠ n, dense or sparse, real or complex): the
  effective rank of the covariance XᴴX, sketched from the smaller side.  Before:
  a crash.  Measured vs exact PR: 225×64 tile 4.8%, 1000×300 rank-40 0.4%
  (sketch rank exactly 40), complex 400×120 2.8% (probes = 128).
- **`gram=True`**: a ready PSD Gram/covariance C reads (Tr C)²/Tr C² through the
  quadratic forms gᵢᵀCgⱼ.  The default (operator) reading of the same C is the
  participation ratio of C² — 18.4 instead of 36.7 on the tile case; with
  `gram=True` 34.9.  `mp_rank(X)` and `mp_rank(XᴴX, gram=True)` agree to 1e-10.
- Square operators: unchanged (same draws, same formula).
- Tests: seven named `mp_rank` tests in `tests/test_cost_dials.py` (tall & wide,
  complex, Gram ⇔ data matrix, decaying spectra vs analytic Φ₁, exact low-rank
  sketch, callable / square back-compat, rank-one & zero edge cases).  The 4.0
  test file was split into subject files (`test_block_krylov`, `test_brown`,
  `test_defect_instruments`, `test_cloud_certificate`, `test_free_probability`,
  `test_wkernel`, `test_linear_lifts`, `test_spectrum_closure`, `test_thermal`,
  `test_cost_dials`); `test_rie_clean_github_issue_2` →
  `test_rie_clean_isolated_outlier_preserved`.

## [4.0.0] — 2026-11-30
Speed, new instruments, honest re-baselines.  **263 tests green** — the full
suite (new tests in subject files — `test_block_krylov`, `test_free_probability`, `test_cost_dials`, … — each against dense / analytic
ground truth).  Gallery ratchet (`.audit/`, restored from a backup) run on a second machine, 3.2.0 vs 4.0:
all 63/64 stands rc=0; 36 identical, 11 timing-only; of 16 to review — 9 timing columns or
~1e-15 rounding, 5 intended (shock_time bisection t_c 0.88→0.87, RIE, more accurate track /
wkernel stands), 2 pre-existing non-determinism (`edge_weight_recovery` scipy FD baseline
varies run to run on 3.2.0 itself; `inverse_spectral` regularized column moves under 1e-15
noise). Convergence gate: 4/4 certificates, 0 new discarded solver flags (same 4 as 3.2.0).
New stand `examples/v4_showcase.py` — 12 head-to-head acts (each 4.0 instrument
vs the classical read), every number computed at run time.

### Faster (same numbers)
- `grad_trace` rides one block Krylov chain (4.7×); `apply(A, f, V)` accepts an
  (N, p) block (3.5× vs a loop); batched Gauss rules in `of`.
- `free_cumulants` 450×, `moments_from_cumulants` 115× (convolution powers);
  `wkernel.wkernel` 20× (block products).
- `brown`: one complex matvec + one rmatvec per realified application (2× fewer
  operator calls); batched SVD in `log_potential(exact=True)` and dense
  `defect.pseudospectrum`; `hard_points` warm-started CG on one probe set.
- `brown._free_add_dos`: plain steps, ½-damping only on stall — the
  non-convergence warnings of `brown_boxplus` are gone (fixed point now converged).
- `thermal.correlator`: one Lanczos basis per vector for the whole time grid,
  taken **only if** the a-posteriori Krylov error is < 1e-12 at every t, else the
  previous stepping path.  L = 8, t ≤ 5 (51 points): **10.9 → 0.16 s**, agreement
  8e-15; at t ≤ 20 the k = 64 basis fails the check and the stepping path runs.
- `Spectral.of`: block-Lanczos threshold lowered N ≥ 1000 → **N ≥ 120** after
  measurement — block 1.4–2.9× faster than the loop at N = 120…1000, 3–8× at
  N = 2000 (α within ~1e-14).  `beta_from(robust=True)` uses one block matvec.
- `brown_boxplus`: converged points are frozen + even symmetry (half grid,
  reflected): **8.60 → 4.12 s**, S within 2.4e-14.

### Fixed
- **`free.rie_clean` default is now the leave-one-out RIE** (GitHub #2): bulk-unit
  η (exactly scale-covariant) and the self-term re-admitted by local density,
  w = (Im G_loo)²/((Im G_loo)² + ¼). The 3×3 array case [83.6, 257.6, 55675.3],
  q = 1/12 keeps its spike (0.008 → 55647); on 84 held-out Wisharts mean
  Frobenius to the oracle 62.0 → 6.2 and the bulk is better than 3.x in 77/84.
  `loo=False` reproduces 3.x. N < 30 warns; PSD output clipped to [0, max λ].
- `lift.koopman` keeps complex snapshots (was a float cast dropping the phase).
- `wkernel.track` matches modes bijectively (Hungarian) and is deterministic
  (fixed ARPACK start vector, then warm start).
- `cloud`: exact conjugate pairs for real operators.
- `lift.cauchy` with an array z: when `len(z)` equalled the number of nodes it
  **silently** returned one wrong scalar; otherwise it crashed.  Fixed, tested.

### Added
- `Cloud.residuals` / `Cloud.certify(tol)` — free Arnoldi residuals (proves
  ε-pseudospectral membership, not eigenvalue proximity).
- `flow.shock_time(caustic=True)` — exact gap-closing time (Biane); the
  default fill read is now bracket + bisection (re-baselined pin 0.87588…).
- `free.rie_clean(loo=True)`, `free.order_matrix`, `cost.weyl_exponent`,
  `cost.mp_rank`, `defect.defect_phase`, `lift.koopman(affine=True)`,
  `lift.shadow_rom`, `wkernel.hessian`, `from_measure(ref_measure=)`,
  `local_density` on a block with `typical=True`.
- `beta_spectrum/beta_from(ref=(λ_D1, λ_D2))` — the shape residual of the larger
  reference, attenuated by the decay γ measured between D₁ and D₂; TFIM
  0.542 → 0.328%, 2D tight binding 2.61 → 0.83% (N = 1024).  The 2.5 in γ was
  tuned on those four systems; held out on 10 others: 9 wins, 1 tie, 0 losses.
- `defect.hard_points(E=None | "auto")` — `None`: blind moment-invariant read
  (one block matvec + two edge solves per k, no CG; sees many-body reshaping,
  barely a single gap closing); `"auto"`: resolvent scan at the barycentre Tr H/N
  (assumes the closing is at the band centre).

### API seams (no breaking change)
- `__all__` in every module (8 had none; `spectral` gained `synthesize`,
  `grad_trace`) — a test checks every listed name exists and every public
  function is listed, across 14 modules.
- `Spectral.capabilities` (+ `has_matvec`, `has_error_bars`, `is_certifiable`)
  and `repr` show what an instance can do — `of()` vs `kpm`/`zoom` vs a
  hand-built measure; `boxplus(as_spectral=True)` keeps `N`.
- `Spectral(nodes, weights)` without `N`: `repr` no longer raises `TypeError`,
  `trace` raises a clear `ValueError`; complex nodes are refused (pointing to
  `resona.cloud`) instead of silently dropping the imaginary part.
- `with_err=True` on `s.cauchy`, `s.r`, `s.s` (per-probe scatter, value
  unchanged) and on `free.freeness_defect` / `free.cross_moment`.
- New gallery stands: `examples/v4_showcase.py` (12 acts comparing `resona 4.0`
  primitives against analytic truth and textbook baselines) and
  `examples/quantum/golden_quantum_scars.py` (Rydberg PXP Lucas momentum sectors
  $E^2 \in \{1, 3, 7\}$, $L=18$ $\dim=5778$ matrix-free Néel scar revivals, and
  Hofstadter/Harper edges $1+\sqrt{3}, \varphi^2$ at golden fluxes $\Phi=2/3, 3/5$).

## [3.2.0] — 2026-06-26
Correctness-hardening batch — a full adversarial audit of all 17 modules, every
claim reproduced against dense/analytic ground truth, then fixed in one pass.
**215 tests green** (was 159; +56 regression tests, one per fixed bug), 4/4 absolute
certificates pass, 0 new discarded solver flags, gallery 722→728 s (flat, noise).
Two API contracts change — the library has no external users, so the correct shape
wins over compatibility.  See `AUDIT_VERIFIED_2026-06-26.md` for the full triage
(every "critical" claim marked REAL / PARTIAL / FALSE with its repro).

### Fixed — silently-wrong numbers (these correct previously-confident garbage)
- **`defect.richardson_limit`** — the Romberg ratio carried a spurious `*col` in the
  exponent (`(n_k/n_{k-col})**(p0*col)` → `**p0`), over-extrapolating every column
  past the first.  `grand_tour` Richardson-to-π: **2.8e-05 → 4.4e-16**;
  `defect_spectroscopy` three-read rel-err: **4.23e-05 → 1.64e-06**.
- **`apply` complex `f` on a real-symmetric A** — the real-Lanczos branch cast
  `f(θ)` to float, silently dropping the imaginary part of e.g. `e^{-iHt}`.  Now keeps
  complex: matches `scipy.linalg.expm(-iA)·v` to **~1e-7**.
- **`defect.defect_jump`** — same gratuitous `float()` cast dropped the imaginary
  part of a complex defect; preserved now.  `richardson_limit` likewise no longer
  crashes on a complex value sequence.
- **`thermal.correlator`** — the uniform fast-path stepped from the unevolved β-state,
  returning `C(t − t₀)` when the time grid started at `t₀≠0`.  Now pre-evolves to
  `ts[0]`; fast and slow branches agree with `expm` to **<1e-8** on a t₀=2.0 grid.
- **`lift.s_transform`** — the bisection bracket `hi = 1/λmax − 1e-12` inverted once
  `1/λmax ≤ 1e-12`, returning an exactly-2× wrong S-transform above λmax≈1e12.
  Bracket now hugs the pole relatively + a residual check; correct at λmax≈1e13.
- **`brown` mass** — the "inside-the-box" mass was integrated from the clipped
  (≥0) density, inflating it under SLQ noise.  Now integrates the signed `mu_raw`:
  Ginibre N=60 exact path **1.0768 → 1.0003** (true 1.0), matrix-free **1.0043 → 0.9956**.
- **`cost.rmt_class`** — index `len(s)//4 − 1` went to −1 on ≤4-value spectra, wrapping
  to `s[-1]` and **always** reporting GSE; clamped + a `<5`-value "undetermined" guard.
- **`cloud_flow.exceptional_point`** — golden-section refinement matched eigenvalues
  against the stale start pair, not the continued pair (the dead `cur = last` was the
  abandoned fix).  Now threads the continued pair: on a 4×4 with a real EP the refined
  `rig_min` drops **0.31 → 3.5e-7** instead of returning a worse-than-coarse result.
- **`solve.rayleigh_polish`** — the matrix-free path used MINRES (symmetric-only) on
  any operator; new `symmetric=False` routes to `lgmres` (flag captured), so a
  non-symmetric A polishes to a true eigenvalue instead of silent garbage.

### Fixed — bad input now errors instead of returning NaN / crashing opaquely
Reachable guards (the normal path is untouched): `k≥1` in `of`/`apply`/`local_spectrum`;
near-zero probe vector; `zoom` on an empty window; `richardson(p>0)`, `generator_read(t>0)`,
`defect` shape-match, `thermal.expect(probes>0)`, `brown_measure` grid ≥3/axis,
`lift_rank` zero/short signal, `level_spacing_ratio`/`rmt_class` min length; `thermal.state`
floors the partition weight (no large-β underflow); `repr` of an empty `Spectral`; `wkernel.track`
falls back to dense `eigh` when `k≥N` (was a hard ARPACK crash); `cloud_flow` matrix-free
routes N<3 to dense (ARPACK shift-invert needs `k<N−1`).

### Added — honest non-convergence diagnostics
`subordination.pastur` and `brown._free_add_dos` now track the fixed-point residual and
`warnings.warn` when it stalls (near hard edges / the σ→0 ridge) — previously silent;
converged results are bit-identical.  `trace(log)` on non-positive nodes and
`rie_clean_additive` driving a spectrum negative also warn.

### Changed — performance & internals
- **`lift.r_transform`/`s_transform`** bisection 110→55 iterations (float64 is already
  below eps by 55): **2× fewer iterations, bit-identical** result (r_transform 0.0 diff,
  s_transform 1 ulp).
- **`zoom`** no longer carries the filtered tridiagonals, so `trace_certified` correctly
  refuses a non-unit-mass zoom measure instead of returning a degenerate bracket.
- **`effective_rank(with_err=True)`** now includes the deflate-atom contribution in the
  per-probe scatter (unbiased error bars when `deflate>0`; `deflate=0` unchanged).
- **Type annotations** across all 14 touched modules (`from __future__ import annotations`;
  runtime no-ops) — coverage was weak.

### Changed — API contracts (BREAKING; no external users)
- **`resona.brown`** — a black-box matvec can't yield its own adjoint, so a non-dense
  operator now **requires** `rmatvec=A*·x`, or an explicit `assume_self_adjoint=True`.
  Previously it silently assumed self-adjointness and built the wrong `(A−z)*(A−z)` for
  any non-normal operator.  Dense-matrix inputs are unaffected (they derive the adjoint).
- **`resona.lift.carleman_scalar`** — the basis is augmented from `(x¹…x^order)` to
  `(x⁰…x^order)` so the polynomial's constant term `c₀` is no longer dropped from `ẋ₁`.
  The matrix is now `(order+1)²` and `x` reads at index 1 (was 0).

## [3.1.2] — 2026-06-20
Docs catch up to 3.0/3.1, plus two data-science stands.  No library API change.
- **New `COOKBOOK.md`** — 13 task→primitive→snippet recipes, organized by the five
  verbs (read / move / trust / compose) across both corners, every number quoted
  from a run: Hessian spectrum, effective DoF, Brown measure, exceptional-point
  locator, matrix-free κ_W, RMT class, departure-from-normality, certified log-det,
  spectrum-from-two-moments.
- **New stands** `examples/data/hessian_spectrum.py` (loss-landscape curvature:
  effective_rank 15.8 vs dense 15.1, flat/sharp count 587/12, scale to d=20k) and
  `examples/data/effective_dof.py` (effective degrees of freedom, rel-err 0.9–1.6%,
  scale to n=50k).  Both verified against dense ground truth.
- **Docs** — README feature table, COMPLEXITY, API_REVIEW (non-Hermitian corner now
  CLOSED), THEORY (W⊥Φ watershed + hermitization), examples index, and NOVELTY
  (matrix-free non-Hermitian closure recorded with a calibrated our-vs-classical
  boundary; Brown measure / biorthogonal theory / RMT classes credited as classical).
  LICENSE gains an attribution pointer to NOVELTY.md.

## [3.1.1] — 2026-06-20
Bugfix — `resona.brown` used `np.trapz`, which numpy 2.0 removed (renamed to
`np.trapezoid`), breaking `brown_boxplus` on numpy ≥ 2.0 (the 3.1.0 CI failed on
Python 3.12).  Use a version-safe `_trapz = getattr(np, "trapezoid", np.trapz)`.
140 tests green on numpy 2.2.

## [3.1.0] — 2026-06-20
Close the non-Hermitian corner — `cloud` gains MOVE and COMPOSE.  Until now the
non-self-adjoint side had only READ (the Ritz `cloud`) and TRUST (`sigma_min`,
`pseudospectrum`, `normality`); the spectral-flow (∂_k) and free-convolution verbs
were Hermitian-only.  Both are now closed, matrix-free, verified against dense
ground truth in the complex plane.  140 tests green.

- **MOVE — `resona.cloud_flow`** (the non-Hermitian spectral Jacobian).  Biorthogonal
  Hellmann–Feynman:  ∂λ_i/∂k_j = (u_i* B_j v_i)/(u_i* v_i)  with left AND right
  eigenvectors (reduces to `wkernel` for Hermitian A).
  - `cloud_wkernel` vs dense finite-difference on a non-normal family: **8.3e-9**.
  - `cloud_track` follows a complex eigenvalue along a path, == dense `eig` continuation.
  - `exceptional_point` / phase rigidity: |u* v| → 0 LOCATES an EP matrix-free; at the
    EP ∂λ diverges like ε^{-1/2} (the feature) — demo `[[0,1],[k,0]]`, min|u*v|=6.3e-5.
- **COMPOSE / plane-READ — `resona.brown`** (the Brown measure via Hermitization).
  S(z)=(1/2N)Tr log((A−z)*(A−z)) (matrix-free SLQ log-det), μ_A=(1/2π)Δ_z S.
  - `brown_measure` reproduces the **circular law** for a Ginibre operator: mass-in-disk
    0.97, interior density **0.318 = 1/π**; matrix-free S(z) matches dense to <0.05.
  - `brown_boxplus` — the Brown measure of a *-FREE sum A⊞B, via the per-z free
    convolution of the two hermitized singular measures.  Tuned with atom-binning
    (800→80, ~19× per point) + a dense-SVD path: **19 s** on a 19×19 grid (was a
    timeout), with **97 % of eig(A+B) inside the predicted support**.

## [3.0.1] — 2026-06-19
Example-revision epic — bring every gallery stand up to the v3 spirit (use the
primitives, not hand-rolled numpy), give the new 3.0 reads live showcases, and a
bugfix to the 3.0.0 flagship.  Library source UNCHANGED (examples only); 126 tests
green; all 56 stands rc=0; numbers below printed by their stands.

- **BUGFIX** — `examples/spectral_phenomena/matrix_free_kernel.py` (the 3.0.0
  flagship) lacked the `sys.path` bootstrap, so it ran only with PYTHONPATH set and
  failed in the gallery / for any user running it directly.  Fixed; rc=0 standalone.
- **Use the primitive** — `edge_weight_recovery` & `inverse_graph_design`: the
  hand-rolled Gauss-Newton normal equations → `wkernel.design` (SVD form).  Spectral
  error 2.59e-5 → **5.13e-16** (edge), 1.26e-2 → 1.13e-2 (design), equal wall-time.
  `phase_transition`: hand-rolled Φ_η → `defect.hard_points` (bit-identical, cleaner
  monotone profile, CG flag now checked).
- **Live v3 showcases (additive)** — `nonnormal_convergence` & `lorenz_control` +
  `defect.normality`; `integrability_detector`, `tracy_widom_edge`, `zeta_ascent` +
  `cost.rmt_class` (zeta: GUE in 17/20 windows); `shor_wall` + `cost.is_extractable`;
  `dequantize` + `effective_rank` (Φ₁=3.28); `kepler_spectrum` + robust Hutchinson trace.
- **Speed, metrics identical** — `killer_tasks` truth eigvalsh→eigsh **548×**;
  `free_convolution_flow`, `grand_tour`, `spike_detection`; `hubbard_mott` 177→81 s.
- **Cleanup** — `ternary`/`boolean_carleman` use `lift.carleman_gf`'s closure (−43
  lines dead code); `impossible_structures` fully matrix-free; `spectral_sort` &
  `riemann_prime_wave` narrative corrections.
- **New stands** — `rmt_universality` (all four Dyson classes via `cost.rmt_class`)
  and `spectrum_that_lies` (`defect.normality`/`sigma_min`/`pseudospectrum`/`cloud`
  on a strongly non-normal operator).

## [3.0.0] — 2026-06-19
Matrix-free epic — kill resona's last dense O(N³), add three matrix-free spectral
reads.  All additions are OPT-IN (the old defaults are bit-for-bit unchanged: the
gallery diffs IDENTICAL against pre-epic `main` save timing/RNG columns; 126 tests
green; absolute-arm certificates 4/4).  Numbers below are printed by the stand
`examples/spectral_phenomena/matrix_free_kernel.py` and asserted in `tests/test_theory.py`.

- **The cube-killer — `wkernel.kappa_w(modes=k)` / `track(modes=k)`.**  κ_W and the
  spectral flow only need the eigenvectors of the modes you track.  `modes=k` routes
  the block to shift-invert Lanczos (`eigsh`) instead of a full `eigh` — matrix-free
  (only matvecs / sparse solves), O(N·k) instead of O(N³) for sparse/structured A.
  - `kappa_w(modes=6)` vs dense κ_W on the same block: **rel.err ~1e-10**, speedup
    **9.9× (N=800) → 114.7× (N=3000)**, growing as N³ (dense 18.2 s vs 0.16 s at N=3000).
  - `track(modes=4)` vs dense `track` (same method): **max|Δλ| = 2.8e-15** (identical);
    a `guard` warns when a tracked mode is about to leave the selected block.
  - `modes='all'` (default) is the unchanged dense path (`kf == ka`, verified).
- **`defect.normality`** — departure-from-normality energy ‖[A,A*]‖²_F, matrix-free
  Hutchinson with **Rademacher probes + median-of-means** (the diagonal of [A,A*]ᵀ[A,A*]
  is captured with zero variance).  Dense random N=400: **rel.err 0.06%** (a Gaussian-probe
  seed that read 49.8% off); **= 0 exactly** for normal (Hermitian/symmetric) operators.
- **`defect.hard_points`** — matrix-free avoided-crossing / exceptional-point locator.
  Φ_η(k)=(η/π)²Tr[B R B R], R=((H(k)−E)²+η²)⁻¹ via Hutchinson + CG (no eig) spikes where
  the gap closes: **argmax_k Φ_η = the avoided crossing (k=0)**, verified against the true
  min-gap.  CG convergence flags are captured and a warning is raised on non-convergence.
- **`cost.rmt_class`** — random-matrix universality class (Poisson/GOE/GUE/GSE) from the
  rigidity meter R4 = ω₄(sorted unfolded spacings); the companion to `level_spacing_ratio`.
  Strict rigidity ordering **Poisson +0.207 > GOE +0.046 > GUE −0.064** (ensemble-averaged).
- **`beta.beta_from(robust=True)`** — optional Rademacher–Hutchinson moments for the Beta-law
  spectrum reconstruction; a GOE seed whose SLQ-quadrature moments read **5.84% off drops to
  0.41%**.  Default (`robust=False`) reproduces `s.levels()` exactly.

## [2.0.1] — 2026-06-13
Bugfix — `examples/quantum/phase_transition.py` had TWO stacked bugs that the
gallery ratchet could not see (it diffs output *stability*, not *correctness*).
Both confirmed against dense exact and the free-fermion analytic TFIM ground
energy; found by an independent multi-agent correctness audit + dense arbitration.
- **Root bug — the Hamiltonian was built wrong.**  `build_tfim_parts` used
  `rows = np.repeat(states, n)`, which is **misaligned** with the bit-major
  `cols = concatenate([states ^ (1<<i) ...])`, so the −ΣXᵢ flip operator (and
  hence H) was **non-symmetric and incorrect** (`allclose(H,Hᵀ)=False`).  resona's
  Hermitian Lanczos then returned a wrong E₀ (−14.31 vs true −15.32).  **Fix**:
  `rows = np.tile(states, n)`.  H is now symmetric and its ground energy matches
  the free-fermion exact value to 1e-14 (n=12,h=1: −15.3226), and resona's
  matrix-free E₀ matches dense `eigvalsh` to 1e-14.
- **Solver bug — the resolvent never converged.**  Φ_η solved `((H−E₀)²+η²)⁻¹`
  with plain CG on the SQUARED operator (condition κ²): `info=5000` every call,
  returning garbage (‖Rz−exact‖/‖·‖ ≈ 16–40).  **Fix**: factor
  `R = ((H−E₀)−iη)⁻¹·((H−E₀)+iη)⁻¹` — two complex-shifted `bicgstab` solves
  (condition κ), `info=0`, ‖Rz−exact‖/‖·‖ ≈ 1e-5.  **48× faster** (191s → 4.0s).
- With both fixes the susceptibility now matches the dense-exact `Tr[B R B R]`
  curve (up to Hutchinson noise) — it rises through the transition and plateaus,
  and `LOCATED ✓` is now a real detection, not a heuristic landing on garbage.
  Baseline snapshot re-ratified; 117 tests green.
- **Ratchet note**: this exposed that the gallery ratchet guards output
  *stability* but not *physical correctness*, and that ~15 stochastic stands ship
  without a fixed RNG seed (so they can't be reproducibly verified).  Follow-ups:
  dense/analytic certificate anchors for the numeric stands, and seeded RNG.

## [2.0.0] — 2026-06-13
EPIC3 Phase 5 — THE BREAK (owner-approved).  The deprecation cycle closes:
old names removed, one consolidation, zero math changes.
- **Removed**: `trace(certified=True)` (→ `trace_certified`),
  `defect.spectroscopy` (→ `defect_barycentres`), `cost.phi1`
  (→ `effective_rank`), `shock_time`'s grid/threshold knobs (now internal;
  dials: `t_max`, `eta`).  See MIGRATION.md — every removal has a 1.4+ name
  that has been live since 2026-06-12.
- **The Lanczos consolidation**: `apply`'s two inline Hermitian Krylov loops
  and `_lanczos`/`_lanczos_herm` now share ONE `_lanczos_core` (callers own
  the start-vector normalization, which keeps every call site bit-identical
  to its pre-merge loop).  Parity certificate: the full example gallery
  diffs clean against the 1.5 baseline (timing lines only).
- CI fix: the version test now asserts `__version__` == pyproject (the real
  invariant) instead of a hardcoded literal that broke on every release.
- Gallery and tests migrated to the 2.0 names; 117 tests.

## [1.5.0] — 2026-06-12
EPIC3 Phase 3 "the doors" — three interop/capability sockets, no new math
surface beyond them, boundary contract intact.
- **`resona.grad_trace`** — DIFFERENTIABLE spectral reads: ∂/∂θ_j Tr f(A(θ))
  = Tr(f′(A)·∂A/∂θ_j), Hutchinson probes SHARED across all parameters (one
  Krylov chain per probe + one matvec per parameter).  `with_err=True` gives
  the per-component probe scatter.  Verified against dense ground truth
  (log-det gradient Tr(A⁻¹B); multi-parameter sharpness 2·Tr(AB_j)).  This
  is the socket that makes spectral regularizers trainable.
- **The interop shim**: everywhere a matvec is taken — `of`, `apply`,
  `quadform`, `local_spectrum`/`local_density`, `cloud`, `grad_trace` — a
  scipy `LinearOperator`, sparse matrix, or dense array now works directly,
  with N read off `.shape` (`resona.of(L)`).  Bare callables are untouched
  bit-identically; shape/N contradictions raise.
- **`defect.generator_read_converged`** — the Richardson line, written:
  three resolutions → two independent generator reads → (extrapolated G,
  rel_dev convergence certificate); measured in tests: the extrapolated
  read beats the plain one with rel_dev < 0.2 as the gate.
- 117 tests; full-gallery ratchet: zero metric diffs (additive only).

## [1.4.0] — 2026-06-12
EPIC3 "the deprecation release" — honesty completion, zero breaks (every old
name still works; removals happen in 2.0 only).  See MIGRATION.md.
- **EPISTEMIC PARITY** — the 2.0 north star lands early: every stochastic
  read now offers its scatter.  `density(xs, with_err=True)`,
  `cumulants(order, with_err=True)` (nonlinearity propagated by per-probe
  recomputation, not linearization), `extreme(with_err=True)` (a
  reproducibility bar, stated as such), `wkernel.kappa_w(..., full=True)`
  (the whole per-direction distribution — curvature anisotropy).
- **The trace split**: `s.trace_certified(f, support=)` — one name per
  return shape; `trace(certified=True)` keeps working through 1.x.
- **`defect.defect_barycentres`** — the honest canonical name
  (`spectroscopy` promised a spectrum it does not deliver; it remains as a
  legacy alias until 2.0).
- **`resona.synthesize`** — the discoverable verb for `from_measure`
  (operator construction; both names stay).
- **`lift.r_inverse` / `lift.s_inverse`** — the missing duals of the R/S
  transforms for spectral design: monotone-window check + bisection to
  machine tightness (round-trip < 1e-10 in tests).
- **The measured retrofits** (EPIC3 Phase 0/1 — every delta measured in a
  scratch BEFORE the gallery; falsified predictions recorded in
  .audit/EPIC3_phase0.md): Chern marker via a precomputed Jackson/Chebyshev
  projector (C = +0.985 at L=20 in seconds; 7× faster at L=12);
  Heisenberg thermodynamics by deflating −H (ground states become exact
  atoms: max Z err 19.4% → 0.09% at L=8, 16.3% → 0.67% at L=12); GP log-det
  deflate=64 (0.84% → 0.53%); Koopman VdP at 4× data (|Δf| = 3e-4, finer
  than the FFT reference's own 1e-3 bin).
- **Persona landing pages** (docs/personas/): five half-page doors — quants,
  physicists, ML, dynamics, numerical analysts — each mapping the persona's
  first five tasks to five verified calls.
- 108 tests; full-gallery ratchet: only the four retrofitted stands moved,
  all by improvement; default paths bit-identical.

## [1.3.0] — 2026-06-12
EPIC2 "the defect listens back" — every port stress-tested in the source
corpus FIRST (FA/revise_stress/STRESS_REPORT.md: 4 of 5 gold survived; the
fifth was demoted by its own table and NOT shipped).  Boundary contract held:
+5 callables, +0 modules, no god-methods.
- **defect.generator_read** — the solver's defect IS the Koopman generator
  (BE: D_n = (t²/4n)·A²e^{−tA}u₀, O(n⁻²) exact incl. defective Grcar κ=∞);
  Crank–Nicolson refused with the measured O(1) deviation.
- **defect.spectroscopy** — per-band barycentre of the defect power (BDS):
  35/35 PDE suite reproduced THROUGH the library function; stable at 5%
  snapshot noise where the classical ratio estimator dies at 1e-5.
- **wkernel.track** — crossing-safe spectral-flow integration (exact at a
  crossing where sorted eigenvalues break by O(1); ≥100× frozen-W);
  **wkernel.kappa_w** — the trust-region dial, documented by its negative
  result first (accuracy ρ=0.93; cost ρ≈0.05 — NOT a difficulty oracle).
- **subordination.contraction** — |T′| of the Pastur fixed point: the
  edge-of-chaos read as a pure observable (the critical-window caveat from
  the stress campaign is in the docstring).
- **THE API BEAUTY PASS** (API_REVIEW.md): three persona reviews + taxonomy
  audit; newcomer guessed 8/10 calls blind.  14 polish items applied (leaked
  imports unlisted, trace certified+with_err guard, effective_rank with_err,
  rie_clean/zoom/track domain guards, honest docstring reframes); 9 written
  up for 2.0, not applied; 9 examined and kept.
- Stand: examples/defect_spectroscopy.py (generator to 4.2e-5
  Richardson-checked; the noise table live).
- 96 tests; the ratchet stayed clean throughout.

## [1.2.0] — 2026-06-12
The epic (see EPIC.md) — three contracts held throughout: zero new
top-level verbs, the metric ratchet (full-gallery diff at every phase, zero
regressions), pre-registered honest limits.
- **Certificates**: `s.trace(f, certified=True, support=)` → Gauss–Radau
  brackets of the k-truncation (Golub–Meurant); `resona.quadform(...,
  certified=True)` — quadratic forms with UNCONDITIONAL brackets (GP
  posterior variance with a proof; width 1.5e-1 → 3.8e-4 as k = 8 → 24).
- **`s.zoom(a, b)`** — Chebyshev spectrum slicing: interior eigenvalues with
  no dense seed (4e-16 of the span after polish).
- **`of(deflate=K)`** — Hutch++ at the measure level: exact top-K atoms +
  complement probes; variance −63× (Tr A²), −724× (Tr eᴬ), honest ~1× on log.
- **`of(engine="kpm")`** — Chebyshev/Jackson harvest, no reorthogonalization;
  2.7× at k=256, same `Spectral` out; no certificates (smoothed measure).
- **Invisible GPU**: array-API dispatch in the Krylov cores — torch/cupy
  matvecs run on-device with zero new API; numpy path bit-identical.
- **`resona.cloud`** — the honest non-Hermitian sibling (Arnoldi+DGKS;
  `abscissa()` reads the NUMERICAL abscissa — the transient-growth dial).
- **`lift.koopman`** — data → the Koopman/DMD propagator's action (one SVD).
- **`resona.thermal`** — typicality: ⟨O⟩_β, C(t), S(ω); incremental stepping
  (O(T) evolutions; 29m48s → 2m30s on the L=13 stand).
- **`apply`** gains the complex-Hermitian Lanczos path (vs expm to 1e-9).
- Jaw gallery: `chern_from_noise` (a topological INTEGER from Krylov chains;
  trivial phase 0.0000 exact), `isospectral_drums` (Kac executable),
  `koopman_dynamics` (odd-harmonic ladder to 7e-4 vs FFT; the chaos wall),
  `thermal_response`, `certified_logdet`.
- Honest parking: the SLQ-measure spectral form factor failed its honesty
  probe (corr 0.45) and was NOT shipped — recorded in EPIC.md.
- 75 tests; CI gallery smoke; CHANGELOG started.

## [1.1.1] — 2026-06-12
- Fix: the 1.1.0 wheel shipped with a stale `__version__ = "1.0.0"` string
  (a disk-full shell interruption skipped one sed; PyPI files are immutable,
  hence the post-release).  Metadata and string now agree.

## [1.1.0] — 2026-06-12
- `of()` / `local_spectrum` probe **complex Hermitian** operators natively
  (complex Gaussian probes, complex Lanczos; the Jacobi tridiagonal and the
  whole read side stay real).  Auto-detected; the real path is bit-untouched.
- `trace` / `moment` gain `with_err=True` → (value, stderr) from the scatter
  of the independent probes — error bars at zero extra matvecs.
- `free.rie_clean` / `free.rie_clean_additive` — free deconvolution
  (Ledoit–Péché / Bun–Bouchaud–Potters RIE): un-add Marchenko–Pastur or
  semicircle noise at the eigenvalue level.  Measured: 1.81× closer to the
  true covariance, 95% of the oracle; the min-variance portfolio's risk
  self-deception drops 4.15× → 0.94× (`examples/covariance_cleaning.py`).
- GitHub Actions CI (py3.10 / py3.12).
- Gallery: `science/hilbert_polya.py` (the zeta-zero operator: realized to
  2.8e-13, Weyl law corr 0.9996, β-fluctuations 1.42× smoother than GUE
  controls), `science/zeta_ascent.py` (Odlyzko tables: ⟨r⟩ = 0.6000 at zero
  #10^12; the rigidity excess decays 1.42× → 1.06× up the critical line).
- `theory/zeta_saturation.py`: the Berry saturation law measured —
  L_sat ≈ ln(t/2π) over eighteen decades of height (0.91/0.96/0.97 at the
  10% criterion), plateau follows (1/π²)·ln ln t to ±0.02.

## [1.0.0] — 2026-06-12
- The journey docs: README with three doors (plain hook / theorem dictionary /
  cookbook), `docs/tour.md` (ten stops, plain words → one-line theorem →
  runnable code, all snippets executed with warnings-as-errors), hero banner
  + metro-map SVG.
- `examples/spectral_phenomena/operator_synthesis.py`: design a measure
  (bands, ⊞, flow), realize a local tridiagonal matvec — eigenvalues match
  the order to 5.6e-15; gap closed live via the free-heat knob.
- README images/door links absolute so the PyPI page renders the journey.

## [0.4.0] — 2026-06-12
- **The Spectral hub**: `boxplus` (+ `as_spectral` via Golub–Welsch),
  `cauchy`, `r`/`s` (+ full-name aliases), `cumulants`, `flow`, `shock_time`,
  `levels`, `condition` (a LOWER bound; `polish=True` refines edges) — all
  reading off the one object.  `apply`-name collision resolved
  (method `reprobe`, `apply` kept as alias).
- **Speed, accuracy bit-preserved** (full-gallery baseline diff): block-probe
  Lanczos (BLAS-3, auto-verified, 2.6× dense / 1.4× sparse), vectorized
  Pastur grid (`shock_time` 31 s → 2.2 s), broadcast `density` (75×),
  vectorized-bisection R/S transforms (~4×, tighter than brentq).
- **Ported from the spectral_hardness program** (verified): `solve`
  (`catastrophe_solve` — cluster order q auto-detected, spends exactly
  q×target digits; `rayleigh_polish`), `defect.pseudospectrum_radius` /
  `sigma_min` (the ε^{1/q} bloom law, dense + matrix-free),
  `lift.conserved_charge`, `cost.level_spacing_ratio`.
- Gallery: 21 stands densified onto the hub with zero metric drift (the only
  changed numbers were improvements: machine-zero rate 99% → 100%);
  `nonnormal_convergence.py`, `integrability_detector.py` added.
- 28 → 47 tests; `pip install resona` (first PyPI release).

## [0.1.0 – 0.3.0] — 2026-06-10 (pre-PyPI)
The research program condensed into a library: `Spectral.of` (SLQ), compose
(`+`, `@`), read (`trace`/`density`/`extreme`/`moment`), `apply` (f(A)·v),
`local_spectrum`/`local_density`, inverses (`from_measure`, `from_eigenbasis`),
theory modules (`wkernel`, `lift`, `beta`, `defect`, `free`, `subordination`,
`cost`, `flow`), the examples gallery, THEORY/NOVELTY/FRONTIER/COMPLEXITY.

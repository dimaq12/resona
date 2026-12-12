# resona: computational complexity, accelerators, and devices

This reference summarizes the asymptotic operator-application count, host and device arithmetic cost, working memory, and matrix-free status of every public routine across the seven subsystems of `resona`.

Throughout the tables below:
- `N` (or `m, n` with `d = min(m, n)`, `D = max(m, n)`) is the ambient vector or matrix dimension.
- `C` is the cost of a single matrix-vector product `v -> A @ v` (`O(nnz)` for sparse operators, `O(N log N)` for FFT stencils, `O(N^2)` for dense arrays).
- `k` is the Krylov subspace depth (`krylov_dim`, typically `32` to `96`), and `p` is the number of stochastic probes (`probes`, typically `4` to `32`).
- In the **Matrix-free** column, `yes` means the routine touches `A` exclusively through `matvec` (and `rmatvec` where noted); `measure` means it operates purely on a compressed spectral measure `(nodes, weights)` already harvested matrix-free; `dense` means it requires explicit matrix entries.

---

## 1. `resona.operator`

Forward spectroscopy scales with `p * k` operator applications rather than `O(N^3)` factorization. When an operator maps `(N, p)` blocks at once (`A @ V`), `probe`, `grad_trace`, and block `local_density` advance all probes in a single `BLAS`-3 call per step.

| Routine | Time / matvec cost | Memory | Matrix-free | Notes |
|---------|--------------------|--------|-------------|-------|
| `probe(A, n, hermitian=True)` | `O(p * k * C + p * k^2 * N)` | `O(k * N)` per chunk (capped at 1 GiB) | yes | Stochastic Lanczos quadrature (`SLQ`) with full reorthogonalization; `certify=True` adds one `k`-step Lanczos audit (`KrylovCert`) holding one basis of `O(k * N)` on the operator's own device (6.0.1: the second `(N, k)` buffer of the images is gone — the residual is accumulated column by column). For strictly `O(N)` memory pass `certify=False` together with `reorth=False` or `engine="kpm"`. |
| `probe(..., reorth=False)` | `O(p * k * C + p * k^2)` | `O(p * N)` | yes | Bare three-term recurrence; drops `O(N * k^2)` orthogonalization and coalesces duplicate Ritz copies (not Gauss-Radau certifiable). |
| `probe(..., deflate=K)` | `SLQ` + `O((K + 16) * C)` | `O((K + k) * N)` | yes | Hutch++ at the measure level: captures top-`K` eigenpairs exactly and projects probes onto the orthogonal complement. |
| `probe(..., engine='kpm')` | `O(4 * p * k * C)` | `O(p * N)` | yes | Jackson-damped Chebyshev moments (`4k` moments, zero reorthogonalization); smooths sharp band edges by `~span / (4k)`. |
| `probe(A, n, hermitian=False)` | `O(p * k * C + p * k^2 * N + p * k^3)` | `O(k * N)` | yes | Pooled Arnoldi with `cgs2`; `.certify(tol)` audits residuals, error discs, and probe stability in `O(p * k^2)` with zero extra matvecs. |
| `apply(A, f, v, k)` | `O(k * C + k^2 * N + k^3)` | `O(k * N)` | yes | Evaluates `f(A)v` (or block `f(A)V`) in one Lanczos (`hermitian=True`) or Arnoldi (`hermitian=False`) subspace (`engine='krylov'`). |
| `apply(A, ('exp', s), v, engine='chebyshev')` | `O(K * (C + N) + setup)` (`K ~ \|s\| r`) | `O(N)` (4 vectors; `4 * p * N` block) | yes | Jacobi-Anger Chebyshev propagation of `e^{sA} v` (`hermitian=True`); `0` inner products inside the loop, returning `(y, ChebyshevCert)`. |
| `fractional_power(A, exponent, v)` | `O(M * C_shift)` (`M = n_nodes + n_nodes_fine`) | `O(N)` (`O(m * N)` for `GMRES`) | yes | Balakrishnan sinc quadrature over `(t + A)^{-1}` (`MINRES` if Hermitian, `GMRES` if non-Hermitian; single `eigh` if dense Hermitian) + widened-window `h/2` certificate. |
| `z_resolvent(step, z, rhs, dt)` | `O(sum_j terms_j * C_step)` (`levels` `dt / 2^j` runs) | `O(levels * N)` | yes (stepper) | Trapezoidal discrete Laplace series of `step(u, dt)` + Richardson extrapolation to `(zI - L)^{-1} rhs` without forming `L`. |
| `quadform(A, f, v, k)` | `O(k * C + k^2 * N + k^3)` | `O(N)` (no basis kept) | yes | Single-vector Gauss (or provable Gauss-Radau `[lo, hi]` with `certified=True`) read of `v^H f(A) v`. |
| `HermitianSpectrum.trace / density / extreme / moment` | `O(p * k)` (`O(p * k^3)` for `certified=True`) | `O(p * k)` | measure | Pure post-processing on stored quadrature nodes, weights, and tridiagonal coefficients; zero extra matvecs. |
| `HermitianSpectrum.zoom(a, b)` | `O(p * (degree + k) * C + p * k^2 * N)` | `O(k * N)` | yes | Jackson-Chebyshev polynomial filter of degree `degree` followed by `k`-step Lanczos inside `[a, b]`. |
| `local_spectrum` / `local_density` | `O(k * C + k^2 * N)` (`O(k * C_block + k * S^2 * N)` for `S` sites) | `O(k * S * N)` | yes | Vector-resolved measure or Lorentzian `LDOS`; `typical=True` computes the geometric mean across `S` site vectors. |
| `grad_trace(A, dAs, fprime)` | `O(p * k * C + p * M * C_dA)` | `O(p * N)` | yes | Differentiates `Tr f(A(theta))` across `M` parameter derivatives sharing one block `apply(A, fprime, Z)` call. |
| `thermal_state` / `thermal_expectation` | `O(p * k * C)` | `O(k * N)` | yes | Quantum typicality `exp(-beta H / 2) |r>`; statistical standard error decays as `O(1 / sqrt(p * D_eff))`. |
| `from_measure(nodes, weights)` | `O(M^2)` (`M = len(nodes)`) | `O(M)` | measure | Inverse Stieltjes-Lanczos reconstruction of Jacobi `(alpha, beta)`; `ref_measure` completes truncated spectra in `O(N log N)` sort. |
| `from_eigenbasis(lam, V)` | `O(N^2)` | `O(N^2)` | dense | Direct tridiagonal band read from full eigenbasis `V`; well-conditioned even on sharp spectra. |

---

## 2. `resona.free`

| Routine | Time / matvec cost | Memory | Matrix-free | Notes |
|---------|--------------------|--------|-------------|-------|
| `cauchy(s, z)` | `O(len(z) * M)` (`M` = atom count) | `O(len(z))` | measure | Stieltjes transform `G(z) = sum_i w_i / (z - lambda_i)`. |
| `r_transform` / `s_transform` | `O(110 * len(w) * M)` | `O(len(w))` | measure | Vectorized bisection inverting `G(z)` across all query points `w` simultaneously. |
| `cumulants` / `moments_from_cumulants` | `O(order^3)` | `O(order^2)` | measure | Non-crossing moment-cumulant recursion; accelerated by the C99 `_accel` kernel when compiled. |
| `boxplus(a, b, order)` | `O(order^3)` | `O(order^2)` | measure | Free additive convolution `A [+] B` returning moments (`level='moments'`) or Golub-Welsch `Spectrum` (`level='spectrum'`). |
| `freeness_defect` / `cross_moment` | `O(p * len(word) * C)` | `O(p * N)` | yes | Rademacher-Hutchinson trace of alternating centered words `tau(A_0 B_0 ...)` or arbitrary operator words. |
| `pastur_subordination` / `pastur_subordination_grid` | `O(iters * n_z * M)` | `O(n_z)` | measure | Damped fixed-point solver for `g = G_A(z - sigma^2 g)` with compacted active-set masking and relative convergence. |
| `averaged_density` / `burgers_flow` / `subordination_contraction` | `O(iters * n_x * M)` | `O(n_x)` | measure | Closed-form semicircular disorder density `-Im g / pi` and fixed-point Jacobian `sigma^2 |G_A'|`. |
| `caustic_time(spectrum)` | `O(iters * M)` per candidate gap | `O(M)` | measure | Exact safeguarded-Newton + extended-precision root of `sum_i w_i / (u - lambda_i)^3 = 0`; sub-millisecond. |
| `block_subordination(A_blocks, zs, variance_profile=S)` | `O(iters * n_z * (M + b^2))` (`b` = block count, `M = sum n_k`) | `O(b * n_z + M)` | measure (or dense blocks) | Earle-Hamilton hyperbolic fixed-point solver for `g_k = G_k(z - S[g]_k)` with active-point freezing, Shiryaev-Roberts stall detector, and `BlockCert`. |
| `block_caustic(A_blocks, variance_profile)` | `O(n_gaps * M + n_cand * steps * (M + b^3))` | `O(n_gaps * b + M)` | measure (or dense blocks) | Vectorized gap lower-bound pruning + pseudo-arclength fold continuation + `(2b + 2)` Newton cusp polish (`BlockCausticResult`); exact Biane shortcut when `S` is uniform. |
| `shock_time(spectrum)` | `O(n_t * iters * n_x * M)` | `O(n_x)` | measure | Empirical 2% midpoint fill time via 32-point bracket + 18 bisections on `averaged_density`. |
| `log_potential` / `brown_measure` | `O(n_z * p * k * C)` matrix-free; `O(N^3 + n_z * N^2)` with `exact=True, eta=0` | `O(n_z + k * N)` (`O(N^2)` exact) | yes (needs `rmatvec`) | Hermitized `SLQ` `Tr log` on `R^{2N}` per grid point `z`, or exact Householder Hessenberg + `O(N^2)` pivoted elimination. |
| `brown_boxplus(A, B)` | `O(n_z * (p * k * C + iters * nfreq * nbins))` | `O(n_z + k * N)` | yes (needs `rmatvec`) | Per-`z` Belinschi-Bercovici subordination on binned symmetrized singular measures. |

---

## 3. `resona.rmt`

| Routine | Time / matvec cost | Memory | Matrix-free | Notes |
|---------|--------------------|--------|-------------|-------|
| `spikes(X)` / `marchenko_pastur(X)` | `O(D * d^2)` | `O(d^2)` (`O(m * n)` in `fp32`) | dense | Forms smaller Gram in `float64` (or compact `SVD` in `float32` to avoid squaring condition numbers) + iterative MP median fit. |
| `mp_rank(A, probes=p)` | `O(p * C + p^2 * N + p^3)` | `O(p * N)` | yes | Gaussian sketch rank and unbiased U-statistic effective rank; supports `center=True` without copying sparse data. |
| `shrink_singular(X)` | `O(B * D * d^2)` (`B` = batch size) | `O(B * m * n)` | dense | Compact `SVD` on the input's own device + `O(d^2)` empirical D-transform (`'optshrink'`) or analytic weights on host. |
| `clean_covariance(C, q)` | `O(B * n^3)` for matrices; `O(B * n^2)` for eigenvalue vectors | `O(B * n^2)` or `O(B * n)` | dense | `eigh` + `O(n^2)` leave-one-out Stieltjes shrinkage (`mode='multiplicative'` or `'additive'`, direct or `inverse=True` precision). |
| `conditional_covariance_spikes(X, y)` | `O(n * d^2 + n_perm * n_slices * d^3)` | `O(n * d + d^2)` | dense | Whitens `X` (`(n, d)`), accumulates `SAVE` slice matrices, and calibrates threshold across `n_permutations` shuffles. |
| `level_spacing_ratio` / `classify_ensemble` / `weyl_exponent` | `O(N log N)` (`O(1)` after sort for `weyl_exponent`) | `O(N)` | measure | Spacing ratios, polynomial CDF unfolding (`R4` tail rigidity), and Möbius-invariant 4-quantile cross-ratios. |
| `beta_levels` / `fit_beta_levels` / `levels` | `O(N)` (`+ O(p * C)` if `robust=True`) | `O(N)` | measure | Inverse incomplete-Beta quantiles via Lentz continued fraction + Halley polish (`_accel` C99 fast path when built). |
| `dyson_ensemble(beta, n)` | `O(n^3)` for `beta` in `{1, 2, 4}`; `O(n^2)` otherwise | `O(n^2)` | measure | Dense GOE/GUE/GSE reference draws or Dumitriu-Edelman tridiagonal eigenvalues for general `beta > 0`. |

---

## 4. `resona.algebra`

| Routine | Time / matvec cost | Memory | Matrix-free | Notes |
|---------|--------------------|--------|-------------|-------|
| `polar(X, solver='svd')` | `O(B * D * d^2 + B * m * n * k_f)` | `O(B * m * n)` | dense | Exact, `'gavish_donoho'`, or `'optshrink'` polar factor + `k_f = 30` Gaussian Freivalds probes per batch slice. |
| `polar(X, denoise='optshrink', solver='randomized')` | `O(B * q_it * m * n * r + B * (m + n) * r^2)` | `O(B * m * n)` | dense | Adaptive range sketch of width `r ~ spikes + 5` with `cgs2` power steps; avoids full `SVD` on low-rank noisy matrices. |
| `polar(X, denoise='bulk_filter', solver='polynomial')` | `O(B * D * d^2)` | `O(B * m * n)` | dense | Gram MP bulk cut followed by cubic Newton-Schulz iterations `Z <- (3Z - Z Z^H Z) / 2`. |
| `joint_diag(ops)` | `O(B * iters * K * n^3)` | `O(B * K * n^2)` | dense | Sweep-based Jacobi rotations on `K` matrices of size `n x n` + `O(K * n^2 * k_f)` Freivalds/stationarity certificate. |
| `procrustes(A, B)` | `O(B * (m * n^2 + n^3))` | `O(B * (m * n + n^2))` | dense | Cross-covariance `A^H B` followed by `n x n` compact `SVD`; supports `scaling=True` and arbitrary leading batch axes. |
| `subspace_angles` / `orthogonal_projector` | `O(D * d^2)` | `O(m * n)` (`O(B * m^2)` projector) | dense | Compact `SVD` range extraction + Björck-Golub sine/cosine principal angles. |
| `streaming_svd(stream, rank)` | `O(N_cols * m * ell + n_blocks * ell^3)` (`ell = rank + oversample`) | `O(m * ell)` | stream | Single-pass Brand incremental `SVD` with QR drift guard and exact triangle-inequality truncation bound. |
| `hermitian_dilation(X)` | `O(C + C_adj)` per matvec on `LinearOperator`; `O(B * (m + n)^2)` copy if dense | `O(1)` wrapper or `O(B * (m + n)^2)` | yes (with `rmatvec`) | Embeds `X` into `[[0, X], [X^H, 0]]` with eigenvalues `+-sigma(X)`. |
| `cross_similarity(seq, m)` | `O(L * m + m^2)` | `O(L * m)` | sequence | Prefix one-hot accumulation and single matrix product for sequence length `L` over alphabet size `m`. |

---

## 5. `resona.dynamics`

| Routine | Time / matvec cost | Memory | Matrix-free | Notes |
|---------|--------------------|--------|-------------|-------|
| `koopman(snapshots)` | `O(n * T * min(n, T) + r^3)` | `O(n * T)` | dense | Thin `SVD` on snapshots (or increments when `affine=True`), optional shrinkage, `O(n * T * k_f)` probe check, exact rational Schur-Cohn for `r <= 24`. |
| `birkhoff_probe(trajectory)` | `O(n_features * T + T log T + max_period * T)` | `O(n_features * T + T)` | trajectory | `C^infty` bump-weighted half-window Birkhoff drift, prefix-pruned recurrence period check, and `8x` zero-padded `FFT` + golden-section `rotation_number`. |
| `duhamel_grad(step, vjp_step, u0, cotangent, t, n)` | `O(n * (C_step + C_vjp))` (`2x` forward with `'checkpoint'`) | `O(n * N)` (`'full'`) or `O(sqrt(n) * N)` (`'checkpoint'`) | yes (stepper + VJP) | Exact discrete Duhamel reverse sweep; `'checkpoint'` holds `<= 2 ceil(sqrt(n)) + 1` states with bit-exact replay verification, optional directional FD audit, and Richardson continuum table. |
| `reduced_order_model(snapshots, rank)` | `O(n_x * n_t * log n_x + n_x * n_t * min(n_x, n_t))` | `O(n_x * n_t)` | dense | One spatial `FFT` plus two thin `SVD`s on amplitude and modulus-weighted unwrapped phase. |
| `carleman(coeffs, order)` | `O(order^2)` build | `O(order^2)` | dense (small `order`) | Builds `(order + 1) x (order + 1)` monomial generator for scalar polynomial ODEs. |
| `carleman_generating_function(p, n, func)` | `O(p^{3n})` | `O(p^{2n})` | dense | Exact Vandermonde Gauss-Jordan lift over `GF(p)` on `M = p^n` monomials; exponential in variable count `n` (practical for `p^n <= 1024`). |
| `conserved_quantities(H, basis)` | `O(|basis| * N^3 + |basis|^3)` | `O(|basis| * N^2)` | dense | Forms commutators `[H, O_a]` and solves generalized Gram eigenproblem `G c = mu S c`. |
| `response_kernel_from_eigenbasis(V, Bs)` | `O(m * M * C_B)` | `O(N * m + m * M)` | yes (for `B_j`) | Hellmann-Feynman Jacobian `W_{ij} = v_i^H B_j v_i` with degenerate block diagonalization when `eigvals` are given. |
| `spectral_hessian(lam, V, Bs)` | `O(M * N^3)` full `V`; `O(m * M * k_minres * C)` partial `V` with `A0` | `O(N^2)` or `O(N * m)` | yes (with `A0`) | Rayleigh-Schrödinger sum over states, or matrix-free Dalgarno-Lewis / Sternheimer `MINRES` solves from `m < N` modes. |
| `design_perturbation(W, shift)` | `O(m * M * min(m, M))` | `O(m * M)` | dense (`m x M`) | Least-squares or Tikhonov-regularized (`reg > 0`) inverse parameter step `dk`. |
| `track_branches(..., hermitian=True)` | `O(T * steps * N^3)` (`modes='all'`); `O(T * steps * k_eigsh * C)` (`modes=k`) | `O(N^2)` or `O(N * |k|)` | yes (`modes=k`) | Midpoint Hellmann-Feynman integration with Hungarian eigenvector matching. |
| `kernel_condition(..., modes=...)` | `O(probes * N^3)` (`'all'`); `O(probes * k_eigsh * C)` (`modes=k`) | `O(N^2)` or `O(N * |k|)` | yes (`modes=k`) | Directional finite-difference Lipschitz curvature of `W(k)` for sizing continuation steps. |
| `biorthogonal_eigs` / `response_kernel` / `phase_rigidity` / `track_branches(hermitian=False)` / `exceptional_point` | `O(n_evals * N^3)` dense; `O(n_evals * (C_lu + k_arn * C_solve))` with `matrix_free=True` | `O(N^2)` dense; `O(N * bandwidth)` sparse banded | sparse / shift-invert | Left/right eigenpairs via dense `eig` or sparse `LU` / banded `LU` shift-invert Arnoldi. |
| `thermal_correlator(H, O, beta, ts, N)` | `O(p * k * C)` (single Krylov basis across `ts` when residual passes) | `O(k * N)` | yes | Dynamical correlation `<O(t) O>_beta` by imaginary- and real-time Krylov evolution. |

---

## 6. `resona.defect`

| Routine | Time / matvec cost | Memory | Matrix-free | Notes |
|---------|--------------------|--------|-------------|-------|
| `discretization_defect` / `richardson_extrapolate` / `generator_symbol` / `dispersion_phase` / `band_barycentres` | `O(N)` (`O(L^2 * N)` for `richardson_limit` over `L` levels) | `O(N)` | yes (snapshot arrays) | Vectorized defect algebra on solver outputs `P_n, P_{2n}, P_{4n}` without touching the solver internals. |
| `convergence_order_jumps(D_n, J, n)` | `O(n * C_J)` | `O(N)` | yes | Propagates stationary linear defect `D_{2n} = J^n D_n`. |
| `semigroup_certificate(step, u0, t, n_steps)` | `O(7 * n_steps * C_step)` (`+ 4` calls if `generator` given) | `O(N)` | yes (stepper) | Three-resolution (`n, 2n, 4n`) Lax-Richtmyer order verification + optional 3-step Neville consistency extrapolation `(step(u0, h) - u0)/h -> L u0`. |
| `smallest_singular_value(A, z)` | `O(k_lanczos * C)` matrix-free; `O(D * d^2)` dense | `O(k * min(m, n))` or `O(m * n)` | yes (needs `rmatvec`) | Thick-restart Lanczos on realified `(A - zI)^* (A - zI)` for square or rectangular operators. |
| `pseudospectrum` / `pseudospectral_radius` | `O(iters * cost(smallest_singular_value))` (`iters ~ 60` for radius, `len(zs)` for grid) | `O(k * N)` (chunked `<= 256` MiB if dense) | yes (needs `rmatvec`) | Geometric log-bisection on `s_min(A - (z_0 + r * dir)I) < eps` or grid mask evaluation. |
| `normality_defect(A)` | `O(p * C)` matrix-free; `O(N^3)` dense | `O(p * N)` or `O(N^2)` | yes (needs `rmatvec`) | Median-of-means Rademacher-Hutchinson estimator of `||[A, A^*]||_F^2`. |
| `hard_points(family, ks, B)` | `O(|ks| * p * k_cg * C)` (`E` float/`'auto'`); `O(|ks| * (p + k_eigsh) * C)` (`E=None`) | `O(p * N)` | yes | Warm-started `block_cg` resolvent susceptibility scan, or CG-free moment-ratio curvature (`E=None`). |
| `spectral_mismatch(s, ref)` | `O((M_1 + M_2) log(M_1 + M_2))` | `O(M_1 + M_2)` | measure | Exact quantile step-function integration for `W_infty` (`'max'`), `W_1` (`'l1'`), or `W_2` (`'l2'`). |

---

## 7. `resona.solve`

| Routine | Time / matvec cost | Memory | Matrix-free | Notes |
|---------|--------------------|--------|-------------|-------|
| `minres(op, b)` | `O(iters * (C + N))` | `O(N)` (7 vectors) | yes | Paige-Saunders recurrence for symmetric/Hermitian indefinite systems, with true-residual verification and up to 3 refinement passes. |
| `gmres(op, b, restart=m)` | `O(restarts * (m * C + m^2 * N))` | `O(m * N)` | yes | Restarted `GMRES(m)` with `cgs2` orthogonalization and Givens rotations; graceful singular-subspace return (`info = -1`). |
| `block_cg(op, B)` | `O(iters * (C_block + p * N))` | `O(p * N)` | yes | Simultaneous `CG` on `p` right-hand sides; converged columns drop out of the active block dynamically. |
| `eigsh(op, N, k)` | `O(restarts * (ncv * C + ncv^2 * N))` | `O(ncv * N)` | yes | Deterministic Wu-Simon thick-restart Lanczos with deflated random-probe continuation to complete degenerate eigenspaces. |
| `shift_invert_eigs(solve, matvec, N, sigma, nev)` | `O(restarts * (ncv * C_solve + ncv^2 * N))` | `O(ncv * N)` | yes | Restarted shift-invert Arnoldi reusing `S V` across QR restarts without repeating linear solves. |
| `rayleigh_polish(A, sigma)` | `O(max_iter * k_krylov * C)` matrix-free; `O(max_iter * N^3)` dense | `O(N)` (`O(m * N)` non-symmetric `GMRES`) | yes | Cubic (symmetric) or quadratic (two-sided non-symmetric) Rayleigh-quotient refinement; typically `3` to `6` solves. |
| `polynomial_roots_exact` / `exact_polynomial` | `O(deg^2)` exact integer GCD + Sturm/Krawczyk at `dps = q * target_digits + 15` | `O(deg * bits)` | polynomial | Exact Yun square-free split, parameter-free cluster order detection `q`, outward-rounded isolating intervals/discs. |
| `nonsmooth_ravine(func, x0)` | `O(calls * C_oracle + iters * (memory_rank * d + memory_rank^3))` | `O(memory_rank * d)` | oracle `(f, g)` | Limited-memory Shor space dilation (`r`-algorithm) with optional `verify_quasidiff=True` LP/zonotope Demyanov-Rubinov check. |
| `lift_rank` / `is_extractable` / `extraction_cost` / `fit_cost_law` / `spectral_complexity` | `O(w^3)` Hankel `SVD` (`lift_rank`); `O(M log M)` (`spectral_complexity`) | `O(w^2)` or `O(M)` | signal / measure | Trajectory Hankel effective rank saturation and Chebyshev/CG/MINRES step bounds. |

---

## Optional C99 extension (`resona._core._accel`)

When a C compiler is present during `pip install`, `setup.py` compiles `resona/_core/_accel.c` (also importable at `resona._accel`) as an optional `ISO` `C99` extension using Python's stable `cp311` limited interface on Python 3.11+. If no compiler is available, installation succeeds cleanly and falls back to bit-compatible pure-NumPy implementations.

| Kernel | Subsystems accelerated | Asymptotic improvement | Typical measured speedup |
|--------|------------------------|------------------------|--------------------------|
| `golub_welsch` | `operator.probe`, `local_density`, `free.boxplus(level='spectrum')` | `O(k^2)` implicit QL tracking only the first eigenvector row vs `O(k^3)` dense `eigh` | `2x` to `6x` on the quadrature rule itself (overall `probe` runtime is dominated by `matvec` for large `N`). |
| non-crossing cumulant recursion | `free.cumulants`, `free.moments_from_cumulants`, `free.boxplus` | `O(order^3)` scalar loop with zero temporary array allocations | `9x` at `order = 30` (`0.09 ms -> 0.01 ms`). |
| `hessenberg_logabsdet` | `free.log_potential(..., exact=True, eta=0)`, `free.brown_measure(..., exact=True)` | `O(N^2)` adjacent-row pivoted elimination per `z` without Python loop overhead (after one `O(N^3)` Hessenberg reduction) | `3x` over vectorized NumPy (`187 ms -> 64 ms` on `N = 200`, `41 x 41` grid) and `64x` over per-point `SVD`. |
| `beta_ppf` | `rmt.beta_levels`, `rmt.fit_beta_levels`, `rmt.levels` | Fused Lentz continued fraction + Halley polish per quantile | `10^7` quantiles in `3.1 s` (faster than `scipy.stats.beta.ppf` at `6.9 s`). |

---

## GPU and array-API device behavior

`resona._core` dispatches on the array namespace (`numpy`, `torch`, `cupy`, or any Python Array API standard tensor) without copying device tensors back to CPU memory unnecessarily:

1. **Zero-copy matrix and batch routines**: `algebra.polar`, `rmt.shrink_singular`, `algebra.procrustes`, `algebra.orthogonal_projector`, `algebra.hermitian_dilation`, `rmt.spikes`, `defect.smallest_singular_value` (dense), `defect.pseudospectrum` (dense), and `defect.normality_defect` (dense) run their heavy `SVD` or `GEMM` kernels directly on the input tensor's device and return tensors in the same namespace, device, and dtype. Small scalar thresholds or Freivalds checks (`k = 30` vectors) touch only compact summary arrays on the host.
2. **Matrix-free Krylov, Chebyshev, and stepper routines on device operators**: When `matvec` or `step` consumes and returns PyTorch or CuPy tensors, `operator.probe` (both `hermitian=True` and `hermitian=False`, including `engine='kpm'` and `deflate`), `operator.apply` (including inner-product-free `engine='chebyshev'`, which issues zero device-to-host reductions inside the recurrence), `operator.z_resolvent`, `operator.quadform`, `operator.local_spectrum`, `operator.local_density`, `operator.grad_trace`, `dynamics.duhamel_grad`, `defect.semigroup_certificate`, `rmt.mp_rank`, `free.freeness_defect`, `defect.smallest_singular_value`, `defect.normality_defect`, `defect.hard_points`, `solve.minres`, `solve.block_cg`, and `solve.eigsh` keep their state vectors on the device. Only `k`-dimensional scalars `(alpha, beta)` or scalar norm checks cross to the host. Below `N ~ 2000`, per-step host-device synchronization outweighs GPU bandwidth, so CPU `BLAS` is typically faster; past `N ~ 10000`, GPU execution yields `4x` to `30x` speedups.
3. **Host-assisted spectral cleaners**: `rmt.clean_covariance`, `algebra.joint_diag`, and `dynamics.koopman` accept device tensors, perform their scalar fixed-point or Jacobi sweeps on the host, and place all output arrays back onto the caller's original device and namespace.
4. **Precision discipline**: `resona` never silently promotes `float32` tensors to `float64`. Because Lanczos recurrences and log-determinants lose accuracy near `10^{-7}` unit roundoff, use `float64` device tensors whenever you need more than 2 to 3 digits from `SLQ` or stiff linear solves.

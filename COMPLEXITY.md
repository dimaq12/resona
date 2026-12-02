# resona — complexity of each method

Cost of every public method, with the architectural point made explicit: the
**forward** transforms are *matrix-free* (cost set by the matvec, not by `N`), the
**inverses** are polynomial in `N`, and the difficulty mirrors how much spectral
data each consumes.  Notation: `N` = dimension, `C` = cost of one matvec (`O(N)`
dense, `O(nnz)` sparse), `k` = Lanczos/Arnoldi steps, `p` = probes.  Empirical
slopes (measured `time ∝ N^s` on tridiagonal operators, N=64…512) are in **bold**.

## Forward / read — MATRIX-FREE (the point of the library)

| method | time | data | matrix-free | notes |
|--------|------|------|:-----------:|-------|
| `of(matvec,N,k,p)` | `O(p·k·C + p·k²)` — **N^0.2 (flat)** | matvec | ✓ | SLQ; cost is the matvec, not N.  If the matvec maps blocks (`A@X`, verified automatically, N≥120 since 4.0), all p probes ride ONE block matvec per step — BLAS-3; measured 1.4–2.9× at N=120…1000, 3–8× at N=2000 |
| `of(..., deflate=K)` | + one padded Lanczos `O((K+16)·C)` | matvec | ✓ | Hutch++ at the measure level: top-K exact atoms + complement probes.  Measured variance drop on spiked operators: **63× (Tr A²), 724× (Tr e^A)**; ~1× for log-flattened f — `effective_rank` predicts the gain |
| `of(..., engine="kpm")` | `O(p·4k·C)` matvecs, **no reorth** (the `p·k²·N` term vanishes) | matvec | ✓ | Chebyshev/Jackson harvest → same `Spectral` via the measure's recurrence.  Wins at high resolution: **2.7× at k=256** with equal-or-better moments; edges smoothed ~span/(4k); no certificates |
| `apply(matvec,f,v,k)` | `O(k·C + k²·N)` (+`k³` Arnoldi) — **N^0.2** | matvec | ✓ | f(A)·v; solve/evolve |
| GPU / device operators (CuPy; torch & array-API for the `spectral` reads) | unchanged, on the operator's device | matvec | ✓ | invisible dispatch on the array namespace of the operator's output / the input vector; vectors never leave the device — only (α,β), k×k projections and per-probe scalars visit the host.  COVERAGE (5.0): `of` (lanczos, kpm, deflate; real and complex-Hermitian), `zoom`, `apply` (vector and block), `quadform`, `local_spectrum`, `local_density`, `cost.mp_rank`, `defect.sigma_min` / `normality` / `hard_points`, `free.freeness_defect`, `cloud`, `wkernel.kappa_w` / `track` (`modes=k`), `wkernel.hessian(..., A0=)`; the dense `modes='all'` paths stay on the host.  The numpy path is unchanged.  Measured on an RTX 5090 vs numpy on 32 cores (dense symmetric): N = 2·10³ 0.4–1.0× (host syncs dominate); N = 10⁴ 2.4–4.4×, `kappa_w` / `cloud` 19.5×; N = 3·10⁴ SLQ 8.2×, kpm 7.5×, block `apply` 7.9×, `mp_rank` 3.8×, `kappa_w` 31×, `cloud` 30× (table in `CHANGELOG.md`, 5.0.0).  fp32 precision: float32 operators cap SLQ at single precision (3e-8 rel. err on Tr A², 2–3 digits for stiff f); build the operator in float64 for ~1e-12 agreement |
| `local_spectrum / local_density` | `O(k·C + k²·N)` | matvec, one probe | ✓ | one Lanczos from a chosen v |
| `local_density(mv, V(N,S), xs, typical=)` | one block Lanczos: `O(k·C_block + k·S²·N)` | matvec, S probe vectors | ✓ | all S local densities harvested together (block vs per-site 9e-16); `typical=True` → geometric mean |
| `moment / trace / extreme / effective_rank / density` | `O(p·k)` | the nodes/weights | ✓ | reads of's output |
| `trace_certified(...)` / `quadform(certified=True)` | `O(p·k³)` (Radau eigh per probe) | stored (α,β) | ✓ | rigorous Gauss–Radau brackets, zero extra matvecs |
| `Spectral.zoom(a,b,degree)` | `O(p·(degree+k)·C)` | matvec | ✓ | Chebyshev slicing; transition band ~span·π/degree |
| `free.freeness_defect / cross_moment` | `O(p·|word|·C)` | matvec | ✓ | Hutchinson |
| `subordination.pastur` | `O(iters·N)` per z | spectrum (nodes,w) | ✓* | scalar fixed point |
| `subordination.pastur_grid / averaged_dos / flow.burgers_density` | `O(iters·n_x·p·k)` vectorized | spectrum | ✓* | whole x-grid in ONE damped iteration with an active mask (~10× the scalar loop), same fixed point & tol |
| `flow.shock_time` | `O(n_t · averaged_dos)` | spectrum | ✓* | default fill read: 32-point bracket + 18 bisections on the vectorized grid |
| `flow.shock_time(caustic=True)` | one 1-D root solve in the widest gap, `O(iters·#atoms)` — **~0.2 ms** | spectrum (nodes,w) | ✓* | exact gap-closing time (Biane); no density scan |
| `defect.sigma_min(matvec,z)` | `O(k·C)` (2N realified Lanczos) | matvec (+rmatvec) | ✓ | dense path: one SVD `O(N³)`, exact (on the GPU for a CuPy matrix) |
| `defect.pseudospectrum_radius` | `O(iters·sigma_min)` | matvec (+rmatvec) | ✓ | log-bisection on the bloom, ~60 σ_min calls |
| `defect.normality(matvec,N,rmatvec)` | `O(p·C)` (p probes × matvec+rmatvec) | matvec (+rmatvec) | ✓ | global `‖[A,A*]‖²_F` by Hutchinson; the non-normality flag, no `eig` |
| `defect.hard_points(family,ks,B)` | `O(\|ks\|·p·k_cg·C)` | matvec (+B matvec) | ✓ | EP / avoided-crossing locator: `argmax_k Φ_η` via Hutchinson+CG (shared probes, warm-started CG), never diagonalizes |
| `defect.hard_points(..., E=None)` | per k: one block matvec on fixed probes + 2 `eigsh` edge solves, **no CG** | matvec | ✓ | blind moment invariant Ω₂(k), shift-invariant; `B` unused |
| `defect.hard_points(..., E="auto")` | the CG scan above + one barycentre read (`O(N)` diagonal for a matrix; Hutchinson for a matvec) | matvec | ✓ | resolvent scan at Tr H/N |
| `defect.defect_phase(P_n,P_2n,t,n)` | `O(#modes)` | mode amplitudes of 2–3 BE runs | ✓ | complex λ per mode; asymptotic in \|tλ\|²/n |
| `cost.level_spacing_ratio(λ)` | `O(N log N)` | eigenvalues | — | 3 lines; resolve symmetry sectors first |
| `defect.generator_read` | `O(N)` (a scaled difference) | two solver runs | ✓ | BE-specific constant; refuses CN (measured O(1) deviation) |
| `defect.defect_barycentres` | `O(Σ\|band\|)` | the defect power in the caller's basis | ✓ | barycentre read; ±1-bin rounding; ~5× the ratio method's matvecs upstream |
| `wkernel.track(modes='all')` | `O(steps·N³)` (one eigh per midpoint) | dense family (A0, B_j) | ✗ | crossing-safe; ~100× frozen-W accuracy per eigh; 44–302× fewer eigh than FD continuation |
| `wkernel.track(modes=k)` | `O(steps·N·k)` (one `eigsh` block per midpoint) | matvec family | ✓ | selected bottom/top-k modes, MATRIX-FREE — closes the W-side dense `O(N³)`; ~294× at N=4000, rel.err 1e-10; `guard` warns on a mode leaving the block |
| `wkernel.kappa_w(modes='all')` | `O(probes·N³)` | dense family | ✗ | frozen-W ACCURACY dial (ρ=0.93); NOT a cost dial (blind ρ≈0.05) |
| `wkernel.kappa_w(modes=k)` | `O(probes·N·k)` (`eigsh` sub-Jacobian) | matvec family | ✓ | curvature of the selected-mode sub-Jacobian, MATRIX-FREE — the conjugate W-side completed |
| `subordination.contraction` | one `pastur_grid` + one G′ eval | spectrum | ✓* | pure read; critical window narrows with σ² (measured) |
| `cloud(mv,N,k,p)` | `O(p·k·C + p·k²·N)` (Arnoldi+CGS2) | matvec | ✓ | complex Ritz cloud ⊂ numerical range; reads are transient-growth dials |
| `Cloud.residuals / Cloud.certify(tol)` | **zero extra matvecs** (`O(p·k²)` from the Arnoldi relation) | stored Hessenberg | ✓ | proves θ ∈ Λ_ε(A), not proximity to an eigenvalue |
| `brown.brown_measure(A)` | `O(grid·p·k·C)` — one SLQ log-det per grid point | matvec (+rmatvec) | ✓ | Brown measure via hermitization: `S(z)=(1/2N)Tr log((A−z)*(A−z))`, `μ=(1/2π)ΔS`; exact-SVD path is `O(grid·N³)` |
| `brown.brown_boxplus(A,B)` | `O(grid·(per-z free conv.))` | spectra | ✓* | free additive sum of two Brown measures (per-z Hermitian free convolution of the hermitizations) |
| `cloud_flow.cloud_wkernel / cloud_track` | `O(m·k_arn·C)` shift-invert Arnoldi (matrix-free) / `O(N³)` dense eig | matvec family | ✓ | biorthogonal `∂λ=(u*Bv)/(u*v)` from left+right Ritz pairs; EP locator (denom→0) |
| `cost.rmt_class(λ)` | `O(N log N)` | eigenvalues | — | R4 / spacing universality class (Poisson / GOE / GUE) |
| `cost.mp_rank(A, probes=p)` | `p` matvecs + a `p×p` Gram | matvec | ✓ | sketch rank (exact when rank < p) + unbiased participation ratio; 1.5% at p=128, 17% at p=32 (measured, rank-60 test) |
| `cost.weyl_exponent(λ, k)` | `O(1)` after sorting (4 quantiles) | eigenvalues | — | Möbius-invariant α; asymptotic |
| `lift.koopman(X)` | one thin SVD `O(n·T·min)` | snapshot matrix | — | returns the r×r reduced action; r = reported data rank |
| `lift.koopman(X, affine=True)` | one thin SVD of the increments | snapshot matrix | — | + `predict(steps)`, `predict(np.inf)` = fixed point |
| `lift.shadow_rom(U, rank)` | one FFT + two SVDs (modulus, unwrapped phase) | snapshot matrix | — | transport-shaped data; ties POD on diffusion |
| `thermal.expect/correlator` | `O(probes·k·C)`; correlator `O(probes·k)` matvecs (one Lanczos basis per vector for the whole t-grid) when the a-posteriori Krylov check passes, else `·len(ts)·2` stepping | matvec | ✓ | typicality error ~1/√D_eff, stderr reported; L=8, t≤5: 10.9 → 0.16 s |

`✓*` = matrix-free given the spectrum, which `of` reads matrix-free.

## Optional C99 kernel `resona._accel` (5.0)

Built at install time when a compiler is present; otherwise the numpy paths run
with the same results.  `import resona._accel` tells which one you have.

| kernel | used by | cost | measured (best of N) |
|--------|---------|------|----------------------|
| first-row Golub–Welsch (implicit QL, first eigenvector row only) | every Gauss rule (`of` reads) | `O(k²)` per rule vs `O(k³)` eigh | 2–6× per rule; end to end ≈ 1× (matvecs dominate) |
| free cumulants ↔ moments (power-series recursion) | `free.free_cumulants`, `moments_from_cumulants`, `cumulants` | `O(n³)` scalar, no allocation | n = 30: 0.09 → 0.01 ms; `cumulants(with_err)` 3.5 → 2.4 ms |
| log\|det(H − zI)\| for an upper-Hessenberg H, many z | `brown` exact log-potential | `O(N²)` per z after one `O(N³)` Hessenberg | N = 200, 41×41 grid: 4099 ms (4.0.1) → 187 ms (numpy) → 64 ms (C) |
| Beta quantile (Lentz continued fraction + Halley) | `beta` | `O(iters)` per point | 10⁷ points: 3.1 s (scipy 6.9 s); numpy fallback 10⁶ points 455 ms |

## Inverse — recover the operator (the DATA ↔ CONDITIONING hierarchy)

| method | time | data needed | matrix-free | conditioning |
|--------|------|-------------|:-----------:|--------------|
| `from_eigenbasis(λ,V)` | `O(N²)` — **N^1.9** | full eigenbasis `V` (`O(N²)`) | ✗ (needs eig) | EXACT, every operator (~1e-14) |
| `from_measure(λ,w)` | `O(N²)`–`O(N³)` — **N^1.5** | one boundary measure (`O(N)`) | ✓* | exact (smooth) / blows up (sharp) |
| `wkernel.design(W,y,reg)` | `O(N³)` SVD (reg) / `O(m·M·minⁿ)` lstsq | response `W` | depends | bounded (reg>0), smoothed |
| `wkernel.wkernel(V,B)` | `O(m·M·C)` | m eigenvectors + M perturbations | ✗ (needs eigvecs) | — |
| `wkernel.hessian(λ,V,Bs)` | one `V^H B_j V` per perturbation: `O(M·N·C + M·m·N²)` on the full eigenbasis, **zero eigensolves** | full eigenbasis + M perturbations | ✗ (needs eigvecs) | needs simple λ_i |
| `from_measure(..., ref_measure=)` | as `from_measure` + a sort and an `O(N)` tail fill (shift by the Weyl mean, rescale to the missing mass) | observed measure + reference measure | ✓* | completes a truncated measure |

The more data you keep, the better conditioned the inverse: full `V` (`O(N²)` data)
→ exact; boundary measure (`O(N)` data) → ill-posed for sharp operators; eigenvalues
only → needs regularization (bounded but biased).  *Difficulty = data discarded.*

## Theory transforms

| method | time | notes |
|--------|------|-------|
| `lift.r_transform / s_transform` | `O(110·n_w·p·k)` | vectorized bisection over `G(z)=Σw/(z−λ)`, ALL w at once (~4× the per-point root-find, tighter than brentq) |
| `lift.conserved_charge(H, basis)` | `O(|basis|·D²·ω)` commutators + `O(|basis|³)` eigh | dense H; the heavy tool — it FORMS `[H,O_a]` |
| `solve.catastrophe_solve` | float64 `np.roots` + `mp.polyroots` at `dps=q·target` | budget auto-set by the detected cluster order q |
| `solve.rayleigh_polish` | `O(iters·N³)` dense solve / `O(iters·k·C)` minres | cubic convergence: iters ≈ 4–6 |
| `lift.free_convolution` | `O(order³)` | cumulants ↔ moments, small `order` |
| `lift.carleman_scalar` | `O(order²)` build + `apply` | polynomial-ODE lift |
| `lift.carleman_gf(p,n,·)` | `O(M³)`, `M=pⁿ` (numpy-vectorized, ~20× the Python loop) | exact GF(p) logic lift; the one genuinely heavy kernel |
| `beta.beta_spectrum / beta_from` | `O(N)` | inverse-CDF |
| `defect.richardson` | `O(N)`; `richardson_limit` `O(L²·N)` | extrapolation |
| `free.free_cumulants / moments_from_cumulants` | `O(n³)` (truncated poly powers) | small n (moments) |
| `free.order_matrix(seq)` | `O(L·m)` (one-hot prefix counts, one matrix product) | L=2e5 in 15 ms (measured) |
| `free.rie_clean(λ, q, loo=True)` | `O(N²)` (as the plain RIE) | leave-one-out, scale-covariant |
| `cost.lift_rank` | `O(k³)` (SVD of a k×k Hankel); `is_extractable` `O(#windows·k³)` | the dial |
| `cost.extraction_cost / fit_law` | `O(#data)` | the law |

## The headline

- **Forward = matrix-free.** `of`/`apply` cost the matvec, not `O(N³)` — flat in the
  measurement. That is the whole library: never form the matrix, never call `eig`.
- **Inverse = polynomial, and conditioning ∝ data kept.** `from_eigenbasis` is exact
  (`O(N²)`, full eigenbasis); `from_measure` uses `O(N)` boundary data and is
  ill-posed for sharp operators; regularization buys robustness at the price of bias.
- **One heavy kernel:** `lift.carleman_gf` is `O(pⁿ·³)` — exponential in the number of
  variables (it builds the full GF(p) monomial table); fine for `n ≲ 10`, vectorized.

*Measured with the benchmark in the commit that added this file; reproduce by timing
the methods across `N` and fitting `log(time)` vs `log(N)`.*

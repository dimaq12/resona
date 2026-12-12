# Composing Operators and Deconvolving Noise

Many problems combine two operators: a clean Hamiltonian plus random disorder, a signal matrix buried in thermal noise, a sum of two kernels, or a sample covariance distorted by finite-sample fluctuations. `resona` handles composition at two levels:

1. **Operator level (`sA + sB`, `sA @ sB`):** when both operators still carry their `matvec` functions on the same vector space, `resona` forms the combined `matvec` (`v -> A v + B v`) and probes the true sum or product without making any independence assumptions. Both forms are Hermitian reads, so both pass the self-adjointness gate of `probe`: the sum of two self-adjoint operators always does, while `sA @ sB` is self-adjoint only for commuting operands and a non-commuting product raises `DemandViolated` (read it with `probe(..., hermitian=False)`, or symmetrize it as `A^(1/2) B A^(1/2)` with `operator.fractional_power`).
2. **Measure level (`resona.free` and `resona.rmt`):** when you only know the two spectra (or want an analytical disorder average without Monte Carlo realizations), Voiculescu's free probability predicts the combined spectrum whenever the eigenbases are in generic relative position, and inverts that composition to clean noisy covariances.

## Exact operator sums vs `free.boxplus` and `freeness_defect`

In classical probability, the cumulants of independent random variables add. In free probability, when two large `N x N` matrices `A` and `B` have eigenbases related by a generic Haar-like rotation, they are asymptotically *free*, and their free cumulants add: `κ_n(A ⊞ B) = κ_n(A) + κ_n(B)`. `free.boxplus(sA, sB, order=...)` computes the moments (or, with `level="spectrum"`, a quadrature spectrum) of `A ⊞ B` purely from the individual spectral measures.

Before trusting `boxplus` on an unfamiliar pair of operators, call `free.freeness_defect(mvA, mvB, N)`. It estimates alternating centered traces such as `|τ(Å B̊ Å B̊)|` via stochastic probes: free operators score near `0`, whereas operators with aligned eigenvectors (such as `A` and `A²`) produce an `O(1)` or larger reading. Freeness asks that *every* centered mixed moment vanish, so this is a necessary condition read on a finite set of words — an `O(1)` value disproves freeness, a small value does not prove it. The default word set is polynomial up to degree 2 (`ABAB`, `A2B2`, `A2BAB`, `AB2AB`, with `A2` the centered square), because the multilinear word alone is identically zero for pairs with orthogonal supports, such as `A = diag(1, -1, 0, 0)` and `B = diag(0, 0, 1, -1)`, which are not free.

```python
import numpy as np
from resona import operator, free, rmt

rng = np.random.default_rng(4)
N = 250
X = rng.standard_normal((N, N))
A = X @ X.T / N + 0.5 * np.eye(N)
Q, _ = np.linalg.qr(rng.standard_normal((N, N)))
B = Q @ np.diag(np.linspace(0.5, 2.5, N)) @ Q.T

sA = operator.probe(lambda v: A @ v, N, probes=6, seed=1)
sB = operator.probe(lambda v: B @ v, N, probes=6, seed=2)

ext_sum = (sA + sB).extreme()
ev_sum = np.linalg.eigvalsh(A + B)
m_box = free.boxplus(sA, sB, order=3)
m_true = np.array([np.mean(ev_sum ** p) for p in (1, 2, 3)])

d_free = free.freeness_defect(lambda v: A @ v, lambda v: B @ v, N, probes=12)
d_comm = free.freeness_defect(lambda v: A @ v, lambda v: A @ (A @ v), N, probes=12)

print("sA + sB extremes:", np.round(ext_sum, 3), "exact:", np.round(ev_sum[[0, -1]], 3))
print("boxplus moments: ", np.round(m_box, 3), "exact:", np.round(m_true, 3))
print(f"freeness_defect(A, B)={d_free:.2e}  freeness_defect(A, A^2)={d_comm:.1f}")
```

```text
sA + sB extremes: [1.294 6.133] exact: [1.294 6.133]
boxplus moments:  [ 2.986 10.267 39.783] exact: [ 2.998 10.327 40.023]
freeness_defect(A, B)=9.13e-03  freeness_defect(A, A^2)=61.3
```

When moments come from stochastic Lanczos quadrature, keep `order <= 4` in `boxplus`, since high-degree moments amplify small sampling fluctuations near the upper spectral edge.

## Linearizing coordinates: `r_transform` and `s_transform`

Under the hood, free convolutions become simple arithmetic after a change of complex coordinate derived from the Cauchy (Stieltjes) transform `G(z) = ∫ (z - λ)⁻¹ dμ(λ)`:

- **`free.r_transform(s, w)`** evaluates `R(w) = G⁻¹(w) - 1/w`, which is additive under free sums: `R_{A ⊞ B}(w) = R_A(w) + R_B(w)`.
- **`free.s_transform(s, w)`** (for positive spectra and `w > 0`) is multiplicative under free symmetric products `A^(1/2) B A^(1/2)`: `S_{A ⊠ B}(w) = S_A(w) * S_B(w)`.

```python
w_pts = np.array([0.02, 0.05])
rA, rB = free.r_transform(sA, w_pts), free.r_transform(sB, w_pts)
r_sum = free.r_transform(sA + sB, w_pts)

valsA, vecsA = np.linalg.eigh(A)
sqA = (vecsA * np.sqrt(valsA)) @ vecsA.T
sP = operator.probe(sqA @ B @ sqA, probes=6, seed=3)
s_trA, s_trB = free.s_transform(sA, w_pts), free.s_transform(sB, w_pts)
s_prod = free.s_transform(sP, w_pts)

print("R_A + R_B:", np.round(rA + rB, 3), "R_{A+B}:", np.round(r_sum, 3))
print("S_A * S_B:", np.round(s_trA * s_trB, 3), "S_{A*B}:", np.round(s_prod, 3))
```

```text
R_A + R_B: [3.014 3.057] R_{A+B}: [3.044 3.087]
S_A * S_B: [0.443 0.435] S_{A*B}: [0.437 0.429]
```

Their functional inverses `free.r_inverse` and `free.s_inverse` solve `R(w) = value` and `S(w) = value` for inverse spectral design; see [inverse-problems](inverse-problems.md).

## Disorder averaging (`averaged_density`), `shock_time`, and `caustic_time`

Adding a Gaussian orthogonal (`GOE`) or unitary (`GUE`) disorder matrix of strength `σ` to a deterministic operator `A` evolves its disorder-averaged spectral measure according to free convolution with a Wigner semicircle of variance `t = σ²`. `free.averaged_density(sA, sigma, xs)` solves Pastur's self-consistent subordination equation `g(z) = G_A(z - σ² g(z))` directly on `xs`, giving the exact ensemble-averaged density of states in milliseconds with zero random realizations (`free.burgers_flow(sA, t, xs)` parameterizes the same complex Burgers flow directly by `t = σ²`).

When `A` starts with two spectral bands separated by a gap, increasing `t` broadens both bands until the gap closes at a critical variance `t_c`:

- **`free.caustic_time(s)`** solves Biane's exact algebraic criterion (`Σ w_i / (u* - λ_i)³ = 0` inside the gap, then `t_c = 1 / Σ w_i / (u* - λ_i)²`) and returns a `CausticResult(t_c, gapless)`.
- **`free.shock_time(s)`** is a coarse grid heuristic that reports when the broadened density at the midpoint of the gap reaches `2%` of its peak. When band weights are unequal, the true merger happens off-center, so always prefer `caustic_time` for the exact phase boundary.

```python
lam2 = np.array([-1.0, 1.0])
w2 = np.array([0.2, 0.8])

rho_avg = free.averaged_density((lam2, w2), 0.4, np.linspace(-2.0, 2.0, 7))
tc_res = free.caustic_time((lam2, w2))
ts_grid = free.shock_time((lam2, w2))
closed_form = 4.0 / (0.2 ** (1 / 3) + 0.8 ** (1 / 3)) ** 3

print("averaged DOS:", np.round(rho_avg, 3))
print(f"caustic_time={tc_res.t_c:.6f} (exact {closed_form:.6f}, gapless={tc_res.gapless})  shock_time={ts_grid:.6f}")
```

```text
averaged DOS: [0.    0.232 0.001 0.    0.623 0.638 0.   ]
caustic_time=1.154619 (exact 1.154619, gapless=False)  shock_time=0.415113
```

## Heteroscedastic block profiles and Pearcey caustics: `block_subordination` and `block_caustic`

When a block-diagonal operator `A = diag(A_1, ..., A_b)` (block sizes `n_k`, weights `w_k = n_k / N`) is perturbed by a Wigner-type random matrix `X` with inhomogeneous block variance profile `S_{kl} = N * Var(X_{ij})`, scalar `boxplus` and `caustic_time` replace `S` by its isotropic average `σ̄² = wᵀ S w` and predict the wrong spectral bulk and the wrong gap-closing shock time. Even worse, off-diagonal block coupling can push an open gap sideways as it narrows, so a gap edge need not move monotonically in `t` and a point can enter and exit the spectrum before the true gap closes.

- **`free.block_subordination(A_blocks, zs, *, variance_profile, rtol=1e-12, iters=2000)`** solves the vector Dyson fixed point `g_k(z) = G_k(z - Σ_l S_{kl} w_l g_l(z))` (`Im z > 0`) via Earle-Hamilton hyperbolic contraction, returning `BlockSubordinationResult` (`G`, `density`, `zs`, `block_weights`, `.g`, and `cert` = `BlockCert` with recomputed `residual`, `contraction < 1`, `herglotz`, and Shiryaev-Roberts `stalled`).
- **`free.block_caustic(A_blocks, variance_profile, *, t=None, t_max=None, cusp_rtol=1e-6)`** traces the fold curve upward by pseudo-arclength continuation and polishes the Pearcey cusp `(t_c, x_star)` by Newton's method, classifying `kind` (`'fold'`, `'cusp'`, `'gapless'`, `'beyond_horizon'`) and measuring `edge_exponent` (`~1/2` at a fold, `~1/3` at a Pearcey cusp). When `variance_profile` is uniform, both routines reduce to scalar `pastur_subordination` and Biane's exact `caustic_time`.

```python
nu_blocks = [np.array([-1.0, -0.8]), np.array([0.9, 1.0, 1.2])]
nu_S = np.array([[0.2, 1.0], [1.0, 0.1]])

bsub = free.block_subordination(nu_blocks, np.array([0.95 + 0.02j, 1.10 + 0.02j]), variance_profile=nu_S)
bc_cusp = free.block_caustic(nu_blocks, nu_S)
bc_fold = free.block_caustic(nu_blocks, nu_S, t=0.5 * bc_cusp.t_c)
tc_scalar_wrong = free.caustic_time((np.concatenate(nu_blocks), np.full(5, 0.2))).t_c

print(f"block_subordination density={np.round(bsub.density, 4)}  cert_ok={bool(bsub.cert)}  max_resid={bsub.cert.residual.max():.1e}")
print(f"block_caustic t_c={bc_cusp.t_c:.6f} (scalar={tc_scalar_wrong:.6f})  x_star={bc_cusp.x_star:.6f}")
print(f"exponents: fold(0.5*t_c)={bc_fold.edge_exponent:.3f} ({bc_fold.kind}) -> cusp(t_c)= {bc_cusp.edge_exponent:.3f} ({bc_cusp.kind})")
```

```text
block_subordination density=[0.574  0.5923]  cert_ok=True  max_resid=7.4e-13
block_caustic t_c=0.031550 (scalar=0.006123)  x_star=0.957541
exponents: fold(0.5*t_c)=0.500 (fold) -> cusp(t_c)= 0.333 (cusp)
```

## Non-normal spectra in the complex plane: `brown_measure`

For non-Hermitian operators, individual eigenvalues can be violently sensitive to rounding, whereas the logarithmic potential `S(z) = (1/N) Σ log σ_i(A - z I)` depends only on singular values and remains stable. `free.brown_measure(A, grid=...)` evaluates `S(z)` across a 2D complex mesh (via matrix-free `SLQ` on `(A - z I)*(A - z I)` by default, or exact `SVD` when `exact=True` on a dense matrix) and takes `(1 / 2π) Δ S` to recover Brown's limiting eigenvalue density `μ_A`.

For a scaled Ginibre random matrix (`N = 40`), Girko's circular law states that `μ_A` is uniform inside the unit disk with density `1 / π ≈ 0.318` and `0` outside:

```python
G_gin = rng.standard_normal((40, 40)) / np.sqrt(40)
bm = free.brown_measure(G_gin, grid=(-1.5, 1.5, -1.5, 1.5, 13), exact=True)
r_mesh = np.abs(bm["Z"])

print(f"mean density |z|<0.8: {bm['mu'][r_mesh < 0.8].mean():.3f} (1/pi = {1 / np.pi:.3f})")
print(f"mean density |z|>1.2: {bm['mu'][r_mesh > 1.2].mean():.3f}")
```

```text
mean density |z|<0.8: 0.314 (1/pi = 0.318)
mean density |z|>1.2: 0.007
```

## Free deconvolution of sample covariances: `rmt.clean_covariance`

A sample covariance `C = Rᵀ R / T` computed from `T` samples in `p` dimensions is a free multiplicative compound of the population covariance `Σ` with a Marchenko-Pastur law of aspect ratio `q = p / T`. Naive inversion `C⁻¹` severely amplifies the smallest, noise-compressed eigenvalues (`1 / (1 - sqrt(q))²`).

`rmt.clean_covariance(C, aspect_ratio)` undoes that Marchenko-Pastur spread via the leave-one-out Ledoit-Peche rotation-invariant estimator (`RIE`), shrinking bulk eigenvalues toward their conditional expectation while leaving isolated factor spikes unbiased (`loo=True` by default). Setting `inverse=True` (valid whenever `q = p / T < 1` and `C` is positive definite) returns a cleaned precision matrix estimator (`CleanCovarianceResult.matrix`). For additive isotropic noise `C_obs = Σ + σ² W`, pass `mode="additive"` and `noise_sigma=sigma`.

```python
p_c, T_c = 100, 200
Sig = np.diag(np.r_[np.full(p_c // 2, 0.5), np.full(p_c // 2, 1.5)])
R_c = rng.standard_normal((T_c, p_c)) @ np.sqrt(Sig)
C_s = R_c.T @ R_c / T_c

c_cov = rmt.clean_covariance(C_s, p_c / T_c)
c_prec = rmt.clean_covariance(C_s, p_c / T_c, inverse=True)
rel = lambda M, M0: np.linalg.norm(M - M0) / np.linalg.norm(M0)
P0 = np.linalg.inv(Sig)

print(f"covariance error: raw={rel(C_s, Sig):.3f} -> cleaned={rel(c_cov.matrix, Sig):.3f}")
print(f"precision error:  raw={rel(np.linalg.inv(C_s), P0):.3f} -> cleaned={rel(c_prec.matrix, P0):.3f}")
```

```text
covariance error: raw=0.614 -> cleaned=0.369
precision error:  raw=1.826 -> cleaned=0.389
```

## Related examples

- Free cumulants, `boxplus`, and `freeness_defect`: [`examples/spectral_phenomena/free_probability.py`](../examples/spectral_phenomena/free_probability.py)
- Subordination and free heat flow: [`examples/spectral_phenomena/free_convolution_flow.py`](../examples/spectral_phenomena/free_convolution_flow.py)
- Heteroscedastic block subordination, re-entrant gaps, and Pearcey cusps: [`examples/block_free_pearcey_caustic.py`](../examples/block_free_pearcey_caustic.py)
- Sample covariance and precision cleaning: [`examples/covariance_cleaning.py`](../examples/covariance_cleaning.py) and [`examples/showcase.py`](../examples/showcase.py)
- Non-normal spectra vs pseudospectra: [`examples/spectral_phenomena/spectrum_that_lies.py`](../examples/spectral_phenomena/spectrum_that_lies.py)

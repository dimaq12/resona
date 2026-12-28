# resona 6.0.0 Cookbook

Textbook numerical workflows routinely pay `O(N^3)` dense arithmetic to answer `O(N)` matrix-free questions, promote finite-sample Marchenko-Pastur noise to unit weight, shatter multiple polynomial roots into complex rings, or halt on nonconvex kinks convinced they have converged. All **51** recipes below put a concrete failure mode or scaling wall of standard NumPy and SciPy head-to-head against its spectral, free-probability, or random-matrix cure, state the exact mathematical hypotheses where the shortcut holds or breaks down, and print benchmarked numbers you can reproduce in milliseconds.

All wall-clock timings in the `Without resona` and `With resona` headers were measured head-to-head on a single dedicated core of an AMD Ryzen 9 9950X3D (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`). The `Without resona` baselines are kept right above each `resona` call as commented reference code so you can inspect every line you no longer have to maintain, while every `With resona` block executes live under `-Werror::DeprecationWarning`.

| Section | Subsystem | Recipes | Coverage |
|---------|-----------|---------|----------|
| [1. Matrix-Free Spectroscopy and Actions](#1-resonaoperator-matrix-free-spectroscopy-and-actions) | `resona.operator` | `1.1` - `1.9` (`9`) | `probe`, `quadform`, `apply` (Krylov & Chebyshev), `NonHermitianSpectrum.certify`, `thermal_expectation`, `grad_trace`, `fractional_power`, `z_resolvent` |
| [2. Free Probability, Subordination, and Brown Measure](#2-resonafree-free-probability-subordination-and-brown-measure) | `resona.free` | `2.1` - `2.6` (`6`) | `freeness_defect`, `cumulants`, `boxplus`, `averaged_density`, `caustic_time`, `brown_measure`, `block_subordination`, `block_caustic` |
| [3. Random Matrices, Shrinkage, and Covariance Cleaning](#3-resonarmt-random-matrices-shrinkage-and-covariance-cleaning) | `resona.rmt` | `3.1` - `3.5` (`5`) | `spikes`, `marchenko_pastur`, `mp_rank`, `shrink_singular`, `clean_covariance`, `conditional_covariance_spikes`, `dyson_ensemble`, `beta_levels` |
| [4. Certified Factorizations and Subspace Geometry](#4-resonaalgebra-certified-factorizations-and-subspace-geometry) | `resona.algebra` | `4.1` - `4.6` (`6`) | `polar`, `joint_diag`, `procrustes`, `subspace_angles`, `orthogonal_projector`, `streaming_svd`, `hermitian_dilation`, `cross_similarity` |
| [5. Koopman, Reduced Models, and Perturbation Flows](#5-resonadynamics-koopman-reduced-models-and-perturbation-flows) | `resona.dynamics` | `5.1` - `5.10` (`10`) | `koopman`, `reduced_order_model`, `carleman`, `conserved_quantities`, `track_branches`, `response_kernel`, `exceptional_point`, `thermal_correlator`, `birkhoff_probe`, `duhamel_grad` |
| [6. Discretization Defects and Pseudospectra](#6-resonadefect-discretization-defects-and-pseudospectra) | `resona.defect` | `6.1` - `6.6` (`6`) | `discretization_defect`, `richardson_limit`, `generator_symbol`, `dispersion_phase`, `smallest_singular_value`, `pseudospectrum`, `hard_points`, `semigroup_certificate` |
| [7. Nonsmooth Ravines, Exact Roots, and Krylov Solvers](#7-resonasolve-nonsmooth-ravines-exact-roots-and-krylov-solvers) | `resona.solve` | `7.1` - `7.7` (`7`) | `nonsmooth_ravine`, `polynomial_roots_exact`, `minres`, `block_cg`, `gmres`, `eigsh`, `shift_invert_eigs`, `rayleigh_polish`, `is_extractable`, `spectral_complexity` |
| [8. End-to-End Pipelines](#8-combining-subsystems-end-to-end-pipelines) | Combined | `8.1` - `8.2` (`2`) | Interior gap zoom + polish + resolvent check (`operator` + `solve` + `defect`); RMT-denoised Koopman + Wasserstein audit (`rmt` + `dynamics` + `defect`) |

---

## 1. `resona.operator`: Matrix-Free Spectroscopy and Actions

Dense eigensolvers and Cholesky factorizations demand all `N^2` entries of an operator up front; `resona.operator` asks only for its action `v -> A v` (or a black-box time stepper), turning matrix-vector products into global spectral traces, deterministic Gauss-Radau brackets, Krylov and zero-reduction Chebyshev propagators, certified fractional powers, black-box step resolvents, non-Hermitian ghost filters, and quantum thermal expectations.

### 1.1 Log-determinants, spectral extremes, error bars, and Krylov audits (`operator.probe`)

Factoring a million-variable covariance or lattice operator by Cholesky requires terabytes of memory before a single digit of `log|A|` appears, even when applying `v -> A v` takes milliseconds. Stochastic Lanczos quadrature (`SLQ`) extracts global spectral traces `Tr f(A)` and Rayleigh-Ritz extreme bounds from matrix-vector products alone: `operator.probe` runs `probes` independent Lanczos chains of length `krylov_dim`, pools their Gauss quadrature nodes and weights into a `HermitianSpectrum`, and attaches a Frobenius-Paige certificate (`krylov_cert`) verifying that the three-term recurrence stayed orthogonal to machine precision.

Two distinct error sources govern `SLQ`: finite Krylov depth `k` and Monte Carlo variance across random probe vectors. `s.trace(np.log, with_err=True)` reports the probe-to-probe standard error, while `s.trace("log", certified=True, support=(a, None))` uses Golub-Meurant Gauss-Radau quadrature to bracket the `k`-truncation error on those exact probe vectors whenever a structural lower bound `a <= lambda_min(A)` (such as a mass term or ridge floor) is known.

```python
import numpy as np
from resona import operator

g = 38
n = g * g                                         # n = 1444 lattice sites
m2 = 0.5                                          # structural floor: lambda_min >= 0.5

def mv(v):
    u = v.reshape(g, g)
    lap = 4.0 * u - np.roll(u, 1, 0) - np.roll(u, -1, 0) - np.roll(u, 1, 1) - np.roll(u, -1, 1)
    return (lap + m2 * u).ravel()

# Analytic 2-D Fourier eigenvalues (for fast ground-truth verification)
k1 = 2.0 - 2.0 * np.cos(2.0 * np.pi * np.arange(g) / g)
ev_true = (k1[:, None] + k1[None, :] + m2).ravel()
truth = float(np.sum(np.log(ev_true)))

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 138.45 ms | 33.36 MB dense allocation (1444 basis probes + O(n^3) Cholesky/eigh) | no Krylov audit
# E = np.eye(n)
# A_dense = np.column_stack([mv(E[:, j]) for j in range(n)])
# _, logdet_np = np.linalg.slogdet(A_dense)
# ev_np = np.linalg.eigvalsh(A_dense)
# ext_np = (float(ev_np[0]), float(ev_np[-1]))

# --- With resona ---
# Measured: 19.77 ms (7.0x faster) | 0.46 MB working memory (72x smaller) | certified k-bracket + KrylovCert
s = operator.probe(mv, n, krylov_dim=40, probes=12, seed=0)
est, se = s.trace(np.log, with_err=True)
lo, hi = s.trace("log", certified=True, support=(m2, None))
lam_lo, lam_hi = s.extreme()

print(f"SLQ log|A| = {est:.2f} +- {se:.2f}  (exact = {truth:.2f}, radau=[{lo:.2f}, {hi:.2f}])")
print(f"inner extremes: ({lam_lo:.6f}, {lam_hi:.6f}) vs exact ({ev_true.min():.6f}, {ev_true.max():.6f})")
print(f"KrylovCert: certified={s.krylov_cert.certified}, "
      f"resid={s.krylov_cert.residual_bound:.1e}, orth={s.krylov_cert.orthogonality_loss:.1e}")
```

On the `38 x 38` screened Poisson lattice (`n = 1444`), `operator.probe` avoids building the `33.36 MB` dense operator and finishes `7.0x` faster (`19.77 ms` vs `138.45 ms`), reading `SLQ log|A| = 1979.53 +- 4.26` against the exact `1974.16`. At `krylov_dim=40`, the Gauss-Radau `k`-truncation bracket `[1979.53, 1979.53]` has already collapsed below `10^{-2}`, showing that remaining scatter comes purely from the 12 Hutchinson probes rather than Krylov depth, while `s.extreme()` recovers the spectral interval `[0.500269, 8.499717]` from inside and `s.krylov_cert` verifies orthogonality loss of `2.1e-15`.

### 1.2 Certified bounds on quadratic forms and GP predictive variance (`operator.quadform`)

Computing a single Gaussian-process predictive variance `k_*^T (K + sigma^2 I)^{-1} k_*` via Cholesky factors an entire `N x N` dense kernel (`O(N^3)` work, `O(N^2)` RAM) just to read one scalar, while stopping an iterative solver early usually leaves an unknown truncation error. Because a quadratic form `v^H f(A) v` needs zero random probes, one Lanczos chain starting at `v` constructs orthogonal polynomials for the exact local spectral measure of `A` at `v`; when `f` has constant-sign higher derivatives (`'inv'`, `'log'`, `'sqrt'`, or `'exp'`), Golub-Meurant Gauss-Radau quadrature pins one node at a known spectral floor such as `sigma^2` to trap `v^H f(A) v` inside a deterministic mathematical enclosure `[lower, upper]`.

```python
import numpy as np
from resona import operator

n, sigma2 = 1400, 0.15
pts = np.linspace(0.0, 14.0, n, endpoint=False)
d0 = np.minimum(pts, 14.0 - pts)
fk = np.fft.rfft(np.exp(-0.5 * (d0 / 0.35) ** 2)) + sigma2
mv = lambda v: np.fft.irfft(fk * np.fft.rfft(v), n=n)

d_star = np.minimum(np.abs(pts - 7.0), 14.0 - np.abs(pts - 7.0))
k_star = np.exp(-0.5 * (d_star / 0.35) ** 2)
exact = float(k_star @ np.fft.irfft(np.fft.rfft(k_star) / fk, n=n))

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 24.31 ms | 31.36 MB dense kernel + Cholesky factor | point estimate only, no truncation bracket
# import scipy.linalg
# D_mat = np.minimum(np.abs(pts[:, None] - pts[None, :]), 14.0 - np.abs(pts[:, None] - pts[None, :]))
# A_gp = np.exp(-0.5 * (D_mat / 0.35) ** 2) + sigma2 * np.eye(n)
# c_fac, low_flag = scipy.linalg.cho_factor(A_gp)
# exact_cho = float(k_star @ scipy.linalg.cho_solve((c_fac, low_flag), k_star))

# --- With resona ---
# Measured: 1.13 ms (21.5x faster) | O(n * k) vectors | deterministic enclosure width = 4.61e-08
lo, hi = operator.quadform(mv, "inv", k_star, k=28, certified=True, support=(sigma2, None))
print(f"bracket: [{lo:.8f}, {hi:.8f}], width={hi - lo:.2e}, exact={exact:.8f}, enclosed={lo <= exact <= hi}")
```

In 28 fast matrix-vector products (`1.13 ms` vs `24.31 ms` and `31.36 MB` for dense kernel assembly plus Cholesky), `quadform` brackets the exact value `0.99518697` inside `[0.99518695, 0.99518700]` (`width = 4.61e-08`). Two hypotheses are mandatory for the enclosure guarantee: `A` must be self-adjoint, and `support[0]` must not exceed `lambda_min(A)`.

### 1.3 Action of a matrix exponential and fractional power `f(A)v` (`operator.apply`)

Calling `scipy.linalg.expm(-t L)` or `numpy.linalg.eigh(L)` just to diffuse heat `exp(-t L) v` or apply a fractional inverse `L^{-1/2} v` to one state vector destroys sparsity immediately, turning a microsecond stencil sweep into `O(N^2)` dense storage and `O(N^3)` arithmetic (`545.63 ms` on a `36 x 36` lattice). `operator.apply` never forms `f(L)`: it builds a `k`-step Lanczos (or Arnoldi, when `hermitian=False`) subspace directly from `v` and evaluates `f` only on the tiny `k x k` projected operator.

```python
import numpy as np
from resona import operator

g = 36
n = g * g                                         # n = 1296 lattice sites
mass = 0.08

def mv(v):
    u = v.reshape(g, g)
    lap = 4.0 * u - np.roll(u, 1, 0) - np.roll(u, -1, 0) - np.roll(u, 1, 1) - np.roll(u, -1, 1)
    return (lap + mass * u).ravel()

v0 = np.zeros(n)
v0[(g // 2) * g + (g // 2)] = 1.0

# Exact 2-D Fourier reference on the periodic lattice
k1 = 2.0 - 2.0 * np.cos(2.0 * np.pi * np.arange(g) / g)
lam_2d = k1[:, None] + k1[None, :] + mass
fv0 = np.fft.fft2(v0.reshape(g, g))
u_heat_ref = np.fft.ifft2(np.exp(-4.0 * lam_2d) * fv0).real.ravel()
u_frac_ref = np.fft.ifft2((1.0 / np.sqrt(lam_2d)) * fv0).real.ravel()

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 545.63 ms | 26.87 MB dense matrices | O(n^3) Pade expm + full eigendecomposition
# import scipy.linalg
# E = np.eye(n)
# L_dense = np.column_stack([mv(E[:, j]) for j in range(n)])
# u_heat_np = scipy.linalg.expm(-4.0 * L_dense) @ v0
# lam_np, V_np = np.linalg.eigh(L_dense)
# u_frac_np = V_np @ ((1.0 / np.sqrt(lam_np)) * (V_np.T @ v0))

# --- With resona ---
# Measured: 2.85 ms (191.3x faster) | O(n * k) memory | 1.80e-13 heat error, 3.24e-06 fractional error
u_heat = operator.apply(mv, lambda lam: np.exp(-4.0 * lam), v0, k=32)
u_frac = operator.apply(mv, lambda lam: 1.0 / np.sqrt(lam), v0, k=48)

print(f"exp(-4L)v error: {np.linalg.norm(u_heat - u_heat_ref):.2e},  "
      f"L^(-1/2)v error: {np.linalg.norm(u_frac - u_frac_ref):.2e}")
```

`operator.apply` cuts runtime `191.3x` (`2.85 ms` vs `545.63 ms` for dense `expm` + `eigh`) while hitting `1.80e-13` `L_2` error on `exp(-4 L) v0` at `k = 32` and `3.24e-06` on `L^{-1/2} v0` at `k = 48`. Smooth functions that decay across the upper spectrum (`exp(-t * lam)`) converge superlinearly in `k`, whereas algebraic singularities near zero (`lam^{-1/2}`) require `k` proportional to the square root of the condition number.

### 1.4 Filtering Arnoldi ghosts on non-Hermitian operators (`NonHermitianSpectrum.certify`)

Run Arnoldi iteration on a strongly non-normal advection or Grcar operator and raw Ritz values scatter across the numerical range `W(A)` instead of locking onto true eigenvalues, filling the complex plane with pseudospectral ghosts while a dense left/right `scipy.linalg.eig` biorthogonal audit costs `O(N^3)`. Calling `operator.probe(..., hermitian=False)` followed by `.certify(tol)` filters out those ghosts matrix-free with zero extra matvecs beyond the probes, intersecting small Hessenberg Arnoldi residuals, isolated Bauer-Fike perturbation discs, and cross-probe invariance.

```python
import numpy as np
from resona import operator

n_grcar = 450
planted = np.array([5.0, 6.5, -3.5])
N = n_grcar + len(planted)

def mv(v):
    out = np.empty_like(v, dtype=float)
    x = v[:n_grcar]
    y = x.copy()
    y[1:] -= x[:-1]
    y[:-1] += x[1:]
    y[:-2] += x[2:]
    out[:n_grcar] = y
    out[n_grcar:] = planted * v[n_grcar:]
    return out

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 83.47 ms | 8.21 MB dense left/right eigenbases | O(N^3) full nonsymmetric Schur + eigenvectors
# import scipy.linalg
# E = np.eye(N)
# A_dense = np.column_stack([mv(E[:, j]) for j in range(N)])
# w_np, vl_np, vr_np = scipy.linalg.eig(A_dense, left=True, right=True)
# cond_cos = np.abs(np.sum(vl_np.conj() * vr_np, axis=0))
# stable_modes = w_np[cond_cos > 0.1]

# --- With resona ---
# Measured: 3.66 ms (22.8x faster) | 132 matrix-free matvecs | planted modes recovered to 4.00e-15
cloud = operator.probe(mv, N, hermitian=False, krylov_dim=44, probes=3, seed=0)
clean = cloud.certify(tol=0.02)
worst_miss = max(float(np.min(np.abs(clean.nodes - p))) for p in planted)

print(f"raw Ritz nodes: {len(cloud.nodes)}, certified: {len(clean.nodes)}")
print(f"worst error on planted modes: {worst_miss:.2e}, numerical abscissa >= {cloud.abscissa():.3f}")
```

In `3.66 ms` (`22.8x` faster than dense left/right `scipy.linalg.eig`), `certify` strips `132` raw Arnoldi Ritz values down to `9` verified nodes, recovering all three planted eigenvalues to `4.00e-15`. At the same time, `cloud.abscissa()` (`6.500`) lower-bounds the numerical abscissa `max Re W(A)`, which controls short-time transient growth `d/dt ||exp(t A)||` at `t = 0+`.

### 1.5 Quantum thermal expectations via imaginary-time typicality (`operator.thermal_expectation`)

Exact diagonalization of an `L`-spin quantum Hamiltonian `H` of dimension `D = 2^L` requires `O(4^L)` memory and `O(8^L)` arithmetic, hitting a hard wall around `L ~ 14` even though canonical thermal averages `<O>_beta = Tr(O exp(-beta H)) / Tr(exp(-beta H))` concentrate exponentially fast around a single random vector evolved in imaginary time. `operator.thermal_expectation` turns quantum typicality directly into a matrix-free solver, evolving `probes` random states `|psi_beta> = exp(-beta H / 2) |r>` via Krylov imaginary-time actions (`114x` less memory already at `L = 11`) and reporting the Monte Carlo standard error.

```python
import numpy as np
from resona import operator

L = 11
D = 1 << L                                        # D = 2048 spin configurations
st = np.arange(D)
zz = 1 - 2 * ((st[:, None] >> np.arange(L)[None, :]) & 1)
diag = -(zz * np.roll(zz, -1, axis=1)).sum(axis=1).astype(float)
flips = st[:, None] ^ (1 << np.arange(L))[None, :]
Hmv = lambda v: diag * v - 0.8 * v[flips].sum(axis=1)

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 534.80 ms | 67.11 MB dense 2048x2048 Hamiltonian | O(8^L) exact diagonalization (-8.5547)
# E = np.eye(D)
# H_dense = np.column_stack([Hmv(E[:, j]) for j in range(D)])
# ev = np.linalg.eigvalsh(H_dense)
# w = np.exp(-0.6 * (ev - ev[0]))
# exact = float(np.sum(ev * w) / np.sum(w))

# --- With resona ---
# Measured: 26.70 ms (20.0x faster) | 0.59 MB Krylov workspace (114x smaller) | typicality + standard error
est, se = operator.thermal_expectation(Hmv, Hmv, beta=0.6, N=D, probes=12, k=36, seed=0)
print(f"<H>_beta = {est:.4f} +- {se:.4f}  (dense exact reference = -8.5547)")
```

On the 11-spin transverse-field Ising ring (`D = 2048`), `thermal_expectation` finishes `20.0x` faster (`26.70 ms` vs `534.80 ms`) and shrinks working memory `114x` (`0.59 MB` vs `67.11 MB`), giving `<H>_{0.6} = -8.7482 +- 0.2024` against the exact canonical energy `-8.5547`. Typicality variance scales inversely with the effective thermal dimension `D_eff = Tr(exp(-beta H)) / exp(-beta E_0)`: it excels at high and intermediate temperatures, and requires more probes as `beta -> inf` freezes the Boltzmann weight onto a non-degenerate ground state.

### 1.6 Differentiating `log|A(theta)|` across multiple hyperparameters (`operator.grad_trace`)

Fitting variance components or multi-kernel Gaussian random fields by textbook Cholesky materializes `P` dense `N x N` derivative matrices and inverts `A(theta)` in `O(N^3 + P N^2)` work (`92.16 MB` at `N = 1200, P = 5`) at every single optimizer step just to read `d/dtheta_j log|A(theta)| = Tr(A^{-1} dA/dtheta_j)`. `operator.grad_trace` shares Hutchinson probes across all hyperparameters at once: for each random probe `z`, one Krylov solve produces `u = f'(A) z = A^{-1} z`, collapsing every partial derivative to a fast vector inner product `u . (dA_j z)`.

```python
import numpy as np
from resona import operator

rng = np.random.default_rng(18)
n, r, P = 1200, 25, 5
Fs = [rng.standard_normal((n, r)) / np.sqrt(r) for _ in range(P)]
theta = np.array([1.4, 0.9, 2.1, 0.6, 1.2, 0.4])  # 5 block variances + noise floor

def mv(v):
    out = theta[-1] * v
    for j in range(P):
        out = out + theta[j] * (Fs[j] @ (Fs[j].T @ v))
    return out

dmvs = [(lambda v, F=Fs[j]: F @ (F.T @ v)) for j in range(P)] + [lambda v: v]

# Fast rank-125 Woodbury reference for exact verification (avoids forming 1200x1200 matrices)
F_cat = np.hstack([np.sqrt(theta[j]) * Fs[j] for j in range(P)])
cap_inv = np.linalg.inv(theta[-1] * np.eye(P * r) + F_cat.T @ F_cat)
inv_apply = lambda M: (M - F_cat @ (cap_inv @ (F_cat.T @ M))) / theta[-1]
grad_true = np.array([float(np.sum(Fs[j] * inv_apply(Fs[j]))) for j in range(P)]
                     + [float((n - np.sum(F_cat * (F_cat @ cap_inv))) / theta[-1])])

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 69.23 ms | 92.16 MB (seven dense 1200x1200 matrices + Cholesky inverse) | O(n^3 + P * n^2)
# import scipy.linalg
# Ks = [F @ F.T for F in Fs] + [np.eye(n)]
# A_dense = sum(theta[j] * Ks[j] for j in range(P + 1))
# c_fac, low_flag = scipy.linalg.cho_factor(A_dense)
# A_inv = scipy.linalg.cho_solve((c_fac, low_flag), np.eye(n))
# grad_np = np.array([float(np.sum(A_inv * Ks[j])) for j in range(P + 1)])

# --- With resona ---
# Measured: 16.36 ms (4.2x faster) | 1.20 MB thin factors (77x smaller) | 1.06% relative gradient error
grad_est, grad_se = operator.grad_trace(
    mv, dmvs, lambda lam: 1.0 / lam, N=n, k=36, probes=20, seed=0, with_err=True
)
rel_err = float(np.linalg.norm(grad_est - grad_true) / np.linalg.norm(grad_true))
print(f"block grads est={np.round(grad_est[:3], 2).tolist()} vs exact={np.round(grad_true[:3], 2).tolist()}")
print(f"noise-floor grad={grad_est[-1]:.1f} +- {grad_se[-1]:.1f} (exact {grad_true[-1]:.1f}), rel_err={rel_err:.4f}")
```

`operator.grad_trace` cuts memory `77x` (`1.20 MB` of thin factors vs `92.16 MB` of dense `1200 x 1200` matrices) and runs `4.2x` faster (`16.36 ms` vs `69.23 ms`), recovering the full 6-parameter gradient vector to `1.06%` relative error (`rel_err = 0.0106`) with per-component standard errors.

### 1.7 Zero-reduction Chebyshev propagation of `exp(sA)v` (`operator.apply`)

Propagating a quantum state or heat field `exp(s A) v` via Lanczos requires two global inner products at every step to maintain three-term orthogonality, turning distributed multi-device evolution into a synchronization bottleneck while storing an `N x k` Krylov basis, whereas `scipy.linalg.expm` materializes a dense `N x N` matrix (`2,345.92 ms` and `47.85 MB` on a `38 x 38` lattice). When `A` is Hermitian with spectrum contained in `[a, b]`, `operator.apply(..., ("exp", s), v, engine="chebyshev")` expands `exp(s A) v` in Chebyshev polynomials weighted by Miller-scaled modified Bessel coefficients `I_k(w)` (`J_k` along the imaginary axis `s = -i t`): the entire `K`-step recurrence holds just four vectors and executes **zero** inner products (`cert.inner_products == 0`).

```python
import numpy as np
import resona
from resona import operator

g_ch = 38
n_ch = g_ch * g_ch                                # n = 1444 lattice sites
m_ch = 0.25

def H_ch(v):
    u = v.reshape(g_ch, g_ch)
    lap = 4.0 * u - np.roll(u, 1, 0) - np.roll(u, -1, 0) - np.roll(u, 1, 1) - np.roll(u, -1, 1)
    return (lap + m_ch * u).ravel()

ix_ch, iy_ch = np.meshgrid(np.arange(g_ch), np.arange(g_ch), indexing="ij")
psi0_ch = np.exp(-0.15 * ((ix_ch - g_ch // 2) ** 2 + (iy_ch - g_ch // 2) ** 2)) * np.exp(0.5j * ix_ch)
psi0_ch = (psi0_ch / np.linalg.norm(psi0_ch)).ravel()

k1_ch = 2.0 - 2.0 * np.cos(2.0 * np.pi * np.arange(g_ch) / g_ch)
psi_ref_ch = np.fft.ifft2(
    np.exp(-6.0j * (k1_ch[:, None] + k1_ch[None, :] + m_ch)) * np.fft.fft2(psi0_ch.reshape(g_ch, g_ch))
).ravel()

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 2345.92 ms | 47.85 MB dense complex matrix + Pade scaling-and-squaring
# import scipy.linalg
# H_dense = np.column_stack([H_ch(e) for e in np.eye(n_ch)])
# psi_np = scipy.linalg.expm(-6.0j * H_dense) @ psi0_ch

# --- With resona ---
# Measured: 1.97 ms (1,191x faster) | 0.14 MB working memory (347x smaller) | 0 inner products in recurrence
psi_out, cert_ch = operator.apply(
    H_ch, ("exp", -6.0j), psi0_ch,
    engine="chebyshev", spectral_interval=(0.20, 8.30), certify=True,
)
try:
    operator.apply(H_ch, ("exp", -6.0j), psi0_ch, engine="chebyshev", spectral_interval=(0.20, 4.00), certify=True)
    escaped_caught = False
except resona.ResonaError:
    escaped_caught = True

print(f"K={cert_ch.K} terms, inner_products={cert_ch.inner_products}, "
      f"|err|={np.linalg.norm(psi_out - psi_ref_ch):.2e} <= bound={cert_ch.error_bound:.2e}")
print(f"accept={cert_ch.accept}, escaped interval [0.20, 4.00] caught: {escaped_caught}")
```

In `55` matrix-vector products (`1.97 ms` vs `2,345.92 ms`, `0.14 MB` vs `47.85 MB`), the Chebyshev recurrence matches exact 2-D Fourier propagation to `2.22e-15` inside a deterministic Bessel-tail plus rounding enclosure of `6.15e-12`. Because Chebyshev polynomials grow exponentially outside `[-1, 1]`, `certify=True` checks `||T_K(X) v|| <= (1 + sqrt(eps)) ||v||` after the loop and raises `ResonaError` immediately if an underestimated `spectral_interval` lets eigenvalues escape; pass `spectral_interval=None` (or a `HermitianSpectrum` from `operator.probe`) when analytical bounds are unknown.

### 1.8 Certified matrix-free fractional powers `A^beta v` (`operator.fractional_power`)

Evaluating nonlocal superdiffusion `(-Delta + m^2)^beta v` via `scipy.linalg.fractional_matrix_power` or `numpy.linalg.eigh` requires assembling all `N^2` entries and running `O(N^3)` dense eigendecomposition or Schur-Pade reductions (`2,024.88 ms` and `145.01 MB` at `N = 1024`), while truncating a polynomial expansion near `0` stalls algebraically because `lambda^beta` has a branch-point derivative singularity at the origin. `operator.fractional_power` maps Balakrishnan's integral representation onto `R` via `t = exp(y)`, where the trapezoidal (sinc) quadrature rule converges exponentially (`~ exp(-2 pi^2 / h)`) over independent shifted `MINRES` (or `GMRES` for non-Hermitian accretive operators) solves `(e^y I + A) u = v`.

```python
import numpy as np
from resona import operator

g_fp = 32
n_fp = g_fp * g_fp                                # n = 1024 lattice sites
m2_fp = 0.85

def A_fp(v):
    u = v.reshape(g_fp, g_fp)
    lap = 4.0 * u - np.roll(u, 1, 0) - np.roll(u, -1, 0) - np.roll(u, 1, 1) - np.roll(u, -1, 1)
    return (lap + m2_fp * u).ravel()

v0_fp = np.zeros(n_fp)
v0_fp[(g_fp // 2) * g_fp + (g_fp // 2)] = 1.0

k1_fp = 2.0 - 2.0 * np.cos(2.0 * np.pi * np.arange(g_fp) / g_fp)
ref_fp = np.fft.ifft2(
    ((k1_fp[:, None] + k1_fp[None, :] + m2_fp) ** 0.45) * np.fft.fft2(v0_fp.reshape(g_fp, g_fp))
).real.ravel()

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 2024.88 ms | 145.01 MB dense Schur-Pade fractional matrix power | no tail/step certificate
# import scipy.linalg
# A_dense = np.column_stack([A_fp(e) for e in np.eye(n_fp)])
# y_np = scipy.linalg.fractional_matrix_power(A_dense, 0.45).real @ v0_fp

# --- With resona ---
# Measured: 116.30 ms (17.4x faster) | 0.69 MB working memory (210x smaller) | step + widened-window certificate
fp = operator.fractional_power(A_fp, 0.45, v0_fp, rtol=1e-6, certify=True)
rel_err_fp = float(np.linalg.norm(fp.y - ref_fp) / np.linalg.norm(ref_fp))

print(f"nodes={fp.n_nodes} coarse + {fp.n_nodes_fine} fine ({fp.shift_solves} shifted MINRES solves)")
print(f"rel_err={rel_err_fp:.2e}, two-rule estimate={fp.estimate:.2e}, accept={fp.accept}")
```

Halving the sinc step `h` alone would miss an overly narrow integration window in `y = ln t`, so `certify=True` halves `h` and widens both ends of the window by `ln(10^4)` simultaneously, returning the finer rule (`rel_err = 1.70e-10`, `estimate = 6.52e-07 <= 1e-6`, `0.69 MB` vs `145.01 MB`). Positive semi-definite operators with zero modes are admissible (zero maps to zero), provided `0 < exponent < 1` and the spectrum avoids the negative real branch cut `(-infty, 0)`.

### 1.9 Resolvent `(zI - L)^{-1} rhs` from a black-box time stepper (`operator.z_resolvent`)

Legacy PDE solvers often hand you only a compiled time-stepping routine `step(u, dt) ~ exp(dt L) u` rather than the generator `L`: approximating `L` column-by-column via `(step(e_j, dt) - e_j) / dt` and solving `(z I - L_fd) y = rhs` demands `N` stepper trajectories, allocates `78.54 MB` of dense complex storage at `N = 1600`, and still stalls at `2.75e-03` relative residual under combined finite-difference and Strang splitting error. `operator.z_resolvent` forms the damped trapezoidal Laplace series `dt * (0.5 rhs + sum_{k >= 1} exp(-z k dt) S(dt)^k rhs)` across `dt, dt/2, dt/4, ...` and eliminates both quadrature and stepper error powers via Richardson extrapolation.

```python
import numpy as np
from resona import operator

n_zr = 1600
x_zr = np.linspace(0.0, 2.0 * np.pi, n_zr, endpoint=False)
kf_zr = np.fft.fftfreq(n_zr, d=1.0 / n_zr)
kr_zr = np.fft.rfftfreq(n_zr, d=1.0 / n_zr)
nu_zr = 0.015
V_zr = 0.6 + 0.45 * np.cos(x_zr) + 0.25 * np.sin(2.0 * x_zr)
rhs_zr = np.cos(x_zr) + 0.5 * np.sin(3.0 * x_zr)
z_zr = 5.5 + 1.5j

def strang_zr(u, dt):
    if np.iscomplexobj(u):
        ef = np.exp(-0.5 * dt * nu_zr * (kf_zr ** 2))
        return np.fft.ifft(ef * np.fft.fft(np.exp(-dt * V_zr) * np.fft.ifft(ef * np.fft.fft(u))))
    er = np.exp(-0.5 * dt * nu_zr * (kr_zr ** 2))
    return np.fft.irfft(er * np.fft.rfft(np.exp(-dt * V_zr) * np.fft.irfft(er * np.fft.rfft(u), n=n_zr)), n=n_zr)

def L_check(u):
    return np.fft.ifft((-nu_zr * (kf_zr ** 2)) * np.fft.fft(u)) - V_zr * u

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 166.57 ms | 78.54 MB dense 1600 x 1600 Jacobian + LU solve | operator residual stuck at 2.75e-03
# E_zr = np.eye(n_zr)
# L_fd = np.column_stack([(strang_zr(E_zr[:, j], 0.04) - E_zr[:, j]) / 0.04 for j in range(n_zr)])
# y_fd = np.linalg.solve(z_zr * E_zr - L_fd, rhs_zr)

# --- With resona ---
# Measured: 89.02 ms (1.9x faster) | 0.27 MB working memory (288x smaller) | operator residual = 1.57e-12 (1.75e9x sharper)
zr = operator.z_resolvent(
    strang_zr, z_zr, rhs_zr, dt=0.04,
    nominal_order=None, richardson_levels=4, growth_bound=-float(V_zr.min()),
)
resid_zr = float(np.linalg.norm(z_zr * zr.y - L_check(zr.y) - rhs_zr) / np.linalg.norm(rhs_zr))

print(f"observed orders={[round(p, 4) for p in zr.orders_observed]}, terms={list(zr.terms)}")
print(f"matrix-free residual={resid_zr:.2e}, estimate={zr.estimate:.2e}, accept={zr.accept}")
```

Because symmetric Strang splitting satisfies `S(-dt) S(dt) = I`, its Baker-Campbell-Hausdorff expansion contains only even powers `dt^2, dt^4, ...` (`nominal_order=None`; pass `nominal_order=p` for asymmetric `p`-th order schemes such as `RK2` or Lie-Trotter). Extrapolating four dyadic steps drives the true operator residual `||(z I - L) y - rhs|| / ||rhs||` `1.75` billion times lower than the `78.54 MB` finite-difference Jacobian (`1.57e-12` vs `2.75e-03`) in `0.27 MB` of memory, provided `Re(z)` sits strictly above the growth bound of the flow.

---

## 2. `resona.free`: Free Probability, Subordination, and Brown Measure

Classical perturbation series diverge when non-commuting operators or strong disorder mix full spectra; `resona.free` uses Voiculescu's free cumulants, scalar and heteroscedastic block Dyson subordination, Biane and Pearcey caustic equations, and Girko hermitization to predict composite and non-normal spectra deterministically without Monte Carlo ensembles.

### 2.1 Predicting the spectrum of `A + B`, cumulants, and auditing freeness (`free.freeness_defect`, `free.cumulants`, `free.boxplus`)

Knowing every eigenvalue of `A` and every eigenvalue of `B` separately leaves the eigenvalues of `A + B` free to roam across the entire Horn polytope, pushing standard workflows into dozens of `O(N^3)` Haar Monte Carlo diagonalizations. When the two eigenbases sit in generic Haar-like relative position, however, Voiculescu's free probability pins the sum down analytically: centered alternating mixed moments vanish as `O(1 / sqrt(N))`, free cumulants add (`kappa_n(A [+] B) = kappa_n(A) + kappa_n(B)`), and `free.boxplus` predicts the moments of `A + B` without ever forming `A + B`, while `free.freeness_defect` screens unknown operator pairs up front so aligned bases never slip through silently.

```python
import numpy as np
from resona import operator, free

rng = np.random.default_rng(10)
n = 500
dA = np.repeat([-1.0, 1.0], n // 2)
dB = np.linspace(-1.5, 1.5, n)
Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
B_free = Q @ np.diag(dB) @ Q.T

A_mv = lambda v: dA * v
B_free_mv = lambda v: B_free @ v
B_aligned_mv = lambda v: dB * v                   # shares A's eigenbasis: violates freeness

sA_ex = operator.HermitianSpectrum(dA, np.full(n, 1.0 / n))
sB_ex = operator.HermitianSpectrum(dB, np.full(n, 1.0 / n))
m_true = free.boxplus(sA_ex, sB_ex, order=4)

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 333.13 ms | 20 Haar QR draws + 20 dense 500x500 eigvalsh calls | no freeness check on given B
# mc_moms = []
# for _ in range(20):
#     Qm, _ = np.linalg.qr(rng.standard_normal((n, n)))
#     ev_m = np.linalg.eigvalsh(np.diag(dA) + Qm @ np.diag(dB) @ Qm.T)
#     mc_moms.append([float(np.mean(ev_m ** p)) for p in range(1, 5)])
# m_mc = np.mean(mc_moms, axis=0)

# --- With resona ---
# Measured: 10.63 ms (31.3x faster) | matrix-free freeness audit + additive cumulants + analytic boxplus
def_free = free.freeness_defect(A_mv, B_free_mv, n, probes=24, seed=0)
def_align = free.freeness_defect(A_mv, B_aligned_mv, n, probes=24, seed=0)

sA = operator.probe(A_mv, n, krylov_dim=32, probes=12, seed=1)
sB = operator.probe(B_free_mv, n, krylov_dim=32, probes=12, seed=2)
k_sum = np.add(free.cumulants(sA, order=4, on="probe"), free.cumulants(sB, order=4, on="probe"))
m_pred = free.boxplus(sA, sB, order=4)

print(f"freeness defect: Haar-rotated={def_free:.4f}, aligned={def_align:.4f}")
print(f"m2, m4 predicted: ({m_pred[1]:.4f}, {m_pred[3]:.4f}) vs exact free ({m_true[1]:.4f}, {m_true[3]:.4f}); "
      f"kappa2+kappa4=({k_sum[1]:.4f}, {k_sum[3]:.4f})")
```

`resona` replaces `333.13 ms` of Haar Monte Carlo diagonalizations with a `10.63 ms` (`31.3x` faster) matrix-free pipeline: `freeness_defect` separates the Haar-rotated pair (`0.0016`) from the aligned trap (`0.7530`) by nearly three orders of magnitude, `cumulants` reads the additive free cumulants `(kappa_2, kappa_4) = (1.7578, -1.1243)`, and `boxplus` predicts `(m_2, m_4) = (1.7582, 5.0578)` against the exact free convolution `(1.7530, 5.0327)`. Keep `order <= 6` when feeding noisy `SLQ` moments into `boxplus`, because higher cumulants amplify polynomial moment variance.

### 2.2 Disorder-averaged density of states without Monte Carlo (`free.averaged_density`, `free.subordination_contraction`)

Averaging the density of states of a disordered Hamiltonian `H = A + sigma * W` by brute-force Monte Carlo diagonalizes dozens of dense `N x N` GOE realizations and smears Lorentzian smoothing tails right across clean spectral gaps (`rho(0) = 0.0067` leakage at `eta = 0.04`). Because large-`N` Wigner disorder equals exact free additive convolution with a semicircle of variance `sigma^2`, `free.averaged_density` solves Pastur's self-consistent subordination equation `g(z) = G_A(z - sigma^2 g(z))` deterministically across the energy grid with zero realization noise, while `free.subordination_contraction` reports the fixed-point Jacobian `|T'(g_*)|` to pinpoint critical slowing down at band edges.

```python
import numpy as np
from resona import operator, free

spec = operator.HermitianSpectrum(np.array([-1.5, 1.5]), np.array([0.5, 0.5]))
xs = np.linspace(-3.0, 3.0, 121)

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 468.52 ms | 60 dense 500x500 GOE eigvalsh runs | Lorentzian eta=0.04 leaks rho(0)=0.0067 in gap
# rng_mc = np.random.default_rng(22)
# d0 = np.repeat([-1.5, 1.5], 250)
# rho_mc = {}
# for sig in (0.6, 1.8):
#     evs = [np.linalg.eigvalsh(np.diag(d0) + sig * (G + G.T) / np.sqrt(1000.0))
#            for G in (rng_mc.standard_normal((500, 500)) for _ in range(30))]
#     all_ev = np.ravel(evs)
#     rho_mc[sig] = np.mean((0.04 / np.pi) / ((xs[:, None] - all_ev[None, :]) ** 2 + 0.04 ** 2), axis=1)

# --- With resona ---
# Measured: 17.38 ms (27.0x faster) | zero Monte Carlo noise | clean gap rho(0)=0.0002 + edge diagnostics
rho_split = free.averaged_density(spec, sigma=0.6, xs=xs)
rho_merged = free.averaged_density(spec, sigma=1.8, xs=xs)
contr = free.subordination_contraction(spec, np.array([0.0, 2.38]), sigma2=0.6 ** 2)

print(f"centre density rho(0): sigma=0.6 -> {rho_split[60]:.4f}, sigma=1.8 -> {rho_merged[60]:.4f}")
print(f"contraction |T'(g*)| at gap centre x=0.0 vs band edge x=2.38: {contr.round(3).tolist()}")
```

Deterministic Pastur subordination runs `27.0x` faster (`17.38 ms` vs `468.52 ms` for 60 GOE diagonalizations) with zero realization noise: weak disorder (`sigma = 0.6`) keeps the bands cleanly split (`rho(0) = 0.0002` at default `eta = 1e-3`, versus `0.0067` smoothing leakage in Monte Carlo), while strong disorder (`sigma = 1.8`) merges them into a central dome (`rho(0) = 0.0978`). Inside the gap (`x = 0`), fixed-point contraction is fast (`0.160`), whereas right at the outer semicircle edge (`x = 2.38`) `|T'(g_*)|` approaches `1.0` (`0.999`).

### 2.3 Exact gap-closing caustics vs grid bisection (`free.caustic_time`, `free.shock_time`)

Bisecting a regularized Stieltjes grid to find the exact noise variance `t_c` at which two spectral bands collide under `mu_A [+] semicircle(t)` blurs the Euler-Tricomi cusp and biases `t_c` by `O(eta^{2/3})`, missing an asymmetric two-atom merger by `0.1295` even at `eta = 2e-3` while empirical midpoint scans (`free.shock_time`) trigger early because the collision drifts off center. `free.caustic_time` bypasses grid regularization altogether, solving Biane's exact algebraic criterion (`sum_i w_i / (u_* - lambda_i)^3 = 0` inside each genuine gap) with safeguarded extended-precision Newton iteration to nail `t_c` to 15 digits in `0.69 ms`.

```python
import numpy as np
from resona import operator, free

asym = operator.HermitianSpectrum(np.array([-1.0, 1.0]), np.array([0.2, 0.8]))
exact = 4.0 / (0.2 ** (1.0 / 3.0) + 0.8 ** (1.0 / 3.0)) ** 3

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 21.62 ms | 24-step bisection x 301-pt damped Stieltjes grid (eta=2e-3) | misses t_c by 0.1295
# zs_b = np.linspace(-0.85, 0.85, 301) + 2e-3j
# lo_t, hi_t = 0.1, 2.0
# for _ in range(24):
#     mid_t = 0.5 * (lo_t + hi_t)
#     g = -1j * np.ones_like(zs_b)
#     for _ in range(120):
#         g_new = 0.2 / (zs_b - mid_t * g + 1.0) + 0.8 / (zs_b - mid_t * g - 1.0)
#         if np.max(np.abs(g_new - g)) < 1e-9:
#             break
#         g = 0.5 * (g + g_new)
#     lo_t, hi_t = (lo_t, mid_t) if float(np.min(-np.imag(g) / np.pi)) > 5e-3 else (mid_t, hi_t)
# tc_bisect = 0.5 * (lo_t + hi_t)

# --- With resona ---
# Measured: 0.69 ms for caustic_time (31.5x faster) | 0.0 ulp error vs exact Biane formula (15 digits)
tc = free.caustic_time(asym)
ts = free.shock_time(asym, t_max=2.0, eta=1e-2)

print(f"caustic_time = {tc.t_c:.12f}  (exact Biane = {exact:.12f}, err={abs(tc.t_c - exact):.1e}, gapless={tc.gapless})")
print(f"empirical midpoint shock_time (eta=1e-2) = {ts:.4f}")
```

`free.caustic_time` runs in `0.69 ms` (`31.5x` faster than Stieltjes grid bisection) and matches the analytic two-atom formula `(Delta lambda)^2 / (w_1^{1/3} + w_2^{1/3})^3 = 1.154619118815` to machine precision (`err = 0.0e+00`), whereas grid Stieltjes bisection at `eta = 2e-3` under-estimates `t_c` at `1.0251` (`0.1295` error) and midpoint `shock_time` triggers early at `0.3646`.

### 2.4 Planar eigenvalue density of non-normal operators (`free.brown_measure`)

Perturbations of `10^{-15}` can scatter the raw eigenvalues of a strongly non-normal operator across the complex plane, yet stabilizing its planar law via Girko's hermitization `S(z) = (1/N) sum_i log sigma_i(A - zI)` by calling `scipy.linalg.svdvals(A - zI)` at every point of a `31 x 31` grid demands `961` dense `O(N^3)` SVDs (`776.84 ms` already at `N = 120`). With `exact=True`, `free.brown_measure` reduces `A` to upper Hessenberg form just once in `O(N^3)` and evaluates `log|H - zI|` in `O(N^2)` per complex shift (`23.8x` faster) before taking `(1 / 2 pi) Laplacian_z S(z)` (or runs matrix-free via `SLQ` when `exact=False`).

```python
import numpy as np
from resona import free

rng = np.random.default_rng(5)
n = 120
G = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2 * n)

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 776.84 ms | 961 dense 120x120 complex SVDs + manual 5-point Laplacian | O(grid^2 * n^3)
# import scipy.linalg
# gx = np.linspace(-1.5, 1.5, 31)
# h = gx[1] - gx[0]
# I_n = np.eye(n, dtype=complex)
# S_grid = np.array([[np.mean(np.log(np.maximum(scipy.linalg.svdvals(G - (xv + 1j * yv) * I_n), 1e-300)))
#                     for xv in gx] for yv in gx])
# mu_np = np.zeros_like(S_grid)
# mu_np[1:-1, 1:-1] = (S_grid[2:, 1:-1] + S_grid[:-2, 1:-1]
#                      + S_grid[1:-1, 2:] + S_grid[1:-1, :-2] - 4.0 * S_grid[1:-1, 1:-1]) / (2.0 * np.pi * h ** 2)

# --- With resona ---
# Measured: 32.67 ms (23.8x faster) | single Hessenberg reduction + O(n^2) sweeps | integrated mass = 1.0003
bm = free.brown_measure(G, grid=(-1.5, 1.5, -1.5, 1.5, 31), exact=True)
R = np.hypot(bm["X"], bm["Y"])
print(f"interior density = {bm['mu'][R < 0.75].mean():.4f}  (circular law 1/pi = {1/np.pi:.4f})")
print(f"exterior density = {bm['mu'][R > 1.25].mean():.4f}, integrated mass = {bm['mass']:.4f}")
```

Across all `961` shifts on the `120 x 120` complex Ginibre matrix, `brown_measure(..., exact=True)` runs `23.8x` faster (`32.67 ms` vs `776.84 ms`), recovering interior density `0.3353` against Girko's circular law `1 / pi = 0.3183`, `0.0002` outside the unit disk, and total integrated mass `1.0003`. For large sparse operators (`exact=False`), pass a small regularizer `eta` (such as `1e-2`) to smooth logarithmic singularities where the smallest singular value of `A - zI` vanishes on the support.

### 2.5 Heteroscedastic block Wigner spectra without Monte Carlo (`free.block_subordination`)

Perturb a block-diagonal Hamiltonian or layered weight matrix `H = diag(A_1, ..., A_b) + X` with inhomogeneous block variance profile `S_{kl} = N * Var(X_{ij})` and scalar free convolution (`free.boxplus`, `free.averaged_density`) collapses all `b x b` couplings into a single isotropic average `sigma_bar^2 = w^T S w`, crushing a weakly coupled central band from `rho(0) = 0.6890` down to `0.2564` (`102x` larger density MAE), while Monte Carlo diagonalization of `20` dense `1000 x 1000` realizations burns `758.27 ms` and `57.61 MB` of RAM. `free.block_subordination` solves the exact operator-valued vector Dyson equation `g_k(z) = G_k(z - sum_l S_{kl} w_l g_l(z))` via Earle-Hamilton hyperbolic contraction in `51.69 ms` with zero random draws and attaches a `BlockCert` auditing the recomputed Dyson residual, contraction rate, Herglotz half-plane sign, and Shiryaev-Roberts stall flag at every point.

```python
import math
import numpy as np
from resona import operator, free

m0, m1, m2 = 250, 350, 400
N_blk = m0 + m1 + m2
B_blk = [
    np.linspace(-2.0, -1.3, m0),
    np.linspace(-0.2, 0.2, m1),
    np.linspace(1.4, 2.1, m2),
]
S_blk = np.array([
    [1.50, 0.04, 1.15],
    [0.04, 0.02, 0.04],
    [1.15, 0.04, 1.25],
])
xs_blk = np.linspace(-3.2, 3.2, 129)
zs_blk = xs_blk + 0.03j
w_blk = np.array([m0, m1, m2], dtype=float) / N_blk
sbar2_blk = float(w_blk @ S_blk @ w_blk)
A_cat = np.concatenate(B_blk)

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 758.27 ms | 57.61 MB for 20 dense 1000x1000 eigvalsh runs; scalar Pastur misses rho(0) by 2.7x
# import scipy.linalg
# rng_b = np.random.default_rng(14)
# var_b = np.block([
#     [np.full((m0, m0), S_blk[0, 0]), np.full((m0, m1), S_blk[0, 1]), np.full((m0, m2), S_blk[0, 2])],
#     [np.full((m1, m0), S_blk[1, 0]), np.full((m1, m1), S_blk[1, 1]), np.full((m1, m2), S_blk[1, 2])],
#     [np.full((m2, m0), S_blk[2, 0]), np.full((m2, m1), S_blk[2, 1]), np.full((m2, m2), S_blk[2, 2])],
# ]) / N_blk
# evs_b = [scipy.linalg.eigvalsh(np.diag(A_cat) + (G + G.T) / math.sqrt(2))
#          for G in (rng_b.standard_normal((N_blk, N_blk)) * np.sqrt(var_b) for _ in range(20))]
# rho_mc_b = np.mean((0.03 / math.pi) / ((xs_blk[:, None] - np.ravel(evs_b)[None, :]) ** 2 + 0.03 ** 2), axis=1)

# --- With resona ---
# Measured: 51.69 ms (14.7x faster) | 2.70 MB working memory (21.4x smaller) | 8.5e-04 MAE vs 20,000-eig MC
bsub = free.block_subordination(B_blk, zs_blk, variance_profile=S_blk)
rho_iso = free.averaged_density(
    operator.HermitianSpectrum(A_cat, np.full(N_blk, 1.0 / N_blk)),
    sigma=math.sqrt(sbar2_blk), xs=xs_blk, eta=0.03,
)

mid_i = len(xs_blk) // 2
print(f"rho(0): block_subordination={bsub.density[mid_i]:.4f} (MC=0.6901) vs scalar Pastur={rho_iso[mid_i]:.4f}")
print(f"scalar isotropic MAE={np.mean(np.abs(rho_iso - bsub.density)):.4f} (102x worse than block Dyson)")
print(f"BlockCert: ok={bool(bsub.cert)}, max_resid={bsub.cert.residual.max():.2e}, "
      f"max_contraction={bsub.cert.contraction.max():.3f}")
```

`free.block_subordination` finishes `14.7x` faster (`51.69 ms` vs `758.27 ms`) in `21.4x` less memory (`2.70 MB` vs `57.61 MB`), matching the `20,000`-eigenvalue Monte Carlo bulk to `8.51e-04` MAE (`rho(0) = 0.6890` vs `0.6901`) where isotropic scalar subordination smears the protected middle block down to `0.2564`. Every query point `z` must lie strictly in the upper half-plane (`Im z > 0`), and `variance_profile` must be real, symmetric, and entrywise non-negative (a uniform profile `S == sigma^2` reproduces scalar `pastur_subordination` identically for any block sizes).

### 2.6 Non-monotone gap closing and Pearcey cusps under block noise (`free.block_caustic`)

Under inhomogeneous block flow `H(t) = diag(A_1, ..., A_b) + sqrt(t / sigma_bar^2) X`, finding the exact variance `t_c` at which the first spectral gap closes hides a geometric trap that defeats both scalar theory and grid scans: off-diagonal block coupling pushes open gaps sideways as they narrow, so **a spectral gap edge need not move monotonically in `t`**. A fixed energy `x` inside an initial gap can enter the bulk spectrum and exit back into the open gap before the two fold branches collide at the Pearcey cusp! Scalar `free.caustic_time` underpredicts `t_c` by `5.15x` (`0.006123` vs `0.031550`), fixed-`x` first-entry scans stop `14.5%` early (`0.026979`), and sweeping `12 x 8` dense `900 x 900` Monte Carlo matrices (`2,868.58 ms`, `26.23 MB`) smears the cusp under `O(N^{-2/3})` edge fluctuations. `free.block_caustic` traces the fold curve upward by pseudo-arclength continuation and polishes the Pearcey cusp `(t_c, x_star)` by Newton's method to `4.16e-16` residual.

```python
import numpy as np
from resona import free

nu_blocks = [np.array([-1.0, -0.8]), np.array([0.9, 1.0, 1.2])]
nu_S = np.array([[0.2, 1.0], [1.0, 0.1]])
x_probe = 0.95746

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 2868.58 ms | 26.23 MB for 96 dense 900x900 eigvalsh runs (O(N^{-2/3}) gap smear = 1.97e-03 at t_c)
# import math, scipy.linalg
# rng_c = np.random.default_rng(21)
# A_c = np.concatenate([np.repeat([-1.0, -0.8], 180), np.repeat([0.9, 1.0, 1.2], 180)])
# st_c = np.sqrt(np.block([[np.full((360, 360), 0.2), np.full((360, 540), 1.0)],
#                          [np.full((540, 360), 1.0), np.full((540, 540), 0.1)]]) / 900.0)
# gaps_mc = [np.mean([np.max(np.diff(ev[(ev > 0.88) & (ev < 1.02)]))
#                     for ev in (scipy.linalg.eigvalsh(np.diag(A_c) + math.sqrt(tv / 0.548) * (G + G.T) / math.sqrt(2))
#                                for G in (rng_c.standard_normal((900, 900)) * st_c for _ in range(8)))])
#            for tv in np.linspace(0.015, 0.040, 12)]

# --- With resona ---
# Measured: 494.80 ms (5.8x faster) | 0.020 MB working memory (1,311x smaller) | 4.16e-16 Pearcey cusp residual
cusp = free.block_caustic(nu_blocks, nu_S, cusp_rtol=1e-8)
b85 = free.block_caustic(nu_blocks, nu_S, t=0.85 * cusp.t_c, cusp_rtol=1e-8)
b95 = free.block_caustic(nu_blocks, nu_S, t=0.95 * cusp.t_c, cusp_rtol=1e-8)
b99 = free.block_caustic(nu_blocks, nu_S, t=0.99 * cusp.t_c, cusp_rtol=1e-8)
tc_scalar = free.caustic_time((np.concatenate(nu_blocks), np.full(5, 0.2))).t_c

print(f"block_caustic t_c={cusp.t_c:.12f} at x_star={cusp.x_star:.9f} (scalar caustic_time={tc_scalar:.12f}, 5.15x off)")
for frac, rec in ((0.85, b85), (0.95, b95), (0.99, b99)):
    lo, hi = rec.edges
    where = "in gap" if lo < x_probe < hi else "in bulk"
    print(f"t={frac:.2f}*t_c: edges=({lo:.6f}, {hi:.6f}) -> x={x_probe} {where}")
print(f"exponents: fold={b85.edge_exponent:.4f} (1/2) -> cusp={cusp.edge_exponent:.4f} (1/3), resid={cusp.residual:.2e}")
```

Watch the right edge of the `[0.9, 1.0]` gap reverse direction as cross-block noise grows: at `0.85 * t_c`, `x = 0.95746` sits cleanly inside the open gap `(0.955200, 0.957746)`; by `0.95 * t_c`, the gap has drifted left to `(0.956951, 0.957426)` so `0.95746` is immersed **inside the spectral bulk**; by `0.99 * t_c`, the right edge reverses rightward to `(0.957450, 0.957492)` so `0.95746` **exits back into the open gap** just before the Pearcey cusp closes at `(t_c, x_star) = (0.031550262717, 0.957540995)` (`494.80 ms`, `0.020 MB` vs `26.23 MB`). Along the way, `edge_exponent` captures the universal catastrophe transition from an Airy square-root fold (`0.5000`) to a Pearcey cube-root cusp (`0.3335`), and when `variance_profile` is uniform, `block_caustic` reduces with `0.0` ulp error to Biane's exact `free.caustic_time`.

---

## 3. `resona.rmt`: Random Matrices, Shrinkage, and Covariance Cleaning

Whenever feature count `N` is comparable to sample count `T`, empirical eigenvalues spread apart and empirical singular vectors tilt away from population directions; `resona.rmt` uses exact Marchenko-Pastur laws, `OptShrink`, Stieltjes rotation-invariant cleaning, second-moment `SAVE` slicing, and continuous-`beta` Dyson ensembles to separate genuine structure from finite-sample distortion.

### 3.1 Counting signal spikes above the Marchenko-Pastur bulk (`rmt.spikes`, `rmt.marchenko_pastur`, `rmt.mp_rank`)

Estimate unknown noise scale `sigma` on a spiked data matrix `X = S + sigma * Z` via the textbook RMS plug-in `||X||_F / sqrt(m * n)` and strong leading factors inflate `||X||_F`, lifting the estimated Marchenko-Pastur edge `sigma * (sqrt(m) + sqrt(n))` and hiding weaker signal spikes near the bulk edge. `rmt.spikes` strips outliers iteratively against the exact Marchenko-Pastur median to recover an unbiased `noise_sigma`, reporting both raw Baik-Ben Arous-Peche edge crossings (`spikes`) and the Frobenius-optimal Gavish-Donoho threshold rank (`gd_rank`), while `rmt.mp_rank` estimates sketch rank and an unbiased U-statistic participation ratio matrix-free from `probes` block matvecs.

```python
import numpy as np
from resona import rmt

rng = np.random.default_rng(11)
m, n = 600, 300
U, _ = np.linalg.qr(rng.standard_normal((m, 4)))
V, _ = np.linalg.qr(rng.standard_normal((n, 4)))
S = U @ np.diag([160.0, 90.0, 31.0, 23.5]) @ V.T
X = S + 0.8 * rng.standard_normal((m, n))

U_big, _ = np.linalg.qr(rng.standard_normal((1200, 6)))
V_big, _ = np.linalg.qr(rng.standard_normal((1200, 6)))
sv_big = np.array([40.0, 32.0, 26.0, 20.0, 15.0, 12.0])
mv_big = lambda v: (U_big @ (sv_big * (V_big.T @ v)) if v.ndim == 1
                    else U_big @ (sv_big[:, None] * (V_big.T @ v)))

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 138.81 ms | naive RMS noise (0.9127 vs 0.8) misses 4th spike (finds 3) + dense 1200x1200 svdvals
# import scipy.linalg
# sv_x = scipy.linalg.svdvals(X)
# sigma_naive = float(np.linalg.norm(X, "fro") / np.sqrt(m * n))
# spikes_naive = int(np.sum(sv_x > sigma_naive * (np.sqrt(m) + np.sqrt(n))))
# sv_dense = scipy.linalg.svdvals(mv_big(np.eye(1200)))
# eff_rank_np = float((np.sum(sv_dense ** 2) ** 2) / np.sum(sv_dense ** 4))

# --- With resona ---
# Measured: 13.64 ms (10.2x faster) | sigma_hat=0.8010 recovers all 4 spikes + matrix-free mp_rank
sp = rmt.spikes(X)
mp = rmt.marchenko_pastur(X)
sk_rank, eff_rank = rmt.mp_rank(mv_big, N=1200, probes=24, seed=0)

print(f"spikes={sp.spikes} (naive RMS finds 3), gd_rank={sp.gd_rank}, sigma_hat={sp.noise_sigma:.4f} (true 0.8)")
print(f"bulk edge={mp.bulk_edge_singular:.2f}; matrix-free sketch rank={int(sk_rank)}, eff_rank={eff_rank:.2f} (true 3.85)")
```

Because the two strong spikes (`160, 90`) inflate `||X||_F`, the naive RMS baseline over-estimates `sigma` at `0.9127`, shifts the threshold up to `38.17`, and misses the fourth signal completely (`3` spikes). `rmt.spikes` strips the outliers iteratively to recover `sigma_hat = 0.8010` (bulk edge `33.33`), catching all `4` spikes (`gd_rank = 3`), while `rmt.mp_rank` reads `sk_rank = 6` and `eff_rank = 3.98` in `13.64 ms` total (`10.2x` faster than dense `svdvals`). Keep in mind that Marchenko-Pastur edges assume independent entries of homogeneous variance; heavy-tailed or strongly correlated noise requires whitening or permutation calibration first.

### 3.2 Optimal singular-value shrinkage on matrices and batches (`rmt.shrink_singular`)

Truncating a noisy batch `SVD` at 90% cumulative energy pulls in dozens of pure-noise modes (`353%` relative error), calibrating rank and singular weights empirically via parallel-analysis permutations plus Gabriel `2 x 2` block holdout bi-cross-validation burns `263.32 ms` across four `360 x 200` slices (`0.974` error), and even an oracle handed the exact true rank `r = 3` stalls at `0.653` error because hard `SVD` leaves the top `r` noisy singular values unshrunk despite upward bulk repulsion and singular-vector cosine loss `(u_i^T u_i^{true}) < 1`. `rmt.shrink_singular(..., method='optshrink')` evaluates Nadakuditi's empirical D-transform directly from the observed bulk singular values in one batched pass (`17.46 ms`, `15.1x` faster), beating the rank-knowing hard-`SVD` oracle (`0.537` error) without knowing `r`, `sigma`, or the noise law.

```python
import numpy as np
from resona import rmt

rng = np.random.default_rng(12)
B, m, n = 4, 360, 200
U, _ = np.linalg.qr(rng.standard_normal((B, m, 3)))
V, _ = np.linalg.qr(rng.standard_normal((B, n, 3)))
S = (U * np.array([38.0, 27.0, 19.0])[None, None, :]) @ np.swapaxes(V, -1, -2)
X = S + 0.7 * rng.standard_normal((B, m, n))
rel = lambda A: float(np.linalg.norm(A - S) / np.linalg.norm(S))

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 263.32 ms | 10-draw parallel analysis + 12-fold Gabriel 2x2 holdout bi-CV (err=0.974); 90%-energy err=3.533; oracle r=3 err=0.653
# import scipy.linalg
# rng_pa = np.random.default_rng(99)
# mr, nc = int(0.8 * m), int(0.8 * n)
# S_bcv = np.empty_like(X)
# for b in range(B):
#     u_b, s_b, vt_b = np.linalg.svd(X[b], full_matrices=False)
#     edges = [float(scipy.linalg.svdvals(np.column_stack([X[b, rng_pa.permutation(m), j] for j in range(n)]))[0])
#              for _ in range(10)]
#     k_pa = max(int(np.sum(s_b > np.max(edges))), 1)
#     w_acc = np.zeros(k_pa)
#     for _ in range(12):
#         pr, pc = rng_pa.permutation(m), rng_pa.permutation(n)
#         ut, st, vtt = np.linalg.svd(X[b][np.ix_(pr[:mr], pc[:nc])], full_matrices=False)
#         P_l = (X[b][np.ix_(pr[mr:], pc[:nc])] @ vtt[:k_pa].T) / st[:k_pa]
#         P_r = ut[:, :k_pa].T @ X[b][np.ix_(pr[:mr], pc[nc:])]
#         M_k = np.array([np.outer(P_l[:, i], P_r[i]).ravel() for i in range(k_pa)])
#         w_fold, *_ = np.linalg.lstsq(M_k.T, X[b][np.ix_(pr[mr:], pc[nc:])].ravel(), rcond=None)
#         w_acc += np.clip(w_fold, 0.0, None) / 12.0
#     S_bcv[b] = (u_b[:, :k_pa] * w_acc) @ vt_b[:k_pa]

# --- With resona ---
# Measured: 17.46 ms for optshrink (15.1x faster) | blind to rank & sigma, lowers error to 0.537 (beats oracle r=3 hard SVD 0.653)
S_opt = rmt.shrink_singular(X, method="optshrink")
S_hard = rmt.shrink_singular(X, method="hard")

print(f"batch={S_opt.shape}; rel error raw={rel(X):.3f}, GD-hard={rel(S_hard):.3f} (oracle r=3 is 0.653), "
      f"optshrink={rel(S_opt):.3f}")
```

In a single batched `SVD` pass (`17.46 ms` vs `263.32 ms` for parallel-analysis plus holdout bi-cross-validation), blind `OptShrink` drops the relative Frobenius error to `0.537`, outperforming 90%-energy truncation (`3.533`), Gabriel block holdout cross-validation (`0.974`), Gavish-Donoho hard thresholding (`0.645`), and even the rank-knowing hard-`SVD` oracle (`0.653`).

### 3.3 Rotation-invariant covariance and precision cleaning (`rmt.clean_covariance`)

Estimate `N = 280` rotated features from `T = 560` observations (`q = N / T = 0.5`) and finite-sample eigenvalue repulsion crowds small sample eigenvalues toward zero: `np.linalg.inv(C)` blows precision Frobenius error up to `35.84`, analytical linear Ledoit-Wolf shrinkage `(1 - alpha) C + alpha mu I` drags genuine factor spikes down a rigid line (`11.26` covariance error, `8.27` precision error), and tuning shrinkage via 30-split sample-splitting cross-validation burns `413.52 ms` of `np.linalg.eigh` sweeps (`14.83` covariance error, `3.29` precision error). `rmt.clean_covariance` implements Bun-Bouchaud-Potters rotation-invariant estimation (`RIE`) in one pass (`9.11 ms`, `45.4x` faster), shrinking each eigenvalue nonlinearly through the empirical Stieltjes transform (`6.59` covariance error) and cutting precision error `11.7x` (`3.07`) via leave-one-out `'reciprocal'` inversion.

```python
import numpy as np
from resona import rmt

rng = np.random.default_rng(14)
N, T = 280, 560
q = N / T
Q_pop, _ = np.linalg.qr(rng.standard_normal((N, N)))
pop = np.geomspace(0.8, 1.4, N)
pop[-3:] = [5.0, 9.0, 18.0]
Sigma = (Q_pop * pop) @ Q_pop.T
Prec_true = (Q_pop * (1.0 / pop)) @ Q_pop.T

X = (rng.standard_normal((T, N)) * np.sqrt(pop)) @ Q_pop.T
C = (X.T @ X) / T

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 413.52 ms | naive inv(C) prec err=35.84; linear LW cov=11.26, prec=8.27; 30-split eigh CV cov=14.83, prec=3.29
# prec_naive = np.linalg.inv(C)
# mu_tr = np.trace(C) / N
# num_lw = float(np.sum((X ** 2).T @ (X ** 2)) / (T ** 2) - np.sum(C ** 2) / T)
# alpha_lw = float(np.clip(num_lw / max(float(np.sum((C - mu_tr * np.eye(N)) ** 2)), 1e-12), 0.0, 1.0))
# C_lw = (1.0 - alpha_lw) * C + alpha_lw * mu_tr * np.eye(N)
# rng_cv = np.random.default_rng(7)
# alphas = np.linspace(0.05, 0.75, 9)
# scores = np.zeros(len(alphas))
# n_tr = int(0.8 * T)
# for _ in range(30):
#     perm = rng_cv.permutation(T)
#     ltr, Utr = np.linalg.eigh((X[perm[:n_tr]].T @ X[perm[:n_tr]]) / n_tr)
#     Cva = (X[perm[n_tr:]].T @ X[perm[n_tr:]]) / (T - n_tr)
#     diag_va = np.einsum("ni,nm,mi->i", Utr, Cva, Utr)
#     for idx_a, a_ in enumerate(alphas):
#         l_sh = (1.0 - a_) * ltr + a_ * float(np.mean(ltr))
#         scores[idx_a] += float(np.sum(diag_va / l_sh + np.log(l_sh)))
# best_a = float(alphas[int(np.argmin(scores))])
# P_cv = np.linalg.inv((1.0 - best_a) * C + best_a * mu_tr * np.eye(N))

# --- With resona ---
# Measured: 9.11 ms (45.4x faster than 30-split CV) | RIE cuts cov error to 6.59 and slashes precision error 11.7x to 3.07
cov_rie = rmt.clean_covariance(C, q)
prec_rie = rmt.clean_covariance(C, q, inverse=True, precision="reciprocal")

print(f"covariance Frobenius error: sample={np.linalg.norm(C - Sigma):.2f} (LW=11.26, CV=14.83) -> RIE={np.linalg.norm(cov_rie.matrix - Sigma):.2f}")
print(f"precision  Frobenius error: naive inv(C)=35.84 (LW=8.27, CV=3.29) -> RIE={np.linalg.norm(prec_rie.matrix - Prec_true):.2f}")
```

At `q = 0.5` (`N = 280, T = 560`), `rmt.clean_covariance` finishes `45.4x` faster than 30-split sample-splitting cross-validation (`9.11 ms` vs `413.52 ms`), cutting covariance Frobenius error from `13.92` (`11.26` under linear Ledoit-Wolf, `14.83` under log-likelihood CV) down to `6.59` and reducing precision error `11.7x` from `35.84` to `3.07` without touching raw observations `X`. Note that `RIE` is equivariant under orthogonal rotations and keeps sample eigenvectors intact; when `Sigma^{-1}` is known to be coordinate-sparse rather than rotationally generic, graphical Lasso estimators encode a different structural prior.

### 3.4 Detecting nonlinear second-moment features (`rmt.conditional_covariance_spikes`)

Feed the symmetric quadratic response `y = x_0^2 + 0.9 x_1 x_2 + noise` to linear correlation, `OLS`, `PCA`, or first-moment sliced inverse regression (`SIR`) and every one of them goes blind (`37.8%` subspace overlap, barely above `25%` random guessing in `R^{12}`) because conditional slice means `E[x_j | y]` vanish identically by symmetry. `rmt.conditional_covariance_spikes` reads the second-moment channel via sliced average variance estimation (`SAVE`): it whitens `X`, forms `M = sum_h p_h (I - Cov(z | h))^2` across quantile slices of `y`, and calibrates the active subspace dimension automatically against permutation null ceilings (`98.9%` overlap).

```python
import numpy as np
from resona import rmt

rng = np.random.default_rng(15)
X = rng.standard_normal((1200, 12))
y = X[:, 0] ** 2 + 0.9 * X[:, 1] * X[:, 2] + 0.15 * rng.standard_normal(1200)

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 0.34 ms for first-moment SIR (fails: 37.8% overlap, near random 3/12=25%) | 3.05 ms for 22-line manual permutation harness
# Xc = X - X.mean(axis=0)
# w_c, V_c = np.linalg.eigh((Xc.T @ Xc) / len(Xc))
# Z = Xc @ (V_c * (1.0 / np.sqrt(w_c))) @ V_c.T
# slices = np.array_split(np.argsort(y), 10)
# M_sir = sum((len(idx) / len(y)) * np.outer(Z[idx].mean(0), Z[idx].mean(0)) for idx in slices)
# dirs_sir = np.linalg.eigh(M_sir)[1][:, -3:]
# overlap_sir = float(np.linalg.norm(dirs_sir[:3, :]) ** 2 / 3.0)

# --- With resona ---
# Measured: 2.74 ms | 1 call replaces 22 lines of whitening + permutation null calibration | 98.9% subspace overlap
cs = rmt.conditional_covariance_spikes(X, y, n_slices=10, n_permutations=20, seed=0)
overlap = float(np.linalg.norm(cs.directions[:3, :cs.spikes]) ** 2 / cs.spikes)

print(f"detected spikes={cs.spikes} (perm threshold={cs.threshold:.3f}, top eig={cs.eigenvalues[0]:.3f})")
print(f"mean subspace overlap with true (x0, x1, x2) span: {overlap:.3f}  (first-moment SIR = 0.378)")
```

Where first-moment `SIR` captures only `37.8%` overlap (barely above the `25.0%` random-subspace baseline in `R^{12}`), `conditional_covariance_spikes` finishes in `2.74 ms`, flags `3` significant directions (`1.467` vs permutation ceiling `0.180`), and recovers `98.9%` of the true `(x_0, x_1, x_2)` span. Because each slice estimates a `d x d` covariance matrix, sample size `n` should comfortably exceed `n_slices * d`.

### 3.5 Continuous-beta Dyson ensembles, chaos classification, and `O(N)` Beta unfolding (`rmt.dyson_ensemble`, `rmt.classify_ensemble`, `rmt.beta_levels`)

Testing quantum-chaos spacing laws and smooth unfolding baselines in raw NumPy forces you to wire separate `GOE`, `GUE`, and `2N x 2N` quaternion `GSE` blocks, diagonalize dense `N x N` matrices on Dumitriu-Edelman `chi_{beta k}` models (since `numpy.linalg` lacks a tridiagonal eigensolver), and average a dozen `O(N^3)` `GUE` realizations (`1,185.62 ms`, `40.98 MB` at `N = 800`) just to approximate smooth semicircle quantiles. `rmt.dyson_ensemble(beta, n)` unifies classical `beta in {1, 2, 4}` and `O(N)` tridiagonal Dumitriu-Edelman draws for continuous `beta > 0` on `[-2, 2]`; `rmt.level_spacing_ratio` and `rmt.classify_ensemble` separate integrable Poisson (`<r> ~ 0.386`) from chaotic repulsion (`~0.536` `GOE`, `0.603` `GUE`, `0.676` `GSE`); and `rmt.beta_levels` unfolds `N` smooth single-band quantiles analytically in `O(N)` work (`49.20 ms` total, `24.1x` faster).

```python
import numpy as np
from resona import rmt

n, n_sym = 800, 280

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 1185.62 ms | 40.98 MB: manual GOE/GUE/2n-quaternion GSE, dense 800x800 chi_{beta k} eigvalsh, and 12-draw 800x800 GUE unfolding average (err/span = 0.0622)
# rng_np = np.random.default_rng(1)
# G1 = rng_np.standard_normal((n_sym, n_sym))
# ev_goe_np = np.linalg.eigvalsh((G1 + G1.T) / np.sqrt(4.0 * n_sym))
# G2 = rng_np.standard_normal((n_sym, n_sym)) + 1j * rng_np.standard_normal((n_sym, n_sym))
# ev_gue_np = np.linalg.eigvalsh((G2 + G2.conj().T) / np.sqrt(8.0 * n_sym))
# Xq = rng_np.standard_normal((n_sym, n_sym)) + 1j * rng_np.standard_normal((n_sym, n_sym))
# Yq = rng_np.standard_normal((n_sym, n_sym)) + 1j * rng_np.standard_normal((n_sym, n_sym))
# Aq, Bq = 0.5 * (Xq + Xq.conj().T), 0.5 * (Yq - Yq.T)
# ev_gse_np = np.linalg.eigvalsh(np.block([[Aq, Bq], [-Bq.conj(), Aq.conj()]]) / np.sqrt(4.0 * n_sym))[::2]
# d_tri = rng_np.normal(0.0, np.sqrt(2), size=n)
# off_tri = np.sqrt(rng_np.chisquare(1.5 * np.arange(n - 1, 0, -1)))
# ev_frac_np = np.linalg.eigvalsh((np.diag(d_tri) + np.diag(off_tri, 1) + np.diag(off_tri, -1)) / np.sqrt(3.0 * n))
# mc_gue = np.mean([np.linalg.eigvalsh((Gm + Gm.conj().T) / np.sqrt(8.0 * n))
#                   for Gm in (rng_np.standard_normal((n, n)) + 1j * rng_np.standard_normal((n, n)) for _ in range(12))], axis=0)

# --- With resona ---
# Measured: 49.20 ms (24.1x faster, 16.88 MB) | O(N) tridiagonal beta=1.5 + chaos classifier + exact O(N) Beta semicircle closure (2.66e-15 ulp)
ev_goe = rmt.dyson_ensemble(1, n_sym, seed=1)
ev_gue = rmt.dyson_ensemble(2, n_sym, seed=4)
ev_gse = rmt.dyson_ensemble(4, n_sym, seed=3)
ev_frac = rmt.dyson_ensemble(1.5, n, seed=0)

cls_goe, _ = rmt.classify_ensemble(ev_goe)
cls_gue, _ = rmt.classify_ensemble(ev_gue)
cls_gse, _ = rmt.classify_ensemble(ev_gse)
beta_sc = rmt.beta_levels(-2.0, 2.0, 0.0, 1.0, n)
mean_gap = float(np.mean(np.abs(beta_sc - ev_frac)) / 4.0)

print(f"<r>: GOE={rmt.level_spacing_ratio(ev_goe):.3f} ({cls_goe}), beta=1.5 -> {rmt.level_spacing_ratio(ev_frac):.3f}, "
      f"GUE={rmt.level_spacing_ratio(ev_gue):.3f} ({cls_gue}), GSE={rmt.level_spacing_ratio(ev_gse):.3f} ({cls_gse})")
print(f"800-level Beta closure vs beta=1.5 semicircle mean error / span: {mean_gap:.4f}")
```

`resona` finishes `24.1x` faster (`49.20 ms` vs `1,185.62 ms`, `16.88 MB` vs `40.98 MB`): `<r>` steps cleanly from `0.511 (GOE)` through `0.566 (beta=1.5)` and `0.642 (GUE)` to `0.678 (GSE)`, and `beta_levels` evaluates the exact `Beta(3/2, 3/2)` semicircle quantiles on `[-2, 2]` to `2.66e-15` (`0.07%` empirical deviation against the single `800`-level `beta = 1.5` draw, vs `6.22%` error in a 12-draw `GUE` Monte Carlo average). One essential physics caveat: always project a physical Hamiltonian into a single symmetry sector (fixed momentum, parity, and conserved charge) before computing spacing ratios, since superposing independent chaotic sectors erases level repulsion and mimics integrable Poisson statistics.

---

## 4. `resona.algebra`: Certified Factorizations and Subspace Geometry

Textbook dense factorizations promote pure-noise singular vectors to unit weight, scramble degenerate subspaces, lose half of float64 precision on micro-radian angles, and materialize dense block matrices; `resona.algebra` pairs `O(m n)` Freivalds witnesses with RMT denoising, joint Jacobi diagonalization, cancellation-free subspace geometry, constant-RAM streaming `SVD`, and `O(L m)` commutator order statistics.

### 4.1 Batched, denoised polar factorization with Freivalds witness (`algebra.polar`)

Run textbook polar decomposition (`scipy.linalg.polar`) on a noisy `(4, 600, 300)` rectangular batch and it promotes all 296 pure-noise singular directions in every slice to full unit weight `1.0`, inflating the isometric factor error past `860%` (`rel_err = 8.614`) while deterministic verification of `P >= 0`, `Q^H Q = I`, and `Q P = X` costs another `O(m n^2)` per slice.

Passing `denoise="optshrink"` with `solver="randomized"` sketches the shared signal subspace across the batch, estimates the Marchenko-Pastur noise floor from the residual Frobenius energy, shrinks retained singular modes continuously in `[0, 1]`, and attaches a 30-probe `FreivaldsCertificate` auditing `s >= -tau`, `V^H V = I`, and `X_hat (V r) = U_hat (V (s * r))` in `O(m n k)` operations.

```python
import numpy as np
from resona import algebra

rng = np.random.default_rng(20)
B, m, n = 4, 600, 300
U, _ = np.linalg.qr(rng.standard_normal((B, m, 4)))
V, _ = np.linalg.qr(rng.standard_normal((B, n, 4)))
U_clean = U @ np.swapaxes(V, -1, -2)
S = (U * np.array([52.0, 40.0, 31.0, 25.0])[None, None, :]) @ np.swapaxes(V, -1, -2)
X = S + 0.6 * rng.standard_normal((B, m, n))

# --- Without resona (standard NumPy/SciPy stand) ---
# 63.11 ms | 10 lines | rel_err = 8.614 (inflates all 296 pure-noise modes to 1.0; O(m n^2) check)
# from scipy.linalg import polar as sp_polar
# Qs, ok = [], True
# for b in range(X.shape[0]):
#     Qb, Pb = sp_polar(X[b])
#     ev_min = np.linalg.eigvalsh(0.5 * (Pb + Pb.T))[0]
#     orth = np.linalg.norm(Qb.T @ Qb - np.eye(n))
#     fact = np.linalg.norm(Qb @ Pb - X[b]) / np.linalg.norm(X[b])
#     ok = ok and (ev_min >= -1e-10) and (orth < 1e-10) and (fact < 1e-10)
#     Qs.append(Qb)
# Q_raw = np.stack(Qs)

# --- With resona ---
# 17.81 ms (3.54x faster) | 1 line | rel_err = 0.624 (13.8x lower error), ranks = [4, 4, 4, 4], certified
p_opt = algebra.polar(X, denoise="optshrink", solver="randomized", rank=10)

err_opt = float(np.linalg.norm(p_opt.factor - U_clean) / np.linalg.norm(U_clean))
print(f"cert={p_opt.certificate.accept}, ranks={p_opt.rank.tolist()}, optshrink rel_err={err_opt:.3f}")
```

On this `(4, 600, 300)` stack, unshrunk `scipy.linalg.polar` blows up the 296 noise singular vectors to unit singular value (`relative error = 8.614`), whereas randomized `OptShrink` isolates rank `[4, 4, 4, 4]`, cuts the relative error 13.8-fold to `0.624`, and finishes 3.54x faster (`17.81 ms` vs `63.11 ms`) with `certificate.accept = True`. Note that when `denoise` is enabled, `p_opt.factor` is a strict contraction (`||U_hat||_2 <= 1`) rather than an exact partial isometry; pass `denoise="bulk_filter", solver="polynomial"` when you need hard 0/1 weights above the Marchenko-Pastur edge.

### 4.2 Approximate joint diagonalization and non-commutativity alarms (`algebra.joint_diag`)

Diagonalizing a single matrix `np.linalg.eigh(comm[0])` to find the shared eigenbasis of a commuting family `{A_m}` breaks down whenever `comm[0]` has clustered or degenerate eigenvalues (arbitrary rotations inside the degenerate block scramble the remaining slices to `off_F = 6.9528`), while optimizing `U = scipy.linalg.expm(S)` over `SO(20)` skew-symmetric generators with `BFGS` burns `901.92 ms` (`off_F = 1.2211`) and gives zero warning when the input matrices do not commute at all.

`algebra.joint_diag` sweeps vectorized round-robin Jacobi rotations across all `K` matrices simultaneously (`94.38 ms`, `9.56x` faster, `14.2x` less memory), certifies orthogonality, first-order Jacobi stationarity `sum_m [D_m, U^H H_m U] = 0`, and a Hutchinson off-diagonal residual band, and runs a Shiryaev-Roberts change-point detector on per-sweep rotation sines to separate genuine convergence (`stalled=False`) from non-commuting contraction collapse (`stalled=True`).

```python
import numpy as np
from resona import algebra

rng = np.random.default_rng(21)
n, K = 20, 5
Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
d0 = np.repeat(np.linspace(-1.5, 1.5, n // 4), 4) + 1e-3 * rng.standard_normal(n)
diags = [d0] + [rng.uniform(-2.0, 2.0, n) for _ in range(K - 1)]
comm = np.stack([
    Q @ np.diag(d) @ Q.T + 5e-3 * (lambda Z: 0.5 * (Z + Z.T))(rng.standard_normal((n, n)))
    for d in diags
])
noncomm = rng.standard_normal((K, n, n))
noncomm = 0.5 * (noncomm + np.swapaxes(noncomm, -1, -2))

# --- Without resona (standard NumPy/SciPy stand) ---
# 901.92 ms | 18 lines | single eigh off_F = 6.9528 (scrambles clusters); SO(20) expm BFGS stalls at off_F = 1.2211 with no non-commutativity alarm
# import scipy.linalg, scipy.optimize
# iu = np.triu_indices(n, 1)
# _, U_single = np.linalg.eigh(comm[0])
# def bfgs_jd(stack):
#     def obj(theta):
#         S = np.zeros((n, n)); S[iu] = theta; S -= S.T
#         U = scipy.linalg.expm(S)
#         M = U.T[None] @ stack @ U[None]
#         M[:, np.arange(n), np.arange(n)] = 0.0
#         return float(np.sum(M ** 2))
#     res = scipy.optimize.minimize(obj, np.zeros(len(iu[0])), method="BFGS", options={"maxiter": 90})
#     S = np.zeros((n, n)); S[iu] = res.x; S -= S.T
#     return scipy.linalg.expm(S)
# U_bfgs_c, U_bfgs_nc = bfgs_jd(comm), bfgs_jd(noncomm)

# --- With resona ---
# 94.38 ms (9.56x faster, 14.2x less RAM) | 2 lines | comm off_F = 0.1383 (50.3x lower than single eigh, 8.8x lower than BFGS, certified); noncomm stalled = True
rc = algebra.joint_diag(comm)
rnc = algebra.joint_diag(noncomm)

print(f"nearly commuting: off_F={rc.off_F:.4f}, converged={rc.converged}, stalled={rc.stalled}, cert={rc.certificate.accept}")
print(f"non-commuting   : off_F={rnc.off_F:.3f}, converged={rnc.converged}, stalled={rnc.stalled}, cert={rnc.certificate.accept}")
```

Because `comm[0]` has fourfold eigenvalue clusters, `eigh(comm[0])` leaves a `6.9528` off-diagonal residual across the remaining four slices and `SO(20)` `BFGS` over `expm(S)` burns `901.92 ms` stalling at `1.2211`, whereas `algebra.joint_diag` resolves all clusters jointly (`off_F = 0.1383`, `9.56x` faster, `cert=True`). On the independent symmetric stack `noncomm`, `stalled=True` and `converged=False` immediately report that no joint eigenbasis exists. Note that Jacobi sweeps require explicit matrix entries (`O(K n^3)` work) and reject matrix-free callables.

### 4.3 Similarity Procrustes, tiny subspace angles, and low-rank projectors (`algebra.procrustes`, `algebra.subspace_angles`, `algebra.orthogonal_projector`)

Compute the principal angle between two tall `2000 x 6` subspaces tilted by `10^{-9}` radians via `arccos(svd(Q_A^T Q_B))` and float64 square-root cancellation in `arccos(1 - theta^2 / 2)` wipes out half your digits (`4.215e-08` rad), while forming dense `2000 x 2000` projector differences `arcsin(||P_A - P_B||_2)` to avoid cosine cancellation burns `579.41 ms` and `61.22 MB` of RAM; two sibling primitives in standard NumPy and SciPy carry equally sharp traps:

1. `scipy.linalg.orthogonal_procrustes(A, B)` solves only rigid `||A R - B||_F` (`scale = 1`, 2-D arrays only), leaving a `215.569` residual whenever `B` differs by an isotropic scale factor `c`.
2. Cosine `arccos(svd(Q_A^T Q_B))` loses precision below `10^{-7}` radians, whereas dense `m x m` projector gaps explode in `O(m^3)` time and `O(m^2)` memory on tall frames.
3. Forming an orthogonal projector via `A @ np.linalg.pinv(A)` projects onto every noisy singular column (`3.001` error) instead of the true low-rank signal span.

`algebra.procrustes(..., scaling=True)`, `algebra.subspace_angles` (thin compact `SVD` with Bjorck-Golub sine switching below `pi / 4`), and `algebra.orthogonal_projector(..., rank=k)` handle all three in `0.53 ms` (`1,101x` faster, `25x` less memory).

```python
import numpy as np
from resona import algebra

rng = np.random.default_rng(22)
m, p = 2000, 12
A = rng.standard_normal((m, p))
Q_true, _ = np.linalg.qr(rng.standard_normal((p, p)))
B = 2.4 * (A @ Q_true) + 0.02 * rng.standard_normal((m, p))

Q_amb, _ = np.linalg.qr(rng.standard_normal((m, 8)))
SubA = Q_amb[:, :6]
SubB = np.column_stack([Q_amb[:, :5], np.cos(1e-9) * Q_amb[:, 5] + np.sin(1e-9) * Q_amb[:, 6]])

Q_pr, _ = np.linalg.qr(rng.standard_normal((400, 6)))
A_noisy = Q_pr[:, :3] @ np.diag([25.0, 15.0, 9.0]) @ rng.standard_normal((3, 12)) + 0.05 * rng.standard_normal((400, 12))
P_true = Q_pr[:, :3] @ Q_pr[:, :3].T

# --- Without resona (standard NumPy/SciPy stand) ---
# 579.41 ms | 61.22 MB | Procrustes resid = 215.569; arccos angle = 4.215e-08 vs 1e-9 (dense PA - PB takes 579 ms); pinv proj err = 3.001
# import scipy.linalg
# R_sp, _ = scipy.linalg.orthogonal_procrustes(A, B)
# res_unscaled = float(np.linalg.norm(A @ R_sp - B))
# QA_n, _ = np.linalg.qr(SubA)
# QB_n, _ = np.linalg.qr(SubB)
# ang_arccos = float(np.arccos(np.clip(np.linalg.svd(QA_n.T @ QB_n, compute_uv=False), -1.0, 1.0)).max())
# ang_proj = float(np.arcsin(np.clip(scipy.linalg.svdvals((QA_n @ QA_n.T) - (QB_n @ QB_n.T))[0], 0.0, 1.0)))
# P_pinv = A_noisy @ np.linalg.pinv(A_noisy)

# --- With resona ---
# 0.53 ms (1,101x faster, 2.44 MB) | 3 lines | scale = 2.3997 (resid = 3.089, 69.8x lower); angle = 1.000000e-09; proj err = 6.799e-02
pr = algebra.procrustes(A, B, scaling=True)
ang_max = float(algebra.subspace_angles(SubA, SubB).max())
P_rk = algebra.orthogonal_projector(A_noisy, rank=3)

err_proj = float(np.linalg.norm(P_rk - P_true))
print(f"scale={pr.scale:.4f}, resid={pr.residual:.3f}; max_angle={ang_max:.6e} rad; proj_err={err_proj:.3e}")
```

`procrustes(..., scaling=True)` recovers `scale = 2.3997` and slashes the alignment residual `69.8x` from `215.569` to `3.089`. `subspace_angles` nails the `1.000000e-09` radian tilt in `O(m p^2)` thin operations (`1,101x` faster than dense `2000 x 2000` projector SVD, where cosine `arccos` misreports `4.215e-08` rad), and `orthogonal_projector(..., rank=3)` cuts projector error `44.1x` (`3.001 -> 0.0680`). Note that `procrustes` and `orthogonal_projector` batch natively over leading dimensions `(..., m, n)`, whereas `subspace_angles` takes 2-D inputs `(m, p)` and `(m, q)`.

### 4.4 Constant-memory streaming SVD with deterministic error bound (`algebra.streaming_svd`)

Concatenating `40` arriving `2400 x 32` state minibatches (`1,280` snapshots total) with `np.hstack` for a batch `SVD` pins the entire `m x N` history in RAM (`24,000 KB` matrix, `106.26 MB` peak `SVD` workspace vs a `225.0 KB` streaming core), pays `O(m N^2)` dense bidiagonalization (`612.94 ms`), and still forces a second full pass over dead blocks just to measure the projection error `||X - U U^H X||_F`.

`algebra.streaming_svd` runs Brand's incremental update on a core of width `rank + oversample` using two-pass Classical Gram-Schmidt and `QR` re-orthonormalization (`40.64 ms`, `15.1x` faster). Working memory stays fixed at `O(m * (rank + oversample))` regardless of stream length `N`, and summing the Frobenius norms of discarded core singular values produces a rigorous deterministic triangle-inequality bound `truncation_error_bound >= ||X - U U^H X||_F` in a single pass.

```python
import numpy as np
from resona import algebra

rng = np.random.default_rng(23)
m, N, chunk = 2400, 1280, 32
U0, _ = np.linalg.qr(rng.standard_normal((m, 4)))
V0, _ = np.linalg.qr(rng.standard_normal((N, 4)))
sv_true = np.array([60.0, 38.0, 21.0, 11.0])
blocks = [(U0 * sv_true) @ V0[i:i + chunk].T + 0.03 * rng.standard_normal((m, chunk)) for i in range(0, N, chunk)]

# --- Without resona (standard NumPy/SciPy stand) ---
# 612.94 ms | 5 lines | 24,000.0 KB dense (m x N) matrix (106.26 MB peak SVD RAM) + second pass over X for residual = 52.434
# X_full = np.hstack(blocks)
# U_f, s_f, _ = np.linalg.svd(X_full, full_matrices=False)
# U_top = U_f[:, :4]
# err_full = float(np.linalg.norm(X_full - U_top @ (U_top.T @ X_full), "fro"))
# sv_batch = s_f[:4]

# --- With resona ---
# 40.64 ms (15.1x faster) | 1 line | 225.0 KB working core (106.7x smaller), single-pass deterministic error bound
st = algebra.streaming_svd((b for b in blocks), rank=4, oversample=8)

X_check = np.hstack(blocks)
true_err = float(np.linalg.norm(X_check - st.basis @ (st.basis.T @ X_check), "fro"))
print(f"samples={st.n_samples}, sv={np.round(st.singular_values, 2).tolist()}")
print(f"true_err={true_err:.3f} <= bound={st.truncation_error_bound:.3f}")
```

Across `1,280` streamed columns of dimension `2,400`, `streaming_svd` finishes `15.1x` faster (`40.64 ms` vs `612.94 ms`), holds a `2400 x 12` core (`225.0 KB` vs `24,000.0 KB` materialized, a `106.7x` reduction), matches the batch singular values `[60.0, 38.06, 21.06, 11.15]` to four digits, and bounds `true_err = 52.434 <= 335.345` without touching old blocks again. Keep in mind that the triangle-inequality bound sums step-by-step discards, so on white noise it grows conservatively as `O(sqrt(num_blocks))` above the true Frobenius residual; when `rank(X) <= rank + oversample`, the recovery is exact to machine precision.

### 4.5 Matrix-free Jordan-Wielandt Hermitian dilation (`algebra.hermitian_dilation`)

Assembling the `(m + n) x (m + n)` Jordan-Wielandt Hermitian dilation `[[0, X], [X^H, 0]]` with `np.block` to read rectangular singular values `sigma_i` as symmetric eigenvalues `+-sigma_i` turns a sparse `800 x 500` operator into `12.89 MB` of dense zeros and `O((m + n)^3)` `eigvalsh` work.

When given a `scipy.sparse.linalg.LinearOperator` (any object exposing `shape`, `matvec`, and `rmatvec`), `algebra.hermitian_dilation` returns a zero-allocation matrix-free Hermitian operator ready to feed directly into `operator.probe` or Lanczos routines.

```python
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator
from resona import algebra, operator

rng = np.random.default_rng(24)
m, n = 800, 500
X_sp = sp.random(m, n, density=0.012, format="csr", random_state=rng) + sp.eye(m, n, format="csr") * 2.5
X_linop = LinearOperator((m, n), matvec=lambda v: X_sp @ v, rmatvec=lambda u: X_sp.T @ u, dtype=float)

# --- Without resona (standard NumPy/SciPy stand) ---
# 64.13 ms | 5 lines | 12.89 MB dense (1300 x 1300) block matrix + O((m + n)^3) eigvalsh
# X_d = X_sp.toarray()
# H_dense = np.block([[np.zeros((m, m)), X_d], [X_d.T, np.zeros((n, n))]])
# ev_hd = np.linalg.eigvalsh(H_dense)
# smax_dense = float(ev_hd[-1])
# m2_dense = float(np.mean(ev_hd ** 2))

# --- With resona ---
# 18.13 ms (3.54x faster) | 2 lines | 0 MB dense allocation; smax = 6.6542 (exact to 4 decimals)
H_mf = algebra.hermitian_dilation(X_linop)
spec = operator.probe(H_mf, krylov_dim=48, probes=8, seed=0)

smax = float(spec.nodes.max())
m2 = float(spec.trace(lambda lam: lam ** 2) / H_mf.shape[0])
print(f"dilation shape={H_mf.shape}, spectral_norm={smax:.4f}, mean_eig2={m2:.4f}")
```

Without ever allocating the `12.89 MB` dense `1300 x 1300` block matrix, `hermitian_dilation` + `operator.probe` finishes 3.54x faster (`18.13 ms` vs `64.13 ms`), hits the top singular value `6.6542` to all four decimal places, and estimates the mean squared eigenvalue `7.1308` (dense truth `7.3540`). Note that `hermitian_dilation` requires an explicit adjoint `rmatvec` on matrix-free operators and raises `OperatorAccessError` on a bare one-sided Python `lambda`.

### 4.6 Commutator order matrix and drift Z-scores of operator schedules (`algebra.cross_similarity`)

Two split-step or Trotter schedules `prod_t exp(h A_{x_t})` using the exact same gate budget can differ dramatically in `O(h^2)` Magnus commutator error `(h^2 / 2) sum_{a < b} K_{ab} [A_a, A_b]` (`K_01 = -512` for alternating `ABAB` vs `K = 0` identically for Thue-Morse), yet counting precedence pairs `K_{ab}` in nested Python loops takes `O(L^2)` operations (`232.71 ms` at `L = 1024`) and gives no statistical scale for non-stationary drift.

`algebra.cross_similarity` evaluates `K` in one `O(L * m)` prefix-sum matrix product (`0.08 ms`, `2,909x` faster), and under `whiten=True` normalizes each entry by its exact Mann-Whitney random-shuffle variance `n_a n_b (n_a + n_b + 1) / 3`.

```python
import numpy as np
from resona import algebra

L = 1024
abab = np.arange(L) % 2
thue_morse = np.array([bin(i).count("1") % 2 for i in range(L)])
drifted = np.r_[np.zeros(L // 2, dtype=int), np.ones(L // 2, dtype=int)]

# --- Without resona (standard NumPy/SciPy stand) ---
# 232.71 ms | 10 lines | O(L^2) nested pair loop; no Mann-Whitney null Z-score calibration
# def order_naive(seq, m=2):
#     K = np.zeros((m, m), dtype=float)
#     for t1 in range(len(seq)):
#         b = seq[t1]
#         for t2 in range(t1 + 1, len(seq)):
#             a = seq[t2]
#             if a != b:
#                 K[a, b] += 1.0
#                 K[b, a] -= 1.0
#     return K
# K_ab_wo, K_tm_wo, K_dr_wo = order_naive(abab), order_naive(thue_morse), order_naive(drifted)

# --- With resona ---
# 0.08 ms (2,909x faster) | 3 lines | single-pass O(L m) prefix product + exact |Z_01| = 27.70 alarm
K_ab, _ = algebra.cross_similarity(abab, whiten=False)
K_tm, _ = algebra.cross_similarity(thue_morse, whiten=False)
Z_dr, _ = algebra.cross_similarity(drifted, whiten=True)

print(f"ABAB K_01={int(K_ab[0, 1])}, Thue-Morse max|K|={int(np.max(np.abs(K_tm)))}, drifted |Z_01|={abs(Z_dr[0, 1]):.2f}")
```

`cross_similarity` runs 2,909x faster than pairwise counting (`0.08 ms` vs `232.71 ms` at `L = 1024`): alternating `ABAB` leaves `K_01 = -512` (nonzero `O(h^2)` commutator bias), the recursive Thue-Morse sequence achieves `K = 0` identically (`max|K| = 0`) at the exact same gate count, and `|Z_01| = 27.70 >> 1` flags the segregated schedule as strongly non-stationary. Note that `K = 0` cancels only the second-order `O(h^2)` commutator `Omega_2`; cancelling `O(h^3)` nested commutators requires higher-order Suzuki-Trotter palindromes.

---

## 5. `resona.dynamics`: Koopman, Reduced Models, and Perturbation Flows

Raw snapshot regressions and finite-difference eigenvalue sweeps break on nonzero sensor baselines, translating wave fronts, symmetry crossings, non-Hermitian branch points, slow Cesaro orbit averages, and memory-bound PDE adjoints; `resona.dynamics` moves nonlinear and parametric evolution into linearizing coordinates where propagators, conserved charges, perturbation derivatives, KAM orbit classifiers, and `O(sqrt(n))`-checkpointed Duhamel gradients become exact.

### 5.1 Shift-invariant and OptShrink-denoised Koopman / DMD with exact Schur-Cohn check (`dynamics.koopman`)

Fit textbook Dynamic Mode Decomposition `K = X_1 @ np.linalg.pinv(X_0)` to a strictly decaying physical system (`true radius = 0.97000`) and two everyday experimental artifacts wreck the spectrum:

1. Any nonzero equilibrium offset `x_* != 0` (a sensor baseline or uncentered steady state) injects a spurious unit-circle eigenvalue `1.00000`, masking true asymptotic decay.
2. When sensor count `n` is comparable to snapshot count `T`, measurement noise on `X_0` creates dozens of spurious bulk modes whose eigenvalues scatter across and outside the unit disk (`spectral_radius = 1.16364`), predicting exponential blow-up for a stable system.

`dynamics.koopman` cancels constant offsets identically via first differences (`affine=True`), applies continuous Marchenko-Pastur shrinkage (`denoise=True`) to isolate the true signal rank and debias noise attenuation, and attaches a `KoopmanCertificate` that decides discrete-time stability (`max |lambda| < 1`) in exact `fractions.Fraction` Schur-Cohn arithmetic for reduced dimension `<= 24`.

```python
import numpy as np
from resona import dynamics

rng = np.random.default_rng(0)
n, T = 90, 95
lam = np.r_[0.97 * np.exp(0.35j), 0.97 * np.exp(-0.35j)]
B = rng.standard_normal((n, 1)) + 1j * rng.standard_normal((n, 1))
B = np.c_[B, B.conj()]
z0 = np.array([1.8 + 0.6j, 1.8 - 0.6j])
S_clean = np.real(B @ (z0[:, None] * lam[:, None] ** np.arange(T)[None, :]))
S_noisy = S_clean + 0.16 * rng.standard_normal(S_clean.shape)
S_off = S_clean + 4.0 * rng.standard_normal((n, 1))

# --- Without resona (standard NumPy/SciPy stand) ---
# 3.38 ms | 6 lines | offset radius = 1.00000 (spurious root); noisy pinv radius = 1.16364 (false blow-up!)
# X0_o, X1_o = S_off[:, :-1], S_off[:, 1:]
# rad_off = float(np.max(np.abs(np.linalg.eigvals(X1_o @ np.linalg.pinv(X0_o, rcond=1e-10)))))
# X0_n, X1_n = S_noisy[:, :-1], S_noisy[:, 1:]
# rad_noisy = float(np.max(np.abs(np.linalg.eigvals(X1_n @ np.linalg.pinv(X0_n)))))

# --- With resona ---
# 2.70 ms (1.25x faster) | 2 lines | affine radius = 0.97000; OptShrink radius = 0.96984 (rank=2, exact Schur-Cohn)
k_aff = dynamics.koopman(S_off, affine=True)
k_opt = dynamics.koopman(S_noisy, affine=False, denoise=True)

print(f"shifted : radius={k_aff.spectral_radius:.5f}, stable={k_aff.schur_stable}")
print(f"noisy   : radius={k_opt.spectral_radius:.5f} (true 0.97000), rank={k_opt.rank}, "
      f"schur_exact={k_opt.certificate.schur_exact}, cert={k_opt.certificate.accept}")
```

Where `X_1 @ pinv(X_0)` hallucinates a marginal mode `1.00000` on the offset data and explodes outside the unit circle (`spectral_radius = 1.16364`) on the noisy `(90, 95)` record, `dynamics.koopman` recovers `0.97000` on the shifted data and `0.96984` at `rank = 2` on the noisy data, certifying `schur_stable = True` over exact rationals in `2.70 ms`. Two practical caveats: differencing (`affine=True`) turns white sensor noise into lag-1 correlated noise, and in extreme wide-short records (`n >> T` with noise as large as the signal), `1 / w` shrinkage de-attenuation can overshoot the unit circle; pass `denoise=False, rank=k_opt.r_mp` when noise approaches `100%` of signal amplitude.

### 5.2 Breaking the Kolmogorov barrier on travelling waves (`dynamics.reduced_order_model`)

Compress a translating soliton `u(x - c t)` to `rank = 2` with standard Proper Orthogonal Decomposition (`np.linalg.svd`) and the Kolmogorov `n`-width barrier leaves an `82.9%` reconstruction error (requiring `rank = 27` just to dip below `1%`), while extrapolating temporal POD coefficients scales stationary bumps in place for a `138.3%` forecast miss at `t + 20`.

`dynamics.reduced_order_model` lifts the space-time field into Fourier modulus and modulus-weighted unwrapped phase coordinates, where rigid translation has exact rank 1 in amplitude and linear rank 2 in phase.

```python
import numpy as np
from resona import dynamics

nx, nt = 256, 80
x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
wave = lambda t: 1.0 / np.cosh(np.angle(np.exp(1j * (x - 0.05 * t - 1.2))) / 0.22) ** 2
U = np.column_stack([wave(t) for t in range(nt)])
u_fut = wave(nt + 20)

# --- Without resona (standard NumPy/SciPy stand) ---
# 1.15 ms | 7 lines | rank-2 POD err = 0.829 (needs rank 27 for <1%); t+20 forecast err = 1.383
# u_s, s_s, vt_s = np.linalg.svd(U, full_matrices=False)
# pod2 = (u_s[:, :2] * s_s[:2]) @ vt_s[:2]
# r_need = next(r for r in range(1, 35) if np.linalg.norm((u_s[:, :r] * s_s[:r]) @ vt_s[:r] - U) / np.linalg.norm(U) < 0.01)
# slope_int = np.polyfit(np.arange(nt, dtype=float), vt_s[:2].T, 1)
# fut_pod = (u_s[:, :2] * s_s[:2]) @ (slope_int[0] * (nt + 20) + slope_int[1])

# --- With resona ---
# 0.98 ms (1.17x faster) | 1 line | rank-2 ROM err = 7.59e-15 (13.5x lower rank); t+20 forecast err = 1.73e-14
rec, predict_at = dynamics.reduced_order_model(U, rank=2)

err_rom = float(np.linalg.norm(rec - U) / np.linalg.norm(U))
err_fut = float(np.linalg.norm(predict_at(nt + 20) - u_fut) / np.linalg.norm(u_fut))
print(f"rank-2 reconstruction error: {err_rom:.2e}; out-of-sample t+20 forecast error: {err_fut:.2e}")
```

At `rank = 2`, standard SVD leaves an `82.9%` reconstruction error (`0.829`), needs `rank = 27` (13.5x more modes) just to dip below `1%`, and fails completely at `t + 20` (`138.3%` error). `reduced_order_model` reconstructs the soliton to `7.59e-15` at `rank = 2` and predicts 20 steps past the training window to `1.73e-14`. Phase unwrapping requires a periodic spatial grid and time sampling fast enough that no energetic wavenumber shifts by `pi` in one step (`|k * c * dt| < pi`).

### 5.3 Carleman ODE linearization with constant drift and exact GF(p) logic lifts (`dynamics.carleman`, `dynamics.carleman_generating_function`)

Linearize an inhomogeneous Riccati ODE `dx/dt = c_0 + c_1 x + c_2 x^2` on homogeneous powers `(x^1, ..., x^order)` without an explicit `z_0 = 1` coordinate and `dz_1/dt` silently drops the constant forcing `c_0` (`0.184` trajectory error vs `3.47e-15` when augmented), while first-order Euler stepping accumulates `O(dt)` drift (`8.10e-04`). Over a finite prime field `GF(p)`, where `x^p = x (mod p)`, the exact same monomial lift turns any `n`-input discrete logic gate `f: {0..p-1}^n -> {0..p-1}` into an exact finite linear functional without truncation error.

`dynamics.carleman` carries the augmented `z_0 = 1` coordinate so inhomogeneous Riccati and Bernoulli flows integrate to machine accuracy via `scipy.linalg.expm` re-lifting, while `dynamics.carleman_generating_function` vectorizes the `GF(p)` Vandermonde build and Gauss-Jordan elimination in NumPy.

```python
from itertools import product
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from resona import dynamics

x_exact = float(solve_ivp(lambda t, y: [0.2 - 0.8 * y[0] - 0.5 * y[0] ** 2], [0.0, 2.0], [0.1], rtol=1e-13, atol=1e-15).y[0, -1])
f_gf3 = lambda pt: (pt[0] * pt[1] * pt[2] + 2 * pt[3] ** 2 * pt[4] + pt[0] + 1) % 3

# --- Without resona (standard NumPy/SciPy stand) ---
# 39.83 ms | 28 lines | homogeneous Carleman err = 1.84e-01 (drops c0), Euler err = 8.10e-04; slow Python GF(3)
# M_hom = np.zeros((8, 8))
# for j in range(1, 9):
#     for k, ck in enumerate([0.2, -0.8, -0.5]):
#         if 1 <= j - 1 + k <= 8:
#             M_hom[j - 1, j - 2 + k] += ck * j
# P_hom = expm(0.05 * M_hom)
# xh, xe = 0.1, 0.1
# for _ in range(40):
#     xh = float((P_hom @ (xh ** np.arange(1, 9)))[0])
#     xe = xe + 0.05 * (0.2 - 0.8 * xe - 0.5 * xe ** 2)
# # plus 18 lines of pure-Python modular Gauss-Jordan over all 3^5 = 243 ternary states

# --- With resona ---
# 8.34 ms (4.78x faster) | 6 lines | augmented Carleman err = 3.47e-15; exact vectorized GF(3)^5 lift
P_aug = expm(0.05 * dynamics.carleman([0.2, -0.8, -0.5], 8))
x = 0.1
for _ in range(40):
    x = float((P_aug @ (x ** np.arange(9)))[1])
coeffs, evaluate = dynamics.carleman_generating_function(3, 5, f_gf3)
exact_ok = all(evaluate(pt) == f_gf3(pt) for pt in list(product(range(3), repeat=5))[:25])

print(f"Riccati error={abs(x - x_exact):.2e}; GF(3)^5 nonzero monomials={int(np.sum(coeffs > 0))}, exact={exact_ok}")
```

Re-lifting `z = (x^0, ..., x^8)` every `dt = 0.05` tracks the forced Riccati trajectory to `3.47e-15` (compared to `0.184` when `z_0 = 1` is omitted and `8.10e-04` for forward Euler), while `carleman_generating_function` extracts the `4` active monomials over `GF(3)^5` (`243` states) 4.78x faster than pure-Python modular elimination. Keep in mind that continuous Carleman truncation diverges near finite-time blow-up poles unless re-lifted at steps small enough to keep `|x * dt| << 1`, and `carleman_generating_function` scales as `O(p^{3n})` (practical up to `p^n ~ 1000`).

### 5.4 Blind discovery of commuting integrals of motion (`dynamics.conserved_quantities`)

Test 50 individual 1-, 2-, and 3-site Pauli strings (or 250 random combinations) against an anisotropic Heisenberg `XXZ` spin ring and not a single candidate comes close to commuting (`min ||[H, O]|| / ||O|| = 4.00`), because lattice conservation laws only vanish in `[H, Q]` when summed translation-invariantly across every site at once.

`dynamics.conserved_quantities` forms the commutator Gram matrix `G_{ab} = Tr([H, O_a]^H [H, O_b])` and overlap metric `S_{ab} = Tr(O_a^H O_b)` and solves the generalized Cholesky eigenproblem `G c = mu S c`, whose zero eigenvalues expose every conserved charge in the span (`1.14e-14` commutator residual) with zero prior physics hints.

```python
import numpy as np
from resona import dynamics

L = 5
I2, X2, Y2, Z2 = np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0.0, -1j], [1j, 0.0]]), np.diag([1.0, -1.0])

def kron_sites(ops_dict):
    res = np.array([[1.0 + 0j]])
    for s in range(L):
        res = np.kron(res, ops_dict.get(s, I2))
    return res

H_xxz = sum(
    kron_sites({i: X2, (i + 1) % L: X2}) + kron_sites({i: Y2, (i + 1) % L: Y2}) + 1.3 * kron_sites({i: Z2, (i + 1) % L: Z2})
    for i in range(L)
)
cand_basis = (
    [kron_sites({i: Z2}) for i in range(L)]
    + [kron_sites({i: A, (i + 1) % L: A}) for A in (X2, Y2, Z2) for i in range(L)]
    + [kron_sites({i: A, (i + 1) % L: B, (i + 2) % L: C})
       for A, B, C in ((X2, Z2, Y2), (Y2, Z2, X2), (X2, Y2, Z2), (Z2, Y2, X2), (Y2, X2, Z2), (Z2, X2, Y2))
       for i in range(L)]
)

# --- Without resona (standard NumPy/SciPy stand) ---
# 20.95 ms | 7 lines | 0 charges found: min single-Pauli ||[H,O]||/||O|| = 4.00, 250 random combos min = 4.29
# indiv_min = min(float(np.linalg.norm(H_xxz @ O - O @ H_xxz) / np.linalg.norm(O)) for O in cand_basis)
# r_search = np.random.default_rng(7)
# rand_min = min(
#     float(np.linalg.norm(H_xxz @ Q - Q @ H_xxz) / np.linalg.norm(Q))
#     for Q in (sum(w * O for w, O in zip(r_search.standard_normal(len(cand_basis)), cand_basis)) for _ in range(250))
# )

# --- With resona ---
# 4.59 ms (4.56x faster) | 1 line | discovers all 3 integrable XXZ charges (Sz, H, 3-body Q3) to 1.14e-14
charges, comm_norms = dynamics.conserved_quantities(H_xxz, cand_basis)

n_found = int(np.sum(comm_norms < 1e-6))
worst_exact = max(float(np.linalg.norm(H_xxz @ charges[j] - charges[j] @ H_xxz)) for j in range(n_found))
print(f"conserved charges found={n_found}, max ||[H, Q_j]||={worst_exact:.2e}, next non-conserved gap={comm_norms[n_found]:.2f}")
```

Out of 50 individual 1-, 2-, and 3-site Pauli strings (every single one having `||[H, O]|| / ||O|| >= 4.00`), `conserved_quantities` runs 4.56x faster (`4.59 ms` vs `20.95 ms`) and blindly isolates all `3` exact integrals of motion of the periodic anisotropic Heisenberg ring (total magnetization `sum Z_i`, the Hamiltonian `H_xxz` itself, and the nontrivial 3-body Bethe-ansatz energy current `Q_3`) with residual commutator norm `1.14e-14`, cleanly separated from the first non-conserved mode at `2.94`. Memory scales as `O(|basis| * dim^2)` since each commutator `[H, O_a]` is formed explicitly.

### 5.5 Crossing-safe matrix-free eigenvalue continuation (`dynamics.track_branches`)

Sweep `np.linalg.eigvalsh(A(k))` across a 21-point parameter path and ascending sort order swaps eigenvalue identities at every genuine level crossing, misreporting branch 0 at `-2.10` instead of `+0.90` (`error = 3.00`) while paying `21` full `O(N^3)` dense diagonalizations even when you only want the bottom four bands.

`dynamics.track_branches` integrates Hellmann-Feynman slopes `d lambda_i / d k_j = v_i^H B_j v_i` across segment midpoints using Hungarian maximal-overlap eigenvector assignment (`linear_sum_assignment`), and with `modes=4` tracks only the bottom four sparse eigenpairs matrix-free via Lanczos (`eigsh`) with a boundary-gap guard.

```python
import numpy as np
import scipy.sparse as sp
from resona import dynamics

N = 600
diag0 = np.r_[-1.5, -0.5, 0.8, 1.4, np.linspace(4.0, 16.0, N - 4)]
diagB = np.r_[1.2, -0.8, 0.1, -0.2, 0.05 * np.sin(np.arange(N - 4))]
rng = np.random.default_rng(30)
Q4, _ = np.linalg.qr(rng.standard_normal((4, 4)))
A0_sp = sp.block_diag([Q4 @ np.diag(diag0[:4]) @ Q4.T, sp.diags(diag0[4:])], format="csr")
B1_sp = sp.block_diag([Q4 @ np.diag(diagB[:4]) @ Q4.T, sp.diags(diagB[4:])], format="csr")
path = np.linspace(0.0, 2.0, 21)[:, None]
true_b0_end = float(diag0[0] + 2.0 * diagB[0])   # -1.5 + 2.4 = +0.90 (crosses branch 1 at k=0.5)

# --- Without resona (standard NumPy/SciPy stand) ---
# 127.48 ms | 3 lines | 21 dense 600x600 eigvalsh calls; sorted order swaps branch 0 to -2.10 (error = 3.00)
# curves_sorted = np.array([
#     np.linalg.eigvalsh((A0_sp + float(k[0]) * B1_sp).toarray())[:4] for k in path
# ])

# --- With resona ---
# 83.80 ms (1.52x faster) | 1 line | sparse modes=4 continuation tracks branch 0 to +0.90 (error = 6.66e-16)
lams, _ = dynamics.track_branches(A0_sp, [B1_sp], path, modes=4)

print(f"branch 0 start={lams[0, 0]:+.2f} -> tracked end={lams[-1, 0]:+.2f} "
      f"(exact={true_b0_end:+.2f}, error={abs(lams[-1, 0] - true_b0_end):.2e})")
```

Across the 21-point sweep, dense `eigvalsh` takes `127.48 ms` and misassigns branch 0 to `-2.10` (`error = 3.00`), whereas sparse `track_branches(..., modes=4)` finishes in `83.80 ms` (scaling linearly in `N` as grid size grows) and follows branch 0 right through the crossing to `+0.90` (`error = 6.66e-16`). When tracking a selected block `modes=k`, keep the tracked subspace gapped from mode `k + 1` (if the boundary gap closes, `guard=True` emits a warning to raise `|modes|`); for non-Hermitian complex trajectories, pass `hermitian=False` along with complex starting targets.

### 5.6 Analytical spectral Jacobians, Rayleigh-Schrodinger Hessians, and inverse design (`dynamics.response_kernel_from_eigenbasis`, `dynamics.spectral_hessian`, `dynamics.design_perturbation`, `dynamics.kernel_condition`)

Approximating the `N x M` eigenvalue Jacobian `d lambda_i / d k_j` and `N x M x M` Hessian `d^2 lambda_i / d k_j d k_l` across `M = 10` design parameters by central finite differences burns `111` dense `O(N^3)` `eigvalsh` calls and still suffers `0.438` curvature error wherever finite-difference step `h` approaches a narrow random-matrix level spacing.

From a single `np.linalg.eigh(A0)` call, `dynamics.response_kernel_from_eigenbasis` (with automatic degenerate-subspace block diagonalization when `eigvals` is supplied) and `dynamics.spectral_hessian` compute exact analytical first and second derivatives with zero extra eigensolves. `dynamics.kernel_condition` probes the local Lipschitz curvature `kappa_W` to size a linear trust region, and `dynamics.design_perturbation` computes a Tikhonov-regularized inverse step `dk`.

```python
import numpy as np
from resona import dynamics

rng = np.random.default_rng(31)
N, M = 150, 10
Z = rng.standard_normal((N, N))
A0 = 0.5 * (Z + Z.T)
Bs = [0.5 * (Zb + Zb.T) for Zb in (rng.standard_normal((N, N)) for _ in range(M))]
target_shift = np.full(5, 0.02)

# --- Without resona (standard NumPy/SciPy stand) ---
# 50.77 ms | 16 lines | 111 dense eigvalsh solves; finite-difference Hessian max error = 4.38e-01
# h = 1e-4
# lam0_fd = np.linalg.eigvalsh(A0)
# W_fd, H_fd = np.empty((N, M)), np.empty((N, M, M))
# lp_l, lm_l = [], []
# for j in range(M):
#     lp, lm = np.linalg.eigvalsh(A0 + h * Bs[j]), np.linalg.eigvalsh(A0 - h * Bs[j])
#     lp_l.append(lp); lm_l.append(lm)
#     W_fd[:, j] = (lp - lm) / (2 * h)
#     H_fd[:, j, j] = (lp - 2 * lam0_fd + lm) / (h ** 2)
# for j in range(M):
#     for l in range(j + 1, M):
#         lpp = np.linalg.eigvalsh(A0 + h * Bs[j] + h * Bs[l])
#         lmm = np.linalg.eigvalsh(A0 - h * Bs[j] - h * Bs[l])
#         H_fd[:, j, l] = H_fd[:, l, j] = (lpp - lp_l[j] - lp_l[l] + 2 * lam0_fd - lm_l[j] - lm_l[l] + lmm) / (2 * h ** 2)
# dk_unreg, *_ = np.linalg.lstsq(W_fd[:5], target_shift, rcond=None)

# --- With resona ---
# 12.78 ms (3.97x faster) | 5 lines | 0 extra eigensolves for exact W and H; regularized inverse step
lam0, V0 = np.linalg.eigh(A0)
W = dynamics.response_kernel_from_eigenbasis(V0, Bs, eigvals=lam0)
H = dynamics.spectral_hessian(lam0, V0, Bs)
kw = dynamics.kernel_condition(A0, Bs, np.zeros(M), probes=4, seed=0)
dk = dynamics.design_perturbation(W[:5], target_shift, reg=1e-3)

actual_shift = np.linalg.eigvalsh(A0 + sum(dk[j] * Bs[j] for j in range(M)))[:5] - lam0[:5]
print(f"W shape={W.shape}, H shape={H.shape}, kappa_w={kw:.1f}, max shift error={np.max(np.abs(actual_shift - target_shift)):.2e}")
```

Even including four directional probes inside `kernel_condition`, the entire analytical pipeline finishes 3.97x faster (`12.78 ms` vs `50.77 ms` for 111 finite-difference `eigvalsh` calls), avoids the `0.438` finite-difference Hessian error caused by close random-matrix level spacings, and shifts the bottom five eigenvalues to `+0.02` within `4.77e-03` in a single linear step. When `N` is too large for a full `eigh(A0)`, pass only `m < N` extreme eigenpairs together with `A0=...` to `spectral_hessian` to evaluate exact second derivatives matrix-free via Sternheimer `MINRES` solves.

### 5.7 Non-Hermitian exceptional points, phase rigidity, and biorthogonal blow-up (`dynamics.exceptional_point`, `dynamics.response_kernel`, `dynamics.biorthogonal_eigs`, `dynamics.phase_rigidity`)

Near a non-Hermitian exceptional point (`EP`) where two complex eigenvalues and eigenvectors coalesce, Puiseux square-root splitting `|lambda_1 - lambda_2| ~ 2 sqrt(|k - k_EP|)` defeats brute-force gap grids: even `4,500` dense `np.linalg.eigvals` solves (`597.22 ms` on `N = 28`) stall at `|k_ep - 1.0| = 1.56e-05` where the cusp gap is still `0.0112`, while central finite differences `(lambda(k + h) - lambda(k - h)) / (2h)` step right across the branch point into the symmetry-broken imaginary sheet and slash the true sensitivity `70.71` down to `31.62`.

At a true `EP`, left and right eigenvectors become mutually orthogonal, driving phase rigidity `r = |u^* v| / (||u|| ||v||)` smoothly to zero. `dynamics.exceptional_point` brackets the coalescing pair on just `21` coarse points via `dynamics.biorthogonal_eigs` and golden-section refines the smooth minimum of `r` (`33.88 ms`, `17.6x` faster), while `dynamics.response_kernel` evaluates the exact biorthogonal slope `(u^* B v) / (u^* v)` at a single point without finite-difference stepping.

```python
import numpy as np
from resona import dynamics

rng = np.random.default_rng(32)
N = 28
A0 = np.zeros((N, N), dtype=complex)
A0[:2, :2] = [[0.0, 1.0], [1.0, 0.0]]
A0[2:, 2:] = np.diag(np.linspace(3.0, 9.0, N - 2) - 0.2j)
B_pt = np.zeros((N, N), dtype=complex)
B_pt[:2, :2] = [[1j, 0.0], [0.0, -1j]]
B_pt[2:, 2:] = np.diag(0.1j * np.ones(N - 2))
Q, _ = np.linalg.qr(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
A0, B_pt = Q @ A0 @ Q.conj().T, Q @ B_pt @ Q.conj().T
pair_start = np.sqrt(1.0 - 0.5 ** 2) * np.array([1.0, -1.0], dtype=complex)

# --- Without resona (standard NumPy/SciPy stand) ---
# 597.22 ms | 14 lines | 4,500-point eigvals gap scan stalls at |k_ep - 1| = 1.56e-05 (gap = 0.0112); FD |dlam/dk| = 31.62 vs true 70.71
# ks = np.linspace(0.5, 1.47, 4500)
# best_k, best_gap = None, 1e9
# for kv in ks:
#     ev = np.linalg.eigvals(A0 + kv * B_pt)
#     ev_d = ev[np.argsort(np.abs(ev))[:2]]
#     if abs(ev_d[0] - ev_d[1]) < best_gap:
#         best_gap, best_k = float(abs(ev_d[0] - ev_d[1])), float(kv)
# k_spot, h_fd, t_spot = 0.9999, 1e-3, np.sqrt(1.0 - 0.9999 ** 2)
# ep_p, ep_m = np.linalg.eigvals(A0 + (k_spot + h_fd) * B_pt), np.linalg.eigvals(A0 + (k_spot - h_fd) * B_pt)
# sens_fd = abs((ep_p[np.argmin(np.abs(ep_p - t_spot))] - ep_m[np.argmin(np.abs(ep_m - t_spot))]) / (2 * h_fd))

# --- With resona ---
# 33.88 ms (17.6x faster) | 4 lines | pinpoints |k_ep - 1| = 4.33e-14 (359 million times closer!); exact |dlam/dk| = 70.71 at k = 0.9999
ep = dynamics.exceptional_point(A0, [B_pt], bracket=(0.5, 1.47), target_pair=pair_start, n_scan=21)
k_spot, t_spot = 0.9999, np.sqrt(1.0 - 0.9999 ** 2)
W_sp, bio = dynamics.response_kernel(A0, [B_pt], targets=[t_spot], k=[k_spot], return_pairs=True)
pr = dynamics.phase_rigidity(A0, [B_pt], targets=[t_spot], k=[k_spot])

print(f"|k_ep - 1.0|={abs(ep['k_ep'] - 1.0):.2e}, rig_min={ep['rig_min']:.2e}")
print(f"at k=0.9999: |dlam/dk|={abs(W_sp[0, 0]):.2f} (exact 70.71), rigidity={pr['rigidity'][0]:.4f}, left_res={bio['res_l'][0]:.1e}")
```

On the `28 x 28` unitarily embedded waveguide operator, golden-section phase-rigidity refinement runs `17.6x` faster than a `4,500`-point gap scan (`33.88 ms` vs `597.22 ms`), locates `k_ep = 1.0` to `4.33e-14` (`359` million times closer than `1.56e-05`) with minimum phase rigidity `2.93e-07`, and recovers the exact Puiseux slope `70.71` (`0.9999 / sqrt(1 - 0.9999^2)`) with left-eigenvector residual `1.4e-13` where central finite differences fail (`31.62`). For large sparse matrices, pass `matrix_free=True` to use targeted shift-invert Arnoldi instead of dense `eig`.

### 5.8 Matrix-free quantum dynamical two-point thermal correlator (`dynamics.thermal_correlator`)

Computing a finite-temperature quantum two-point correlator `C(t) = <O(t) O>_beta = Tr(e^{-beta H} e^{i H t} O e^{-i H t} O) / Z` via exact diagonalization allocates `O(4^L)` dense memory and pays two `O(8^L)` dense steps (`eigh` plus full eigenbasis rotation of `O`), exceeding half a second already at `L = 10` (`D = 1024`) and exhausting RAM past `L = 14`.

`dynamics.thermal_correlator` combines imaginary-time quantum typicality `|psi_beta> = e^{-beta H / 2} |r>` with a key structural shortcut: because the Lanczos Krylov basis of `|psi_beta>` (and of `O |psi_beta>`) does not depend on `t`, a single Krylov basis of dimension `k` evolves the state across all 32 points of `ts` simultaneously whenever the a-posteriori residual bound `beta_k |e_k^T e^{-i T t} e_1|` stays below `10^{-12}`.

```python
import numpy as np
from resona import dynamics

L = 10
D = 1 << L
st = np.arange(D)
zz = 1 - 2 * ((st[:, None] >> np.arange(L)[None, :]) & 1)
diag = -(zz * np.roll(zz, -1, axis=1)).sum(axis=1).astype(float)
z0_diag = zz[:, 0].astype(float)

def Hmv(v):
    out = diag * v
    for i in range(L):
        out = out - 0.8 * v[st ^ (1 << i)]
    return out

Omv = lambda v: z0_diag * v
ts = np.linspace(0.0, 2.5, 32)

# --- Without resona (standard NumPy/SciPy stand) ---
# 524.62 ms | 10 lines | 8.0 MB dense (1024 x 1024) H + O(D^3) eigh and dense basis transform
# H_d = np.diag(diag)
# for i in range(L):
#     H_d[st, st ^ (1 << i)] -= 0.8
# ev, V = np.linalg.eigh(H_d)
# O_eig = V.T @ (z0_diag[:, None] * V)
# boltz = np.exp(-0.5 * (ev - ev[0]))
# W_nm = (boltz[:, None] / np.sum(boltz)) * (np.abs(O_eig) ** 2)
# C_exact = np.array([np.sum(W_nm * np.exp(1j * (ev[:, None] - ev[None, :]) * t)) for t in ts])

# --- With resona ---
# 75.03 ms (6.99x faster) | 1 line | 0 MB dense memory, 1 Krylov basis per vector over all 32 time points
C_t = dynamics.thermal_correlator(Hmv, Omv, beta=0.5, ts=ts, N=D, probes=6, k=64, seed=0)

print(f"C(0)={C_t[0].real:.4f} (exact 1.0000), Re C(1.25)={C_t[16].real:+.4f}, Re C(2.50)={C_t[-1].real:+.4f}")
```

On the 10-spin transverse-field Ising ring (`D = 1024`), `thermal_correlator` finishes 6.99x faster (`75.03 ms` vs `524.62 ms`) with zero dense matrices allocated, tracking the exact canonical correlator across all 32 time points to `0.0314` RMS error using just `6` typicality vectors. Two practical sizing rules: choose `k` somewhat larger than `t_max * ||H||` (here `2.5 * 18 = 45 < 64`) so the single-basis fast path covers the entire time grid without falling back to incremental stepping, and increase `probes` at low temperatures (`beta >> 1`) where the effective thermal dimension `D_eff` shrinks toward the ground-state degeneracy.

### 5.9 KAM torus vs chaos classification via weighted Birkhoff sums (`dynamics.birkhoff_probe`)

Time-averaging an observable along a Hamiltonian orbit with the unweighted Cesaro sum `(1 / T) sum_{t=0}^{T-1} f(x_t)` suffers `O(1 / T)` endpoint leakage: even after `T = 131,072` iterations of the Chirikov standard map (`314.11 ms`), unweighted half-window disagreement sits at `3.24e-05` on an exact period-3 cycle (whenever `T / 2` is not a multiple of `3`) and `3.09e-08` on a smooth KAM torus. `dynamics.birkhoff_probe` windows both halves of the trajectory with the `C^infty` bump `w(s) = exp(-1 / (s * (1 - s)))`, collapsing quasi-periodic KAM drift super-algebraically to `6.57e-14` in just `T = 1,024` samples while exposing chaotic separatrices (`O(T^{-1/2})`) across ten orders of magnitude.

```python
import math
import numpy as np
from resona import dynamics

twopi_bp = 2.0 * math.pi
K_bp = 0.75

# Exact elliptic period-3 island center on theta_0 = pi solves 3*p - K*sin(p) = 2*pi
p3_bp = twopi_bp / 3.0
for _ in range(15):
    p3_bp -= (3.0 * p3_bp - K_bp * math.sin(p3_bp) - twopi_bp) / (3.0 - K_bp * math.cos(p3_bp))

def map_orbits(ics, T):
    th = np.array([ic[0] for ic in ics], dtype=float)
    p = np.array([ic[1] for ic in ics], dtype=float)
    out = np.empty((len(ics), 2, T))
    for t in range(T):
        p = (p + K_bp * np.sin(th)) % twopi_bp
        th = (th + p) % twopi_bp
        out[:, 0, t] = np.cos(th)
        out[:, 1, t] = np.cos(p)
    return out

ics_bp = [(math.pi, p3_bp), (math.pi, 0.25), (0.0, 0.01)]

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 314.11 ms | 12.00 MB for T=131,072 unweighted steps | period-3 Cesaro drift still stuck at 3.24e-05
# tr_long = map_orbits(ics_bp, 131072)
# cesaro_drifts = np.max(
#     np.abs(tr_long[:, :, :65536].mean(axis=2) - tr_long[:, :, 65536:].mean(axis=2)) / tr_long.std(axis=2),
#     axis=1,
# )

# --- With resona ---
# Measured: 5.56 ms (56.5x faster) | 0.34 MB at T=1024 (35x smaller) | 1.25e-16 periodic & 6.57e-14 KAM drift
tr_short = map_orbits(ics_bp, 1024)
labels_bp = ["elliptic period-3", "KAM island torus", "chaotic layer"]
for name, traj in zip(labels_bp, tr_short):
    res = dynamics.birkhoff_probe(traj)
    print(f"{name:18s}: class={res.orbit_class:14s}, period={res.period}, "
          f"rot={res.rotation_number}, drift={res.drift_rel:.2e}")
```

In `1,024` iterations (`5.56 ms`, `56.5x` faster than `131,072` unweighted steps), `birkhoff_probe` identifies the elliptic period-3 island (`orbit_class='periodic'`, `period=3`, `rotation_number=0.333333333336`, `drift_rel=1.25e-16`), the quasi-periodic KAM torus (`orbit_class='quasi_periodic'`, `rotation_number=0.28312696`, `drift_rel=6.57e-14`), and the homoclinic chaotic layer (`orbit_class='chaotic'`, `drift_rel=2.19e-02`). Orbits trapped near sticky cantori over timescales comparable to `T / 2` return `'undetermined'` rather than guessing prematurely; pass at least `T_min = 256` host samples.

### 5.10 Checkpointed `O(sqrt(n))` reverse-mode Duhamel adjoints (`dynamics.duhamel_grad`)

Differentiating a terminal PDE objective `L(theta) = Re <cotangent, u_n(theta)>` across `32` spatial control parameters and `1,600` nonlinear reaction-diffusion steps via central finite differences runs `64` full trajectories (`1,722.35 ms`) and loses three digits (`1.17e-03` relative error at `h = 10^{-11}`) to floating-point subtraction cancellation, while naive reverse-mode backpropagation stores all `1,601` intermediate state vectors in RAM (`3.32 MB`). `dynamics.duhamel_grad(..., memory="checkpoint", certify=True)` stores only every `ceil(sqrt(n))`-th state (`81` peak vectors instead of `1,601`), replays deterministic segments bit for bit so the discrete gradient is **bitwise identical** to `memory="full"`, and checks `vjp_step` against one random directional difference.

```python
import numpy as np
from resona import dynamics

n_dg, p_dg, ns_dg = 256, 32, 1600
t_dg, nu_dg, al_dg = 1.0, 0.04, 0.25
k_dg = np.fft.rfftfreq(n_dg, d=1.0 / n_dg)
x_dg = np.linspace(0.0, 2.0 * np.pi, n_dg, endpoint=False)
u0_dg = np.sin(x_dg) + 0.5 * np.cos(2.0 * x_dg)
cot_dg = np.cos(x_dg) - 0.4 * np.sin(3.0 * x_dg)
theta_dg = 0.5 + 0.2 * np.random.default_rng(7).standard_normal(p_dg)

def step_dg(u, dt, th):
    nl = u - dt * np.repeat(th, n_dg // p_dg) * u - dt * al_dg * (u ** 3)
    return np.fft.irfft(np.exp(-nu_dg * (k_dg ** 2) * dt) * np.fft.rfft(nl), n=n_dg)

def vjp_dg(u, dt, th, w):
    z = np.fft.irfft(np.exp(-nu_dg * (k_dg ** 2) * dt) * np.fft.rfft(w), n=n_dg)
    ju = (1.0 - dt * np.repeat(th, n_dg // p_dg) - 3.0 * dt * al_dg * (u ** 2)) * z
    jth = -dt * (u * z).reshape(p_dg, n_dg // p_dg).sum(axis=1)
    return ju, jth

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 1722.35 ms for 64 central-FD runs (1.17e-03 cancellation error); full tape holds 1601 vectors (3.32 MB)
# g_fd = np.empty(p_dg)
# for j in range(p_dg):
#     tp, tm = theta_dg.copy(), theta_dg.copy()
#     tp[j] += 1e-11; tm[j] -= 1e-11
#     ...

# --- With resona ---
# Measured: 127.29 ms (13.5x faster than FD) | 0.18 MB (18.6x smaller than full tape, 81 vs 1601 vectors)
dg = dynamics.duhamel_grad(
    step_dg, vjp_dg, u0_dg, cot_dg, t_dg, ns_dg,
    theta=theta_dg, memory="checkpoint", certify=True,
)
dg_full = dynamics.duhamel_grad(step_dg, vjp_dg, u0_dg, cot_dg, t_dg, ns_dg, theta=theta_dg, memory="full")

print(f"peak_vectors: checkpoint={dg.certificate.peak_vectors} vs full={dg_full.certificate.peak_vectors}, "
      f"replay_ok={dg.certificate.replay_ok}, bitwise_eq={np.array_equal(dg.grad, dg_full.grad)}")
print(f"VJP audit: dir_check={dg.certificate.dir_check:.2e}, accept={dg.certificate.accept}")
```

`memory="checkpoint"` cuts live vector storage `19.8x` (`81` vs `1,601` state vectors, `0.18 MB` vs `3.32 MB`), matches `memory="full"` down to the last IEEE-754 bit (`bitwise_eq=True`), and certifies the hand-written adjoint via `dir_check = 1.58e-11`. Note that checkpoint replay enforces deterministic forward steps (`DemandViolated` is raised if stochastic noise mutates `step_dg`), and setting `richardson_levels >= 1` extrapolates the discrete-map sensitivity to the continuous-time PDE adjoint.

---

## 6. `resona.defect`: Discretization Defects and Pseudospectra

Truncation error and non-normality look like numerical nuisances until you measure their geometry directly; `resona.defect` turns coarse multi-step differences into high-order Richardson extrapolants, black-box generator symbols, and Lax semigroup consistency certificates, while mapping pseudospectral instability or topological gap closings without dense `SVD` grids.

### 6.1 Coarse solver defects, Richardson towers, and black-box generator symbols (`defect.discretization_defect`, `defect.richardson_extrapolate`, `defect.richardson_limit`, `defect.generator_symbol`, `defect.convergence_order_jumps`)

Brute-forcing five digits of accuracy out of unmodified backward Euler on `u_t = -A u` burns `25,000` tiny time steps (and `75,000` steps to finite-difference `A^2 exp(-t A) u_0` in `t`), even though the coarse discretization defect `D_n = P_n - P_{2n}` between `50` and `100` steps already carries `(t^2 / 4n) A^2 exp(-t A) u_0 + O(n^{-2})` in plain sight.

`defect.richardson_extrapolate` cancels the `O(n^{-1})` error in one step, `defect.richardson_limit` builds a full Neville-Richardson tableau across geometric doublings `(n, 2n, 4n)` to reach `O(n^{-3})` accuracy, and `defect.generator_symbol(..., converged=True)` extracts `A^2 exp(-t A) u_0` alongside an empirical asymptotic check. On stationary linear iterations `z <- J z + c`, `defect.convergence_order_jumps` uses the exact doubling identity `D_{2n} = J^n (I + J^n) D_n` (`S_{2n} - S_{4n} = J^n (I + J^n) (S_n - S_{2n})`) to predict the doubled-horizon defect jump without advancing the fixed-point state.

```python
import numpy as np
from resona import defect

n_modes = 800
x = np.linspace(0.0, np.pi, n_modes, endpoint=False)
lam = 0.4 + 8.0 * (np.arange(1, n_modes + 1) / n_modes) ** 2
u0 = np.cos(2 * x) + 0.5 * np.sin(5 * x)
t_end = 0.35
u_exact = np.exp(-t_end * lam) * u0
gen_true = (lam ** 2) * u_exact

def backward_euler_to(t_val, n_steps):
    u = u0.copy()
    inv = 1.0 / (1.0 + (t_val / n_steps) * lam)
    for _ in range(n_steps):
        u = inv * u
    return u

j_diag = 0.85 - 0.5 * (np.arange(n_modes) / n_modes)
c_vec = 0.2 * u0

def jacobi_steps(m):
    z = np.zeros(n_modes)
    for _ in range(m):
        z = j_diag * z + c_vec
    return z

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 23.83 ms, 75,050 total solver steps | state rel err = 1.26e-05, finite-diff generator rel err = 2.08e-05
# u_fine = backward_euler_to(t_end, 25000)
# dt_fd = 2e-3
# u_plus = backward_euler_to(t_end + dt_fd, 25000)
# u_minus = backward_euler_to(t_end - dt_fd, 25000)
# gen_fd = (u_plus - 2.0 * u_fine + u_minus) / (dt_fd ** 2)
# D_next_brute = jacobi_steps(20) - jacobi_steps(40)

# --- With resona ---
# Measured: 0.18 ms (130.5x faster, 390 total steps) | state rel err = 1.33e-07 (95x more accurate), jump err = 2.14e-15
P50, P100, P200 = backward_euler_to(t_end, 50), backward_euler_to(t_end, 100), backward_euler_to(t_end, 200)
D50 = defect.discretization_defect(P50, P100)
P_rich = defect.richardson_extrapolate(P100, P200, p=1)
P_lim = defect.richardson_limit([P50, P100, P200], [50, 100, 200], p0=1.0)
gen_est, rel_dev = defect.generator_symbol(P50, P100, t_end, 50, converged=True, P_4n=P200)

S10, S20 = jacobi_steps(10), jacobi_steps(20)
D_jump = defect.convergence_order_jumps(defect.discretization_defect(S10, S20), lambda v: j_diag * v, 10)
jump_err = np.linalg.norm(D_jump - (S20 - jacobi_steps(40)))

print(f"||D_50||={np.linalg.norm(D50):.2e}; rel err: richardson={np.linalg.norm(P_rich - u_exact)/np.linalg.norm(u_exact):.2e}, "
      f"tableau={np.linalg.norm(P_lim - u_exact)/np.linalg.norm(u_exact):.2e}")
print(f"generator rel err={np.linalg.norm(gen_est - gen_true)/np.linalg.norm(gen_true):.2e} (check={rel_dev:.2e}), "
      f"defect jump err={jump_err:.2e}")
```

Using `350` total backward-Euler steps instead of `75,000` (`130.5x` faster on a single core), `richardson_limit` cuts the relative state error to `1.33e-07` (`95x` tighter than a `25,000`-step brute-force integration), while `generator_symbol` recovers `A^2 exp(-t A) u_0` to `1.48e-04` (`rel_dev = 4.18e-03`) without ever accessing `A`. Remember two boundaries: the prefactor `4n / t^2` belongs specifically to backward Euler (`solver='be'`, so Crank-Nicolson inputs are rejected rather than mis-scaled), and snapshots must be `float64` in the resolved regime `|t * lambda| / n << 1`.

### 6.2 Complex dispersion phase and noise-immune waveband barycentres (`defect.dispersion_phase`, `defect.band_barycentres`)

Add just `0.2%` physical-space sensor noise to coarse PDE snapshots and the textbook convergence-order estimator `log2(||D_n|| / ||D_{2n}||)` collapses across damped frequency shells (`[0.80, -0.47, 0.96, 0.80, 0.28]` instead of `1.0`), while single-grid log-ratios `-log(u_hat(t) / u_hat(0)) / t` need `8,192` backward-Euler steps to beat down `O(1 / n)` numerical damping and phase lag.

`defect.dispersion_phase` divides the complex Fourier defect by the fine-grid state across `(n, 2n, 4n)` to recover both damping and propagation frequency to `O(n^{-2})`, using `P_0` to resolve the branch sign of purely dispersive waves (`|t * Im lambda| < pi`). Under sensor noise, `defect.band_barycentres` summarizes the defect power spectrum `|D_hat|^2` by its energy centroid per wavevector shell, staying locked onto the active PDE modes where norm ratios collapse.

```python
import numpy as np
from resona import defect

nx = 256
k_grid = np.fft.fftfreq(nx, d=1.0 / nx)
kmag = np.abs(k_grid)
active_ks = np.array([2, 5, 12, 24, 48])
sym = 0.01 * kmag ** 2 + 1j * 0.06 * k_grid
u_init = sum(amp * np.cos(2 * np.pi * km * np.arange(nx) / nx + 0.3 * km)
             for km, amp in zip(active_ks, [1.0, 0.8, 0.6, 0.45, 0.35]))
u0_hat = np.fft.fft(u_init)
t_end = 0.3
bands = [(kmag >= 2 ** j) & (kmag < 2 ** (j + 1)) for j in range(1, 6)]

def be_fourier_loop(n_steps):
    p = u0_hat.copy()
    step = 1.0 / (1.0 + (t_end / n_steps) * sym)
    for _ in range(n_steps):
        p = step * p
    return p

rng = np.random.default_rng(7)
n1, n2, n4 = rng.standard_normal((3, nx))
u8 = np.fft.ifft((1.0 + (t_end / 8) * sym) ** (-8) * u0_hat).real
u16 = np.fft.ifft((1.0 + (t_end / 16) * sym) ** (-16) * u0_hat).real
u8_noisy = u8 + 0.002 * (np.linalg.norm(u8) / np.sqrt(nx)) * n1
u16_noisy = u16 + 0.002 * (np.linalg.norm(u16) / np.sqrt(nx)) * n2

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 2.60 ms (8,192 steps) | log-ratio dispersion err = 4.25e-04; under 0.2% noise, norm-ratio orders = [0.80, -0.47, 0.96, 0.80, 0.28] (true 1.0)
# p_fine = be_fourier_loop(8192)
# lam_log = -np.log(p_fine[active_ks] / u0_hat[active_ks]) / t_end
# u32 = np.fft.ifft((1.0 + (t_end / 32) * sym) ** (-32) * u0_hat).real
# u32_noisy = u32 + 0.002 * (np.linalg.norm(u32) / np.sqrt(nx)) * n4
# D1_n, D2_n = np.fft.fft(u8_noisy - u16_noisy), np.fft.fft(u16_noisy - u32_noisy)
# noisy_orders = [np.log2(np.linalg.norm(D1_n[b]) / np.linalg.norm(D2_n[b])) for b in bands]

# --- With resona ---
# Measured: 0.65 ms (4.0x faster, 896 total steps) | dispersion rel err = 2.56e-04, noisy waveband bins = [2, 5, 12, 24, 47]
P128, P256, P512 = be_fourier_loop(128), be_fourier_loop(256), be_fourier_loop(512)
lam_est = defect.dispersion_phase(
    P128[active_ks], P256[active_ks], t_end, 128, P_4n=P512[active_ks], P_0=u0_hat[active_ks]
)
disp_err = float(np.max(np.abs(lam_est - sym[active_ks]) / np.abs(sym[active_ks])))

power_noisy = np.abs(np.fft.fft(u8_noisy - u16_noisy)) ** 2
kbar, signal = defect.band_barycentres(power_noisy, bands, coords=kmag)

print(f"complex dispersion max rel error: {disp_err:.2e}")
print(f"noisy shell barycentres (rounded): {[int(round(v)) for v in kbar]} vs planted {active_ks.tolist()}")
```

In `896` total solver steps (`0.65 ms` vs `2.60 ms` for an `8,192`-step fine run), `dispersion_phase` recovers the complex symbol `lambda(k)` to `2.56e-04` relative error, while `band_barycentres` identifies `[2, 5, 12, 24, 47]` under `0.2%` physical-space noise that scrambles per-band norm-ratio order estimates to `[0.80, -0.47, 0.96, 0.80, 0.28]`.

### 6.3 Matrix-free smallest singular value on tall rectangular operators (`defect.smallest_singular_value`)

Measuring distance to rank deficiency `s_min(M - z I)` or resolvent norm `||(M - z I)^{-1}||_2 = 1 / s_min(M - z I)` on a `3000 x 1500` matrix-free operator via `scipy.linalg.svdvals` forces you to materialize a `36.0 MB` dense array (`400.10 ms`) just to read the single bottom singular value. `defect.smallest_singular_value` instead runs thick-restart Lanczos on the smaller realified normal Gram operator (`(M - z I)^* (M - z I)` on `R^{2n}` when `m > n`) from `matvec` and `rmatvec` callables alone, matching `LAPACK` to `1.39e-17` in `27.76 ms` with zero dense storage.

```python
import numpy as np
from resona import defect

rng = np.random.default_rng(40)
m, n = 3000, 1500
u_left = rng.standard_normal(m)
u_left /= np.linalg.norm(u_left)
u_right = rng.standard_normal(n)
u_right /= np.linalg.norm(u_right)
sv_planted = np.r_[0.0175, np.linspace(0.25, 5.0, n - 1)]

def mv(x):
    y = x - 2.0 * u_right * (u_right @ x)
    z = np.zeros(m, dtype=y.dtype)
    z[:n] = sv_planted * y
    return z - 2.0 * u_left * (u_left @ z)

def rmv(w):
    z = w - 2.0 * u_left * (u_left @ w)
    y = sv_planted * z[:n]
    return y - 2.0 * u_right * (u_right @ y)

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 400.10 ms, 36.0 MB dense matrix allocation | s_min = 0.0175000000000000
# import scipy.linalg
# M_dense = np.column_stack([mv(e) for e in np.eye(n)])
# s_dense = float(scipy.linalg.svdvals(M_dense)[-1])

# --- With resona ---
# Measured: 27.76 ms (14.4x faster), 0 MB dense matrix | agrees with LAPACK SVD to 1.39e-17
s_mf = defect.smallest_singular_value(mv, z=0.0, N=n, rmatvec=rmv, k=36)
print(f"matrix-free s_min={s_mf:.16f} (planted=0.0175000000000000, |diff|={abs(s_mf - 0.0175):.2e})")
```

On the `3000 x 1500` Householder-rotated operator, `smallest_singular_value` finishes `14.4x` faster than dense assembly plus `scipy.linalg.svdvals` (`27.76 ms` vs `400.10 ms`), avoids the `36.0 MB` dense matrix completely, and matches `0.0175` to `1.39e-17`. When `A` is a bare callable that is non-Hermitian or rectangular, `smallest_singular_value` enforces an explicit `rmatvec` rather than silently treating `A` as self-adjoint.

### 6.4 Non-normal stability illusions, normality defect, and pseudospectral bloom (`defect.normality_defect`, `defect.pseudospectral_radius`, `defect.pseudospectrum`)

Every eigenvalue of a Grcar advection matrix can sit safely in the left half-plane (`max Re lambda = -1.241 < 0`), promising exponential decay while transient energy `||exp(8 A)||_2` explodes `53x` and perturbations of norm `10^{-2}` push eigenvalues right across the imaginary axis to `Re(z) = +0.418130`, yet mapping `eps`-pseudospectra via a Python `scipy.linalg.svdvals` grid loop burns half a second.

`defect.normality_defect` flags global non-normality `||[A, A^*]||_F^2` immediately (exact on arrays, or Rademacher median-of-means on matvecs), `defect.pseudospectral_radius` finds the directional `eps`-bloom in `iters` logarithmic bisections without a 2-D grid sweep, and `defect.pseudospectrum` evaluates planar `eps`-masks via batched LAPACK SVDs.

```python
import numpy as np
from resona import defect

n = 100
A = (-1.35 * np.eye(n) + 1.15 * np.diag(np.ones(n - 1), 1)
     + 0.85 * np.diag(np.ones(n - 2), 2) - 0.15 * np.diag(np.ones(n - 1), -1))
eigs = np.linalg.eigvals(A)
z_right = eigs[np.argmax(eigs.real)]

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 533.13 ms | eigvals falsely claims safe margin max Re(lam) = -1.241 < 0 (despite ||exp(8A)||_2 = 53.33); 35x35 SVD loop takes 0.53 s
# import scipy.linalg
# naive_abscissa = float(np.max(np.linalg.eigvals(A).real))
# Z_fine = np.linspace(-2.5, 1.0, 35)[None, :] + 1j * np.linspace(-1.8, 1.8, 35)[:, None]
# mask_loop = np.array([scipy.linalg.svdvals(A - z * np.eye(n))[-1] < 1e-2
#                       for z in Z_fine.ravel()]).reshape(Z_fine.shape)

# --- With resona ---
# Measured: 126.31 ms (4.2x faster) | flags ||[A,A*]||_F^2 = 13.05 and pinpoints unstable Re(z) = +0.418130 bloom
Z_grid = np.linspace(-2.5, 1.0, 15)[None, :] + 1j * np.linspace(-1.8, 1.8, 15)[:, None]
nd_val, _ = defect.normality_defect(A)
r_bloom = defect.pseudospectral_radius(A, eps=1e-2, z0=z_right, direction=1.0, iters=24)
mask = defect.pseudospectrum(A, Z_grid, eps=1e-2)
unstable_pts = int(np.sum(mask & (Z_grid.real > 0)))

print(f"eigvals max Re={z_right.real:+.3f}, but ||[A,A*]||_F^2={nd_val:.2f}")
print(f"eps=1e-2 bloom radius={r_bloom:.6f} -> rightmost pseudospectral edge Re(z)={z_right.real + r_bloom:+.6f} "
      f"({unstable_pts} unstable grid pts)")
```

Whereas `eigvals` reports a reassuring `-1.241` decay margin, `normality_defect` warns that `[A, A^*]` carries Frobenius energy `13.05`, and `pseudospectral_radius` reveals in 24 directional probes that an `eps = 10^{-2}` perturbation blooms `1.659550` units rightward to `Re(z) = +0.418130` (confirmed by `7` right-half-plane points on the `15 x 15` `pseudospectrum` grid).

### 6.5 Matrix-free phase-transition scans under unknown shifts and Wasserstein mismatch (`defect.hard_points`, `defect.spectral_mismatch`)

Scanning `min |lambda(k)|` near `E = 0` to locate a topological gap closing on a `1,000`-site chain misses the transition completely whenever an unknown chemical-potential offset (`mu = 2.35`) shifts the band center, returning the scan boundary `k = +0.50` after `17` dense `O(N^3)` diagonalizations (`612.88 ms`). `defect.hard_points(..., E='auto')` centers its warm-started `block_cg` resolvent susceptibility automatically on the Hutchinson trace barycentre `Tr H / N` from matrix-vector products alone (`127.3x` contrast at `k* = 0.00`), and `defect.spectral_mismatch` compares full and decimated spectra via exact quantile (`L_infty`, `L_1`, or `L_2` Wasserstein) distance.

```python
import numpy as np
from resona import defect

n_sites, mu = 1000, 2.35
ks = np.linspace(-0.5, 0.5, 17)
even_mask = (np.arange(n_sites - 1) % 2 == 0)

def ssh_family(k):
    hop = np.where(even_mask, 1.0 + k, 1.0 - k)
    def mv(v):
        out = mu * v
        out[:-1] = out[:-1] + (v[1:].T * hop).T
        out[1:] = out[1:] + (v[:-1].T * hop).T
        return out
    return mv

b_sign = np.where(even_mask, 1.0, -1.0)
def b_op(v):
    out = np.zeros_like(v)
    out[:-1] += (v[1:].T * b_sign).T
    out[1:] += (v[:-1].T * b_sign).T
    return out

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 612.88 ms, 8.0 MB dense matrix per point | unshifted E=0 gap check misses mu=2.35 and returns boundary k = +0.50
# import scipy.linalg
# gaps_at_zero = []
# for k in ks:
#     mv = ssh_family(float(k))
#     Hk = np.column_stack([mv(e) for e in np.eye(n_sites)])
#     gaps_at_zero.append(float(np.min(np.abs(scipy.linalg.eigvalsh(Hk) - 0.0))))
# k_naive = float(ks[int(np.argmin(gaps_at_zero))])

# --- With resona ---
# Measured: 271.10 ms (2.3x faster, 0 MB dense matrix) | E='auto' locates k* = 0.00 at 127.3x contrast; exact quantile mismatch
k_star, prof = defect.hard_points(ssh_family, ks, b_op, N=n_sites, E="auto", eta=0.10, probes=6, seed=0)

q_ang = np.pi * np.arange(1, n_sites // 2 + 1) / (n_sites // 2 + 1)
ev_ref = np.sort(np.r_[mu - 2.0 * np.cos(q_ang / 2), mu + 2.0 * np.cos(q_ang / 2)])
w_max = defect.spectral_mismatch(ev_ref[::5], ev_ref, norm="max")
w_l1 = defect.spectral_mismatch(ev_ref[::5], ev_ref, norm="l1")

print(f"shifted SSH gap scan (E='auto'): k*={k_star:+.2f} (true 0.00), peak/median={prof.max()/np.median(prof):.1f}x")
print(f"200-node vs 1000-node Wasserstein mismatch: W_inf={w_max:.5f}, W_1={w_l1:.5f}")
```

Without forming a single `1000 x 1000` matrix, `hard_points(..., E='auto')` locks onto the shifted band barycentre `2.35` and flags `k* = +0.00` at `127.3x` contrast above median (`2.3x` faster than dense `eigvalsh`, where a naive `E = 0` window drifts to the scan edge `+0.50`). Note that `E='auto'` targets symmetric mid-band closings; for ground-state quantum phase transitions where the whole spectrum reshapes, pass `E=None` to run the shift-invariant `Omega_2` moment-curvature detector instead.

### 6.6 Semigroup error certificates and Lax consistency audits (`defect.semigroup_certificate`)

Checking a second-order Strang PDE splitter solely by halving `dt` twice (`p_obs = log2(||U_n - U_2n|| / ||U_2n - U_4n||)`) hides a classic Lax-Richtmyer trap: if a bug leaves `0.25 * dt` instead of `0.5 * dt` on the potential half-steps (applying `0.5 * dt * V` total), the buggy integrator still converges smoothly at second order (`p_obs = 2.0003`, apparent Richardson error `5.52e-05`) to the **wrong** PDE (`true_err = 0.6525`, `11,800x` larger). Actually verifying candidate steppers against a target generator `L` on an `N = 1,088` grid via `scipy.linalg.expm(t * L_dense) @ u0` allocates `54.47 MB` of dense complex matrices and takes `1,678.03 ms`. `defect.semigroup_certificate` combines three-grid defect scaling (`n, 2n, 4n`) with a Neville-extrapolated generator consistency audit `(step(u, h) - u) / h -> L u` as `h -> 0`, separating `'accept'`, `'pre_asymptotic'`, `'inconsistent'`, `'unstable'`, and `'roundoff'` matrix-free in `34.84 ms` (`48.2x` faster).

```python
import math
import numpy as np
from resona import defect

n_sc = 1088
x_sc = np.linspace(0.0, 2.0 * math.pi, n_sc, endpoint=False)
k_sc = np.fft.fftfreq(n_sc, d=1.0 / n_sc)
nu_sc, c_sc, t_sc = 0.04, 1.1, 0.4
V_sc = (0.7 + 0.5 * np.cos(x_sc)) + 0.3j * np.sin(2.0 * x_sc)
u0_sc = np.exp(-2.0 * (x_sc - math.pi) ** 2) * np.exp(1.5j * x_sc)
lin_sc = -nu_sc * (k_sc ** 2) - 1j * c_sc * k_sc

def gen_sc(u):
    return np.fft.ifft(lin_sc * np.fft.fft(u)) - V_sc * u

def step_lie_bug(u, dt):
    return np.exp(-dt * V_sc) * np.fft.ifft(np.exp(dt * lin_sc) * np.fft.fft(u))

def step_half_v_bug(u, dt):
    ev = np.exp(-0.25 * dt * V_sc)
    return ev * np.fft.ifft(np.exp(dt * lin_sc) * np.fft.fft(ev * u))

def step_strang_clean(u, dt):
    ev = np.exp(-0.5 * dt * V_sc)
    return ev * np.fft.ifft(np.exp(dt * lin_sc) * np.fft.fft(ev * u))

def run_k_sc(st, m):
    u = u0_sc
    for _ in range(m):
        u = st(u, t_sc / m)
    return u

u_ref_sc = (4.0 * run_k_sc(step_strang_clean, 192) - run_k_sc(step_strang_clean, 96)) / 3.0

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 1678.03 ms | 54.47 MB dense 1088 x 1088 complex expm(t * L_dense) @ u0_sc
# (Unverified 3-grid Richardson without generator check gets fooled: p_obs = 2.0003, apparent err 5.52e-05 vs true 0.6525)
# import scipy.linalg
# E_sc = np.eye(n_sc, dtype=complex)
# L_dense = np.column_stack([gen_sc(E_sc[:, j]) for j in range(n_sc)])
# u_expm = scipy.linalg.expm(t_sc * L_dense) @ u0_sc

# --- With resona ---
# Measured: 34.84 ms for all 3 audits (48.2x faster) | 1.28 MB working memory (42.7x smaller)
c_lie = defect.semigroup_certificate(step_lie_bug, u0_sc, t_sc, 6, nominal_order=2, generator=gen_sc)
c_inc = defect.semigroup_certificate(step_half_v_bug, u0_sc, t_sc, 6, nominal_order=2, generator=gen_sc)
c_ok = defect.semigroup_certificate(step_strang_clean, u0_sc, t_sc, 6, nominal_order=2, generator=gen_sc)

print(f"unsymmetrized Lie : verdict={c_lie.verdict!r}, p_obs={c_lie.p_obs:.4f}, consistent={c_lie.consistent}")
print(f"0.5*dt V typo     : verdict={c_inc.verdict!r}, p_obs={c_inc.p_obs:.4f}, cons_limit={c_inc.consistency_limit:.4f}")
print(f"clean Strang      : verdict={c_ok.verdict!r}, p_obs={c_ok.p_obs:.4f}, "
      f"true_err={np.linalg.norm(c_ok.solution - u_ref_sc):.2e} <= E_est={c_ok.E_est:.2e}")
```

`semigroup_certificate` catches the forgotten Strang symmetrization (`p_obs = 0.9961 != 2 -> 'pre_asymptotic'`), exposes the `0.5 * dt` potential bug despite its `p_obs = 2.0003` self-convergence (`consistency_limit = 0.0619 -> 'inconsistent'`), and certifies the fixed Strang run (`'accept'`, `true_err = 1.04e-04 <= E_est = 2.08e-04`). Always pass `step(u, dt)` with `dt` as an explicit argument rather than a fixed-step closure, and supply `generator=L` whenever consistency with a target operator must be verified alongside self-convergence.

---

## 7. `resona.solve`: Nonsmooth Ravines, Exact Roots, and Krylov Solvers

Double-precision companion eigensolvers, smooth quasi-Newton line searches, and single-vector Lanczos runs fail on multiple polynomial roots, sharp `L_1` creases, nonconvex Clarke ridges, and degenerate eigenspaces; `resona.solve` pairs space-dilation optimization and exact integer root isolation with multiplicity-complete, residual-verified matrix-free Krylov engines.

### 7.1 Gliding down rotated ill-conditioned exact-$L_1$ ravines (`solve.nonsmooth_ravine`)

Hand `scipy.optimize.minimize(..., method='L-BFGS-B')` a rotated `120`-dimensional exact-$L_1$ ravine (`kappa = 10^4`) and infinite secant curvature across the kink hyperplanes `a_i^T (x - x_*) = 0` jams its line search immediately at `f = 60.14`, while switching to SciPy's derivative-free `method='Powell'` (`maxfev = 95,000`) burns `695.50 ms` of coordinate line searches only to stall even higher at `f = 175.50` (`||x - x_*|| = 18.74`).

`solve.nonsmooth_ravine` implements Shor's space-dilation `r`-algorithm in `O(memory_rank * d)` memory (`memory_floats`), selectively compressing coordinates orthogonal to the ravine walls so iterates slide rapidly along the crease intersection (`51.46 ms`, `13.5x` faster).

```python
import numpy as np
from resona import solve

rng = np.random.default_rng(0)
d, r_kinks, kappa = 120, 8, 1e4
Q, _ = np.linalg.qr(rng.standard_normal((d, r_kinks)))
A, x_star = Q.T, rng.standard_normal(d)

def exact_l1_ravine(x):
    e = x - x_star
    Ae = A @ e
    pe = e - A.T @ Ae
    return 0.5 * float(pe @ pe) + kappa * float(np.abs(Ae).sum()), pe + kappa * (A.T @ np.sign(Ae))

exact_l1_ravine.lower_bound = 0.0
x0 = np.zeros(d)

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 695.50 ms | L-BFGS-B line search jams at f = 60.1422 (||x - x*|| = 10.97); Powell (95k fev) stalls at f = 175.5013 (||x - x*|| = 18.74)
# import scipy.optimize
# res_lbfgs = scipy.optimize.minimize(exact_l1_ravine, x0, method="L-BFGS-B", jac=True,
#                                     options={"maxiter": 1000, "ftol": 1e-15, "gtol": 1e-12})
# res_powell = scipy.optimize.minimize(lambda x: exact_l1_ravine(x)[0], x0, method="Powell",
#                                      options={"maxfev": 95000, "ftol": 1e-12})

# --- With resona ---
# Measured: 51.46 ms (13.5x faster), 4,096 metric floats | reaches f = 2.98e-09 (2.02e10x lower than L-BFGS-B) and ||x - x*|| = 7.67e-05
rav = solve.nonsmooth_ravine(exact_l1_ravine, x0, memory_rank=16, max_iter=800)
print(f"f(x0)={exact_l1_ravine(x0)[0]:.1f} -> ravine f={rav.f:.2e}, ||x-x*||={np.linalg.norm(rav.x - x_star):.2e}")
print(f"oracle calls={rav.calls}, metric memory={rav.memory_floats} floats (vs dense d^2={d*d})")
```

Starting at `f(x_0) = 79794.4`, `L-BFGS-B` aborts at `f = 60.14` (`||x - x_*|| = 10.97`) and `95,000` `Powell` evaluations stall at `f = 175.50` (`695.50 ms`), whereas `nonsmooth_ravine` finishes `13.5x` faster (`51.46 ms`) and drives the objective `2.02 x 10^{10}` times lower to `2.98e-09` (`||x - x_*|| = 7.67e-05`) while storing only `4,096` metric floats instead of a `14,400`-float dense inverse-Hessian approximation.

### 7.2 Refuting and escaping nonconvex Clarke saddles (`solve.nonsmooth_ravine`)

Start `BFGS` at `x = 0` on the nonconvex difference-of-convex ridge `f(x) = |u_1^T x| - |u_2^T x| + 0.5 ||x||_2^2` (true global minimum `-0.5` at `x = +-u_2`) and it sees `g(0) = 0`, halting immediately with `success=True` at `f = 0.0` because zero sits inside the Clarke subdifferential `partial_C f(0)`, while `Nelder-Mead` stalls short at `-0.3076` in `20` dimensions.

Passing `verify_quasidiff=True` tests Demyanov-Rubinov inclusion (`-partial_upper f(x) subseteq partial_lower f(x)`). When `x = 0` fails the inclusion test, `nonsmooth_ravine` extracts a descent witness direction, steps off the ridge by golden-ratio-damped line search so the metric does not bounce back onto `0`, and certifies exact `DC` stationarity at the true minimum when supplied a `.quasidiff` zonotope oracle.

```python
import numpy as np
from resona import solve

U2, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((20, 2)))
u1, u2 = U2[:, 0], U2[:, 1]

class ClarkeSaddle:
    def __call__(self, x):
        a, b = u1 @ x, u2 @ x
        return float(abs(a) - abs(b) + 0.5 * (x @ x)), np.sign(a) * u1 - np.sign(b) * u2 + x

    def quasidiff(self, x, kink_tol):
        a, b = u1 @ x, u2 @ x
        tol = kink_tol * max(1.0, float(np.linalg.norm(x)))
        cl = x + (np.sign(a) * u1 if abs(a) > tol else 0.0)
        Gl = u1[:, None] if abs(a) <= tol else np.zeros((len(x), 0))
        cu = -np.sign(b) * u2 if abs(b) > tol else np.zeros(len(x))
        Gu = u2[:, None] if abs(b) <= tol else np.zeros((len(x), 0))
        return cl, Gl, cu, Gu

saddle = ClarkeSaddle()
x0 = np.zeros(20)

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 41.46 ms | BFGS freezes at x=0 reporting success=True at f = +0.000000; Nelder-Mead stalls at f = -0.307636
# import scipy.optimize
# res_bfgs = scipy.optimize.minimize(saddle, x0, method="BFGS", jac=True)
# res_nm = scipy.optimize.minimize(lambda x: saddle(x)[0], x0, method="Nelder-Mead")

# --- With resona ---
# Measured: 8.35 ms (5.0x faster) | refutes x=0 Clarke saddle, reaches exact f = -0.5000000000, certifies level='dc'
plain = solve.nonsmooth_ravine(saddle, x0)
escaped = solve.nonsmooth_ravine(saddle, x0, verify_quasidiff=True)

print(f"unverified at x=0: f={plain.f:+.6f} ({plain.stop_reason})")
print(f"verify_quasidiff : f={escaped.f:+.10f} (true -0.5, level={escaped.quasidiff['cert_level']!r}, "
      f"refuted={escaped.quasidiff['refuted']})")
```

While `BFGS` accepts `f = 0.0` as optimal and `Nelder-Mead` stalls at `-0.3076`, `verify_quasidiff=True` refutes the Clarke saddle, escapes along `+-u_2` to `-0.5000000000` in `8.35 ms`, and confirms `cert_level='dc'` with `refuted=False`. Without a `.quasidiff` method, a plain `(f, g)` oracle still refutes false Clarke saddles numerically via directional difference quotients (`cert_level='refute_only'`).

### 7.3 Certified exact polynomial roots and multiplicities (`solve.exact_polynomial`, `solve.polynomial_roots_exact`)

Feed the degree-14 polynomial `p(x) = (x + 1/2)^2 (x - 1)^6 (x - 7/5)^3 (x - 2)^3` through `numpy.poly` and `numpy.roots`: binary64 rounding loses `1 - 1/m` of working precision at an `m`-fold root, shattering the sixfold real root at `1.0` into a complex ring of radius `1.67e-02` with spurious imaginary parts `+-1.60e-02i`, while running pure-Python `decimal` (`prec = 90`) Durand-Kerner root iteration without square-free deflation crawls linearly at factor `5/6` per sweep (`157.07 ms` for `360` sweeps) and still provides neither exact multiplicities nor rigorous interval enclosures.

`solve.exact_polynomial` builds exact `fractions.Fraction` coefficients without rounding loss, and `solve.polynomial_roots_exact` strips multiplicities algebraically up front via exact integer Yun square-free factorization (`7.45 ms`, `21.1x` faster), isolates distinct real roots with Sturm chains, encloses them with outward-rounded Krawczyk intervals at `dps = q * target_digits + 15` working digits, and provides `.certifies(claimed, multiplicity)` for independent verification.

```python
from fractions import Fraction
import numpy as np
from resona import solve

planted_roots = [1] * 6 + [2] * 3 + [Fraction(7, 5)] * 3 + [Fraction(-1, 2)] * 2

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 157.07 ms | np.roots shatters 6-fold root at 1.0 by 1.67e-02 (+-1.60e-02j); 90-digit decimal Durand-Kerner crawls 360 sweeps without Yun GCD or enclosures
# import decimal, math
# r_np = np.roots(np.poly([float(r) for r in planted_roots]))
# scatter_at_1 = float(np.max(np.abs(r_np[np.argsort(np.abs(r_np - 1.0))[:6]] - 1.0)))
# # plus 22 lines of 90-digit decimal Durand-Kerner iteration (linear 5/6 contraction at m=6 root, no interval certificate)

# --- With resona ---
# Measured: 7.45 ms (21.1x faster, 105 working digits) | 0.00e+00 root error, exact multiplicities [2, 6, 3, 3], rigorous Krawczyk certificates
coeffs_exact = solve.exact_polynomial(planted_roots)
res = solve.polynomial_roots_exact(coeffs_exact, target_digits=15)

print(f"certified roots={res.roots.tolist()}, multiplicity={res.multiplicity.tolist()}, dps={res.dps}")
print(f"certifies exact: {res.certifies([-0.5, 1.0, 1.4, 2.0], multiplicity=[2, 6, 3, 3])}, "
      f"wrong mult: {res.certifies([-0.5, 1.0, 1.4, 2.0], multiplicity=[2, 5, 4, 3])}, "
      f"shifted +1e-13: {res.certifies([-0.5, 1.0 + 1e-13, 1.4, 2.0], multiplicity=[2, 6, 3, 3])}")
```

In `7.45 ms` (`21.1x` faster than 90-digit `decimal` Durand-Kerner), `polynomial_roots_exact` returns `[-0.5, 1.0, 1.4, 2.0]` with exact multiplicities `[2, 6, 3, 3]` and `0.0` float64 error, accepts the true root-and-multiplicity claim, and rejects both swapped multiplicities and a `10^{-13}` perturbation outside the Krawczyk enclosure. Always pass `int` or `Fraction` coefficients when decimal rationals like `7/5` are exact; `float` inputs are interpreted at their literal IEEE-754 binary value.

### 7.4 Verified matrix-free `MINRES`, vectorized `block_cg`, and `GMRES` (`solve.minres`, `solve.block_cg`, `solve.gmres`)

Materializing three `1200 x 1200` stencil matrices just to call `numpy.linalg.solve` wastes `34.6 MB` of RAM and `O(N^3)` LU work, yet naive iterative replacements carry quiet traps of their own: textbook Paige-Saunders `MINRES` recurrence estimates can drift away from the true residual `||b - A x||` on stiff indefinite systems, and looping single-vector `CG` over `12` right-hand sides forfeits vectorized `BLAS` block throughput.

`solve.minres` verifies `info == 0` against an explicit product `b - A x` (refining on the true residual when recurrence drift appears), `solve.block_cg` advances all `p` columns in a single block call per step while retiring converged columns dynamically, and `solve.gmres` solves general non-symmetric systems in pure NumPy.

```python
import numpy as np
from resona import solve

n = 1200
rng = np.random.default_rng(74)
d_indef = np.r_[-np.linspace(0.6, 4.0, 400), np.linspace(0.5, 6.0, 800)]
u_ref = rng.standard_normal(n)
u_ref /= np.linalg.norm(u_ref)

def op_indef(v):
    y = v - 2.0 * u_ref * (u_ref @ v)
    return (d_indef * y) - 2.0 * u_ref * (u_ref @ (d_indef * y))

def op_spd_block(X):
    out = 2.08 * X
    out[:-1] = out[:-1] - X[1:]
    out[1:] = out[1:] - X[:-1]
    return out

def op_nonsym(v):
    out = 2.5 * v
    out[1:] = out[1:] - 1.2 * v[:-1]
    out[:-1] = out[:-1] - 0.8 * v[1:]
    return out

b = rng.standard_normal(n)
B_rhs = rng.standard_normal((n, 12))

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 62.04 ms, 34.6 MB for three 1200 x 1200 dense matrices + np.linalg.solve
# eye_n = np.eye(n)
# x_indef_dense = np.linalg.solve(np.column_stack([op_indef(e) for e in eye_n]), b)
# X_spd_dense = np.linalg.solve(op_spd_block(eye_n), B_rhs)
# x_ns_dense = np.linalg.solve(np.column_stack([op_nonsym(e) for e in eye_n]), b)

# --- With resona ---
# Measured: 12.91 ms (4.8x faster, 0 MB dense matrices) | verified true residuals < 1e-10 across all three regimes
x_mr, info_mr = solve.minres(op_indef, b, rtol=1e-11)
X_bcg, unc_bcg = solve.block_cg(op_spd_block, B_rhs, rtol=1e-10)
x_gm, info_gm = solve.gmres(op_nonsym, b, restart=32, rtol=1e-11)

print(f"minres info={info_mr}, verified rel resid={np.linalg.norm(op_indef(x_mr) - b)/np.linalg.norm(b):.2e}")
print(f"block_cg (12 RHS) unconverged={unc_bcg}, max col rel resid="
      f"{np.max(np.linalg.norm(op_spd_block(X_bcg) - B_rhs, axis=0) / np.linalg.norm(B_rhs, axis=0)):.2e}")
print(f"gmres  info={info_gm}, true rel resid={np.linalg.norm(op_nonsym(x_gm) - b)/np.linalg.norm(b):.2e}")
```

Across all three `N = 1200` problems (`14` total linear solves), the matrix-free `resona.solve` trio finishes in `12.91 ms` versus `62.04 ms` for dense assembly and `LU` factorization (`4.8x` faster, saving `34.6 MB` of dense storage), with every true relative residual below `10^{-10}`.

### 7.5 Multiplicity-complete `eigsh` and matrix-free `shift_invert_eigs` (`solve.eigsh`, `solve.shift_invert_eigs`)

Run a single-vector Lanczos solver on a `1,000`-dimensional operator whose `-4.5` ground state has multiplicity `3` and Krylov cyclicity blinds it to two of the three degenerate states, returning `[-4.5, -3.8, -3.0829, -3.0348]` without a hint that two ground-state copies were skipped while dense `eigvalsh` and `eigvals` cost `635.89 ms`.

`solve.eigsh` follows its initial thick-restart Wu-Simon run with deflated random-probe continuation on `(I - Z Z^H) A (I - Z Z^H)`, guaranteeing that degenerate extreme eigenvalues are completed up to `k`. For interior or complex targets on non-Hermitian operators, `solve.shift_invert_eigs` pairs Arnoldi restarts with any matrix-free shifted linear solver `(A - sigma I)^{-1}` and checks convergence against a scale-covariant operator norm.

```python
import numpy as np
from resona import solve

n = 1000
rng = np.random.default_rng(75)
d_deg = np.r_[np.array([-4.5, -4.5, -4.5, -3.8]), np.linspace(-3.1, 6.0, n - 4)]
u_rot = rng.standard_normal(n)
u_rot /= np.linalg.norm(u_rot)

def op_deg(v):
    y = v - 2.0 * u_rot * (u_rot @ v)
    return (d_deg * y) - 2.0 * u_rot * (u_rot @ (d_deg * y))

def op_nonherm(v):
    v = np.asarray(v, complex)
    out = np.empty_like(v)
    out[0] = -0.4 * v[0] - 1.25 * v[1]
    out[1] = 1.25 * v[0] - 0.4 * v[1]
    out[2:] = np.linspace(0.5, 8.0, n - 2) * v[2:] + 0.15 * np.roll(v[2:], -1)
    return out

sigma = -0.35 + 1.20j

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 635.89 ms, 24.0 MB dense matrices | 40-step single-vector Lanczos returns [-4.5, -3.8, -3.0829, -3.0348], missing 2 of 3 ground states!
# import scipy.linalg
# ev_dense = scipy.linalg.eigvalsh(np.column_stack([op_deg(e) for e in np.eye(n)]))[:4]
# ev_nh_dense = scipy.linalg.eigvals(np.column_stack([op_nonherm(e) for e in np.eye(n)]))

# --- With resona ---
# Measured: 150.64 ms (4.2x faster, 0 MB dense matrices) | recovers all 3 copies [-4.5, -4.5, -4.5, -3.8] to 1.07e-14 and -0.4+1.25j to 1.46e-15
vals_deg, _ = solve.eigsh(op_deg, n, k=4, which="SA", tol=1e-11)
vals_nh, _ = solve.shift_invert_eigs(
    lambda rhs: solve.gmres(lambda x: op_nonherm(x) - sigma * x, rhs, restart=24, rtol=1e-12)[0],
    op_nonherm, n, sigma=sigma, nev=1, tol=1e-11
)

print(f"bottom-4 eigsh (3x degenerate ground state): {np.round(vals_deg, 6).tolist()}")
print(f"shift-invert complex mode={vals_nh[0]:.12f} (error vs -0.4+1.25j: {abs(vals_nh[0] - (-0.4 + 1.25j)):.2e})")
```

In `150.64 ms` (`4.2x` faster than dense `eigvalsh` + `eigvals` and `0 MB` vs `24.0 MB`), `eigsh` recovers all three `-4.5` ground states plus `-3.8` to `1.07e-14`, and `shift_invert_eigs` (backed by matrix-free `gmres`) pinpoints `-0.4 + 1.25j` to `1.46e-15`.

### 7.6 Cubic matrix-free Rayleigh polishing (`solve.rayleigh_polish`)

Once stochastic Lanczos quadrature or Chebyshev filtering places a coarse Ritz seed at `4.30` near an isolated interior eigenvalue `4.3210987654321`, paying `122.43 ms` and `20.5 MB` for a full `1600 x 1600` dense `eigvalsh` just to pick up the remaining 12 digits throws away the entire matrix-free speedup. `solve.rayleigh_polish` runs scale-covariant Rayleigh-quotient iteration using matrix-free `MINRES` (or two-sided `GMRES` when `symmetric=False`), tripling the number of accurate digits per shifted solve to hit `8.88e-16` error in four solves (`13.62 ms`, `0 MB` dense storage).

```python
import numpy as np
from resona import solve

n = 1600
rng = np.random.default_rng(76)
planted = 4.3210987654321
d = np.r_[np.linspace(0.5, 3.6, 750), np.array([planted]), np.linspace(5.1, 10.0, n - 751)]
u_rot = rng.standard_normal(n)
u_rot /= np.linalg.norm(u_rot)

def op_gap(v):
    y = v - 2.0 * u_rot * (u_rot @ v)
    return (d * y) - 2.0 * u_rot * (u_rot @ (d * y))

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 122.43 ms, 20.5 MB dense 1600 x 1600 matrix + global scipy.linalg.eigvalsh
# import scipy.linalg
# M_dense = np.column_stack([op_gap(e) for e in np.eye(n)])
# ev_all = scipy.linalg.eigvalsh(M_dense)
# lam_dense = float(ev_all[np.argmin(np.abs(ev_all - 4.30))])

# --- With resona ---
# Measured: 13.62 ms (9.0x faster, 0 MB dense matrix) | 4 shifted MINRES solves reach 8.88e-16 error
pol = solve.rayleigh_polish(op_gap, sigma=4.30, N=n, max_iter=5, tol=1e-13)
print(f"seed=4.30 -> polished={float(pol):.13f} in {pol.iterations} solves "
      f"(|err|={abs(float(pol) - planted):.2e}, resid={pol.residual:.2e}, converged={pol.converged})")
```

Starting `2.1e-02` away at `sigma = 4.30`, four shifted `MINRES` solves refine `4.3210987654321` to `8.88e-16` (`residual = 1.53e-16`) in `13.62 ms` (`9.0x` faster than `eigvalsh`, with `0 MB` of `O(N^2)` matrix storage).

### 7.7 Predicting Krylov step budgets and testing trajectory extractability (`solve.is_extractable`, `solve.lift_rank`, `solve.spectral_complexity`, `solve.extraction_cost`, `solve.fit_cost_law`)

Assemble a `2800 x 800` dense trajectory Hankel matrix (`17.09 MB`, `73.25 MB` peak `SVD` workspace, `212.87 ms`) to fit a rank-6 `SVD` blindly to `L = 3,600` samples of `3^t mod 65537` and it fails with `98.6%` relative error because the modular sequence's effective trajectory rank climbs unabated with window width (`7.96 -> 67.75`), just as applying a positive-definite `CG` step budget (`60` steps) to an indefinite spectrum underestimates `MINRES` work nearly sevenfold (`400` steps).

`solve.lift_rank` and `solve.is_extractable` probe zero-copy `(k, k)` sliding Hankel views across growing windows `(20, 40, 80, 140)` in `1.97 ms` (`107.8x` faster, `0.06 MB` RAM) to separate removable nonlinearities from genuine complexity walls; `solve.spectral_complexity` computes definite `CG` versus indefinite `MINRES` step bounds (capped by distinct levels); and `solve.extraction_cost` / `solve.fit_cost_law` evaluate and fit the two-exponent singularity scaling law `Cost ~ c * eps^{-a} * dist^{-b}`.

```python
import numpy as np
from resona import solve

L = 3600
t_idx = np.arange(L, dtype=float)
sig_wave = 1.0 / (1.25 - np.cos(0.17 * t_idx))                # steepened nonlinear periodic wave
sig_mod = np.array([pow(3, int(t), 65537) for t in range(L)], dtype=float)

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 212.87 ms | 73.25 MB peak SVD RAM on 2800 x 800 dense Hankel matrix: rank-6 SVD suffers 98.6% error with no saturation audit
# W = 800
# H_mod = np.column_stack([sig_mod[i:i + (L - W)] for i in range(W)])
# H_mod -= H_mod.mean()
# U_h, s_h, Vt_h = np.linalg.svd(H_mod, full_matrices=False)
# blind_rel_err = float(np.linalg.norm(H_mod - (U_h[:, :6] * s_h[:6]) @ Vt_h[:6]) / np.linalg.norm(H_mod))

# --- With resona ---
# Measured: 1.97 ms (107.8x faster, 0.06 MB) | flags wave=True (saturates at 3.32) vs modular=False (climbs 7.96 -> 67.75); 60 CG vs 400 MINRES steps
ext_wave, ranks_wave = solve.is_extractable(sig_wave, windows=(20, 40, 80, 140))
ext_mod, ranks_mod = solve.is_extractable(sig_mod, windows=(20, 40, 80, 140))
r60 = solve.lift_rank(sig_wave, k=60)

comp_spd = solve.spectral_complexity(np.linspace(0.2, 8.0, 400), eps=1e-8)
comp_indef = solve.spectral_complexity(np.r_[-np.linspace(0.2, 4.0, 150), np.linspace(0.2, 8.0, 250)], eps=1e-8)

eps_g, dist_g = np.meshgrid([1e-2, 1e-4, 1e-6], [0.2, 0.05, 0.01])
costs = solve.extraction_cost(eps_g.ravel(), dist_g.ravel(), a=0.5, b=1.0, c=2.5)
a_hat, b_hat, c_hat = solve.fit_cost_law(costs, eps_g.ravel(), dist_g.ravel())

print(f"steepened wave: extractable={ext_wave}, ranks={[round(x, 2) for x in ranks_wave]} (k=60 -> {r60:.2f})")
print(f"3^t mod 65537 : extractable={ext_mod}, ranks={[round(x, 2) for x in ranks_mod]}")
print(f"Krylov steps (eps=1e-8): SPD CG={comp_spd['krylov_steps']} vs indefinite MINRES={comp_indef['krylov_steps']}; "
      f"fitted law=(a={a_hat:.2f}, b={b_hat:.2f}, c={c_hat:.2f})")
```

In `1.97 ms` (`107.8x` faster than full-trajectory Hankel `SVD` and `1,200x` smaller peak memory), `is_extractable` confirms that the steepened nonlinear wave saturates quickly (`[2.38, 3.20, 3.29, 3.32]`, `extractable=True`), whereas `3^t mod 65537` climbs unabated across windows (`[7.96, 15.38, 36.42, 67.75]`, `extractable=False`). Meanwhile `spectral_complexity` shows why crossing zero hurts Krylov solvers (`60` steps for `SPD` `condition = 40` vs `400` steps capped by `distinct_levels` when indefinite), and `fit_cost_law` recovers `(0.50, 1.00, 2.50)`.

---

## 8. Combining Subsystems: End-to-End Pipelines

Because every `resona` subsystem exchanges plain arrays, spectrum records, and matvec callables through `resona._core` without cross-importing sibling packages, multi-stage pipelines compose cleanly from initial probe to final certificate.

### 8.1 Matrix-free interior gap spectroscopy, Rayleigh polishing, and resolvent check (`operator` + `solve` + `defect`)

Isolating two defect states buried deep inside an interior band gap `[2.1, 2.9]` of a `1,600`-dimensional Hamiltonian normally forces you either to materialize a `20.5 MB` dense matrix for `O(N^3)` `eigvalsh` (`118.57 ms`) or to build sparse matrices for fill-in LU shift-invert factorizations. Chaining `operator.probe`, `solve.spectral_complexity`, Jackson-damped Chebyshev filtering (`HermitianSpectrum.zoom`), `solve.rayleigh_polish`, and `defect.smallest_singular_value` counts, isolates, polishes (`1.33e-15` error in `2` solves), and verifies interior gap states from matrix-vector products alone (`0 MB` dense RAM).

```python
import numpy as np
from resona import operator, solve, defect

n = 1600
rng = np.random.default_rng(9)
ev_planted = np.r_[np.linspace(0.2, 1.8, 780), np.array([2.35, 2.62]), np.linspace(3.2, 5.0, n - 782)]
u_a = rng.standard_normal(n)
u_a /= np.linalg.norm(u_a)
u_b = rng.standard_normal(n)
u_b /= np.linalg.norm(u_b)

def H_mv(v):
    if v.ndim == 2:
        y = v - 2.0 * np.outer(u_a, u_a @ v)
        y = y - 2.0 * np.outer(u_b, u_b @ y)
        z = (y.T * ev_planted).T
        z = z - 2.0 * np.outer(u_b, u_b @ z)
        return z - 2.0 * np.outer(u_a, u_a @ z)
    y = v - 2.0 * u_a * (u_a @ v)
    y = y - 2.0 * u_b * (u_b @ y)
    z = ev_planted * y
    z = z - 2.0 * u_b * (u_b @ z)
    return z - 2.0 * u_a * (u_a @ z)

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 118.57 ms, 20.5 MB dense 1600 x 1600 Hamiltonian + full scipy.linalg.eigvalsh
# import scipy.linalg
# H_dense = H_mv(np.eye(n))
# ev_all = scipy.linalg.eigvalsh(H_dense)
# gap_dense = ev_all[(ev_all >= 2.1) & (ev_all <= 2.9)]

# --- With resona ---
# Measured: 54.77 ms (2.2x faster, 0 MB dense matrix) | zooms into [2.1, 2.9], polishes 2.35 to 1.33e-15 in 2 solves
spec = operator.probe(H_mv, n, krylov_dim=40, probes=8, seed=0)
budget = solve.spectral_complexity(spec, eps=1e-8)
zoomed = spec.zoom(2.1, 2.9, k=28, probes=12, degree=120, seed=0)

in_gap = (zoomed.nodes >= 2.1) & (zoomed.nodes <= 2.9)
state_count = float(zoomed.N * zoomed.weights[in_gap].sum())
ritz_seed = float(zoomed.nodes[in_gap][np.argmin(np.abs(zoomed.nodes[in_gap] - 2.35))])

polished = solve.rayleigh_polish(H_mv, ritz_seed, N=n, max_iter=5, tol=1e-13)
s_min_check = defect.smallest_singular_value(H_mv, z=float(polished), N=n, k=36)

print(f"global SPD Krylov budget={budget['krylov_steps']} steps; estimated states in [2.1, 2.9]={state_count:.2f} (true 2)")
print(f"zoom seed={ritz_seed:.6f} -> polished |err|={abs(float(polished) - 2.35):.2e} in {polished.iterations} solves "
      f"(s_min check={s_min_check:.2e})")
```

In `54.77 ms` (`2.2x` faster than dense `eigvalsh` and `0 MB` vs `20.5 MB`), the pipeline estimates `2.46` states inside `[2.1, 2.9]`, places a Chebyshev-filtered Ritz node right on `2.350000`, polishes it to `1.33e-15` in two shifted `MINRES` solves, and verifies a vanishing resolvent distance `s_min(H - lambda I) = 1.29e-09`.

### 8.2 Marchenko-Pastur spike rank, OptShrink Koopman denoising, and Wasserstein audit (`rmt` + `dynamics` + `defect`)

Fit raw rank-4 `SVD` Dynamic Mode Decomposition (`X_1 V S^{-1} U^T`) directly to noisy, baseline-shifted 60-channel sensor snapshots and the nonzero sensor baseline injects a fake unstable mode at `1.00091`, knocking the true `0.88` oscillatory pair out of the rank-4 subspace (`W_inf` modulus mismatch `0.320`); calibrating rank empirically via 40-shuffle parallel analysis plus 20-fold rolling DMD cross-validation burns `41.31 ms` (with uncentered parallel analysis collapsing to `r_pa = 1` because channel shuffling smears the `2.5` DC offset across the noise bulk), and even centered plain DMD biases damping moduli downward (`1.05e-03`) because noisy singular values remain unshrunk.

Combining baseline centering with `rmt.spikes` (Gavish-Donoho signal rank and bulk noise calibration), `dynamics.koopman(..., denoise=True)` (`OptShrink` singular-value weighting plus exact rational Schur-Cohn stability certification), and `defect.spectral_mismatch` produces a self-auditing system-identification pipeline in `3.46 ms` (`11.9x` faster).

```python
import numpy as np
from resona import rmt, dynamics, defect

rng = np.random.default_rng(0)
n_chan, n_steps = 60, 200
lam_true = np.r_[0.96 * np.exp(0.35j), 0.96 * np.exp(-0.35j),
                 0.88 * np.exp(0.80j), 0.88 * np.exp(-0.80j)]
b1 = rng.standard_normal((n_chan, 1)) + 1j * rng.standard_normal((n_chan, 1))
b2 = rng.standard_normal((n_chan, 1)) + 1j * rng.standard_normal((n_chan, 1))
B = np.c_[b1, b1.conj(), b2, b2.conj()]
z0 = np.array([1.4 + 0.5j, 1.4 - 0.5j, 1.1 - 0.3j, 1.1 + 0.3j])

S_clean = np.real(B @ (z0[:, None] * lam_true[:, None] ** np.arange(n_steps)[None, :]))
S_obs = S_clean + 2.5 * rng.standard_normal((n_chan, 1)) + 0.06 * rng.standard_normal((n_chan, n_steps))
ref_moduli = np.array([0.88, 0.88, 0.96, 0.96])

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 41.31 ms | 40-shuffle parallel analysis (r_pa=1 under DC offset) + 20-fold DMD rank CV + raw DMD (spurious 1.00091 mode, W_inf = 3.20e-01; centered plain DMD = 1.05e-03)
# import scipy.linalg
# rng_pa = np.random.default_rng(5)
# X0, X1 = S_obs[:, :-1], S_obs[:, 1:]
# U_d, s_d, Vt_d = np.linalg.svd(X0, full_matrices=False)
# pa_edges = [float(scipy.linalg.svdvals(np.column_stack([X0[rng_pa.permutation(n_chan), t] for t in range(X0.shape[1])]))[0])
#             for _ in range(40)]
# A_raw4 = (U_d[:, :4].T @ X1) @ Vt_d[:4].T / s_d[:4]
# Sc = S_obs - S_obs.mean(axis=1, keepdims=True)
# fold_w = (n_steps - 1) // 20
# cv_err = np.zeros(15)
# for f in range(20):
#     sl = np.r_[:f * fold_w, (f + 1) * fold_w:n_steps - 1]
#     va = np.arange(f * fold_w, (f + 1) * fold_w)
#     Uf, sf, Vtf = np.linalg.svd(Sc[:, sl], full_matrices=False)
#     for rk in range(1, 16):
#         Af = Uf[:, :rk] @ ((Uf[:, :rk].T @ Sc[:, sl + 1]) @ Vtf[:rk].T / sf[:rk]) @ Uf[:, :rk].T
#         cv_err[rk - 1] += float(np.linalg.norm(Af @ Sc[:, va] - Sc[:, va + 1]))

# --- With resona ---
# Measured: 3.46 ms (11.9x faster) | detects gd_rank=4 (sigma_hat=0.0598), cuts W_inf modulus mismatch 1,965x to 1.63e-04, certifies Schur stability
S_centered = S_obs - S_obs.mean(axis=1, keepdims=True)
sp = rmt.spikes(S_centered)
k_plain = dynamics.koopman(S_centered, affine=False, denoise=False, rank=sp.gd_rank)
k_opt = dynamics.koopman(S_centered, affine=False, denoise=True)

mm_plain = defect.spectral_mismatch(np.abs(k_plain.multipliers), ref_moduli, norm="max")
mm_opt = defect.spectral_mismatch(np.abs(k_opt.multipliers), ref_moduli, norm="max")

print(f"RMT gd_rank={sp.gd_rank}, sigma_hat={sp.noise_sigma:.4f} (true 0.0600)")
print(f"W_inf modulus mismatch: centered plain DMD={mm_plain:.2e} -> OptShrink Koopman={mm_opt:.2e} "
      f"(schur_stable={k_opt.schur_stable}, cert={k_opt.certificate.accept})")
```

In `3.46 ms` (`11.9x` faster than parallel-analysis plus 20-fold DMD cross-validation), `rmt.spikes` isolates `gd_rank = 4` and estimates `sigma_hat = 0.0598` (`true = 0.0600`). Feeding the centered snapshots into `dynamics.koopman(..., denoise=True)` eliminates the `1.00091` offset ghost (`1,965x` lower `L_infty` modulus error than raw uncentered DMD) and cuts finite-sample attenuation bias `6.5x` further than centered plain DMD (`1.05e-03 -> 1.63e-04`), with `schur_stable=True` and `certificate.accept=True`.

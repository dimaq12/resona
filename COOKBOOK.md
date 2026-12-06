# resona 6.0.0 Cookbook

Every recipe below starts from a concrete computational problem, shows what a standard NumPy and SciPy implementation has to build or approximate by hand, explains why the spectral, free-probability, or random-matrix formulation resolves the bottleneck, notes where the underlying mathematical assumptions hold or break down, and prints numbers you can reproduce in milliseconds.

All wall-clock timings in the `Without resona` and `With resona` headers were measured head-to-head on a single dedicated core of an AMD Ryzen 9 9950X3D (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`). The `Without resona` baselines are kept right above each `resona` call as commented reference code so you can inspect every line you no longer have to maintain, while every `With resona` block executes live under `-Werror::DeprecationWarning`.

---

## 1. `resona.operator`: Matrix-Free Spectroscopy and Actions

### 1.1 Log-determinants, spectral extremes, error bars, and Krylov audits (`operator.probe`)

Evaluating the log-determinant `log|A|` and extreme eigenvalues `(lambda_min, lambda_max)` of an `N x N` symmetric positive-definite stencil or structured precision operator with Cholesky and symmetric eigensolvers forces you to materialize an `O(N^2)` dense array and pay `O(N^3)` arithmetic. Stochastic Lanczos quadrature (`SLQ`) evaluates global spectral traces `Tr f(A)` and Rayleigh-Ritz extreme bounds from matrix-vector products alone: `operator.probe` runs `probes` independent Lanczos chains of length `krylov_dim`, pools their Gauss quadrature nodes and weights into a `HermitianSpectrum`, and attaches a Frobenius-Paige certificate (`krylov_cert`) verifying that the three-term recurrence stayed orthogonal to machine precision.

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

Unlike a full trace, a single quadratic form `v^H f(A) v` requires zero random probes: one Lanczos chain starting from `v` constructs orthogonal polynomials for the exact local spectral measure of `A` at `v`. When `f` has constant-sign higher derivatives on the spectrum (`'inv'`, `'log'`, `'sqrt'`, or `'exp'`), Golub-Meurant Gauss-Radau quadrature turns a known spectral floor into a deterministic mathematical enclosure `[lower, upper]`. A classic application is Gaussian-process predictive variance reduction `k_*^T (K + sigma^2 I)^{-1} k_*`, where observation noise `sigma^2` supplies a strict lower bound on `lambda_min(K + sigma^2 I)` and fast Toeplitz, FFT, or structured kernel products make dense `O(N^3)` Cholesky factorization unnecessary.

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

Integrating linear heat diffusion `exp(-t L) v`, evaluating fractional spatial covariance actions `L^{-1/2} v`, or applying spectral graph filters to a state vector never requires forming the dense matrix `f(L)`. Calling `scipy.linalg.expm` or `numpy.linalg.eigh` destroys sparsity and scales as `O(N^3)` time and `O(N^2)` memory. `operator.apply` projects `L` onto a `k`-step Lanczos (or Arnoldi, when `hermitian=False`) subspace built directly from `v` and evaluates `f` only on the tiny `k x k` projected operator.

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

For strongly non-normal operators such as advection-dominated or Grcar matrices, raw Arnoldi Ritz values sit inside the numerical range `W(A)` rather than near true eigenvalues, scattering spurious pseudospectral ghosts across the complex plane. In a dense SciPy workflow, separating genuine isolated eigenvalues from pseudospectral curves requires computing full left and right eigenvectors (`scipy.linalg.eig(A, left=True, right=True)`) at `O(N^3)` cost and filtering by biorthogonal condition cosines `|u_i^* v_i|`. `operator.probe(..., hermitian=False)` followed by `.certify(tol)` performs this audit matrix-free with zero extra matvecs beyond the probes by combining small Hessenberg Arnoldi residuals, isolated Bauer-Fike perturbation discs, and cross-probe invariance.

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

Exact diagonalization of a quantum spin Hamiltonian `H` of Hilbert-space dimension `D = 2^L` requires `O(4^L)` memory and `O(8^L)` arithmetic, hitting a hard wall around `L ~ 14`. Canonical thermal averages `<O>_beta = Tr(O exp(-beta H)) / Tr(exp(-beta H))`, however, concentrate exponentially fast around random states evolved in imaginary time: `|psi_beta> = exp(-beta H / 2) |r>`. `operator.thermal_expectation` averages this quantum typicality estimator over `probes` random vectors using Krylov imaginary-time actions and reports its standard error.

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

Fitting variance components, spatial kernels, or multi-block Gaussian random fields requires the gradient `d/dtheta_j log|A(theta)| = Tr(A^{-1} dA/dtheta_j)` across all `P` hyperparameters at every optimizer step. A standard dense workflow forms all `P` component matrices `K_j`, computes `A^{-1}` via Cholesky (`O(N^3)`), and takes `P` dense matrix inner products. `operator.grad_trace` exploits shared Hutchinson probing: for each random probe `z`, a single Krylov solve produces `u = f'(A) z = A^{-1} z`, after which every parameter derivative reduces to a cheap vector inner product `u . (dA_j z)`.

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

---

## 2. `resona.free`: Free Probability, Subordination, and Brown Measure

### 2.1 Predicting the spectrum of `A + B`, cumulants, and auditing freeness (`free.freeness_defect`, `free.cumulants`, `free.boxplus`)

Knowing the eigenvalues of `A` and `B` separately does not fix the eigenvalues of `A + B`, because eigenvector alignment spans the entire Horn polytope. When the eigenbases sit in generic Haar-like relative position, Voiculescu's free probability applies: centered alternating mixed moments vanish as `O(1 / sqrt(N))`, free cumulants add (`kappa_n(A [+] B) = kappa_n(A) + kappa_n(B)`), and `free.boxplus` predicts the moments of `A + B` analytically without ever forming `A + B` or sampling random orthogonal rotations. Always screen an unknown operator pair with `free.freeness_defect` first so aligned bases never slip through silently.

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

Adding Wigner random-matrix disorder `H = A + sigma * W` corresponds in the large-`N` limit to free additive convolution with a semicircle of variance `sigma^2`. Brute-force disorder averaging generates dozens of `N x N` Gaussian matrices, diagonalizes each realization, and smooths the pooled eigenvalues with a broad Lorentzian kernel `eta` that leaks artificial weight into clean spectral gaps. `free.averaged_density` solves Pastur's self-consistent subordination equation `g(z) = G_A(z - sigma^2 g(z))` deterministically across the entire energy grid, while `free.subordination_contraction` reports the fixed-point Jacobian `|T'(g_*)|` to show where band edges slow iteration down.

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

As semicircular noise variance `t` grows in `mu_A [+] semicircle(t)`, separate spectral bands broaden until their inner edges collide at an Euler-Tricomi caustic. Searching for gap closure without Biane's algebraic characterization requires bisecting in `t` over a dense spatial grid of damped Stieltjes fixed-point solves, where any finite regularization `eta` blurs the cusp and biases `t_c` by `O(eta^{2/3})`. Even `free.shock_time` (an empirical grid scan for 2% midpoint fill) triggers early when spectral weights are asymmetric because the collision point drifts off center. `free.caustic_time` solves Biane's exact criterion (`sum_i w_i / (u_* - lambda_i)^3 = 0` inside each genuine gap) with safeguarded Newton in extended precision, pinpointing `t_c` to machine accuracy in sub-millisecond time.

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

When an operator `A` is strongly non-normal, raw eigenvalues can jump macroscopically under `10^{-15}` rounding perturbations. Girko's hermitization replaces ill-conditioned eigenvalues with the stable singular values of `A - zI`: the Brown measure equals `(1 / 2 pi) Laplacian_z S(z)` of the logarithmic potential `S(z) = (1/N) sum_i log sigma_i(A - zI)`. Computing `scipy.linalg.svdvals(A - zI)` independently at every point of a `G x G` complex grid costs `G^2 * O(N^3)`. With `exact=True`, `free.brown_measure` reduces `A` to upper Hessenberg form once in `O(N^3)` and evaluates `log|H - zI|` in `O(N^2)` per grid shift (or runs matrix-free via `SLQ` when `exact=False`).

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

---

## 3. `resona.rmt`: Random Matrices, Shrinkage, and Covariance Cleaning

### 3.1 Counting signal spikes above the Marchenko-Pastur bulk (`rmt.spikes`, `rmt.marchenko_pastur`, `rmt.mp_rank`)

In a noisy observation matrix `X = S + sigma * Z` of shape `(m, n)` with unknown noise scale `sigma`, white noise spreads singular values up to the Marchenko-Pastur upper edge `sigma * (sqrt(m) + sqrt(n))`. A naive Frobenius plug-in `sigma_rms = ||X||_F / sqrt(m * n)` absorbs signal energy from strong leading factors, inflating the estimated noise floor and masking weaker spikes near the bulk edge. `rmt.spikes` strips outliers iteratively against the exact Marchenko-Pastur median to recover an unbiased `noise_sigma`, reporting both raw edge crossings (`spikes`) and the Frobenius-optimal Gavish-Donoho threshold rank (`gd_rank`). For large matrix-free operators, `rmt.mp_rank` estimates sketch rank and an unbiased U-statistic participation ratio from `probes` block matvecs without dense `SVD`.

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

Standard truncated `SVD` (whether chosen by a cumulative-energy heuristic like 90% variance or even by an oracle knowing the true rank `r`) keeps the top `r` noisy singular values unshrunk, ignoring both upward singular-value repulsion and singular-vector cosine loss `(u_i^T u_i^{true}) < 1` near the bulk edge. `rmt.shrink_singular` applies optimal continuous shrinkage (`method='optshrink'`, `'gavish_donoho'`, `'hard'`, or `'soft'`) across single matrices or `(..., m, n)` batches in one call. Nadakuditi's `'optshrink'` evaluates the empirical D-transform directly from the observed bulk singular values, achieving Frobenius optimality for any bi-unitarily invariant bulk noise without assuming Gaussian entries or knowing `r` or `sigma`.

```python
import numpy as np
from resona import rmt

rng = np.random.default_rng(12)
B, m, n = 6, 300, 150
U, _ = np.linalg.qr(rng.standard_normal((B, m, 3)))
V, _ = np.linalg.qr(rng.standard_normal((B, n, 3)))
S = (U * np.array([35.0, 25.0, 18.0])[None, None, :]) @ np.swapaxes(V, -1, -2)
X = S + 0.7 * rng.standard_normal((B, m, n))
rel = lambda A: float(np.linalg.norm(A - S) / np.linalg.norm(S))

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 15.82 ms | per-slice SVD loop: 90%-energy err=3.014, even oracle rank-3 hard SVD err=0.616
# S_energy90 = np.empty_like(X)
# S_oracle_r3 = np.empty_like(X)
# for b in range(B):
#     u_b, s_b, vt_b = np.linalg.svd(X[b], full_matrices=False)
#     k90 = int(np.searchsorted(np.cumsum(s_b ** 2) / np.sum(s_b ** 2), 0.90)) + 1
#     S_energy90[b] = (u_b[:, :k90] * s_b[:k90]) @ vt_b[:k90]
#     S_oracle_r3[b] = (u_b[:, :3] * s_b[:3]) @ vt_b[:3]

# --- With resona ---
# Measured: 17.30 ms (same single-SVD pass) | blind to rank & sigma, lowers error to 0.514 (beats oracle hard SVD)
S_hard = rmt.shrink_singular(X, method="hard")
S_opt = rmt.shrink_singular(X, method="optshrink")

print(f"batch={S_opt.shape}; rel error raw={rel(X):.3f}, GD-hard={rel(S_hard):.3f} (oracle r=3 is 0.616), "
      f"optshrink={rel(S_opt):.3f}")
```

Both paths spend `~16-17 ms` in the underlying batch `SVD`, so the gain is estimation accuracy without tuning knobs: a 90%-energy rule absorbs dozens of noise modes (`error = 3.014`), even an oracle rank-3 hard `SVD` stalls at `0.616` because noisy singular values are left unshrunk, and blind `OptShrink` drops the relative Frobenius error to `0.514`.

### 3.3 Rotation-invariant covariance and precision cleaning (`rmt.clean_covariance`)

When `N` features are estimated from `T` samples at a non-negligible aspect ratio `q = N / T`, sample eigenvalues spread apart: small eigenvalues crowd toward zero and large eigenvalues overshoot. Inverting the sample covariance (`np.linalg.inv(C)`) magnifies those small noisy eigenvalues catastrophically, while linear Ledoit-Wolf shrinkage toward a scaled identity `(1 - alpha) C + alpha mu I` pulls genuine factor spikes downward along a rigid straight line. `rmt.clean_covariance` implements Bun-Bouchaud-Potters rotation-invariant estimation (`RIE`), applying nonlinear Stieltjes shrinkage to each eigenvalue individually while preserving eigenvectors. Passing `inverse=True` (`q < 1`) returns a cleaned precision matrix `Sigma^{-1}` via trace-preserved leave-one-out `'reciprocal'` inversion.

```python
import numpy as np
from resona import rmt

rng = np.random.default_rng(14)
N, T = 150, 300
q = N / T
pop = np.ones(N)
pop[:3] = [12.0, 6.0, 3.0]
Sigma, Prec_true = np.diag(pop), np.diag(1.0 / pop)

X = rng.standard_normal((T, N)) * np.sqrt(pop)
C = (X.T @ X) / T

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 0.85 ms | naive inv(C) precision err=27.60; linear Ledoit-Wolf cov err=7.30, prec err=6.21
# prec_naive = np.linalg.inv(C)
# mu_tr = np.trace(C) / N
# num_lw = float(np.sum((X ** 2).T @ (X ** 2)) / (T ** 2) - np.sum(C ** 2) / T)
# alpha_lw = float(np.clip(num_lw / max(float(np.sum((C - mu_tr * np.eye(N)) ** 2)), 1e-12), 0.0, 1.0))
# C_lw = (1.0 - alpha_lw) * C + alpha_lw * mu_tr * np.eye(N)
# prec_lw = np.linalg.inv(C_lw)

# --- With resona ---
# Measured: 2.43 ms | RIE halves cov error (9.90 -> 4.54) and cuts precision error 14.7x (27.60 -> 1.88)
cov_rie = rmt.clean_covariance(C, q)
prec_rie = rmt.clean_covariance(C, q, inverse=True, precision="reciprocal")

print(f"covariance Frobenius error: sample={np.linalg.norm(C - Sigma):.2f} (linear LW=7.30) -> RIE={np.linalg.norm(cov_rie.matrix - Sigma):.2f}")
print(f"precision  Frobenius error: naive inv(C)=27.60 (linear LW=6.21) -> RIE={np.linalg.norm(prec_rie.matrix - Prec_true):.2f}")
```

At `q = 0.5` (`N = 150, T = 300`), `rmt.clean_covariance` takes `2.43 ms` (one `eigh` call plus `O(N^2)` Stieltjes evaluation), cutting covariance Frobenius error from `9.90` (`7.30` under linear Ledoit-Wolf shrinkage) to `4.54` and slashing precision Frobenius error `14.7x` from `27.60` (`6.21` under linear shrinkage) down to `1.88`. Note that `RIE` is equivariant under orthogonal rotations and keeps sample eigenvectors intact; when `Sigma^{-1}` is known to be coordinate-sparse rather than rotationally generic, graphical Lasso estimators encode a different structural prior.

### 3.4 Detecting nonlinear second-moment features (`rmt.conditional_covariance_spikes`)

Linear correlation screening, `OLS`, `PCA` on `X`, and first-moment sliced inverse regression (`SIR`, based on slice means `E[X | y]`) are blind to symmetric quadratic or bilinear interactions such as `y = x_0^2 + 0.9 x_1 x_2`, where `E[x_j | y] = 0` everywhere. `rmt.conditional_covariance_spikes` implements sliced average variance estimation: it whitens `X`, partitions `y` into quantile slices, forms `M = sum_h p_h (I - Cov(z | h))^2`, and calibrates the active subspace dimension automatically against the top eigenvalue of `M` under random permutations of `y`.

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

Testing quantum-chaos diagnostics across symmetry classes without `resona` means assembling separate real symmetric (`GOE`), complex Hermitian (`GUE`), and `2N x 2N` quaternion-embedded (`GSE`, followed by Kramers doublet deduplication) matrices, plus wiring up Dumitriu-Edelman `chi_{beta k}` tridiagonal matrices for non-integer `beta > 0`, matching all four variance normalizations to `[-2, 2]`, and calling `scipy.special.betaincinv` for semicircle quantiles. `rmt.dyson_ensemble(beta, n)` unifies classical `beta in {1, 2, 4}` and continuous `beta > 0` on `[-2, 2]`; `rmt.level_spacing_ratio` and `rmt.classify_ensemble` separate integrable Poisson (`<r> ~ 0.386`) from chaotic repulsion (`~0.536` `GOE`, `0.603` `GUE`, `0.676` `GSE`); and `rmt.beta_levels` unfolds `N` smooth single-band quantiles in `O(N)` work from support `[E_0, E_max]` and two moments `(mu_1, mu_2)`.

```python
import numpy as np
from resona import rmt

n, n_gse = 700, 300

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 133.29 ms | 20 lines of manual GOE/GUE, 2n x 2n quaternion GSE + Kramers slice, chi tridiagonal, and betaincinv
# import scipy.linalg, scipy.special
# rng_np = np.random.default_rng(1)
# G1 = rng_np.standard_normal((n, n))
# ev_goe_np = np.linalg.eigvalsh((G1 + G1.T) / np.sqrt(4.0 * n))
# G2 = rng_np.standard_normal((n, n)) + 1j * rng_np.standard_normal((n, n))
# ev_gue_np = np.linalg.eigvalsh((G2 + G2.conj().T) / np.sqrt(8.0 * n))
# X_q = rng_np.standard_normal((n_gse, n_gse)) + 1j * rng_np.standard_normal((n_gse, n_gse))
# Y_q = rng_np.standard_normal((n_gse, n_gse)) + 1j * rng_np.standard_normal((n_gse, n_gse))
# A_q, B_q = 0.5 * (X_q + X_q.conj().T), 0.5 * (Y_q - Y_q.T)
# ev_gse_np = np.linalg.eigvalsh(np.block([[A_q, B_q], [-B_q.conj(), A_q.conj()]]) / np.sqrt(4.0 * n_gse))[::2]
# d_tri = rng_np.normal(0.0, np.sqrt(2), size=n)
# off_tri = np.sqrt(rng_np.chisquare(1.5 * np.arange(n - 1, 0, -1)))
# ev_frac_np = scipy.linalg.eigvalsh_tridiagonal(d_tri, off_tri) / np.sqrt(3.0 * n)
# beta_np = -2.0 + 4.0 * scipy.special.betaincinv(1.5, 1.5, (np.arange(n) + 0.5) / n)

# --- With resona ---
# Measured: 148.27 ms (same exact eigensolvers) | 4 unified calls for any beta > 0 + automatic chaos classifier + O(N) Beta closure
ev_goe = rmt.dyson_ensemble(1, n, seed=1)
ev_gue = rmt.dyson_ensemble(2, n, seed=2)
ev_gse = rmt.dyson_ensemble(4, n_gse, seed=3)
ev_frac = rmt.dyson_ensemble(1.5, n, seed=0)

cls_goe, _ = rmt.classify_ensemble(ev_goe)
cls_gue, _ = rmt.classify_ensemble(ev_gue)
cls_gse, _ = rmt.classify_ensemble(ev_gse)
beta_sc = rmt.beta_levels(-2.0, 2.0, 0.0, 1.0, n)
mean_gap = float(np.mean(np.abs(beta_sc - ev_gue)) / 4.0)

print(f"<r>: GOE={rmt.level_spacing_ratio(ev_goe):.3f} ({cls_goe}), beta=1.5 -> {rmt.level_spacing_ratio(ev_frac):.3f}, "
      f"GUE={rmt.level_spacing_ratio(ev_gue):.3f} ({cls_gue}), GSE={rmt.level_spacing_ratio(ev_gse):.3f} ({cls_gse})")
print(f"Beta closure vs GUE semicircle mean error / span: {mean_gap:.4f}")
```

Both paths spend `~135-148 ms` diagonalizing the underlying classical matrices, while `resona` replaces twenty lines of delicate quaternion block wiring, Kramers deduplication, and `chi_{beta k}` scaling with one uniform interface: `<r>` steps cleanly from `0.527 (GOE)` through `0.572 (beta=1.5)` and `0.601 (GUE)` to `0.685 (GSE)`, and `beta_levels` matches the 700-level semicircle to `0.06%` of its span (`0.0006`) because Wigner's semicircle is an exact `Beta(3/2, 3/2)` law on `[-2, 2]`. One essential physics caveat: always project a physical Hamiltonian into a single symmetry sector (fixed momentum, parity, and conserved charge) before computing spacing ratios, since superposing independent chaotic sectors erases level repulsion and mimics integrable Poisson statistics.

---

## 4. `resona.algebra`: Certified Factorizations and Subspace Geometry

### 4.1 Batched, denoised polar factorization with Freivalds witness (`algebra.polar`)

The polar decomposition `X = Q P` (`Q^H Q = I`, `P >= 0`) gives the nearest isometric factor `Q` to `X` in both Frobenius and spectral norms, making it a workhorse of orthogonal layer projection, rigid frame alignment, and Riemannian optimization. When `X = S + sigma * Z` carries additive sensor or minibatch noise, however, a textbook `scipy.linalg.polar` loop over a batch has three practical liabilities: it runs a full `O(m n^2)` SVD per slice, it promotes every pure-noise singular direction to unit weight (`1.0`), and deterministic verification of `P >= 0`, `Q^H Q = I`, and `Q P = X` costs another `O(m n^2)` matrix multiplication and eigensolve per slice.

Passing `denoise="optshrink"` with `solver="randomized"` sketches the signal subspace across the entire batch, estimates the Marchenko-Pastur noise floor from the residual Frobenius energy, weights retained singular modes continuously in `[0, 1]`, and attaches a 30-probe `FreivaldsCertificate` checking `s >= -tau`, `V^H V = I`, and `X_hat (V r) = U_hat (V (s * r))` in `O(m n k)` operations.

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

Blind source separation, lagged covariance models, and commuting symmetry reductions seek a single orthogonal (or unitary, with `unitary=True`) basis `U` that simultaneously diagonalizes a family `{A_m}`. Neither NumPy nor SciPy ships a joint diagonalizer. Diagonalizing one slice `np.linalg.eigh(comm[0])` breaks whenever that slice has clustered or degenerate eigenvalues (rotations inside the degenerate subspace scramble the remaining matrices), and silently hands back a basis even when the family does not commute at all.

`algebra.joint_diag` sweeps Jacobi rotations across all `K` matrices simultaneously, certifies orthogonality, first-order Jacobi stationarity `sum_m [D_m, U^H H_m U] = 0`, and a Hutchinson off-diagonal residual band, and runs a Shiryaev-Roberts change-point detector on per-sweep rotation sines to separate genuine convergence (`stalled=False`) from non-commuting contraction collapse (`stalled=True`).

```python
import numpy as np
from resona import algebra

rng = np.random.default_rng(21)
n, K = 16, 4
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
# 0.04 ms | 8 lines | comm off_F = 6.3151 (scrambles clustered modes); noncomm off_F = 18.790 (no alarm)
# def off_frob(stack, U_basis):
#     M = U_basis.T[None] @ stack @ U_basis[None]
#     idx = np.arange(stack.shape[-1])
#     M[:, idx, idx] = 0.0
#     return float(np.sqrt(np.sum(M ** 2)))
# _, U_single = np.linalg.eigh(comm[0])
# off_single = off_frob(comm, U_single)
# _, U_nc = np.linalg.eigh(noncomm[0])

# --- With resona ---
# 70.38 ms | 2 lines | comm off_F = 0.0895 (70.6x lower error, certified); noncomm stalled = True
rc = algebra.joint_diag(comm)
rnc = algebra.joint_diag(noncomm)

print(f"nearly commuting: off_F={rc.off_F:.4f}, converged={rc.converged}, stalled={rc.stalled}, cert={rc.certificate.accept}")
print(f"non-commuting   : off_F={rnc.off_F:.3f}, converged={rnc.converged}, stalled={rnc.stalled}, cert={rnc.certificate.accept}")
```

Because `comm[0]` has fourfold eigenvalue clusters, `eigh(comm[0])` leaves a massive off-diagonal residual across the remaining three slices (`off_F = 6.3151`), whereas `algebra.joint_diag` resolves all clusters jointly (`off_F = 0.0895`, 70.6x lower, `cert=True`). On the independent symmetric stack `noncomm`, `stalled=True` and `converged=False` immediately report that no joint eigenbasis exists. Note that Jacobi sweeps require explicit matrix entries (`O(K n^3)` work) and reject matrix-free callables.

### 4.3 Similarity Procrustes, tiny subspace angles, and low-rank projectors (`algebra.procrustes`, `algebra.subspace_angles`, `algebra.orthogonal_projector`)

Comparing learned representations, molecular conformers, or modal subspaces involves three closely related geometric primitives, each with a subtle trap in standard libraries:

1. `scipy.linalg.orthogonal_procrustes(A, B)` solves only rigid `||A R - B||_F` (`scale = 1`, 2-D arrays only), leaving huge residuals whenever `B` differs by an overall isotropic scale factor `c`.
2. Computing principal angles from `arccos(svd(Q_A^T Q_B))` loses half of float64 precision to square-root cancellation in `arccos(1 - theta^2 / 2)` for angles smaller than `10^{-7}` radians, clamping `10^{-9}` rad to `1.49e-8` rad.
3. Forming an orthogonal projector via `A @ np.linalg.pinv(A)` projects onto every noisy singular column instead of the true low-rank signal span.

`algebra.procrustes(..., scaling=True)`, `algebra.subspace_angles` (with Björck-Golub sine switching below `pi / 4`), and `algebra.orthogonal_projector(..., rank=k)` handle all three cleanly.

```python
import numpy as np
from resona import algebra

rng = np.random.default_rng(22)
A = rng.standard_normal((200, 6))
Q_true, _ = np.linalg.qr(rng.standard_normal((6, 6)))
B = 2.4 * (A @ Q_true) + 0.02 * rng.standard_normal((200, 6))

Q_amb, _ = np.linalg.qr(rng.standard_normal((200, 6)))
SubA = Q_amb[:, :3]
SubB = np.column_stack([Q_amb[:, 0], Q_amb[:, 1], np.cos(1e-9) * Q_amb[:, 2] + np.sin(1e-9) * Q_amb[:, 3]])

A_noisy = Q_amb[:, :3] @ np.diag([20.0, 12.0, 7.0]) @ rng.standard_normal((3, 8)) + 0.05 * rng.standard_normal((200, 8))
P_true = Q_amb[:, :3] @ Q_amb[:, :3].T

# --- Without resona (standard NumPy/SciPy stand) ---
# 0.11 ms | 7 lines | Procrustes resid = 47.429; naive angle = 1.490e-08 vs 1e-9; pinv proj err = 2.238
# from scipy.linalg import orthogonal_procrustes
# R_sp, _ = orthogonal_procrustes(A, B)
# res_unscaled = float(np.linalg.norm(A @ R_sp - B))
# QA_n, _ = np.linalg.qr(SubA)
# QB_n, _ = np.linalg.qr(SubB)
# ang_naive = float(np.arccos(np.clip(np.linalg.svd(QA_n.T @ QB_n, compute_uv=False), -1.0, 1.0)).max())
# P_pinv = A_noisy @ np.linalg.pinv(A_noisy)

# --- With resona ---
# 0.15 ms | 3 lines | scale = 2.3999 (resid = 0.676, 70.2x lower); angle = 1.000000e-09; proj err = 9.352e-02
pr = algebra.procrustes(A, B, scaling=True)
ang_max = float(algebra.subspace_angles(SubA, SubB).max())
P_rk = algebra.orthogonal_projector(A_noisy, rank=3)

err_proj = float(np.linalg.norm(P_rk - P_true))
print(f"scale={pr.scale:.4f}, resid={pr.residual:.3f}; max_angle={ang_max:.6e} rad; proj_err={err_proj:.3e}")
```

`procrustes(..., scaling=True)` recovers `scale = 2.3999` and slashes the alignment residual from `47.429` to `0.676`. `subspace_angles` nails the `1.000000e-09` radian tilt to seven digits where cosine `arccos` misreports `1.490e-08` rad, and `orthogonal_projector(..., rank=3)` cuts projector error 23.9-fold (`2.238 -> 0.0935`). Note that `procrustes` and `orthogonal_projector` batch natively over leading dimensions `(..., m, n)`, whereas `subspace_angles` takes 2-D inputs `(m, p)` and `(m, q)`.

### 4.4 Constant-memory streaming SVD with deterministic error bound (`algebra.streaming_svd`)

When simulation snapshots or sensor columns arrive in a stream `(m, N)` with `N >> m`, calling `np.hstack` followed by `np.linalg.svd` holds all `m * N` floats in RAM and still needs a second pass over the entire dataset to measure the projection error `||X - U U^H X||_F`.

`algebra.streaming_svd` runs Brand's incremental update on a core of width `rank + oversample` using two-pass Classical Gram-Schmidt and QR re-orthonormalization. Working memory stays fixed at `O(m * (rank + oversample))` regardless of stream length `N`, and summing the Frobenius norms of discarded core singular values produces a rigorous deterministic triangle-inequality bound `truncation_error_bound >= ||X - U U^H X||_F` in a single pass.

```python
import numpy as np
from resona import algebra

rng = np.random.default_rng(23)
m, N, chunk = 120, 6000, 600
U0, _ = np.linalg.qr(rng.standard_normal((m, 4)))
V0, _ = np.linalg.qr(rng.standard_normal((N, 4)))
sv_true = np.array([60.0, 38.0, 21.0, 11.0])
blocks = [(U0 * sv_true) @ V0[i:i + chunk].T + 0.03 * rng.standard_normal((m, chunk)) for i in range(0, N, chunk)]

# --- Without resona (standard NumPy/SciPy stand) ---
# 29.16 ms | 5 lines | 5,625.0 KB dense (m x N) allocation + second pass over X for residual = 24.999
# X_full = np.hstack(blocks)
# U_f, s_f, _ = np.linalg.svd(X_full, full_matrices=False)
# U_top = U_f[:, :4]
# err_full = float(np.linalg.norm(X_full - U_top @ (U_top.T @ X_full), "fro"))
# sv_batch = s_f[:4]

# --- With resona ---
# 42.74 ms | 1 line | 11.2 KB working core (500x less RAM), single-pass deterministic error bound
st = algebra.streaming_svd((b for b in blocks), rank=4, oversample=8)

X_check = np.hstack(blocks)
true_err = float(np.linalg.norm(X_check - st.basis @ (st.basis.T @ X_check), "fro"))
print(f"samples={st.n_samples}, sv={np.round(st.singular_values, 2).tolist()}")
print(f"true_err={true_err:.3f} <= bound={st.truncation_error_bound:.3f}")
```

Across `6,000` streamed columns, `streaming_svd` uses a `120 x 12` core (`11.2 KB` vs `5,625.0 KB` materialized, a 500x memory reduction), matches the batch singular values `[60.06, 38.04, 21.11, 11.24]` to four digits, and bounds `true_err = 24.999 <= 82.887` without touching old blocks again. Keep in mind that the triangle-inequality bound sums step-by-step discards, so on white noise it grows conservatively as `O(sqrt(num_blocks))` above the true Frobenius residual; when `rank(X) <= rank + oversample`, the recovery is exact to machine precision.

### 4.5 Matrix-free Jordan-Wielandt Hermitian dilation (`algebra.hermitian_dilation`)

Every singular value `sigma_i` of a rectangular `m x n` operator `X` appears as a symmetric pair `+-sigma_i` (alongside `|m - n|` structural zeros) in the eigenvalues of its `(m + n) x (m + n)` Jordan-Wielandt Hermitian dilation `[[0, X], [X^H, 0]]`. Materializing that block matrix with `np.block` turns a sparse or matrix-free operator into `O((m + n)^2)` dense memory and `O((m + n)^3)` `eigvalsh` work.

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

In a product of non-commuting exponentials `prod_t exp(h A_{x_t})` -- such as Trotterized quantum circuits, split-step PDE integrators, or cyclic multi-task SGD -- first-order Magnus theory sees only symbol counts `n_a`, whereas the leading `O(h^2)` error is `(h^2 / 2) sum_{a < b} K_{ab} [A_a, A_b]`, where `K_{ab}` counts how often `b` precedes `a` minus `a` precedes `b`. Counting pairs in a naive nested loop costs `O(L^2)` operations and gives no statistical scale for judging whether an empirical event log has drifted away from stationary mixing.

`algebra.cross_similarity` evaluates `K` in one `O(L * m)` prefix-sum matrix product, and under `whiten=True` normalizes each entry by its exact Mann-Whitney random-shuffle variance `n_a n_b (n_a + n_b + 1) / 3`.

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

### 5.1 Shift-invariant and OptShrink-denoised Koopman / DMD with exact Schur-Cohn check (`dynamics.koopman`)

Fitting a linear propagator directly via least-squares Dynamic Mode Decomposition `K = X_1 @ np.linalg.pinv(X_0)` fails in two routine experimental regimes:

1. Any nonzero equilibrium offset `x_* != 0` (a sensor baseline or uncentered steady state) injects a spurious unit-circle eigenvalue `1.00000`, masking true asymptotic decay.
2. When sensor count `n` is comparable to snapshot count `T`, measurement noise on `X_0` creates dozens of spurious bulk modes whose eigenvalues scatter across -- and outside -- the unit disk, predicting exponential instability for a strictly decaying physical system.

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

Compressing a localized pulse or shock `u(x - c t)` via standard Proper Orthogonal Decomposition (`np.linalg.svd`) hits the Kolmogorov `n`-width barrier: rigid spatial translation rotates every Fourier wavenumber simultaneously, forcing stationary spatial modes to approximate a moving front by linear superposition. Worse, extrapolating temporal POD coefficients into the future simply scales stationary bumps in place rather than advecting the wave.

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

Carleman embedding turns a nonlinear polynomial ODE `dx/dt = sum_k c_k x^k` into a finite linear system on monomial coordinates `z = (1, x, x^2, ..., x^order)`. Building the matrix naively on homogeneous powers `(x^1, ..., x^order)` silently drops the inhomogeneous forcing `c_0` (`dz_1/dt` loses `c_0 x^0`), while first-order Euler stepping accumulates `O(dt)` drift. Over a finite prime field `GF(p)`, where `x^p = x (mod p)`, the exact same monomial lift turns any `n`-input discrete logic gate `f: {0..p-1}^n -> {0..p-1}` into an exact linear functional, though solving the `p^n x p^n` modular Vandermonde system in pure Python loops is sluggish.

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

Testing whether a quantum or classical-lifted Hamiltonian `H` is integrable means finding operators `Q` in a local operator span `{O_a}` that commute with `H`: `[H, Q] = 0`. Checking candidate Pauli strings one by one fails completely because translation-invariant conservation laws are specific linear combinations across all sites, and random sampling in a 50-dimensional operator pool never lands near the nullspace.

`dynamics.conserved_quantities` forms the commutator Gram matrix `G_{ab} = Tr([H, O_a]^H [H, O_b])` and overlap metric `S_{ab} = Tr(O_a^H O_b)` and solves the generalized Cholesky eigenproblem `G c = mu S c`, whose zero eigenvalues expose every conserved charge in the span with zero prior physics hints.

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

Out of 50 individual 1-, 2-, and 3-site Pauli strings (every single one having `||[H, O]|| / ||O|| >= 4.00`), `conserved_quantities` runs 4.56x faster (`4.59 ms` vs `20.95 ms`) and blindly isolates all `3` exact integrals of motion of the periodic anisotropic Heisenberg ring -- total magnetization `sum Z_i`, the Hamiltonian `H_xxz` itself, and the nontrivial 3-body Bethe-ansatz energy current `Q_3` -- with residual commutator norm `1.14e-14`, cleanly separated from the first non-conserved mode at `2.94`. Memory scales as `O(|basis| * dim^2)` since each commutator `[H, O_a]` is formed explicitly.

### 5.5 Crossing-safe matrix-free eigenvalue continuation (`dynamics.track_branches`)

Calling `np.linalg.eigvalsh(A(k))` along a parameter sweep has two painful flaws on large sparse operators: every path step pays a full `O(N^3)` dense diagonalization even when you only care about the lowest few bands, and ascending eigenvalue order swaps branch identities by `O(1)` at every genuine symmetry crossing.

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

Tuning `M` structural or Hamiltonian parameters `{k_j}` to steer eigenvalues toward target frequencies requires first derivatives `W_{ij} = d lambda_i / d k_j` and often second-order curvature `H_{ijl} = d^2 lambda_i / d k_j d k_l`. Approximating the full `N x M` Jacobian and `N x M x M` Hessian by central finite differences costs `1 + 2M + M(M - 1)` full `O(N^3)` `eigvalsh` calls (`111` diagonalizations at `M = 10`!) and suffers severe nonlinear distortion whenever the finite-difference step `h` is comparable to a narrow level spacing.

From a single `np.linalg.eigh(A0)` call, `dynamics.response_kernel_from_eigenbasis` (with automatic degenerate-subspace block diagonalization when `eigvals` is supplied) and `dynamics.spectral_hessian` compute exact analytical first and second derivatives with **zero** extra eigensolves. `dynamics.kernel_condition` probes the local Lipschitz curvature `kappa_W` to size a linear trust region, and `dynamics.design_perturbation` computes a Tikhonov-regularized inverse step `dk`.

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

In non-Hermitian optical waveguides, open quantum dimers, and aeroelastic flutter models `A(k) = A_0 + k B`, two complex eigenvalues and their eigenvectors can coalesce at an exceptional point (`EP`), where the operator becomes defective (non-diagonalizable). Hunting for an `EP` on a uniform parameter grid via `min |lambda_1 - lambda_2|` works poorly because the Puiseux square-root splitting `|lambda_1 - lambda_2| ~ 2 sqrt(|k - k_EP|)` stays wide (`0.049`) even at grid spacing `3e-4` from `k_EP`. Worse, central finite differences `(lambda(k + h) - lambda(k - h)) / (2h)` near `k_EP` step right across the branch point into the symmetry-broken imaginary sheet, corrupting the sensitivity by more than `50%`.

At a true `EP`, left and right eigenvectors become mutually orthogonal, driving phase rigidity `r = |u^* v| / (||u|| ||v||)` smoothly to zero. `dynamics.exceptional_point` tracks the coalescing pair via `dynamics.biorthogonal_eigs` and golden-section refines the minimum of `r`, while `dynamics.response_kernel` evaluates the exact biorthogonal slope `(u^* B v) / (u^* v)` at a single point without finite-difference stepping.

```python
import numpy as np
from resona import dynamics

rng = np.random.default_rng(32)
N = 20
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
# 7.21 ms | 14 lines | grid gap scan |k_ep - 1| = 3.03e-04 (gap = 0.049); FD |dlam/dk| = 31.62 vs true 70.71
# ks = np.linspace(0.5, 1.47, 100)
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
# 35.44 ms | 4 lines | pinpoints |k_ep - 1| = 3.53e-14 (8.6e9x closer!); exact |dlam/dk| = 70.71 at k = 0.9999
ep = dynamics.exceptional_point(A0, [B_pt], bracket=(0.5, 1.47), target_pair=pair_start, n_scan=100)
k_spot, t_spot = 0.9999, np.sqrt(1.0 - 0.9999 ** 2)
W_sp, bio = dynamics.response_kernel(A0, [B_pt], targets=[t_spot], k=[k_spot], return_pairs=True)
pr = dynamics.phase_rigidity(A0, [B_pt], targets=[t_spot], k=[k_spot])

print(f"|k_ep - 1.0|={abs(ep['k_ep'] - 1.0):.2e}, rig_min={ep['rig_min']:.2e}")
print(f"at k=0.9999: |dlam/dk|={abs(W_sp[0, 0]):.2f} (exact 70.71), rigidity={pr['rigidity'][0]:.4f}, left_res={bio['res_l'][0]:.1e}")
```

On the `20 x 20` unitarily embedded waveguide operator, golden-section phase-rigidity refinement locates `k_ep = 1.0` to `3.53e-14` (8.6 billion times closer than the `3.03e-04` grid scan) with minimum phase rigidity `2.66e-07`, and `response_kernel` recovers the exact Puiseux slope `70.71` (`0.9999 / sqrt(1 - 0.9999^2)`) with left-eigenvector residual `6.4e-14` where central finite differences fail (`31.62`). For large sparse matrices, pass `matrix_free=True` to use targeted shift-invert Arnoldi instead of dense `eig`.

### 5.8 Matrix-free quantum dynamical two-point thermal correlator (`dynamics.thermal_correlator`)

Evaluating a finite-temperature dynamical two-point correlation function `C(t) = <O(t) O>_beta = Tr(e^{-beta H} e^{i H t} O e^{-i H t} O) / Z` via exact diagonalization requires forming the dense `D x D` Hamiltonian (`D = 2^L`), diagonalizing it in `O(D^3)` operations, and rotating `O` into the full eigenbasis (`O(D^3)`). Already at `L = 10` (`D = 1024`) that dense pipeline exceeds half a second, and past `L = 14` it runs out of memory.

`dynamics.thermal_correlator` combines imaginary-time quantum typicality `|psi_beta> = e^{-beta H / 2} |r>` with a key structural shortcut: because the Lanczos Krylov basis of `|psi_beta>` (and of `O |psi_beta>`) does not depend on `t`, **one** Krylov basis of dimension `k` evolves the state across the entire time grid `ts` simultaneously whenever the a-posteriori residual bound `beta_k |e_k^T e^{-i T t} e_1|` stays below `10^{-12}`.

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

---

## 6. `resona.defect`: Discretization Defects and Pseudospectra

### 6.1 Coarse solver defects, Richardson towers, and black-box generator symbols (`defect.discretization_defect`, `defect.richardson_extrapolate`, `defect.richardson_limit`, `defect.generator_symbol`, `defect.convergence_order_jumps`)

When an unmodified first-order solver such as backward Euler integrates `u_t = -A u` to time `t`, brute-forcing five-digit accuracy requires tens of thousands of tiny time steps, and estimating second-order generator observables like `A^2 exp(-t A) u_0` by finite differencing in `t` amplifies roundoff against step-size error. Yet the discretization defect `D_n = P_n - P_{2n}` between two coarse runs already carries the leading asymptotic term `(t^2 / 4n) A^2 exp(-t A) u_0 + O(n^{-2})`.

`defect.richardson_extrapolate` cancels the `O(n^{-1})` error in one step, `defect.richardson_limit` builds a full Neville-Richardson tableau across geometric doublings `(n, 2n, 4n)` to reach `O(n^{-3})` accuracy, and `defect.generator_symbol(..., converged=True)` extracts `A^2 exp(-t A) u_0` alongside an empirical asymptotic check `rel_dev`. On stationary linear iterations `z <- J z + c`, `defect.convergence_order_jumps` uses the exact identity `D_{2n} = J^n D_n` (`S_{2n} - S_{3n} = J^n (S_n - S_{2n})`) to predict the next defect jump without advancing the fixed-point state.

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
# D_next_brute = jacobi_steps(20) - jacobi_steps(30)

# --- With resona ---
# Measured: 0.18 ms (130.5x faster, 390 total steps) | state rel err = 1.33e-07 (95x more accurate), jump err = 2.14e-15
P50, P100, P200 = backward_euler_to(t_end, 50), backward_euler_to(t_end, 100), backward_euler_to(t_end, 200)
D50 = defect.discretization_defect(P50, P100)
P_rich = defect.richardson_extrapolate(P100, P200, p=1)
P_lim = defect.richardson_limit([P50, P100, P200], [50, 100, 200], p0=1.0)
gen_est, rel_dev = defect.generator_symbol(P50, P100, t_end, 50, converged=True, P_4n=P200)

S10, S20 = jacobi_steps(10), jacobi_steps(20)
D_jump = defect.convergence_order_jumps(defect.discretization_defect(S10, S20), lambda v: j_diag * v, 10)
jump_err = np.linalg.norm(D_jump - (S20 - jacobi_steps(30)))

print(f"||D_50||={np.linalg.norm(D50):.2e}; rel err: richardson={np.linalg.norm(P_rich - u_exact)/np.linalg.norm(u_exact):.2e}, "
      f"tableau={np.linalg.norm(P_lim - u_exact)/np.linalg.norm(u_exact):.2e}")
print(f"generator rel err={np.linalg.norm(gen_est - gen_true)/np.linalg.norm(gen_true):.2e} (check={rel_dev:.2e}), "
      f"defect jump err={jump_err:.2e}")
```

Using `350` total backward-Euler steps instead of `75,000` (`130.5x` faster on a single core), `richardson_limit` cuts the relative state error to `1.33e-07` (`95x` tighter than a `25,000`-step brute-force integration), while `generator_symbol` recovers `A^2 exp(-t A) u_0` to `1.48e-04` (`rel_dev = 4.18e-03`) without ever accessing `A`. Remember two boundaries: the prefactor `4n / t^2` belongs specifically to backward Euler (`solver='be'`, so Crank-Nicolson inputs are rejected rather than mis-scaled), and snapshots must be `float64` in the resolved regime `|t * lambda| / n << 1`.

### 6.2 Complex dispersion phase and noise-immune waveband barycentres (`defect.dispersion_phase`, `defect.band_barycentres`)

Estimating complex advection-diffusion dispersion `lambda(k) = nu k^2 + i c k` from a single backward-Euler run via `-log(u_hat(t) / u_hat(0)) / t` suffers from `O(1 / n)` numerical damping and phase lag unless you run thousands of fine steps. Worse, if physical-space snapshots contain even `0.2%` sensor noise, the textbook convergence-order estimator `log2(||D_n|| / ||D_{2n}||)` breaks down completely in damped frequency shells.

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

Computing distance to rank deficiency `s_min(M - z I)` or resolvent norm `||(M - z I)^{-1}||_2 = 1 / s_min(M - z I)` on a large `m x n` operator via `scipy.linalg.svdvals` forces you to materialize a dense `m x n` array in RAM and pay `O(m n^2)` work. `defect.smallest_singular_value` instead applies thick-restart Lanczos to the smaller realified normal Gram operator (`(M - z I)^* (M - z I)` on `R^{2n}` when `m > n`), requiring only forward `matvec` and adjoint `rmatvec` callables.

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

On a convection-dominated or Grcar-type operator `A`, `numpy.linalg.eigvals(A)` can place every eigenvalue safely inside the left half-plane (`max Re lambda = -1.241 < 0`) even while `||exp(t A)||_2` surges past `53` and perturbations of norm `10^{-2}` push eigenvalues well into the unstable right half-plane! Checking `eps`-pseudospectra by looping `scipy.linalg.svdvals` point-by-point across a fine 2-D grid in Python is accurate but slow.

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

Locating a topological gap closing or avoided crossing across a parameter sweep `H(k)` by assembling dense matrices and calling `scipy.linalg.eigvalsh` costs `O(N^3)` per scan point, and checking `min |lambda|` near `E = 0` misses the transition completely whenever an unknown chemical-potential offset `mu * I` shifts the band center. `defect.hard_points(..., E='auto')` centers its warm-started `block_cg` resolvent susceptibility at the Hutchinson trace barycentre `Tr H / N` using matrix-vector products alone. Once candidate or reduced spectra are obtained, `defect.spectral_mismatch` compares real measures of equal or unequal length via exact quantile (`L_infty`, `L_1`, or `L_2` Wasserstein) distance.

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

---

## 7. `resona.solve`: Nonsmooth Ravines, Exact Roots, and Krylov Solvers

### 7.1 Gliding down rotated ill-conditioned exact-$L_1$ ravines (`solve.nonsmooth_ravine`)

Minimizing an ill-conditioned exact-$L_1$ penalty `f(x) = 0.5 ||P_perp (x - x_*)||_2^2 + kappa ||A (x - x_*)||_1` (`kappa = 10^4`) breaks smooth quasi-Newton solvers: `scipy.optimize.minimize(..., method='L-BFGS-B')` sees infinite secant curvature whenever an iterate crosses a kink hyperplane `a_i^T (x - x_*) = 0`, jams its line search, and declares convergence far from `x_*`, while diminishing-step subgradient descent zigzags across the steep penalty walls.

`solve.nonsmooth_ravine` implements Shor's space-dilation `r`-algorithm in `O(memory_rank * d)` memory (`memory_floats`), selectively compressing coordinates orthogonal to the ravine walls so iterates slide rapidly along the crease intersection.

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
# Measured: 14.72 ms | L-BFGS-B stalls at f = 60.1422 (||x - x*|| = 10.97) claiming convergence; 1,000 subgradient steps stall at f = 288.61
# import scipy.optimize
# res_lbfgs = scipy.optimize.minimize(exact_l1_ravine, x0, method="L-BFGS-B", jac=True,
#                                     options={"maxiter": 1000, "ftol": 1e-15, "gtol": 1e-12})
# x_sg = x0.copy()
# for k in range(1, 1001):
#     _, g_sg = exact_l1_ravine(x_sg)
#     x_sg -= (1.0 / np.sqrt(k)) * (g_sg / np.linalg.norm(g_sg))

# --- With resona ---
# Measured: 51.56 ms, 4,096 metric floats | reaches f = 2.98e-09 (2.02e10x lower than L-BFGS-B) and ||x - x*|| = 7.67e-05
rav = solve.nonsmooth_ravine(exact_l1_ravine, x0, memory_rank=16, max_iter=800)
print(f"f(x0)={exact_l1_ravine(x0)[0]:.1f} -> ravine f={rav.f:.2e}, ||x-x*||={np.linalg.norm(rav.x - x_star):.2e}")
print(f"oracle calls={rav.calls}, metric memory={rav.memory_floats} floats (vs dense d^2={d*d})")
```

Starting at `f(x_0) = 79794.4`, `L-BFGS-B` halts prematurely at `f = 60.14` (`||x - x_*|| = 10.97`), whereas `nonsmooth_ravine` drives the objective `2.02 x 10^{10}` times lower to `2.98e-09` (`||x - x_*|| = 7.67e-05`) while storing only `4096` metric floats instead of a `14,400`-float dense inverse-Hessian approximation.

### 7.2 Refuting and escaping nonconvex Clarke saddles (`solve.nonsmooth_ravine`)

In nonconvex difference-of-convex (`DC`) problems `f(x) = g(x) - h(x)`, zero can lie inside the Clarke subdifferential `partial_C f(x)` at a sharp ridge that is not a local minimum, such as `f(x) = |u_1^T x| - |u_2^T x| + 0.5 ||x||_2^2` at `x = 0` (true global minimum `-0.5` at `x = +-u_2`). Gradient-based solvers (`BFGS`, `L-BFGS-B`) see `g(0) = 0` and immediately return `success=True` at `f = 0.0`, while derivative-free simplex search (`Nelder-Mead`) wanders off and stalls short of the optimum in `20` dimensions.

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

Expanding roots in `float64` (`numpy.poly`) and solving via a companion-matrix QR eigensolver (`numpy.roots`) loses `1 - 1/m` of working precision at an `m`-fold root: on `p(x) = (x - 1)^4 (x - 7/5)^2 (x - 2)^3`, `numpy.roots` splits the fourfold real root at `1.0` into a complex diamond of radius `1.41e-03` with spurious imaginary parts `+-1.40e-03i`.

`solve.exact_polynomial` builds exact `fractions.Fraction` coefficients without rounding loss, and `solve.polynomial_roots_exact` removes multiplicities up front via exact integer Yun square-free factorization, isolates distinct real roots with Sturm chains, encloses them with outward-rounded Krawczyk intervals at `dps = q * target_digits + 15` working digits, and provides `.certifies(claimed, multiplicity)` for independent verification.

```python
from fractions import Fraction
import numpy as np
from resona import solve

planted_roots = [1, 1, 1, 1, 2, 2, 2, Fraction(7, 5), Fraction(7, 5)]

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 0.11 ms | np.roots shatters 4-fold root at 1.0 by 1.41e-03 with spurious +-1.40e-03j imaginary parts; no multiplicities
# coeffs_fp = np.poly([float(r) for r in planted_roots])
# r_np = np.roots(coeffs_fp)
# scatter_at_1 = float(np.max(np.abs(r_np[np.argsort(np.abs(r_np - 1.0))[:4]] - 1.0)))

# --- With resona ---
# Measured: 3.03 ms (75 working digits) | 0.00e+00 root error, exact multiplicities [4, 2, 3], rigorous Krawczyk certificates
coeffs_exact = solve.exact_polynomial(planted_roots)
res = solve.polynomial_roots_exact(coeffs_exact, target_digits=15)

print(f"certified roots={res.roots.tolist()}, multiplicity={res.multiplicity.tolist()}, dps={res.dps}")
print(f"certifies exact: {res.certifies([1.0, 1.4, 2.0], multiplicity=[4, 2, 3])}, "
      f"wrong mult: {res.certifies([1.0, 1.4, 2.0], multiplicity=[3, 2, 4])}, "
      f"shifted +1e-13: {res.certifies([1.0 + 1e-13, 1.4, 2.0], multiplicity=[4, 2, 3])}")
```

`polynomial_roots_exact` returns `[1.0, 1.4, 2.0]` with exact multiplicities `[4, 2, 3]` and `0.0` error, accepts the true root-and-multiplicity claim, and rejects both swapped multiplicities and a `10^{-13}` perturbation outside the Krawczyk enclosure. Always pass `int` or `Fraction` coefficients when decimal rationals like `7/5` are exact; `float` inputs are interpreted at their literal IEEE-754 binary value.

### 7.4 Verified matrix-free `MINRES`, vectorized `block_cg`, and `GMRES` (`solve.minres`, `solve.block_cg`, `solve.gmres`)

Assembling dense `N x N` matrices from stencil callables just to call `numpy.linalg.solve` wastes `O(N^2)` RAM and `O(N^3)` work, while unguarded iterative solvers carry subtle traps: standard Paige-Saunders `MINRES` recurrence estimates drift away from the true residual `||b - A x||` on stiff indefinite systems, and looping single-vector `CG` over `p` right-hand sides misses vectorized `BLAS` block throughput.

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

A single-vector Lanczos run can see at most one direction inside any degenerate eigenspace: on an operator whose ground state `-4.5` has multiplicity `3`, textbook Lanczos returns one copy of `-4.5` and silently skips straight to excited levels `-3.8, -3.08, ...`, while dense `scipy.linalg.eigvalsh` and `eigvals` cost `O(N^3)`.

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

Once stochastic Lanczos quadrature or Chebyshev filtering places a coarse Ritz estimate `sigma` within half a level spacing of an isolated gap eigenvalue, running a global `O(N^3)` dense `eigvalsh` just to gain 12 extra digits is overkill. `solve.rayleigh_polish` runs scale-covariant Rayleigh-quotient iteration using matrix-free `MINRES` (or two-sided `GMRES` when `symmetric=False`), tripling the number of accurate digits per shifted solve.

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

Fitting a fixed-rank Hankel or Koopman model blindly to an arbitrary time series fails silently when the underlying dynamics has no finite-dimensional linearizing chart: on a number-theoretic modular trajectory `3^t mod 65537`, a rank-6 Hankel SVD leaves `88.3%` reconstruction error because its effective trajectory rank grows linearly with window width `k`. Similarly, guessing `maxiter` without accounting for indefiniteness underestimates `MINRES` work by an order of magnitude relative to positive-definite `CG`.

`solve.lift_rank` and `solve.is_extractable` test Hankel participation-ratio saturation across growing windows `(20, 40, 80, 120)` to separate removable nonlinearities from genuine complexity walls; `solve.spectral_complexity` computes definite `CG` versus indefinite `MINRES` step bounds (capped by distinct levels); and `solve.extraction_cost` / `solve.fit_cost_law` evaluate and fit the two-exponent singularity scaling law `Cost ~ c * eps^{-a} * dist^{-b}`.

```python
import numpy as np
from resona import solve

t_idx = np.arange(300, dtype=float)
sig_wave = 1.0 / (1.25 - np.cos(0.17 * t_idx))                # steepened nonlinear periodic wave
sig_mod = np.array([pow(3, int(t), 65537) for t in range(300)], dtype=float)

# --- Without resona (standard NumPy/SciPy stand) ---
# Measured: 1.09 ms | blind rank-6 Hankel SVD on 3^t mod 65537 suffers 88.3% relative error with no non-extractability warning
# H_mod = np.column_stack([sig_mod[i:i + 120] for i in range(120)])
# H_mod -= H_mod.mean()
# U_h, s_h, Vt_h = np.linalg.svd(H_mod, full_matrices=False)
# blind_rel_err = float(np.linalg.norm(H_mod - (U_h[:, :6] * s_h[:6]) @ Vt_h[:6]) / np.linalg.norm(H_mod))

# --- With resona ---
# Measured: 1.81 ms | flags wave=True (rank saturates at 3.32) vs modular=False (climbs 8.17 -> 55.22); predicts 60 CG vs 400 MINRES steps
ext_wave, ranks_wave = solve.is_extractable(sig_wave, windows=(20, 40, 80, 120))
ext_mod, ranks_mod = solve.is_extractable(sig_mod, windows=(20, 40, 80, 120))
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

`is_extractable` confirms that the steepened nonlinear wave saturates quickly (`[2.36, 3.20, 3.29, 3.32]`, `extractable=True`), whereas `3^t mod 65537` climbs unabated across windows (`[8.17, 14.56, 33.02, 55.22]`, `extractable=False`). Meanwhile `spectral_complexity` shows at a glance why crossing zero hurts Krylov solvers (`60` steps for SPD `condition = 40` vs `400` steps capped by `distinct_levels` when indefinite), and `fit_cost_law` recovers `(0.50, 1.00, 2.50)`.

---

## 8. Combining Subsystems: End-to-End Pipelines

### 8.1 Matrix-free interior gap spectroscopy, Rayleigh polishing, and resolvent check (`operator` + `solve` + `defect`)

Extracting isolated defect states deep inside an interior band gap `[2.1, 2.9]` of a matrix-free Hamiltonian `H` normally forces you either to materialize `H` densely (`O(N^3)` `eigvalsh`) or to assemble sparse matrices for fill-in `LU` shift-invert factorizations. Chaining `operator.probe`, `solve.spectral_complexity`, Jackson-damped Chebyshev filtering (`HermitianSpectrum.zoom`), `solve.rayleigh_polish`, and `defect.smallest_singular_value` counts, extracts, and verifies interior gap states from matrix-vector products alone.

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

Fitting manual SVD-truncated Dynamic Mode Decomposition (`X_1 V S^{-1} U^T`) directly to noisy, baseline-shifted multi-channel sensor snapshots triggers two compounding errors: the non-zero sensor baseline injects a fake marginal/unstable eigenvalue near `1.0` (`1.00091`), knocking one true oscillatory pair out of the rank-4 subspace (`L_infty` modulus error `0.3195`), and even after subtracting the mean baseline, unshrunk singular values bias damping moduli downward (`1.05e-03` mismatch).

Combining baseline centering with `rmt.spikes` (Gavish-Donoho signal rank and bulk noise calibration), `dynamics.koopman(..., denoise=True)` (`OptShrink` singular-value weighting plus exact rational Schur-Cohn stability certification), and `defect.spectral_mismatch` produces a self-auditing system-identification pipeline.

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
# Measured: 0.57 ms | raw rank-4 SVD DMD hallucinates unstable unit mode 1.00091 and misses 0.88 pair (W_inf mismatch = 3.20e-01; centered plain DMD = 1.05e-03)
# X0, X1 = S_obs[:, :-1], S_obs[:, 1:]
# U_d, s_d, Vt_d = np.linalg.svd(X0, full_matrices=False)
# A_raw4 = (U_d[:, :4].T @ X1) @ Vt_d[:4].T / s_d[:4]
# eigs_raw4 = np.linalg.eigvals(A_raw4)

# --- With resona ---
# Measured: 5.46 ms | detects gd_rank=4 (sigma_hat=0.0598), cuts W_inf modulus mismatch 1,965x to 1.63e-04, certifies Schur stability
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

`rmt.spikes` isolates `gd_rank = 4` and estimates `sigma_hat = 0.0598` (true `0.0600`). Feeding the centered snapshots into `dynamics.koopman(..., denoise=True)` eliminates the `1.00091` offset ghost (`1,965x` lower `L_infty` modulus error than raw uncentered DMD) and cuts finite-sample attenuation bias `6.5x` further than centered plain DMD (`1.05e-03 -> 1.63e-04`), with `schur_stable=True` and `certificate.accept=True`.

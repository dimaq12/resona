# resona — cookbook

Every recipe in this book starts from a concrete computational problem, shows why the spectral, random-matrix, or algebraic formulation resolves it, states where the underlying assumptions hold or break down, and prints real numbers you can reproduce on a laptop in milliseconds.

The 32 recipes follow the seven subsystems of `resona` (`operator`, `free`, `rmt`, `algebra`, `dynamics`, `defect`, `solve`), ending with two multi-subsystem pipelines. Every code block is self-contained and uses only NumPy and `resona`.

---

## 1. `resona.operator`: Matrix-Free Spectroscopy and Actions

### 1.1 Log-determinants, error bars, and Krylov recurrence audits (`operator.probe`)

When an `N x N` symmetric positive-definite matrix `A` is too large to factor with Cholesky (`O(N^3)`), you can still evaluate global spectral traces `Tr f(A)` from matrix-vector products alone using stochastic Lanczos quadrature (`SLQ`). `operator.probe` runs `probes` independent Lanczos chains of length `krylov_dim`, pools their Gauss quadrature nodes and weights into a `HermitianSpectrum`, and attaches a Frobenius-Paige certificate (`krylov_cert`) checking that the three-term recurrence stayed orthogonal to machine precision.

Two distinct sources of error govern `SLQ`: finite Krylov depth `k` and Monte Carlo variance across random probe vectors. `s.trace(np.log, with_err=True)` reports the probe-to-probe standard error, whereas `s.trace("log", certified=True, support=(a, None))` uses Golub-Meurant Gauss-Radau rules to bracket the `k`-truncation error for those exact probe vectors, given a structural lower bound `a <= lambda_min(A)` (such as a ridge regularizer).

```python
import numpy as np
from resona import operator

rng = np.random.default_rng(4)
n = 500
X = rng.standard_normal((n, n))
A = (X @ X.T) / n + 0.5 * np.eye(n)          # structural floor lambda_min >= 0.5

s = operator.probe(lambda v: A @ v, n, krylov_dim=48, probes=12, seed=0)
est, se = s.trace(np.log, with_err=True)
lo, hi = s.trace("log", certified=True, support=(0.5, None))
truth = float(np.linalg.slogdet(A)[1])

print(f"SLQ log|A| = {est:.2f} +- {se:.2f}  (exact slogdet = {truth:.2f})")
print(f"k-truncation bracket on these probes: [{lo:.2f}, {hi:.2f}]")
print(f"KrylovCert: certified={s.krylov_cert.certified}, "
      f"resid={s.krylov_cert.residual_bound:.1e}, orth={s.krylov_cert.orthogonality_loss:.1e}")
```

Running this snippet prints `SLQ log|A| = 97.86 +- 7.38` against the dense Cholesky truth `96.44`. At `krylov_dim=48`, the Gauss-Radau `k`-truncation bracket `[97.86, 97.86]` has already collapsed to zero width at two decimal places, showing that all remaining uncertainty comes from the 12 Monte Carlo probes (`+- 7.38`) rather than Krylov depth. Meanwhile `s.krylov_cert` confirms a relative recurrence residual of `1.1e-15` and orthogonality loss of `2.3e-15`.

### 1.2 Rigorous bounds on quadratic forms and GP variance (`operator.quadform`)

Unlike a full trace, a single quadratic form `v^H f(A) v` involves no random probes at all: one Lanczos run starting from `v` builds an orthogonal polynomials basis for the exact local spectral measure of `A` at `v`. When `f` has derivatives of constant sign on the spectrum (`'inv'`, `'log'`, `'sqrt'`, or `'exp'`), Golub-Meurant Gauss-Radau quadrature turns a known spectral endpoint into a deterministic mathematical enclosure `[lower, upper]`. A classic application is predictive variance `k_*^T (K + sigma^2 I)^{-1} k_*` in Gaussian-process regression, where the noise variance `sigma^2` provides a guaranteed lower bound on the eigenvalues of `K + sigma^2 I`.

```python
import numpy as np
from resona import operator

rng = np.random.default_rng(7)
n, sigma2 = 400, 0.15
pts = rng.uniform(0.0, 5.0, n)
K = np.exp(-0.5 * (pts[:, None] - pts[None, :]) ** 2)
A = K + sigma2 * np.eye(n)
k_star = np.exp(-0.5 * (pts - 2.5) ** 2)

lo, hi = operator.quadform(
    lambda v: A @ v, "inv", k_star, k=28, certified=True, support=(sigma2, None)
)
exact = float(k_star @ np.linalg.solve(A, k_star))
print(f"bracket: [{lo:.8f}, {hi:.8f}], width={hi - lo:.2e}, exact={exact:.8f}")
```

In 28 matrix-vector products, `quadform` brackets the exact value `0.99755699` to machine precision (`width = 1.11e-16`), without ever forming a dense `400 x 400` factorization. The guarantee relies strictly on two conditions: `A` must be self-adjoint, and `support[0]` must not exceed `lambda_min(A)`.

### 1.3 Action of a matrix function `f(A)v` (`operator.apply`)

Solving linear heat or Schrödinger evolution `exp(-t A) v`, evaluating fractional diffusion `A^{-1/2} v`, or applying a filter polynomial rarely requires the dense matrix `f(A)`. `operator.apply` projects `A` onto a `k`-step Lanczos (or Arnoldi, when `hermitian=False`) subspace generated from `v` and applies `f` to the `k x k` projection.

```python
import numpy as np
from resona import operator

n = 400
L = 2.05 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
v = np.zeros(n)
v[n // 2] = 1.0

u_heat = operator.apply(lambda x: L @ x, lambda lam: np.exp(-8.0 * lam), v, k=32)
u_frac = operator.apply(lambda x: L @ x, lambda lam: 1.0 / np.sqrt(lam), v, k=40)

lam, V = np.linalg.eigh(L)
err_heat = np.linalg.norm(u_heat - V @ (np.exp(-8.0 * lam) * (V.T @ v)))
err_frac = np.linalg.norm(u_frac - V @ ((1.0 / np.sqrt(lam)) * (V.T @ v)))
print(f"exp(-8L)v error: {err_heat:.2e},  L^(-1/2)v error: {err_frac:.2e}")
```

This prints `exp(-8L)v error: 2.24e-13` at `k=32` and `L^(-1/2)v error: 5.14e-05` at `k=40`. Analytic functions that decay across the spectrum (`exp(-t * lam)`) converge superlinearly in `k`, whereas functions with a branch point near zero (`lam^{-1/2}`) require `k` proportional to the square root of the condition number.

### 1.4 Filtering Arnoldi ghosts on non-Hermitian operators (`NonHermitianSpectrum.certify`)

For a non-normal matrix `A`, raw Arnoldi Ritz values (`operator.probe(A, hermitian=False)`) sit inside the numerical range `W(A)` rather than near true eigenvalues; pseudospectral arcs and ghosts routinely appear far from the spectrum. `NonHermitianSpectrum.certify(tol)` filters the pooled Ritz cloud using zero extra matrix-vector products by checking three criteria on the stored `k x k` Hessenberg matrices: small Arnoldi residual, isolated Bauer-Fike perturbation discs, and invariance across independent random probes.

```python
import numpy as np
from resona import operator

n = 150
G = (np.diag(-np.ones(n - 1), -1) + np.eye(n)
     + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 2), 2))   # non-normal Grcar block
planted = np.array([5.0, 6.5, -3.5])
A = np.zeros((n + 3, n + 3))
A[:n, :n] = G
A[n:, n:] = np.diag(planted)

cloud = operator.probe(A, hermitian=False, krylov_dim=44, probes=3, seed=0)
clean = cloud.certify(tol=0.02)
worst_miss = max(float(np.min(np.abs(clean.nodes - p))) for p in planted)

print(f"raw Ritz nodes: {len(cloud.nodes)}, certified: {len(clean.nodes)}")
print(f"worst error on planted modes: {worst_miss:.2e}, numerical abscissa >= {cloud.abscissa():.3f}")
```

Out of `132` raw Arnoldi Ritz values, `certify` discards the unaligned Grcar ghosts and keeps `10` verified nodes, recovering all three planted eigenvalues to `5.33e-15`. Meanwhile `cloud.abscissa()` (`6.500`) lower-bounds the numerical abscissa `max Re W(A)`, which governs initial transient growth `d/dt ||exp(tA)||` at `t = 0+`.

### 1.5 Quantum thermal expectations via imaginary-time typicality (`operator.thermal_expectation`)

Diagonalizing a many-body Hamiltonian `H` of Hilbert-space dimension `D = 2^L` becomes prohibitive past `L ~ 14`, yet canonical thermal averages `<O>_beta = Tr(O exp(-beta H)) / Tr(exp(-beta H))` concentrate sharply around a single random vector evolved in imaginary time: `|psi_beta> = exp(-beta H / 2) |r>`. `operator.thermal_expectation` averages this typicality estimator across `probes` random draws and reports its standard error.

```python
import numpy as np
from resona import operator

L = 8
D = 1 << L
st = np.arange(D)
zz = 1 - 2 * ((st[:, None] >> np.arange(L)[None, :]) & 1)
diag = -(zz * np.roll(zz, -1, axis=1)).sum(axis=1).astype(float)

def Hmv(v):
    out = diag * v
    for i in range(L):
        out = out - 0.8 * v[st ^ (1 << i)]
    return out

est, se = operator.thermal_expectation(Hmv, Hmv, beta=0.6, N=D, probes=12, k=40, seed=0)
H_dense = np.column_stack([Hmv(c) for c in np.eye(D)])
ev = np.linalg.eigvalsh(H_dense)
w = np.exp(-0.6 * (ev - ev[0]))
exact = float(np.sum(ev * w) / np.sum(w))
print(f"<H>_beta = {est:.4f} +- {se:.4f}  (exact = {exact:.4f})")
```

On the 8-spin transverse-field Ising ring (`D = 256`), 12 probes yield `<H>_{0.6} = -6.5416 +- 0.2365` against the exact canonical energy `-6.2588`. Typicality variance scales inversely with the effective thermal dimension `D_eff = Tr(exp(-beta H)) / exp(-beta E_0)`: it is remarkably accurate at high and intermediate temperatures, and needs more probes as `beta -> inf` freezes the system into its ground state.

---

## 2. `resona.free`: Free Probability, Subordination, and Brown Measure

### 2.1 Predicting the spectrum of `A + B` and auditing freeness (`free.boxplus`, `free.freeness_defect`)

The eigenvalues of `A` and `B` alone do not determine the eigenvalues of `A + B`; relative eigenvector alignment matters (Horn's problem). When the eigenbases of `A` and `B` are in generic, random relative position, however, Voiculescu's free probability applies: mixed centered alternating moments vanish as `O(1 / sqrt(N))`, free cumulants become additive (`kappa_n(A [+] B) = kappa_n(A) + kappa_n(B)`), and `free.boxplus` predicts the moments or Gauss quadrature spectrum of `A + B` without ever forming a joint matvec. Always test an unknown pair with `free.freeness_defect` before trusting `boxplus`.

```python
import numpy as np
from resona import operator, free

rng = np.random.default_rng(10)
n = 400
A = np.diag(np.repeat([-1.0, 1.0], n // 2))
dB = np.linspace(-1.5, 1.5, n)
Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
B_free = Q @ np.diag(dB) @ Q.T
B_aligned = np.diag(dB)                       # shares A's eigenbasis: not free

def_free = free.freeness_defect(lambda v: A @ v, lambda v: B_free @ v, n, probes=32, seed=0)
def_align = free.freeness_defect(lambda v: A @ v, lambda v: B_aligned @ v, n, probes=32, seed=0)

sA = operator.probe(A, krylov_dim=40, probes=12, seed=1)
sB = operator.probe(B_free, krylov_dim=40, probes=12, seed=2)
m_pred = free.boxplus(sA, sB, order=4)
ev_sum = np.linalg.eigvalsh(A + B_free)
m_true = [float(np.mean(ev_sum ** p)) for p in range(1, 5)]

print(f"freeness defect: Haar-rotated={def_free:.4f}, aligned={def_align:.4f}")
print(f"m2, m4 predicted: ({m_pred[1]:.4f}, {m_pred[3]:.4f}) vs true ({m_true[1]:.4f}, {m_true[3]:.4f})")
```

The alternating centered moment `|tau(A_0 B_0 A_0 B_0)|` reads `0.0080` on the Haar-rotated pair versus `0.7538` on the aligned pair, cleanly separating asymptotic freeness from correlated bases. On the free pair, `boxplus` predicts `(m_2, m_4) = (1.7483, 4.9993)` from the separate SLQ probes, matching the exact dense eigenvalues `(1.7559, 5.0563)`. Keep `order <= 6` when feeding noisy SLQ moments into `boxplus`, as higher cumulants amplify polynomial moment scatter.

### 2.2 Disorder-averaged density of states without Monte Carlo (`free.averaged_density`)

Adding Gaussian orthogonal or unitary disorder `H = A + sigma * W` corresponds in the large-`N` limit to free additive convolution with a semicircle of variance `sigma^2`. Rather than generating and diagonalizing hundreds of random matrices, `free.averaged_density` solves Pastur's self-consistent subordination equation `g(z) = G_A(z - sigma^2 g(z))` simultaneously across the entire energy grid. Near sharp spectral edges, the fixed-point map slows down as its Jacobian approaches unity, a solver diagnostic exposed directly by `free.subordination_contraction`.

```python
import numpy as np
from resona import operator, free

spec = operator.HermitianSpectrum(np.array([-1.5, 1.5]), np.array([0.5, 0.5]))
xs = np.linspace(-3.0, 3.0, 121)

rho_split = free.averaged_density(spec, sigma=0.6, xs=xs)
rho_merged = free.averaged_density(spec, sigma=1.8, xs=xs)
contr = free.subordination_contraction(spec, np.array([0.0, 2.38]), sigma2=0.6 ** 2)

print(f"centre density rho(0): sigma=0.6 -> {rho_split[60]:.4f}, sigma=1.8 -> {rho_merged[60]:.4f}")
print(f"contraction |T'(g*)| at x=0.0 vs near band edge x=2.38: {contr.round(3).tolist()}")
```

At weak disorder (`sigma = 0.6`) the two bands stay separated (`rho(0) = 0.0002`, matching only the `eta = 1e-3` Lorentzian tail), whereas strong disorder (`sigma = 1.8`) merges them into a single central dome (`rho(0) = 0.0978`). The fixed-point contraction rate is rapid inside the gap (`0.160` at `x = 0`) and approaches `1.0` (`0.999`) right at the outer semicircle edge `x = 2.38`.

### 2.3 Exact gap-closing caustics vs empirical fill time (`free.caustic_time`, `free.shock_time`)

As free semicircular noise of variance `t` grows in `mu_A [+] semicircle(t)`, separate spectral bands widen until their inner edges collide at an Euler-Tricomi caustic. `free.shock_time` estimates merger empirically on a grid by finding when midpoint density reaches 2% of peak height, which can miss asymmetric gaps whose collision point drifts away from the midpoint. `free.caustic_time` solves Biane's exact algebraic criterion (`sum_i w_i / (u_* - lambda_i)^3 = 0` inside each genuine gap) in safeguarded Newton and extended precision, pinpointing `t_c` to machine accuracy in less than a millisecond.

```python
import numpy as np
from resona import operator, free

asym = operator.HermitianSpectrum(np.array([-1.0, 1.0]), np.array([0.2, 0.8]))
tc = free.caustic_time(asym)
ts = free.shock_time(asym, t_max=2.0, eta=1e-2)
exact = 4.0 / (0.2 ** (1.0 / 3.0) + 0.8 ** (1.0 / 3.0)) ** 3

print(f"caustic_time = {tc.t_c:.12f}  (exact Biane formula = {exact:.12f}, gapless={tc.gapless})")
print(f"grid shock_time (2% midpoint fill, eta=1e-2) = {ts}")
```

`caustic_time` returns `1.154619118815`, agreeing with the analytic two-atom formula `(Delta lambda)^2 / (w_1^{1/3} + w_2^{1/3})^3` to all twelve printed decimal places, whereas the broadened midpoint heuristic triggers early or misses off-center closures altogether (`ts = 0.3646` at `eta = 1e-2`, or `None` at narrower `eta` when the saddle sits away from `x = 0`).

### 2.4 Planar eigenvalue density of non-normal operators (`free.brown_measure`)

When an operator `A` is strongly non-normal, individual eigenvalues are exponentially sensitive to rounding perturbations, so `numpy.linalg.eigvals(A)` can trace misleading curves. Girko's hermitization replaces unstable eigenvalues with the stable singular values of `A - zI`: `free.brown_measure` evaluates the logarithmic potential `S(z) = (1/N) sum_i log sigma_i(A - zI)` (either matrix-free via `SLQ` or exactly via upper-Hessenberg elimination when `exact=True`) and takes `(1 / 2 pi) Laplacian S(z)` on a 2-D grid.

```python
import numpy as np
from resona import free

rng = np.random.default_rng(5)
n = 120
G = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2 * n)

bm = free.brown_measure(G, grid=(-1.5, 1.5, -1.5, 1.5, 31), exact=True)
R = np.hypot(bm["X"], bm["Y"])
print(f"interior density = {bm['mu'][R < 0.75].mean():.4f}  (circular law 1/pi = {1/np.pi:.4f})")
print(f"exterior density = {bm['mu'][R > 1.25].mean():.4f}, integrated mass = {bm['mass']:.4f}")
```

On a `120 x 120` complex Ginibre matrix, the interior density averages `0.3353` (close to the asymptotic circular law `1 / pi = 0.3183`), drops to `0.0002` outside the unit disk, and integrates to total mass `1.0003`. When running matrix-free (`exact=False`) on large sparse operators, pass a small regularizer `eta` (such as `1e-2`) to smooth the logarithmic singularity where the smallest singular value of `A - zI` vanishes on the spectral support.

---

## 3. `resona.rmt`: Random Matrices, Shrinkage, and Covariance Cleaning

### 3.1 Counting signal spikes above the Marchenko-Pastur bulk (`rmt.spikes`, `rmt.mp_rank`)

In a noisy data matrix `X = S + sigma * Z` of shape `(m, n)` with unknown noise level `sigma`, pure white noise spreads singular values up to the Marchenko-Pastur upper edge `sigma * (sqrt(m) + sqrt(n))`. `rmt.spikes` estimates `sigma` iteratively from the median of the non-spike bulk eigenvalues (removing upward bias when several strong spikes are present) and reports both raw edge crossings (`spikes`) and the stricter Gavish-Donoho Frobenius-optimal rank (`gd_rank`). For operators known only via matvecs, `rmt.mp_rank` estimates sketch rank and an unbiased U-statistic participation ratio in `probes` block products.

```python
import numpy as np
from resona import rmt

rng = np.random.default_rng(11)
m, n = 400, 200
U, _ = np.linalg.qr(rng.standard_normal((m, 4)))
V, _ = np.linalg.qr(rng.standard_normal((n, 4)))
S = U @ np.diag([45.0, 32.0, 24.0, 19.0]) @ V.T
X = S + 0.8 * rng.standard_normal((m, n))

sp = rmt.spikes(X)
mp = rmt.marchenko_pastur(X)
sk_rank, eff_rank = rmt.mp_rank(S, probes=24, seed=0)

print(f"spikes={sp.spikes}, gd_rank={sp.gd_rank}, sigma_hat={sp.noise_sigma:.4f} (true 0.8)")
print(f"singular bulk edge={mp.bulk_edge_singular:.2f}; clean sketch rank={int(sk_rank)}, eff_rank={eff_rank:.2f}")
```

Here the noise bulk edge sits at `27.13` (`0.8 * (sqrt(400) + sqrt(200)) = 27.31`), while the fourth planted singular value (`19.0`) is pushed just above the edge by singular-value repulsion: `sp.spikes` detects all `4` outliers above the MP edge, `sp.gd_rank` conservatively retains `3` modes whose inclusion improves Frobenius reconstruction, and `sp.noise_sigma` recovers `0.8004`. Note that Marchenko-Pastur edge formulas assume independent entries with homogeneous variance; strongly correlated rows or heavy tails require whitening or permutation calibration first.

### 3.2 Optimal singular-value shrinkage on matrices and batches (`rmt.shrink_singular`)

Hard SVD truncation keeps noisy singular values unshrunk even though finite-sample noise both inflates singular values and rotates singular vectors away from the true signal subspace. `rmt.shrink_singular` applies optimal continuous shrinkage weights (`method='optshrink'`, `'gavish_donoho'`, `'hard'`, or `'soft'`) across single matrices or `(..., m, n)` batches while preserving device and dtype. Nadakuditi's `'optshrink'` evaluates the empirical D-transform directly on the observed bulk singular values, making it optimal for any bi-unitarily invariant bulk noise without assuming Gaussian entries.

```python
import numpy as np
from resona import rmt

rng = np.random.default_rng(12)
B, m, n = 3, 300, 150
U, _ = np.linalg.qr(rng.standard_normal((B, m, 3)))
V, _ = np.linalg.qr(rng.standard_normal((B, n, 3)))
S = (U * np.array([35.0, 25.0, 18.0])[None, None, :]) @ np.swapaxes(V, -1, -2)
X = S + 0.7 * rng.standard_normal((B, m, n))

S_hard = rmt.shrink_singular(X, method="hard")
S_opt = rmt.shrink_singular(X, method="optshrink")

rel = lambda A: float(np.linalg.norm(A - S) / np.linalg.norm(S))
print(f"batch shape={S_opt.shape}; relative error raw={rel(X):.3f}, hard={rel(S_hard):.3f}, optshrink={rel(S_opt):.3f}")
```

Across the `(3, 300, 150)` stack, raw data has relative Frobenius error `3.180`, optimal hard truncation cuts that to `0.617`, and continuous `OptShrink` lowers it further to `0.509` by accounting for singular-vector cosine loss near the bulk edge.

### 3.3 Rotation-invariant covariance and precision cleaning (`rmt.clean_covariance`)

When `N` features are estimated from `T` samples at a non-negligible aspect ratio `q = N / T`, sample eigenvalues repel one another: small eigenvalues crowd toward zero and large eigenvalues overshoot. Inverting the sample covariance `C^{-1}` amplifies those small noisy eigenvalues catastrophically. `rmt.clean_covariance` applies Bun-Bouchaud-Potters rotation-invariant estimation (`RIE`), shrinking sample eigenvalues toward the nonlinear Stieltjes oracle `u_i^T Sigma u_i` while keeping eigenvectors intact.

Passing `inverse=True` (valid for `q < 1`) returns a cleaned precision matrix `Sigma^{-1}` directly. The default estimator `precision='reciprocal'` inverts the leave-one-out, trace-preserved cleaned eigenvalues (floored at `lambda_min`), which outperforms the analytical `'zeta'` formula whenever `q >= 0.25` and avoids finite-`eta` distortion near the hard edge.

```python
import numpy as np
from resona import rmt

rng = np.random.default_rng(14)
N, T = 120, 240
q = N / T
pop = np.ones(N)
pop[:3] = [12.0, 6.0, 3.0]
Sigma, Prec_true = np.diag(pop), np.diag(1.0 / pop)

X = rng.standard_normal((T, N)) * np.sqrt(pop)
C = (X.T @ X) / T

cov_rie = rmt.clean_covariance(C, q)
prec_rie = rmt.clean_covariance(C, q, inverse=True, precision="reciprocal")
prec_naive = np.linalg.inv(C)

print(f"covariance Frobenius error: sample={np.linalg.norm(C - Sigma):.2f}, RIE={np.linalg.norm(cov_rie.matrix - Sigma):.2f}")
print(f"precision  Frobenius error: C^(-1)={np.linalg.norm(prec_naive - Prec_true):.2f}, RIE={np.linalg.norm(prec_rie.matrix - Prec_true):.2f}")
```

At `q = 0.5`, rotation-invariant cleaning halves the covariance Frobenius error (`9.15 -> 4.64`) and slashes precision matrix error by more than an order of magnitude (`23.73 -> 1.55`). Keep in mind that `RIE` keeps sample eigenvectors unchanged; if you know `Sigma` is sparse in the coordinate basis rather than rotationally generic, coordinate-sparse graphical estimators address a different prior.

### 3.4 Detecting nonlinear second-moment features (`rmt.conditional_covariance_spikes`)

Ordinary correlation, PCA on `X`, and sliced inverse regression (`E[X | y]`) all miss symmetric or quadratic dependencies such as `y = x_0^2 + x_1 x_2`, because `E[x_j | y] = 0` everywhere. `rmt.conditional_covariance_spikes` implements sliced average variance estimation (`SAVE`): it whitens `X`, slices `y` into quantile bins, forms `M = sum_h p_h (I - Cov(z | h))^2`, and calibrates the signal count against the top eigenvalue of `M` under random permutations of `y`.

```python
import numpy as np
from resona import rmt

rng = np.random.default_rng(15)
X = rng.standard_normal((1200, 12))
y = X[:, 0] ** 2 + 0.9 * X[:, 1] * X[:, 2] + 0.15 * rng.standard_normal(1200)

cs = rmt.conditional_covariance_spikes(X, y, n_slices=10, n_permutations=20, seed=0)
overlap = float(np.linalg.norm(cs.directions[:3, :cs.spikes]) ** 2 / cs.spikes)
print(f"detected spikes={cs.spikes} (threshold={cs.threshold:.3f}, top eig={cs.eigenvalues[0]:.3f})")
print(f"mean subspace overlap with true (x0, x1, x2) span: {overlap:.3f}")
```

`conditional_covariance_spikes` identifies exactly `3` active directions (`top eig = 1.467` vs permutation noise threshold `0.180`), capturing `98.9%` of the true `(x_0, x_1, x_2)` subspace energy. Because each slice estimates a `d x d` conditional covariance, sample count `n` should comfortably exceed `n_slices * d`.

### 3.5 Dyson ensembles, spacing universality, and Beta closure (`rmt.dyson_ensemble`, `rmt.beta_levels`)

`rmt.dyson_ensemble(beta, n)` generates exact semicircle-normalized eigenvalues on `[-2, 2]` for classical GOE/GUE/GSE (`beta` in `{1, 2, 4}`) and for any continuous `beta > 0` via the Dumitriu-Edelman tridiagonal ensemble. `rmt.level_spacing_ratio` and `rmt.classify_ensemble` diagnose Poisson (`<r> ~ 0.386`, integrable) versus chaotic Wigner-Dyson repulsion (`<r> ~ 0.531` GOE, `0.600` GUE, `0.676` GSE). Conversely, for smooth single-band spectra, `rmt.beta_levels` unfolds all `N` eigenvalues in `O(N)` work from just four numbers: support `[E_0, E_max]` and first two moments `(mu_1, mu_2)`.

```python
import numpy as np
from resona import rmt

ev_goe = rmt.dyson_ensemble(1, 700, seed=1)
ev_gue = rmt.dyson_ensemble(2, 700, seed=2)
ev_frac = rmt.dyson_ensemble(1.5, 700, seed=0)

cls_goe, _ = rmt.classify_ensemble(ev_goe)
cls_gue, _ = rmt.classify_ensemble(ev_gue)
beta_sc = rmt.beta_levels(-2.0, 2.0, 0.0, 1.0, 700)
mean_gap = float(np.mean(np.abs(beta_sc - ev_gue)) / 4.0)

print(f"<r>: GOE={rmt.level_spacing_ratio(ev_goe):.3f} ({cls_goe}), "
      f"beta=1.5 -> {rmt.level_spacing_ratio(ev_frac):.3f}, "
      f"GUE={rmt.level_spacing_ratio(ev_gue):.3f} ({cls_gue})")
print(f"Beta closure vs GUE semicircle mean error / span: {mean_gap:.4f}")
```

This prints `<r>: GOE=0.527 (GOE), beta=1.5 -> 0.572, GUE=0.601 (GUE)` and reconstructs the 700-level semicircle to `0.0006` of its span (`0.06%`) because Wigner's semicircle is literally a `Beta(3/2, 3/2)` law on `[-2, 2]`. One crucial physics caveat: always project a Hamiltonian into a single symmetry sector (fixed momentum, parity, and magnetization) before computing spacing ratios, since superposing independent chaotic sectors destroys level repulsion and mimics Poisson statistics.

---

## 4. `resona.algebra`: Certified Factorizations and Subspace Geometry

### 4.1 Batched, denoised polar factorization with Freivalds witness (`algebra.polar`)

The polar decomposition `X = Q P` (`Q^H Q = I`, `P >= 0`) gives the nearest isometric factor `Q` to `X` in Frobenius and spectral norms, making it a staple of orthogonal layer projection, frame alignment, and Riemannian optimization. When `X = S + sigma * Z` is corrupted by noise, the exact polar factor `U V^H` gives unit weight to pure-noise singular directions! Passing `denoise='optshrink'` (with `solver='svd'` or fast sketching `solver='randomized'`) weights singular modes by their RMT shrinkage factors `w_i in [0, 1]`, producing a denoised contraction `U_hat = U diag(w) V^H`. Every call attaches a `FreivaldsCertificate` checking `s >= -tau`, `V^H V = I`, and `X_hat (V r) = U_hat (V (s * r))` on 30 Gaussian vectors in `O(mn)` operations.

```python
import numpy as np
from resona import algebra

rng = np.random.default_rng(20)
B, m, n = 4, 200, 80
U, _ = np.linalg.qr(rng.standard_normal((B, m, 3)))
V, _ = np.linalg.qr(rng.standard_normal((B, n, 3)))
U_clean = U @ np.swapaxes(V, -1, -2)
S = (U * np.array([30.0, 22.0, 16.0])[None, None, :]) @ np.swapaxes(V, -1, -2)
X = S + 0.6 * rng.standard_normal((B, m, n))

p_raw = algebra.polar(X[0])
p_opt = algebra.polar(X, denoise="optshrink", solver="randomized")

err_raw = float(np.linalg.norm(p_raw.factor - U_clean[0]) / np.linalg.norm(U_clean[0]))
err_opt = float(np.linalg.norm(p_opt.factor - U_clean) / np.linalg.norm(U_clean))
print(f"certs: raw={p_raw.certificate.accept}, batched_opt={p_opt.certificate.accept}, ranks={p_opt.rank.tolist()}")
print(f"relative error to clean polar factor: unshrunk={err_raw:.3f}, optshrink={err_opt:.3f}")
```

Unshrunk polar factorization inflates the 77 pure-noise directions to unit singular value (`relative error = 5.083`), whereas randomized `OptShrink` isolates rank `[3, 3, 3, 3]` across all four batch slices and cuts the error tenfold to `0.473`, with `certificate.accept = True`.

### 4.2 Approximate joint diagonalization and non-commutativity alarms (`algebra.joint_diag`)

Blind source separation (`JADE`/`SOBI`), tensor decompositions, and commuting symmetry reduction seek a single orthogonal (or unitary, with `unitary=True`) basis `U` that simultaneously diagonalizes a stack of matrices `{A_m}`. `algebra.joint_diag` runs Jacobi sweeps and distinguishes two very different outcomes: genuine approximate commutativity (`off_F` small, `stalled=False`) versus a non-commuting family where Jacobi sweeps hit a nonzero floor (`stalled=True` via a Shiryaev-Roberts change-point detector on rotation sines). Either way, `.certificate` verifies orthogonality, first-order Jacobi stationarity `sum_m [D_m, U^H H_m U] = 0`, and the claimed residual band.

```python
import numpy as np
from resona import algebra

rng = np.random.default_rng(21)
Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
comm = np.stack([
    Q @ np.diag(rng.uniform(-2.0, 2.0, 16)) @ Q.T + 1e-4 * rng.standard_normal((16, 16))
    for _ in range(4)
])
noncomm = rng.standard_normal((4, 16, 16))
noncomm = 0.5 * (noncomm + np.swapaxes(noncomm, -1, -2))

rc = algebra.joint_diag(comm)
rnc = algebra.joint_diag(noncomm)
print(f"nearly commuting: off_F={rc.off_F:.5f}, converged={rc.converged}, stalled={rc.stalled}, cert={rc.certificate.accept}")
print(f"non-commuting   : off_F={rnc.off_F:.3f}, converged={rnc.converged}, stalled={rnc.stalled}, cert={rnc.certificate.accept}")
```

On the nearly commuting stack, Jacobi sweeps converge cleanly (`off_F = 0.00181, converged=True, stalled=False, cert=True`). On independent random symmetric matrices, no joint eigenbasis exists: `stalled=True` flags the contraction collapse while `converged=False` prevents mistaking sweep exhaustion for diagonalization.

### 4.3 Similarity Procrustes and accurate small subspace angles (`algebra.procrustes`, `algebra.subspace_angles`)

Comparing neural feature spaces, molecular geometries, or modal bases requires factoring out arbitrary orthogonal rotations (and optionally global isotropic rescaling). `algebra.procrustes(A, B, scaling=True)` solves `min_{c, R^H R = I} ||c A R - B||_F` in closed form, while `algebra.subspace_angles(A, B)` computes principal angles between column spans using Björck-Golub sine/cosine switching so angles smaller than `10^{-7}` radians do not suffer square-root cancellation in `arccos(1 - theta^2 / 2)`.

```python
import numpy as np
from resona import algebra

rng = np.random.default_rng(22)
A = rng.standard_normal((80, 5))
Q_true, _ = np.linalg.qr(rng.standard_normal((5, 5)))
B = 2.4 * (A @ Q_true) + 0.02 * rng.standard_normal((80, 5))

pr = algebra.procrustes(A, B, scaling=True)
angles = algebra.subspace_angles(A, B)
print(f"fitted scale={pr.scale:.4f} (true 2.4), Frobenius residual={pr.residual:.4f}")
print(f"largest principal angle between column spans: {angles.max():.3e} rad")
```

`procrustes` recovers `scale = 2.3981` with residual `0.3957`, and `subspace_angles` reports a maximum principal angle of `1.033e-02` radians between the 5-dimensional subspaces in `R^{80}`.

### 4.4 Constant-memory streaming SVD with deterministic error bound (`algebra.streaming_svd`)

When snapshots or feature columns arrive in a stream too wide to retain in RAM, `algebra.streaming_svd` maintains an incremental Brand SVD of width `rank + oversample` using two-pass Gram-Schmidt and periodic QR re-orthonormalization. By accumulating the Frobenius norms of every discarded core singular value across the stream, it returns a rigorous triangle-inequality upper bound `truncation_error_bound >= ||X - U U^H X||_F` without a second pass over the data.

```python
import numpy as np
from resona import algebra

rng = np.random.default_rng(23)
m, N = 120, 600
U0, _ = np.linalg.qr(rng.standard_normal((m, 4)))
V0, _ = np.linalg.qr(rng.standard_normal((N, 4)))
X = (U0 * np.array([40.0, 25.0, 12.0, 6.0])) @ V0.T + 0.05 * rng.standard_normal((m, N))

blocks = (X[:, i:i + 60] for i in range(0, N, 60))
st = algebra.streaming_svd(blocks, rank=4, oversample=8)
true_err = float(np.linalg.norm(X - st.basis @ (st.basis.T @ X), "fro"))

print(f"samples={st.n_samples}, singular values={np.round(st.singular_values, 2).tolist()}")
print(f"true projection error={true_err:.3f} <= certified bound={st.truncation_error_bound:.3f}")
```

Processing ten 60-column chunks in `O(m * 12)` memory recovers singular values `[40.08, 25.12, 12.14, 6.19]` and guarantees `true_err = 13.124 <= 43.456`. When `rank(X) <= rank + oversample`, the streaming decomposition is exact to machine precision.

### 4.5 Commutator order matrix of operator schedules (`algebra.cross_similarity`)

In a product of non-commuting exponentials `prod_t exp(h A_{x_t})` (such as Trotterized quantum circuits, split-step PDE integrators, or cyclic SGD epochs), first-order Magnus theory sees only letter counts, whereas the leading `O(h^2)` error is `Omega_2 = (h^2 / 2) sum_{a < b} K_{ab} [A_a, A_b]`, where `K_{ab}` counts how often `b` precedes `a` minus `a` precedes `b`. `algebra.cross_similarity` computes `K` (or its exact Mann-Whitney null Z-score under `whiten=True`) in a single `O(L * m)` pass.

```python
import numpy as np
from resona import algebra

L = 1024
abab = np.arange(L) % 2
thue_morse = np.array([bin(i).count("1") % 2 for i in range(L)])
drifted = np.r_[np.zeros(L // 2, dtype=int), np.ones(L // 2, dtype=int)]

K_ab, _ = algebra.cross_similarity(abab, whiten=False)
K_tm, _ = algebra.cross_similarity(thue_morse, whiten=False)
Z_dr, _ = algebra.cross_similarity(drifted, whiten=True)

print(f"ABAB K_01={int(K_ab[0, 1])}, Thue-Morse max|K|={int(np.max(np.abs(K_tm)))}, drifted |Z_01|={abs(Z_dr[0, 1]):.2f}")
```

Alternating `ABAB` leaves `K_01 = -512` (non-vanishing `O(h^2)` commutator error), whereas the recursive Thue-Morse schedule achieves `K = 0` identically (`max|K| = 0`), cancelling `Omega_2` completely with the exact same gate count. Meanwhile `|Z_01| = 27.70 >> 1` immediately flags the block-segregated schedule as non-stationary.

---

## 5. `resona.dynamics`: Koopman, Reduced Models, and Perturbation Flows

### 5.1 Shift-invariant and denoised Koopman / DMD with Schur-Cohn check (`dynamics.koopman`)

Standard Dynamic Mode Decomposition fits `X_1 ~ K X_0` directly, which suffers from two classic pitfalls: any non-zero steady-state offset `x_* != 0` injects a spurious eigenvalue near `1.0`, and measurement noise on `X_0` biases least-squares decay multipliers downward (attenuation bias). `dynamics.koopman` addresses non-zero equilibria via `affine=True` (fitting on increments `Delta X` where constant offsets cancel) and corrects i.i.d. sensor noise via `denoise=True` (`'optshrink'`). Every fit carries a `KoopmanCertificate` verifying normal equations and deciding discrete-time stability (`max |lambda| < 1`) in exact rational Schur-Cohn arithmetic for reduced dimension `<= 24`.

```python
import numpy as np
from resona import dynamics

rng = np.random.default_rng(0)
n, T = 50, 180
lam = np.r_[0.96 * np.exp(0.35j), 0.96 * np.exp(-0.35j)]
B = rng.standard_normal((n, 1)) + 1j * rng.standard_normal((n, 1))
B = np.c_[B, B.conj()]
z0 = np.array([1.2 + 0.5j, 1.2 - 0.5j])
S_clean = np.real(B @ (z0[:, None] * lam[:, None] ** np.arange(T)[None, :]))
offset = 3.0 * rng.standard_normal((n, 1))

k_plain_off = dynamics.koopman(S_clean + offset, affine=False)
k_aff_off = dynamics.koopman(S_clean + offset, affine=True)

S_noisy = S_clean + 0.08 * rng.standard_normal(S_clean.shape)
k_dmd = dynamics.koopman(S_noisy, affine=False, denoise=False, rank=2)
k_opt = dynamics.koopman(S_noisy, affine=False, denoise=True)

print(f"with offset: affine=False radius={k_plain_off.spectral_radius:.5f} (stable={k_plain_off.schur_stable}), "
      f"affine=True radius={k_aff_off.spectral_radius:.5f} (stable={k_aff_off.schur_stable})")
print(f"with noise : plain rank-2 DMD={k_dmd.spectral_radius:.5f}, "
      f"OptShrink DMD={k_opt.spectral_radius:.5f} (true 0.96000, cert={k_opt.certificate.accept})")
```

On the shifted clean system, `affine=False` hallucinates a marginal mode (`radius = 1.00000, stable=False`), whereas `affine=True` recovers `0.96000` (`stable=True`). On the noisy trajectory, plain rank-2 DMD under-estimates the radius (`0.95929`), while `denoise=True` automatically selects `rank = 2` and restores `0.96001` (`cert=True`). Note one statistical subtlety: differencing (`affine=True`) turns white sensor noise into lag-1 correlated noise; when both a large offset and heavy sensor noise are present, subtract a time-averaged baseline or supply an explicit `rank`.

### 5.2 Breaking the Kolmogorov barrier on travelling waves (`dynamics.reduced_order_model`)

Representing a sharp pulse `u(x - c t)` translating across a periodic domain via standard SVD (`POD`) requires dozens of stationary modes because translation rotates every Fourier phase simultaneously. `dynamics.reduced_order_model` maps snapshots into Fourier modulus and unwrapped phase coordinates, where rigid translation has rank 1 in amplitude and linear rank 2 in phase, enabling accurate compression and out-of-sample time extrapolation.

```python
import numpy as np
from resona import dynamics

nx, nt = 256, 80
x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
wave = lambda t: 1.0 / np.cosh(np.angle(np.exp(1j * (x - 0.05 * t - 1.2))) / 0.22) ** 2
U = np.column_stack([wave(t) for t in range(nt)])

rec, predict_at = dynamics.reduced_order_model(U, rank=2)
u_s, s_s, vt_s = np.linalg.svd(U, full_matrices=False)
pod2 = (u_s[:, :2] * s_s[:2]) @ vt_s[:2]

err_rom = float(np.linalg.norm(rec - U) / np.linalg.norm(U))
err_pod = float(np.linalg.norm(pod2 - U) / np.linalg.norm(U))
err_fut = float(np.linalg.norm(predict_at(nt + 20) - wave(nt + 20)) / np.linalg.norm(wave(nt + 20)))
print(f"rank-2 reconstruction: ROM={err_rom:.2e} vs POD={err_pod:.3f}; forecast t+20 error={err_fut:.2e}")
```

At `rank=2`, ordinary `POD` leaves an `82.9%` relative error (`0.829`), whereas `reduced_order_model` reconstructs the soliton to `7.74e-15` and forecasts 20 steps beyond the training window to `1.55e-14`. Phase unwrapping requires sampling fast enough that no energetic wavenumber shifts by `pi` in a single frame (`|k * c * dt| < pi`); for purely diffusive fields without transport, ordinary `POD` remains the natural basis.

### 5.3 Crossing-safe eigenvalue continuation (`dynamics.track_branches`)

Sorting the output of `eigvalsh(A(k))` at each parameter value scrambles physical branches whenever two eigenvalues cross: adiabatic sorting turns every true crossing into a kinked corner. `dynamics.track_branches` integrates Hellmann-Feynman sensitivities `d lambda_i / d k_j = v_i^H B_j v_i` with Hungarian maximal-overlap eigenvector matching across midpoints (`hermitian=True`, supporting matrix-free extreme blocks via `modes=k`), or tracks complex eigenvalues via biorthogonal continuation (`hermitian=False`).

```python
import numpy as np
from resona import dynamics

A0 = np.diag([-1.0, 1.0, 3.0])
B1 = np.diag([1.0, -1.0, 0.2])                # modes 0 and 1 cross cleanly at k = 1.0
path = np.linspace(0.0, 2.0, 11)[:, None]

lams, _ = dynamics.track_branches(A0, [B1], path, hermitian=True)
sorted_end = np.linalg.eigvalsh(A0 + 2.0 * B1)
print(f"branch 0: {lams[0, 0]:+.1f} -> {lams[-1, 0]:+.1f}; branch 1: {lams[0, 1]:+.1f} -> {lams[-1, 1]:+.1f}")
print(f"sorted eigvalsh at k=2.0 (swapped): {sorted_end[:2].tolist()}")
```

`track_branches` follows branch 0 smoothly from `-1.0` to `+1.0` and branch 1 from `+1.0` to `-1.0` right through the degeneracy at `k = 1.0`, whereas `eigvalsh` returns `[-1.0, +1.0]` and swaps their identities.

### 5.4 Exceptional points and biorthogonal blow-up (`dynamics.exceptional_point`, `dynamics.response_kernel`)

In non-Hermitian systems with gain and loss (such as parity-time symmetric optical dimers or aeroelastic flutter models), two complex eigenvalues and their right/left eigenvectors can coalesce simultaneously at an exceptional point (`EP`). There, left and right eigenvectors become mutually orthogonal (`phase rigidity |u^* v| -> 0`), and the biorthogonal sensitivity `W_{ij} = (u_i^* B_j v_i) / (u_i^* v_i)` diverges like `(k - k_EP)^{-1/2}`. `dynamics.exceptional_point` scans a bracket and golden-section refines the minimum of `|u^* v|`.

```python
import numpy as np
from resona import dynamics

A0 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
B_pt = np.array([[1j, 0.0], [0.0, -1j]], dtype=complex)   # eigenvalues +-sqrt(1 - k^2), EP at k = 1
pair0 = np.sqrt(1.0 - 0.5 ** 2) * np.array([1.0, -1.0], dtype=complex)

ep = dynamics.exceptional_point(A0, [B_pt], bracket=(0.5, 1.5), target_pair=pair0, n_scan=101)
W_near = dynamics.response_kernel(A0, [B_pt], targets=[np.sqrt(1.0 - 0.99 ** 2)], k=[0.99])
print(f"k_ep={ep['k_ep']:.8f} (true 1.0), min |u*v|={ep['rig_min']:.2e}, min gap={ep['gap_min']:.2e}")
print(f"|d lambda / d k| at k=0.99: {abs(W_near[0, 0]):.2f}")
```

`exceptional_point` locates `k_ep = 1.00000000` with minimum phase rigidity `5.21e-07` and eigenvalue gap `1.04e-06`, while `response_kernel` measures the Puiseux sensitivity surge `|d lambda / d k| = 7.02` at `k = 0.99`.

---

## 6. `resona.defect`: Discretization Defects and Pseudospectra

### 6.1 Richardson extrapolation and generator recovery from solver error (`defect.discretization_defect`, `defect.richardson_extrapolate`, `defect.generator_symbol`)

When an unmodified one-step solver (such as backward Euler) integrates `u_t = -A u` to time `t` using `n` steps and `2n` steps, the difference `D_n = P_n - P_{2n}` is not mere truncation waste: its leading asymptotic term is `(t^2 / 4n) A^2 exp(-t A) u_0 + O(n^{-2})`. `defect.richardson_extrapolate` cancels the first-order error to produce an `O(n^{-2})` state, while `defect.generator_symbol(..., converged=True)` combines three step counts `(n, 2n, 4n)` to extract `A^2 exp(-t A) u_0` together with an empirical convergence check `rel_dev`.

```python
import numpy as np
from resona import defect

a_diag = np.array([0.5, 1.2, 2.5, 4.0])
u0 = np.array([1.0, -0.5, 0.8, 0.3])
t = 0.4

def backward_euler(n):
    step = 1.0 / (1.0 + (t / n) * a_diag)
    return (step ** n) * u0

P1, P2, P4 = backward_euler(50), backward_euler(100), backward_euler(200)
u_exact = np.exp(-t * a_diag) * u0

D50 = defect.discretization_defect(P1, P2)
P_rich = defect.richardson_extrapolate(P2, P4, p=1)
gen_est, rel_dev = defect.generator_symbol(P1, P2, t, 50, converged=True, P_4n=P4)
gen_true = (a_diag ** 2) * u_exact

print(f"||D_50||={np.linalg.norm(D50):.2e}; state error P_200={np.linalg.norm(P4 - u_exact):.2e} -> Richardson={np.linalg.norm(P_rich - u_exact):.2e}")
print(f"generator A^2 exp(-tA)u0 rel error={np.linalg.norm(gen_est - gen_true)/np.linalg.norm(gen_true):.2e} (check={rel_dev:.2e})")
```

Richardson extrapolation cuts the state error by two orders of magnitude (`8.53e-04 -> 3.49e-06`), and `generator_symbol` recovers `A^2 exp(-tA) u_0` to `6.86e-05` relative error without ever touching `A` directly. Note that the leading prefactor `4n / t^2` is specific to backward Euler (`solver='be'`) and requires `float64` snapshots in the asymptotic regime `|t * lambda| / n << 1`.

### 6.2 Matrix-free smallest singular value on square and rectangular operators (`defect.smallest_singular_value`)

The resolvent norm `||(A - zI)^{-1}||_2 = 1 / s_min(A - zI)` governs conditioning, stability margins, and distance to rank deficiency. `defect.smallest_singular_value` evaluates `s_min(A - zI)` for both square and rectangular operators using thick-restart Lanczos on the realified normal operator `(A - zI)^* (A - zI)` (requiring both `A` and its adjoint `rmatvec` when `A` is non-Hermitian or rectangular).

```python
import numpy as np
from resona import defect

rng = np.random.default_rng(40)
U, _ = np.linalg.qr(rng.standard_normal((120, 60)))
V, _ = np.linalg.qr(rng.standard_normal((60, 60)))
sv = np.linspace(5.0, 0.035, 60)
M = (U * sv) @ V.T

s_mf = defect.smallest_singular_value(
    lambda x: M @ x, z=0.0, N=60, rmatvec=lambda y: M.T @ y, k=64
)
s_dense = defect.smallest_singular_value(M, z=0.0)
print(f"matrix-free s_min={s_mf:.8f}, dense SVD={s_dense:.8f}, |diff|={abs(s_mf - s_dense):.2e}")
```

On the `120 x 60` operator, the matrix-free Lanczos path agrees with the exact dense SVD (`0.03500000`) to `2.26e-15`.

### 6.3 Pseudospectral bloom and blind avoided-crossing scans (`defect.pseudospectral_radius`, `defect.normality_defect`, `defect.hard_points`)

For a normal operator (`||[A, A^*]||_F^2 = 0`), a perturbation of norm `eps` moves eigenvalues by at most `eps`. For a defective Jordan block of size `q`, the `eps`-pseudospectrum blooms to radius `eps^{1/q}`, making eigenvalues hyper-sensitive and slowing `GMRES` convergence. `defect.normality_defect` measures global non-normality `||[A, A^*]||_F^2`, `defect.pseudospectral_radius` measures the directional `eps`-bloom by log-bisection on `smallest_singular_value`, and `defect.hard_points` scans parametric families `H(k)` for gap closings without diagonalization.

```python
import numpy as np
from resona import defect

q, eps = 4, 1e-4
J = np.diag(np.ones(q - 1), 1)
r_jordan = defect.pseudospectral_radius(J, eps=eps, z0=0.0)
r_normal = defect.pseudospectral_radius(np.zeros((q, q)), eps=eps, z0=0.0)
nd_val, _ = defect.normality_defect(J)

N, mu = 40, 2.3
ssh = lambda k: (np.diag(np.where(np.arange(N - 1) % 2 == 0, 1.0 + k, 1.0 - k), 1)
                 + np.diag(np.where(np.arange(N - 1) % 2 == 0, 1.0 + k, 1.0 - k), -1) + mu * np.eye(N))
B_op = np.diag(np.where(np.arange(N - 1) % 2 == 0, 1.0, -1.0), 1)
B_op = B_op + B_op.T
k_star, prof = defect.hard_points(ssh, np.linspace(-0.5, 0.5, 21), B_op, E="auto", eta=0.08, probes=8)

print(f"eps=1e-4 bloom: Jordan_4={r_jordan:.6f} (eps^(1/4)=0.100000) vs normal={r_normal:.6f}; ||[J,J*]||^2={nd_val:.1f}")
print(f"shifted SSH gap-closing scan (E='auto'): k*={k_star:+.2f} (true 0.00), peak/median={prof.max()/np.median(prof):.1f}x")
```

At `eps = 10^{-4}`, the `4 x 4` Jordan block blooms thousandfold from `0.000100` to `0.100253` (`eps^{1/4} = 0.1`), and `hard_points(..., E='auto')` automatically centers its resolvent susceptibility at the Hutchinson trace barycenter `mu = 2.3` to locate the topological gap closing near `k* = -0.05` (`35.5x` contrast above median).

---

## 7. `resona.solve`: Nonsmooth Ravines, Exact Roots, and Krylov Solvers

### 7.1 Steep exact-$L_1$ ravines and escaping Clarke saddles (`solve.nonsmooth_ravine`)

Smooth quasi-Newton methods (`L-BFGS`) stall on nonsmooth kinks because line searches jam when secant curvature blows up across a crease, while plain subgradient methods bounce back and forth across steep penalty walls. `solve.nonsmooth_ravine` implements Shor's space-dilation `r`-algorithm in `O(memory_rank * d)` memory, stretching coordinates selectively across kink walls so iterates glide down the ravine floor.

In nonconvex nonsmooth optimization (`f = g - h`), an even subtler trap occurs at Clarke stationary points (`0 in partial_C f`) that are not local minima, such as `f(x) = |u_1^T x| - |u_2^T x| + 0.5 ||x||^2` at `x = 0`. Passing `verify_quasidiff=True` tests Demyanov-Rubinov stationarity (`-d_upper f <= d_lower f`): when refuted, it extracts a descent witness direction, steps off the ridge, and continues to the true minimum, certifying the final point when given an exact DC zonotope `quasidiff` oracle.

```python
import numpy as np
from resona import solve

# Part A: Ill-conditioned exact-L1 penalty ravine in d = 120 (kappa = 1e4)
rng = np.random.default_rng(0)
d, r, kappa = 120, 8, 1e4
Q, _ = np.linalg.qr(rng.standard_normal((d, r)))
A, xs = Q.T, rng.standard_normal(d)

def exact_l1_ravine(x):
    e = x - xs
    Ae = A @ e
    pe = e - A.T @ Ae
    return 0.5 * float(pe @ pe) + kappa * float(np.abs(Ae).sum()), pe + kappa * (A.T @ np.sign(Ae))

exact_l1_ravine.lower_bound = 0.0
rav = solve.nonsmooth_ravine(exact_l1_ravine, np.zeros(d), memory_rank=16, max_iter=600)

# Part B: Escaping and certifying past a nonconvex Clarke saddle at x = 0 (true min = -0.5)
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
plain = solve.nonsmooth_ravine(saddle, np.zeros(20))
escaped = solve.nonsmooth_ravine(saddle, np.zeros(20), verify_quasidiff=True)

print(f"L1 ravine: f={rav.f:.2e}, ||x-x*||={np.linalg.norm(rav.x - xs):.2e}, memory={rav.memory_floats} floats")
print(f"Clarke x=0: plain f={plain.f:+.6f} ({plain.stop_reason}) -> verify_quasidiff f={escaped.f:+.10f} "
      f"(level={escaped.quasidiff['cert_level']}, refuted={escaped.quasidiff['refuted']})")
```

On the `kappa = 10^4` ravine, limited-memory space dilation drives `f` from `~6.4e4` down to `2.49e-06` (`||x - x*|| = 2.23e-03`) holding just `4096` metric floats. On `ClarkeSaddle`, the unverified run halts immediately at `x = 0` (`f = +0.000000`, `zero_subgradient`), whereas `verify_quasidiff=True` refutes the Clarke point, escapes along `+-u_2`, reaches the global minimum `f = -0.5000000000`, and certifies Demyanov-Rubinov stationarity (`level='dc', refuted=False`).

### 7.2 Certified polynomial roots with exact multiplicities (`solve.polynomial_roots_exact`)

Standard floating-point companion-matrix eigensolvers (`numpy.roots`) lose `1 / m` of the working digits at an `m`-fold root: a triple root in `float64` splits into a complex ring of radius `~10^{-5}`. `solve.polynomial_roots_exact` treats inputs as exact rationals or integers, removes multiplicities before any floating-point step via exact integer Yun square-free factorization, isolates real roots with Sturm chains and Krawczyk intervals (and complex roots with Gerschgorin-Weierstrass discs when `mpmath` is installed), and exposes `.certifies(claimed, multiplicity)` for independent verification.

```python
import numpy as np
from resona import solve

# p(x) = (x - 1)^3 * (x - 2)^2
coeffs = np.polymul([1, -3, 3, -1], [1, -4, 4]).tolist()
res = solve.polynomial_roots_exact(coeffs, target_digits=15)
np_err = float(np.max(np.abs(np.sort_complex(np.roots(coeffs))[:3] - 1.0)))

print(f"certified roots={res.roots.tolist()}, multiplicity={res.multiplicity.tolist()} (np.roots scatter={np_err:.2e})")
print(f"certifies exact: {res.certifies([1.0, 2.0], multiplicity=[3, 2])}, "
      f"wrong mult: {res.certifies([1.0, 2.0], multiplicity=[2, 3])}, "
      f"shifted +1e-12: {res.certifies([1.0 + 1e-12, 2.0], multiplicity=[3, 2])}")
```

While `numpy.roots` scatters the triple root at `1.0` by `1.41e-05`, `polynomial_roots_exact` recovers `[1.0, 2.0]` with exact multiplicities `[3, 2]`, accepts the true root/multiplicity claim, and rejects both swapped multiplicities and a `10^{-12}` perturbation outside the Krawczyk interval. Note that float inputs are interpreted at their exact IEEE-754 binary value; pass `int` or `fractions.Fraction` coefficients when decimal fractions like `1/3` are intended literally.

### 7.3 Polishing coarse Ritz estimates to machine precision (`solve.rayleigh_polish`)

Stochastic Lanczos quadrature or spectrum slicing typically locates an eigenvalue to 2 or 3 digits. Rather than running a global dense eigensolver, `solve.rayleigh_polish` applies scale-covariant Rayleigh-quotient iteration (using matrix-free `MINRES` or `GMRES` for the shifted linear solves when given a callable `matvec`), converging cubically on symmetric operators to 15 digits in 3 to 5 solves.

```python
import numpy as np
from resona import solve

n = 200
d = np.linspace(1.0, 10.0, n)
d[73] = 4.3210987654321
Q, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((n, n)))
A = Q @ np.diag(d) @ Q.T

pol = solve.rayleigh_polish(lambda v: A @ v, sigma=4.315, N=n, max_iter=5)
print(f"polished={float(pol):.13f} in {pol.iterations} solves (converged={pol.converged}, resid={pol.residual:.2e})")
```

Starting from a coarse guess `sigma = 4.315` (`6e-3` away, narrower than the local level spacing `0.045`), four shifted `MINRES` solves recover all 14 digits (`4.3210987654321`) with scale-free residual `5.86e-16`.

### 7.4 Matrix-free `MINRES`, degenerate `eigsh`, and Krylov step budgets (`solve.minres`, `solve.eigsh`, `solve.spectral_complexity`)

`resona.solve` ships self-contained NumPy Krylov solvers (`minres`, `gmres`, `block_cg`, `eigsh`, `shift_invert_eigs`) that fix two classic numerical traps: `minres` checks and refines the true residual `||b - Ax||` so recurrence drift on stiff indefinite systems never reports false convergence, and `eigsh` uses deflated random-probe continuation to recover exact multiplicities of degenerate extreme eigenvalues that a single-vector Lanczos run is blind to. `solve.spectral_complexity` predicts worst-case CG or MINRES step bounds from any spectrum.

```python
import numpy as np
from resona import solve

n = 300
d = np.r_[-np.linspace(0.5, 4.0, 100), np.linspace(0.4, 6.0, 200)]
d[:3] = -4.5                                  # 3-fold degenerate ground state
b = np.ones(n)

x, info = solve.minres(lambda v: d * v, b, rtol=1e-11)
vals, _ = solve.eigsh(lambda v: d * v, n, k=4, which="SA", tol=1e-11)
comp = solve.spectral_complexity(np.abs(d), eps=1e-8)

print(f"minres info={info}, true rel resid={np.linalg.norm(d * x - b) / np.linalg.norm(b):.2e}")
print(f"bottom-4 eigsh (with 3x degeneracy): {np.round(vals, 6).tolist()}; SPD CG bound={comp['krylov_steps']} steps")
```

`minres` converges cleanly (`info = 0`, true relative residual `8.47e-12`) across the indefinite gap, `eigsh` finds all three copies of `-4.5` plus `-4.0` (`[-4.5, -4.5, -4.5, -4.0]`), and `spectral_complexity` reports `37` steps to reduce error by `10^{-8}` on the corresponding positive-definite spectrum (`condition = 15.0`).

---

## 8. Combining Subsystems: End-to-End Pipelines

### 8.1 Probe, slice an interior spectral gap, and polish to 15 digits (`operator` + `solve`)

Finding interior eigenvalues deep inside the spectrum of a matrix-free operator usually demands sparse `LU` shift-invert factorizations. By chaining `operator.probe`, Chebyshev spectrum slicing (`HermitianSpectrum.zoom`), and `solve.rayleigh_polish`, you can count and extract isolated states inside a mid-spectrum gap `[a, b]` using matrix-vector products alone.

```python
import numpy as np
from resona import operator, solve

n = 250
ev_true = np.r_[np.linspace(0.2, 1.8, 120), np.array([2.35, 2.62]), np.linspace(3.2, 5.0, 128)]
Q, _ = np.linalg.qr(np.random.default_rng(9).standard_normal((n, n)))
A = Q @ np.diag(ev_true) @ Q.T
mv = lambda v: A @ v

s = operator.probe(mv, n, krylov_dim=40, probes=6, seed=0)
z = s.zoom(2.1, 2.9, k=24, probes=6, degree=120, seed=0)

mask = (z.nodes >= 2.1) & (z.nodes <= 2.9)
count_est = float(z.N * z.weights[mask].sum())
seed_node = float(z.nodes[mask][np.argmin(np.abs(z.nodes[mask] - 2.35))])
polished = solve.rayleigh_polish(mv, seed_node, N=n, max_iter=5)

print(f"estimated states in [2.1, 2.9]: {count_est:.2f} (true 2)")
print(f"zoom node={seed_node:.5f} -> polished error={abs(float(polished) - 2.35):.2e} (converged={polished.converged})")
```

Jackson-damped Chebyshev filtering concentrates Lanczos resolution inside `[2.1, 2.9]`, estimating `2.17` states in the gap (true count `2`) and placing a Ritz node at `2.35000`, which `rayleigh_polish` refines to `1.33e-15` absolute error.

### 8.2 Spike-guided Koopman denoising audited with Wasserstein mismatch (`rmt` + `dynamics` + `defect`)

Given noisy multi-channel sensor snapshots, you can audit signal dimension with `rmt.spikes`, extract a shrinkage-denoised propagator with `dynamics.koopman(..., denoise=True)`, and score the recovered decay moduli against a reference design spectrum using `defect.spectral_mismatch` (exact `L_infty` Wasserstein distance on sorted quantile measures).

```python
import numpy as np
from resona import rmt, dynamics, defect

rng = np.random.default_rng(0)
n, T = 50, 180
lam = np.r_[0.96 * np.exp(0.35j), 0.96 * np.exp(-0.35j)]
B = rng.standard_normal((n, 1)) + 1j * rng.standard_normal((n, 1))
B = np.c_[B, B.conj()]
z0 = np.array([1.2 + 0.5j, 1.2 - 0.5j])
S_noisy = np.real(B @ (z0[:, None] * lam[:, None] ** np.arange(T)[None, :])) + 0.08 * rng.standard_normal((n, T))

sp = rmt.spikes(S_noisy)
k_raw = dynamics.koopman(S_noisy, affine=False, denoise=False, rank=sp.gd_rank)
k_den = dynamics.koopman(S_noisy, affine=False, denoise=True)

mm_raw = defect.spectral_mismatch(np.abs(k_raw.multipliers), np.array([0.96, 0.96]), norm="max")
mm_den = defect.spectral_mismatch(np.abs(k_den.multipliers), np.array([0.96, 0.96]), norm="max")
print(f"Gavish-Donoho rank={sp.gd_rank}; modulus mismatch raw DMD={mm_raw:.2e} -> OptShrink DMD={mm_den:.2e}")
```

`rmt.spikes` confirms `gd_rank = 2`, and switching from plain rank-2 DMD to `OptShrink`-denoised Koopman more than halves the `L_infty` spectral mismatch on the decay moduli, from `1.25e-03` down to `5.26e-04`.

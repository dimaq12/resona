# Reading Spectra Without Forming the Matrix

Suppose you have a linear operator `A` of dimension `N` that you can apply to vectors (`v -> A v`), such as a Gaussian-process kernel, a loss Hessian accessed through automatic differentiation, a sparse graph Laplacian, or a many-body Hamiltonian. Diagonalizing `A` directly costs `O(N³)` operations and `O(N²)` memory. Yet most global spectral quantities (log-determinants, partition functions, Schatten norms, densities of states, extreme eigenvalues, and effective ranks) are integrals against the spectral measure of `A`, and Krylov quadrature estimates them in a fixed budget of matrix-vector products independent of `N`.

## Probing a Hermitian operator and certifying the Lanczos basis

`operator.probe(A, n, ...)` runs stochastic Lanczos quadrature (`SLQ`) when `hermitian=True` (the default). Starting from `probes` independent random vectors (default `8`), each Lanczos run of `krylov_dim` steps (default `48`) constructs a small symmetric tridiagonal matrix whose eigenvalues (Ritz nodes) and squared first-row eigenvector components (Gauss weights) approximate the spectral measure seen from that probe.

In finite-precision arithmetic, Lanczos vectors gradually lose orthogonality, and a buggy user `matvec` might not actually be symmetric. Passing `certify=True` runs one extra verification pass and attaches a `KrylovCert` (`s.krylov_cert`) reporting the Frobenius-Paige residual bound of `A V - V T - beta v eᵀ`, the orthogonality loss of `V`, and a `hidden_spike_alert` flag based on Kaniel-Paige-Saad convergence bounds.

```python
import numpy as np
from resona import operator

rng = np.random.default_rng(11)
N = 300
X = rng.standard_normal((N, N))
A = X @ X.T / N + 0.2 * np.eye(N)
mv = lambda v: A @ v

s = operator.probe(mv, N, probes=6, certify=True, seed=2)
lo, hi = s.extreme()
val, err = s.trace(np.log, with_err=True)
exact_ld = np.linalg.slogdet(A)[1]
cert = s.krylov_cert

print(f"support=[{lo:.3f}, {hi:.3f}]  logdet={val:.2f} +/- {err:.2f} (exact {exact_ld:.2f})")
print(f"certified={cert.certified}  residual={cert.residual_bound:.1e}  orth_loss={cert.orthogonality_loss:.1e}  spike_alert={cert.hidden_spike_alert}")
```

```text
support=[0.201, 4.186]  logdet=-46.70 +/- 6.92 (exact -58.58)
certified=True  residual=1.0e-15  orth_loss=2.3e-15  spike_alert=False
```

Once `s` (`HermitianSpectrum`) is computed, every spectral functional reuses the same stored Ritz nodes and weights at zero extra `matvec` cost:

| Method | Mathematical quantity | Notes |
|---|---|---|
| `s.trace(f, with_err=True)` | `Tr f(A)` and probe standard error | Smooth `f` defined on `[lo, hi]` |
| `s.moment(p, with_err=True)` | `Tr(A^p)` | Exact up to degree `2 * krylov_dim - 1` per probe |
| `s.density(xs, eta=0.1)` | Lorentzian-broadened density of states | Broadening width `eta` |
| `s.extreme()` | `(lambda_min, lambda_max)` | Inner Ritz bounds on spectral support |
| `s.effective_rank()` | `(Tr A)² / Tr(A²)` | Participation ratio for positive semidefinite `A` |
| `s.condition(polish=False)` | `lambda_max / lambda_min` | Set `polish=True` to refine both edges |

## Variance deflation (`deflate`) and Chebyshev moments (`engine="kpm"`)

Random trace estimators suffer when `A` has a handful of large outlier eigenvalues above a flat bulk: probe-to-probe variance scales with the squared Frobenius norm of `f(A)`. Setting `deflate=K` extracts the top `K` Ritz eigenpairs first, evaluates `f` on them deterministically, and restricts stochastic probing to the deflated orthogonal complement (the Hutch++ idea).

When you want a high-resolution density of states across hundreds of Chebyshev moments without storing or reorthogonalizing `krylov_dim` Lanczos vectors, set `engine="kpm"`. The Kernel Polynomial Method (`KPM`) advances a bare three-term Chebyshev recurrence with Jackson damping, using `O(N)` memory regardless of `krylov_dim`.

```python
U, _ = np.linalg.qr(rng.standard_normal((N, 5)))
K_sp = U @ np.diag([300.0, 150.0, 80.0, 40.0, 20.0]) @ U.T + 0.2 * np.eye(N)
exact_sp = np.linalg.slogdet(K_sp)[1]

for d in (0, 5):
    v_d, e_d = operator.probe(lambda v: K_sp @ v, N, probes=6, deflate=d, seed=2).trace(np.log, with_err=True)
    print(f"deflate={d}: logdet={v_d:.4f}  stderr={e_d:.2e}  rel_err={abs(v_d - exact_sp) / abs(exact_sp):.2e}")

s_kpm = operator.probe(mv, N, krylov_dim=96, probes=4, engine="kpm", seed=1)
xs = np.linspace(0.1, 4.5, 5)
print("KPM density:", np.round(s_kpm.density(xs, eta=0.08), 3))
```

```text
deflate=0: logdet=-456.6246  stderr=6.17e+00  rel_err=8.04e-03
deflate=5: logdet=-452.9837  stderr=3.47e-13  rel_err=5.02e-16
KPM density: [0.272 0.313 0.189 0.054 0.005]
```

Deflating the 5 spikes collapses the standard error by thirteen orders of magnitude because the remaining bulk is completely flat (`0.2 * I`).

## Interior slicing (`zoom`), local density, and differentiable traces

Global Lanczos quadrature clusters its nodes near the spectral extremes and leaves interior windows coarsely sampled. Three targeted routines address local and parametric questions:

- **`s.zoom(a, b, ...)`:** applies a Jackson-damped Chebyshev polynomial band-pass filter of degree `degree` to suppress modes outside `[a, b]` before running Lanczos, concentrating resolution inside the interval. Summing `N * z.weights` over nodes in `[a, b]` estimates the eigenvalue count in that window.
- **`operator.local_density(A, V, xs, typical=...)`:** computes the local density of states (`LDOS`) projected onto a vector or a block of site vectors `V` in one block Lanczos run. With `typical=True` it returns the geometric mean across columns of `V`, which vanishes in localized phases and serves as an order parameter for Anderson localization.
- **`operator.grad_trace(A, dmatvecs, fprime, ...)`:** estimates parameter derivatives `∂/∂θ_j Tr f(A(θ)) = Tr(f'(A) ∂A/∂θ_j)` by sharing one `operator.apply(A, fprime, z)` solve across all parameter tangents `∂A/∂θ_j`.

```python
D_diag = np.diag(np.linspace(0.5, 5.5, 200))
s_diag = operator.probe(lambda v: D_diag @ v, 200, probes=4, seed=1)
z = s_diag.zoom(2.0, 3.0, k=24, probes=4, degree=80, seed=1)
in_win = (z.nodes >= 2.0) & (z.nodes <= 3.0)
est_count = 200 * z.weights[in_win].sum()
true_count = int(np.sum((np.diag(D_diag) >= 2.0) & (np.diag(D_diag) <= 3.0)))

V_sites = np.eye(200)[:, :6]
ldos_typ = operator.local_density(D_diag, V_sites, np.linspace(0.5, 2.0, 4), k=32, eta=0.1, typical=True)

B_1 = np.eye(200)
B_2 = np.diag(np.linspace(0.1, 1.0, 200))
A_th = D_diag + 0.4 * B_1 + 0.7 * B_2
grads = operator.grad_trace(A_th, [B_1, B_2], lambda x: 1.0 / x, k=32, probes=12, seed=1)
exact_grads = [np.trace(np.linalg.solve(A_th, B_1)), np.trace(np.linalg.solve(A_th, B_2))]

print(f"zoom count in [2, 3]: {est_count:.1f} (true {true_count})")
print("typical LDOS:", np.round(ldos_typ, 3))
print("grad_trace:", np.round(grads, 2), "exact:", np.round(exact_grads, 2))
```

```text
zoom count in [2, 3]: 38.7 (true 40)
typical LDOS: [2.14  0.16  0.036 0.015]
grad_trace: [70.22 28.43] exact: [68.37 28.21]
```

Note that Chebyshev window filters have a smooth transition band of width roughly `(lambda_max - lambda_min) * pi / degree` near `a` and `b`; increase `degree` when eigenvalues sit right on the window boundary.

## Non-Hermitian operators and `NonHermitianSpectrum.certify`

For non-symmetric operators (advection-diffusion stencils, Markov generators, damped Jacobians), pass `hermitian=False`. `operator.probe` runs Arnoldi iterations and returns a `NonHermitianSpectrum` exposing `.nodes`, `.radius()` (largest modulus), and `.abscissa()` (largest real part).

On strongly non-normal matrices such as the Grcar Toeplitz matrix, raw Arnoldi Ritz values scatter across the numerical range and produce spurious "ghost" points far from true eigenvalues. Calling `cloud.certify(tol)` filters the pooled cloud using the stored Hessenberg residual at zero extra `matvec` cost, retaining only Ritz values that are isolated, reproducible across probes, and below residual tolerance `tol`.

```python
n_g = 90
G = (np.diag(-np.ones(n_g - 1), -1) + np.eye(n_g) + np.diag(np.ones(n_g - 1), 1)
     + np.diag(np.ones(n_g - 2), 2) + np.diag(np.ones(n_g - 3), 3))
planted = np.array([6.0, 7.0, -4.0])
A_nh = np.zeros((n_g + 3, n_g + 3))
A_nh[:n_g, :n_g] = G
A_nh[n_g:, n_g:] = np.diag(planted)

cloud = operator.probe(A_nh, hermitian=False, krylov_dim=36, probes=2, seed=1)
clean_cloud = cloud.certify(0.02)
miss = max(np.min(np.abs(clean_cloud.nodes - p)) for p in planted)

print(f"raw_nodes={len(cloud.nodes)} -> certified_nodes={len(clean_cloud.nodes)}")
print(f"abscissa={clean_cloud.abscissa():.3f}  max_planted_error={miss:.1e}")
```

```text
raw_nodes=72 -> certified_nodes=11
abscissa=7.000  max_planted_error=1.4e-14
```

Keep in mind what residual certification proves: a residual below `tol` guarantees membership in the `tol`-pseudospectrum, which can still be wide when `A` is highly non-normal (see [precision-and-defects](precision-and-defects.md)).

## Practical caveats

- **Domain of `f`:** `s.trace(np.log)` requires positive Ritz nodes (`A` positive definite), and `1 / x` requires `0` to lie outside the spectral support.
- **Independent random seeds:** `operator.probe` defaults to `seed=0`. Never generate a synthetic random test matrix with `np.random.default_rng(0)` and probe it with `seed=0`, or the first probe vector will align with the matrix construction.
- **Symmetry checks:** `hermitian=True` verifies symmetry on dense inputs (`NotHermitian`) and checks `<u, A v> == <A u, v>` on two random test vectors for callables (`DemandViolated`).

## Related examples

- Log-determinants, trace inverses, and sharpness: [`examples/killer_tasks.py`](../examples/killer_tasks.py)
- Spiked neural/data Hessians: [`examples/data/hessian_spectrum.py`](../examples/data/hessian_spectrum.py)
- Typical vs mean `LDOS` in 3D Anderson localization: [`examples/anderson_localization.py`](../examples/anderson_localization.py) and [`examples/showcase.py`](../examples/showcase.py)
- Spectrum slicing and eigenvalue polishing: [`examples/spectra_to_machine_precision.py`](../examples/spectra_to_machine_precision.py)

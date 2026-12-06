# Quantitative finance and statistics

Empirical return covariances and large kernel matrices suffer from finite-sample eigenvalue spreading whenever the asset or feature count $N$ is a non-trivial fraction of the sample length $T$. Inverting a raw sample covariance magnifies the smallest, noise-dominated eigenvalues into spurious low-risk bets. `resona` cleans sample covariances and precision matrices directly from random-matrix theory, aligns and updates factor subspaces across rolling windows, and solves constrained portfolio objectives with non-differentiable $L_1$ kinks.

## Common tasks at a glance

| Task | Entry point | Practical notes |
|---|---|---|
| Rotation-invariant covariance cleaning | `rmt.clean_covariance(C, aspect_ratio=N/T)` | Leave-one-out Ledoit-Peche shrinkage (`loo=True` default) cleans the bulk while preserving factor spikes and total trace. |
| Cleaned precision matrix $\hat{\Sigma}^{-1}$ | `rmt.clean_covariance(C, N/T, inverse=True, precision=...)` | Requires $q = N/T < 1$; choose `precision="reciprocal"` (default) or `"zeta"` depending on $q$ (see below). |
| Count true factors above the noise bulk | `rmt.spikes(R, center=True)` / `rmt.marchenko_pastur(R, center=True)` | Fits the Marchenko-Pastur bulk variance $\hat{\sigma}^2$ and edge; reports both edge-exceedance `spikes` and `gd_rank`. |
| Optimal singular-value shrinkage on return panels | `rmt.shrink_singular(R, method="optshrink", center=True)` | Supports `"optshrink"`, `"gavish_donoho"`, `"hard"`, and `"soft"` on `(..., T, N)` stacks. |
| Joint factor basis across regimes or lags | `algebra.joint_diag(cov_stack)` | Jacobi sweeps returning `(basis, diagonals)` plus `off_F`, a Shiryaev-Roberts `stalled` diagnostic, and a Freivalds `certificate`. |
| Align rolling-window factor loadings | `algebra.procrustes(Loadings_t, Loadings_ref)` | Finds the orthogonal rotation $R$ minimizing $\|A R - B\|_F$ so factor signs and rotations stay consistent over time. |
| Incremental / out-of-core factor SVD | `algebra.streaming_svd(blocks, rank=k, oversample=10)` | Brand incremental update in $O(m(k + \text{oversample}))$ memory with a rigorous `truncation_error_bound` on $\|X - U U^\mathsf{H} X\|_F$. |
| Matrix-free log-determinant with Gauss-Radau bounds | `operator.probe(K_mv, N, deflate=32).trace_certified(np.log, support=(a, None))` | Separates Lanczos truncation error (provable interval) from Hutchinson probe scatter. |
| Portfolio optimization with $L_1$ leverage, turnover, or exact penalties | `solve.nonsmooth_ravine(obj, w0)` | Limited-memory space dilation handles sharp $|w_i|$ and exact-penalty kinks without interior-point barrier tuning. |

## Covariance and precision cleaning: `"reciprocal"` vs `"zeta"`

Given a sample covariance $C = \frac{1}{T} R^\mathsf{T} R$ at aspect ratio $q = N / T$, `rmt.clean_covariance(C, q)` applies rotation-invariant estimation: it keeps the sample eigenvectors $V$ and shrinks the eigenvalues toward their nonlinear Stieltjes deconvolution values $\xi_i$. Because `loo=True` is the default, outlier factor eigenvalues above the Marchenko-Pastur threshold avoid the downward shrinkage that older bulk formulas inflicted on top spikes.

For minimum-variance portfolios, Mahalanobis distances, and Gaussian likelihoods, you want an estimate of the precision matrix $\Sigma^{-1}$ rather than $\Sigma$. Calling `rmt.clean_covariance(C, q, inverse=True)` requires $q < 1$ (for $q \ge 1$ the sample covariance is singular and raises `DomainError`) and offers two estimators via `precision`:

- `precision="reciprocal"` (default): takes the direct leave-one-out, trace-preserving cleaned eigenvalues $\xi_i$, floors them at $\lambda_{\min}(C)$, and sets $\zeta_i = 1 / \xi_i$. On spiked and multi-level Wishart models with moderate to high aspect ratio ($q \gtrsim 0.5$), `"reciprocal"` achieves substantially lower error against the oracle $u_i^\mathsf{T} \Sigma^{-1} u_i$ (for instance, MSE $0.021$ vs $0.053$ at $N/T = 200/400$, and $0.046$ vs $2.45$ near the singular wall $N/T = 300/330$).
- `precision="zeta"`: evaluates the analytical Stieltjes precision formula $\zeta_i = (1 - q + 2 q \lambda_i \operatorname{Re} g(\lambda_i - i\eta)) / \lambda_i$, floored at $1/\lambda_{\max}(C)$ and never trace-renormalized (passing `preserve_trace=True` with `"zeta"` raises `InvalidArgument`). `"zeta"` is slightly more accurate only at small aspect ratios ($q \lesssim 0.25$), where inverting $\xi_i$ incurs a mild downward Jensen bias; as $q$ approaches $1$, finite-$\eta$ smoothing near the lower bulk edge degrades `"zeta"`.

Both estimators beat the naive sample inverse $1/\lambda_i$ by one to two orders of magnitude in mean squared error.

## Multi-regime covariances, streaming panels, and factor alignment

When you estimate covariances across multiple volatility regimes, horizons, or autocovariance lags, `algebra.joint_diag(cov_stack)` searches for a single orthogonal basis $U$ that approximately diagonalizes the entire stack. If the matrices genuinely share factors up to idiosyncratic noise, `off_F` is small and `stalled` is `False`; if factor structure shifts across regimes so the matrices refuse to commute, the Shiryaev-Roberts change detector sets `stalled=True` rather than failing silently, and `certificate` verifies orthogonality and first-order Jacobi stationarity.

For wide panels or tick-by-tick streams that do not fit in RAM at once, pass an iterator of column blocks to `algebra.streaming_svd(blocks, rank=k, oversample=10)`. Each block is folded in via two-pass Gram-Schmidt and a small core SVD, returning `basis`, `singular_values`, and `truncation_error_bound` (a triangle-inequality upper bound on the discarded Frobenius energy). Rolling-window bases suffer arbitrary orthogonal rotations and sign flips from day to day; `algebra.procrustes(U_today, U_yesterday)` removes that gauge freedom in one compact SVD.

## Exact-penalty and $L_1$ portfolio ravines

Adding a gross-leverage penalty $\gamma \|w\|_1$, a proportional transaction cost $\sum_i c_i |w_i - w_{i,0}|$, or an exact Eremin-Zangwill penalty $\kappa |\mathbf{1}^\mathsf{T} w - 1|$ creates steep piecewise-linear kinks. Quasi-Newton solvers built for smooth objectives stall when subgradients flip sign across the constraint hyperplane. `solve.nonsmooth_ravine` learns the local ravine geometry in limited memory and drives $w$ directly along the intersection of active kinks.

## Runnable example

```python
import numpy as np
from resona import rmt, algebra, solve

rng = np.random.default_rng(7)

# 1. Sample covariance and precision cleaning at aspect ratio q = N/T = 0.30
T, N = 400, 120
q = N / T
factors = np.ones(N)
factors[:3] = [18.0, 10.0, 5.0]
R = rng.standard_normal((T, N)) * np.sqrt(factors)
C_sample = (R.T @ R) / T

sp = rmt.spikes(R)
c_cov = rmt.clean_covariance(C_sample, q)
c_rec = rmt.clean_covariance(C_sample, q, inverse=True, precision="reciprocal")
c_zeta = rmt.clean_covariance(C_sample, q, inverse=True, precision="zeta")
Sigma_inv = np.diag(1.0 / factors)
print(f"spikes={sp.spikes}, precision Fro error: raw={np.linalg.norm(np.linalg.inv(C_sample) - Sigma_inv):.2f}, "
      f"reciprocal={np.linalg.norm(c_rec.matrix - Sigma_inv):.2f}, zeta={np.linalg.norm(c_zeta.matrix - Sigma_inv):.2f}")

# 2. Joint diagonalization of regime covariances and streaming factor alignment
Q0, _ = np.linalg.qr(rng.standard_normal((16, 16)))
stack = np.stack([Q0 @ np.diag(rng.uniform(0.5, 4.0, 16)) @ Q0.T + 0.01 * np.eye(16) for _ in range(3)])
jd = algebra.joint_diag(stack)
st = algebra.streaming_svd([R[i:i + 100].T for i in range(0, T, 100)], rank=3, oversample=8)
U_ref, _, _ = np.linalg.svd(R.T, full_matrices=False)
proc = algebra.procrustes(st.basis, U_ref[:, :3])
print(f"joint_diag: off_F={jd.off_F:.2e}, cert={jd.certificate.accept}; streaming align residual={proc.residual:.2e}")

# 3. Minimum-variance portfolio with L1 gross-exposure penalty and exact budget constraint sum(w) = 1
C_clean = c_cov.matrix
def minvar_l1(w):
    diff = float(np.sum(w) - 1.0)
    Cw = C_clean @ w
    return (0.5 * float(w @ Cw) + 0.02 * float(np.sum(np.abs(w))) + 50.0 * abs(diff),
            Cw + 0.02 * np.sign(w) + 50.0 * np.sign(diff) * np.ones_like(w))

rav = solve.nonsmooth_ravine(minvar_l1, np.full(N, 1.0 / N), max_iter=300)
print(f"ravine portfolio: sum(w)={rav.x.sum():.6f}, gross_L1={np.abs(rav.x).sum():.4f}, f={rav.f:.5f}")
```

```
spikes=3, precision Fro error: raw=11.23, reciprocal=1.17, zeta=1.87
joint_diag: off_F=1.26e-14, cert=True; streaming align residual=5.41e-02
ravine portfolio: sum(w)=1.000000, gross_L1=1.0000, f=0.02427
```

## Further reading and examples

- Worked scripts: [`covariance_cleaning.py`](../../examples/covariance_cleaning.py), [`precision_matrix_cleaning.py`](../../examples/precision_matrix_cleaning.py), [`spike_detection.py`](../../examples/spike_detection.py), [`certified_logdet.py`](../../examples/certified_logdet.py), [`nonsmooth_ravine_eremin.py`](../../examples/nonsmooth_ravine_eremin.py), and [`showcase.py`](../../examples/showcase.py) (act 9).
- Subsystem guides: [reading-spectra](../reading-spectra.md), [composing-operators](../composing-operators.md), and [precision-and-defects](../precision-and-defects.md).

# Machine learning and deep learning

Neural network Hessians, empirical Fisher matrices, and Gaussian process kernels routinely have dimension $d$ in the hundreds of thousands or millions, where forming or factoring the matrix is out of reach. Automatic differentiation still gives you exact matrix-vector products (`v -> H @ v` or `v -> K @ v`) in linear memory. That callable is the direct input to `resona.operator`, while `algebra`, `rmt`, `dynamics`, and `solve` handle noisy weight matrices, optimizer trajectories, and nonsmooth objectives.

## Common tasks at a glance

| Task | Entry point | Practical notes |
|---|---|---|
| Sharpness $\lambda_{\max}(H)$ and negative curvature from HVPs | `operator.probe(hvp, d).extreme()` | Returns `(lambda_min, lambda_max)` via stochastic Lanczos quadrature; check `krylov_cert.hidden_spike_alert` when outliers are sparse. |
| Loss landscape spectral density | `operator.probe(hvp, d).density(xs)` | Negative support indicates saddle directions; isolated mass at the upper edge reveals sharp directions. |
| GP or Laplace marginal log-determinant | `operator.probe(K_mv, N, deflate=64).trace(np.log, with_err=True)` | `deflate=K` splits off the top $K$ Ritz pairs as exact atoms (Hutch++ style), collapsing variance on spiked kernels and NTKs. |
| Differentiable spectral regularizer $\partial_\theta \operatorname{Tr} f(H(\theta))$ | `operator.grad_trace(hvp, dhvps, fprime, d)` | Reuses the same probe vectors across parameter directional derivatives; wrap inside a custom autograd function. |
| Denoised polar update (Muon-style orthogonalized step) | `algebra.polar(G, denoise="optshrink", solver="randomized")` | Batched `(..., m, n)` zero-copy GPU execution; returns `factor`, eigen-witness `(V, s)`, shrinkage `weights`, and a Freivalds `certificate`. |
| Signal rank and optimal singular-value shrinkage | `rmt.spikes(X)` / `rmt.shrink_singular(X, method="optshrink")` | Separates low-rank signal directions above the Marchenko-Pastur bulk edge from finite-sample gradient or activation noise. |
| Second-order nonlinear feature discovery | `rmt.conditional_covariance_spikes(X, y)` | Sliced average variance estimation with permutation thresholding; catches quadratic interactions ($y = x_1^2$, $x_1 x_2$) invisible to linear correlation. |
| Non-commuting update or gate ordering | `algebra.cross_similarity(seq, whiten=False)` | Measures the second-order Baker-Campbell-Hausdorff commutator coefficient of a data-shuffling or operator-splitting schedule. |
| Optimizer convergence rate and fixed point from weights | `dynamics.koopman(W_traj, affine=True)` | Fits $w_{t+1} = K w_t + c$ on increments so a non-zero optimum $w^*$ does not create a unit-eigenvalue artifact; reports exact Schur-Cohn stability. |
| Stiff nonsmooth exact-penalty or minimax objectives | `solve.nonsmooth_ravine(func, x0, verify_quasidiff=True)` | Limited-memory Shor space dilation ($O(\text{memory\_rank} \cdot d)$ floats) with optional Demyanov-Rubinov stationarity refutation on Clarke saddles. |

## Matrix-free curvature, log-determinants, and spectral gradients

Kernel matrices, empirical NTKs, and Gauss-Newton blocks almost always consist of a small number of large outlier eigenvalues above a decaying tail. Plain stochastic trace estimation wastes most of its variance budget re-sampling those top outliers. Passing `deflate=K` to `operator.probe` extracts the leading $K$ eigenpairs first, evaluates $f$ on them deterministically, and runs stochastic Lanczos quadrature only on the deflated bulk.

When `certify=True` (the default for operators with an accessible matvec), `spec.krylov_cert` records the Frobenius-Paige Lanczos residual, basis orthogonality loss, and a Kaniel-Paige-Saad `hidden_spike_alert` flag warning if probe count and `krylov_dim` are too small to rule out an unseen outlier 1% beyond the Ritz hull.

When you want to backpropagate through a spectral penalty such as $\operatorname{Tr} \log(H(\theta) + \lambda I)$ or $\operatorname{Tr}(H(\theta)^2)$, call `operator.grad_trace(hvp, dhvps, fprime, d)` with $f'$ rather than differentiating through Lanczos steps. Sharing one set of probe vectors across `dhvps` keeps gradient estimates consistent across coordinates.

## Batched GPU polar updates and singular-value denoising

Orthogonalized momentum updates map a noisy gradient matrix $G$ to its polar factor $U V^\mathsf{H}$. When mini-batch noise inflates small singular values, an exact polar factor amplifies pure noise directions to unit singular value. `algebra.polar` suppresses those directions before forming the factor:

- `denoise="optshrink"` with `solver="randomized"` sketches the range in `rank` (or automatic spike count plus buffer) columns using `power_iterations` two-pass Gram-Schmidt steps, estimates bulk noise from the residual Frobenius energy, and applies Marchenko-Pastur D-transform weights.
- `denoise="bulk_filter"` with `solver="polynomial"` zeroes modes below the Marchenko-Pastur edge and iterates an odd Newton-Schulz polynomial so dropped modes remain zero.
- Batched PyTorch CUDA or CuPy tensors `(..., m, n)` run in their native namespace and stay on their device without host copies (`asarray` is zero-copy, and PyTorch lazy conjugate views are materialized on return so DLPack or `.numpy()` calls never trip).
- Every `PolarResult` carries the right singular witness `(V, s)` and a `FreivaldsCertificate` (`k = 30` Gaussian projections checking $s \ge -\tau$, $V^\mathsf{H} V = I$, and $\hat{X}(V r) = \hat{U}(V(s \odot r))$), catching silent sign flips or numerical rank collapse in $O(m n k)$ operations.

## Nonlinear feature screening, trajectories, and nonsmooth ravines

Before fitting a heavy model on tabular or latent representations, `rmt.spikes(X)` gives the Marchenko-Pastur signal count on $X$ itself, while `rmt.conditional_covariance_spikes(X, y)` whitens $X$, slices $y$ into quantiles, and tests whether $\operatorname{Cov}(z \mid y)$ departs from the identity against a permutation null. Directions where $y$ modulates variance rather than mean (symmetric thresholds, XOR-like products, volatility) stand out cleanly above `save.threshold`.

During training, stacking weight checkpoints column-wise into `W_traj` of shape `(d, T)` and calling `dynamics.koopman(W_traj, affine=True)` separates the contraction operator $K$ from the stationary offset $(I - K)w^*$. Plain DMD (`affine=False`) folds $w^* \ne 0$ into the operator and often reports a spurious multiplier near 1.0; the affine fit recovers the true slowest-mode contraction radius and checks discrete stability via an exact rational Schur-Cohn test when the reduced rank is at most 24.

When your objective has sharp kinks (exact $L_1$ constraint penalties, hinge losses, piecewise-linear minimax envelopes) where Adam and L-BFGS oscillate across ravine walls, `solve.nonsmooth_ravine` dilates space along successive subgradient differences in `O(memory_rank * d)` memory. Passing `verify_quasidiff=True` checks Demyanov-Rubinov stationarity at termination so the solver escapes non-minimal Clarke points (such as $|u_1^\top x| - |u_2^\top x|$ at the origin) along a certified descent witness.

## Runnable example

```python
import numpy as np
from resona import operator, rmt, algebra, dynamics

rng = np.random.default_rng(7)

# 1. Spiked GP kernel log-determinant from matvecs alone (deflate=8 removes top spikes from SLQ variance)
N = 200
pts = rng.standard_normal((N, 5))
d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
K = np.exp(-0.5 * d2 / 1.5 ** 2) + 0.2 * np.eye(N)
spec = operator.probe(lambda v: K @ v, N, krylov_dim=40, probes=8, deflate=8)
est_ld, err_ld = spec.trace(np.log, with_err=True)
print(f"logdet: {est_ld:.2f} +/- {err_ld:.2f} (exact {np.linalg.slogdet(K)[1]:.2f}), certified={spec.krylov_cert.certified}")

# 2. Batched randomized OptShrink polar update with Freivalds witness certificate
U0, _ = np.linalg.qr(rng.standard_normal((120, 4)))
V0, _ = np.linalg.qr(rng.standard_normal((80, 4)))
G_batch = np.stack([(U0 * [8.0, 6.0, 4.0, 3.0]) @ V0.T + 0.15 * rng.standard_normal((120, 80)) for _ in range(3)])
pol = algebra.polar(G_batch, denoise="optshrink", solver="randomized", rank=8)
print(f"polar: shape={pol.factor.shape}, ranks={pol.rank.tolist()}, witness_accept={pol.certificate.accept}")

# 3. Second-order nonlinear feature discovery (y = x0^2 - x1^2 has zero linear correlation with X)
X = rng.standard_normal((600, 12))
y = X[:, 0] ** 2 - X[:, 1] ** 2 + 0.1 * rng.standard_normal(600)
save = rmt.conditional_covariance_spikes(X, y, seed=0)
print(f"cond_cov spikes={save.spikes}, top_eigs={np.round(save.eigenvalues[:3], 2).tolist()} (threshold {save.threshold:.2f})")

# 4. Affine Koopman convergence rate from an optimizer trajectory toward w* != 0
H_diag = np.linspace(0.05, 0.8, 20)
w_star = rng.standard_normal(20)
w = np.zeros(20)
traj = [w]
for _ in range(35):
    w = w - 0.8 * H_diag * (w - w_star)
    traj.append(w)
kp = dynamics.koopman(np.column_stack(traj), affine=True)
print(f"koopman: radius={kp.spectral_radius:.4f} (true {1 - 0.8 * 0.05:.4f}), schur_stable={kp.schur_stable}")
```

```
logdet: -167.85 +/- 6.77 (exact -165.53), certified=True
polar: shape=(3, 120, 80), ranks=[4, 4, 4], witness_accept=True
cond_cov spikes=2, top_eigs=[1.63, 1.38, 0.3] (threshold 0.36)
koopman: radius=0.9600 (true 0.9600), schur_stable=True
```

## Further reading and examples

- Worked scripts: [`showcase.py`](../../examples/showcase.py) (acts 2, 6, 9, 13), [`killer_tasks.py`](../../examples/killer_tasks.py), [`nonsmooth_ravine_eremin.py`](../../examples/nonsmooth_ravine_eremin.py), [`data/hessian_spectrum.py`](../../examples/data/hessian_spectrum.py), and [`data/effective_dof.py`](../../examples/data/effective_dof.py).
- Subsystem guides: [reading-spectra](../reading-spectra.md), [lifting-nonlinear](../lifting-nonlinear.md), and [precision-and-defects](../precision-and-defects.md).

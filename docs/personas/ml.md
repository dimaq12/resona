# resona for ML people

Your Hessian is d×d with d in the millions, but you can compute Hessian-vector
products (autograd gives them for free).  That is exactly resona's input.

Your first tasks:

| task | call |
|---|---|
| sharpness λ_max(H) from HVPs | `resona.of(hvp, d).extreme()[1]` |
| total curvature Tr H, with an error bar | `s.moment(1, with_err=True)` |
| Hessian eigenvalue DENSITY (the loss landscape's shape) | `s.density(xs)` — negative mass = saddles, outliers = sharp directions |
| GP / Laplace marginal-likelihood log-det | `resona.of(Kmv, N, deflate=64).trace("log")` |
| effective dimensionality of a representation | `resona.of(cov_mv, d).effective_rank(with_err=True)` |
| TRAIN against a spectral regularizer (∂/∂θ Tr f(H(θ))) | `resona.grad_trace(hvp, dhvps, fprime, d)` — same probes across all parameters; wrap in `torch.autograd.Function` |

New in 4.0:

| task | call |
|---|---|
| fixed point of an optimizer from its trajectory alone | `mv, rmv, r, predict = resona.lift.koopman(W_traj, affine=True)`; `predict(np.inf)` — GD on a d = 40 quadratic (κ = 20): w* to 9.5e-6; plain DMD reports a spurious \|λ\| = 1.009 |
| effective rank of a (non-symmetric) operator from p matvecs | `resona.cost.mp_rank(A, probes=128)` — 1.5% at p = 128, 17% at p = 32 |
| second-order eigenvalue response ∂²λ/∂θ∂θ' | `resona.wkernel.hessian(λ, V, Bs)` — from the full eigenbasis you already have, zero extra eigensolves; needs simple λ_i |

Notes that save you a day: `deflate=K` is Hutch++ — on spiked spectra
(kernels, covariances, NTKs are all spiked) it collapses the estimator
variance by orders of magnitude for K extra Lanczos vectors.  The default
read path runs on GPU transparently: hand resona a matvec that takes/returns
torch CUDA tensors and the harvest stays on device, bit-identical reads
(`deflate`/`engine="kpm"` are CPU-side today and say so if asked).

Worked examples: [`v4_showcase.py`](../../examples/v4_showcase.py) (acts 2, 9, 10),
[`killer_tasks.py`](../../examples/killer_tasks.py) (tasks
1–2: GP log-det, Hessian sharpness),
[`image_anomaly.py`](../../examples/image_anomaly.py) (graph-Laplacian
filtering).  Guides: [reading-spectra](../reading-spectra.md),
[measuring-difficulty](../measuring-difficulty.md).

# Dynamical systems, PDEs, and reduced-order modeling

Time-stepping solvers, fluid simulations, and sensor arrays hand you snapshot trajectories rather than explicit linearized operators. Standard modal decompositions struggle in three common regimes: sensor noise biases Dynamic Mode Decomposition eigenvalues inward or outward, travelling waves and sharp fronts defeat fixed linear POD bases, and non-normal advection or shear operators exhibit large transient energy growth even when every eigenvalue lies in the stable half-plane. `resona.dynamics` and `resona.defect` address each of these directly.

## Common tasks at a glance

| Task | Entry point | Practical notes |
|---|---|---|
| Koopman / DMD operator with stability certificate | `dynamics.koopman(snapshots, dt=..., affine=True, denoise=...)` | Returns `multipliers`, `rates`, `spectral_radius`, exact rational `schur_stable` (for reduced rank $\le 24$), and a Freivalds `certificate`. |
| Reduced-order model for transport and travelling waves | `dynamics.reduced_order_model(U, rank=2)` | Modulus-phase ("shadow") decomposition; captures translating solitons and fronts in 2 modes where linear POD needs dozens. |
| Carleman linearization of polynomial ODEs and logic | `dynamics.carleman(coeffs, order)` / `dynamics.carleman_generating_function(p, n, func)` | Builds the finite-section linear generator on monomials $x^k$ for scalar polynomial flows or exact finite-field maps over $\mathrm{GF}(p)$. |
| Eigenvalue sensitivity and continuation across crossings | `dynamics.response_kernel(A0, Bs, targets)` / `dynamics.track_branches(A0, Bs, path, hermitian=...)` | Tracks physical modes across avoided crossings by eigenvector overlap (Hermitian) or biorthogonal continuation (`hermitian=False`). |
| Discretization defect and Richardson extrapolation | `defect.discretization_defect(P_n, P_2n)` / `defect.richardson_extrapolate(P_n, P_2n, p=1)` | Extracts $D_n = P_n - P_{2n}$ both to cancel leading $O(n^{-p})$ solver error and to read generator dispersion (`defect.dispersion_phase`). |
| Non-normal transient growth and pseudospectral bloom | `defect.pseudospectral_radius(A, eps, z0)` / `defect.normality_defect(A)` | Measures how far $\Lambda_\varepsilon(A)$ protrudes into the unstable half-plane ($\varepsilon^{1/q}$ near defective blocks); pair with `operator.probe(A, hermitian=False).abscissa()`. |

## Denoised Koopman operators and honest noise limits

Given a `(n_features, n_times)` snapshot array, `dynamics.koopman` fits a reduced propagator $M$ in the leading singular subspace of $X_0$. Two switches matter in practice:

- `affine=True` (the default) fits $x_{t+1} = K x_t + c$ on time increments so a non-zero equilibrium or steady-state mean cancels out instead of producing an artificial multiplier at $\lambda = 1$.
- `denoise=True` (alias for `"optshrink"`, or `"gavish_donoho"`) replaces the raw singular values of $X_0$ by their Marchenko-Pastur shrinkage weights (with the inverse weight floored at $1/2$ so marginal modes near the bulk edge do not explode). Keep one caveat in mind: in wide, heavy-noise records where measurement noise is comparable to the signal increment (for example, when combining `affine=True` differencing with small time steps and noisy sensors), dividing by shrunk weights can over-correct attenuation and push stable multipliers outside the unit circle. In that regime, plain rank truncation (`denoise=False, rank=r_mp`) is more reliable, and `kp.schur_stable` immediately flags whether $M$ stays inside the unit disc.

Every `KoopmanResult` carries a `certificate` checking basis orthonormality and normal-equation residuals on random projections alongside the Schur-Cohn stability verdict (`kp.certificate.schur_exact` tells you when the stability check ran in exact rational arithmetic).

## Transport-dominated PDEs, Carleman lifts, and branch continuation

Linear subspace methods (POD / SVD) represent a translating pulse of width $w$ poorly because shifted copies of a narrow wave are nearly orthogonal; rank-2 POD routinely leaves 75% to 90% relative error. `dynamics.reduced_order_model(U, rank=2)` separates complex modulus and unwrapped spatial phase before reducing, reconstructing smooth translating waves to near machine precision and forecasting out of sample via `predict_at(t)`. On purely diffusive fields without coherent transport, it offers no advantage and ties with standard POD.

For low-dimensional nonlinear ODEs $\dot{x} = \sum_k c_k x^k$, `dynamics.carleman(coeffs, order)` assembles the truncated linear matrix acting on $(1, x, x^2, \dots, x^{\text{order}})$ so short-time evolution reduces to `operator.apply` with `np.exp`. When you sweep parameters in $A(\lambda) = A_0 + \sum_j \lambda_j B_j$, sorting eigenvalues by magnitude swaps branch labels at every avoided crossing; `dynamics.track_branches` matches consecutive eigenspaces (and at an avoided-crossing apex where first-order slopes $W_{ij} = \partial \lambda_i / \partial \lambda_j$ vanish, `dynamics.spectral_hessian` recovers the exact curvature $\mp 1/\Delta$).

## Reading solver defects and non-normal transient growth

Running an existing PDE integrator at $n$ steps and $2n$ steps yields the defect $D_n = P_n - P_{2n}$ (`defect.discretization_defect`). Beyond standard order-$p$ cancellation via `defect.richardson_extrapolate(P_n, P_2n, p)`, the defect of backward Euler satisfies $D_n \approx \frac{t^2}{4n} A^2 e^{-t A} u_0$: `defect.generator_symbol` and `defect.dispersion_phase` read damping rates and signed wave speeds directly from black-box solver outputs without access to the internal Jacobian.

Finally, before trusting linear modal decay rates on shear flows, convection-diffusion operators, or non-reciprocal networks, check `defect.normality_defect(A)` and `defect.pseudospectral_radius(A, eps, z0)`. When $\|A A^* - A^* A\|_F$ is large, eigenvalues in the left half-plane still permit transient amplification $\|e^{t A}\| \gg 1$ whenever the $\varepsilon$-pseudospectrum crosses the imaginary axis; `operator.probe(A, hermitian=False).abscissa()` bounds the initial growth rate $\left.\frac{d}{dt}\|e^{tA}\|\right|_{t=0^+}$ from below using matvecs alone.

## Runnable example

```python
import numpy as np
from resona import dynamics, defect

rng = np.random.default_rng(4)

# 1. Modulus-phase reduced-order model on a travelling pulse vs rank-2 POD
nx, nt = 128, 80
x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
pulse = lambda t: 1.0 / np.cosh(np.angle(np.exp(1j * (x - 0.04 * t - 1.0))) / 0.2) ** 2
U = np.column_stack([pulse(t) for t in range(nt)])
rec, forecast = dynamics.reduced_order_model(U, rank=2)
u, s, vt = np.linalg.svd(U, full_matrices=False)
pod2 = (u[:, :2] * s[:2]) @ vt[:2]
print(f"rank-2 error: reduced_order_model={np.linalg.norm(rec - U) / np.linalg.norm(U):.1e}, "
      f"POD={np.linalg.norm(pod2 - U) / np.linalg.norm(U):.1%}, "
      f"forecast(+20)={np.linalg.norm(forecast(nt + 20) - pulse(nt + 20)) / np.linalg.norm(pulse(nt + 20)):.1e}")

# 2. Denoised Koopman operator on a noisy damped oscillator embedded in 40 sensors
theta = 0.35
K2 = 0.96 * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
C_lift, _ = np.linalg.qr(rng.standard_normal((40, 2)))
z = np.array([2.0, 0.0]); states = [z]
for _ in range(100):
    z = K2 @ z; states.append(z)
Y = C_lift @ np.column_stack(states) + 0.02 * rng.standard_normal((40, 101))
kp = dynamics.koopman(Y, affine=False, denoise=True)
print(f"koopman: rank={kp.rank}, rho={kp.spectral_radius:.4f} (true 0.9600), schur_stable={kp.schur_stable}, cert={kp.certificate.accept}")

# 3. Branch tracking across an avoided crossing + Carleman + defect & pseudospectral radius
A0 = np.diag([-1.0, 1.0])
B1 = np.diag([1.0, -1.0]); B2 = np.array([[0.0, 0.05], [0.05, 0.0]])
path = np.column_stack([np.linspace(0.0, 2.0, 21), np.ones(21)])
branches, _ = dynamics.track_branches(A0, [B1, B2], path)
M_carl = dynamics.carleman([0.0, -1.0, 0.2], order=4)
lam = 1.5; T_end = 1.0
P_n, P_2n = np.array([1.0 / (1.0 + (T_end / 100) * lam) ** 100]), np.array([1.0 / (1.0 + (T_end / 200) * lam) ** 200])
D_n = defect.discretization_defect(P_n, P_2n)
P_ext = defect.richardson_extrapolate(P_n, P_2n, p=1)
J3 = np.diag([-0.2, -0.2, -0.2]) + np.diag([2.0, 2.0], 1)
print(f"branch_0: {branches[0, 0]:+.3f} -> {branches[-1, 0]:+.3f}, carleman={M_carl.shape}, "
      f"BE_defect={D_n[0]:.2e}, richardson_err={abs(P_ext[0] - np.exp(-lam * T_end)):.2e}, "
      f"pseudospec_r={defect.pseudospectral_radius(J3, 1e-3, z0=-0.2):.3f}")
```

```
rank-2 error: reduced_order_model=4.2e-08, POD=80.5%, forecast(+20)=5.8e-08
koopman: rank=3, rho=0.9606 (true 0.9600), schur_stable=True, cert=True
branch_0: -1.001 -> +0.920, carleman=(5, 5), BE_defect=1.25e-03, richardson_err=5.45e-06, pseudospec_r=0.159
```

## Further reading and examples

- Worked scripts: [`showcase.py`](../../examples/showcase.py) (acts 1, 2, 7, 10), [`nonlinear_pde.py`](../../examples/nonlinear_pde.py), [`defect_spectroscopy.py`](../../examples/defect_spectroscopy.py), [`science/koopman_dynamics.py`](../../examples/science/koopman_dynamics.py), [`science/lorenz_control.py`](../../examples/science/lorenz_control.py), and [`spectral_phenomena/spectrum_that_lies.py`](../../examples/spectral_phenomena/spectrum_that_lies.py).
- Subsystem guides: [lifting-nonlinear](../lifting-nonlinear.md), [solving-and-evolving](../solving-and-evolving.md), and [precision-and-defects](../precision-and-defects.md).

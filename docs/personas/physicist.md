# Condensed matter, quantum, and statistical physics

Many-body Hilbert spaces reach dimension $2^L$ long before dense diagonalization runs out of RAM ($L \approx 14$ for full `eigh`), and tight-binding lattices in three dimensions easily reach millions of sites. Every core routine in `resona.operator` and `resona.dynamics` works directly from a sparse matrix or a matrix-vector callable `v -> H @ v`, never assembling dense blocks. Alongside matrix-free spectroscopy, `free` and `rmt` provide disorder-averaged spectral densities, exact gap-closing caustics, level-spacing universality diagnostics, and non-Hermitian open-system tools.

## Common tasks at a glance

| Task | Entry point | Practical notes |
|---|---|---|
| Bulk density of states (KPM or SLQ) | `operator.probe(H_mv, D, engine="kpm").density(xs)` | Kernel polynomial method (`engine="kpm"`) suppresses Gibbs ringing via Jackson damping; default `"lanczos"` excels on smooth traces and moments. |
| Low-temperature partition function $Z(\beta)$ and energy | `operator.probe(lambda v: -(H @ v), D, deflate=24).trace(...)` | `deflate=K` extracts the top $K$ Ritz pairs as exact atoms; probing $-H$ makes the $K$ lowest energy levels exact while random probes cover the thermal bulk. |
| Real-time state evolution $e^{-i H t} \psi$ | `operator.apply(H_mv, lambda e: np.exp(-1j * t * e), psi)` | Hermitian Lanczos preserves complex scalar functions $f(H)$ to machine precision; pass `hermitian=False` only when $H \ne H^\dagger$. |
| Site-resolved LDOS and Anderson localization | `operator.local_density(H_mv, sites, xs, eta=0.01, typical=True)` | `typical=False` computes the arithmetic mean LDOS; `typical=True` computes the geometric mean $\rho_{\text{typ}}$, whose ratio $\rho_{\text{typ}} / \rho_{\text{mean}}$ drops across the localization transition. |
| Finite-temperature observables and dynamical structure factor $S(\omega)$ | `operator.thermal_expectation(H_mv, O_mv, beta, D)` / `dynamics.thermal_correlator(H_mv, O_mv, beta, ts, D)` | Evaluates $\langle O \rangle_\beta$ and $C(t) = \langle O(t) O \rangle_\beta$ via canonical quantum typicality states $e^{-\beta H / 2} |r\rangle$. |
| Disorder-averaged DOS without disorder realizations | `free.averaged_density(spec, sigma, xs)` | Solves the Pastur subordination fixed point $g(z) = G_H(z - \sigma^2 g(z))$ for $H + \sigma \cdot \text{GOE}$ in a single deterministic pass. |
| Exact gap-closing caustic under free semicircular flow | `free.caustic_time(spec)` | Safeguarded Newton plus extended-precision Biane evaluation of $t_c$ where bands of $\mu_H \boxplus \text{semicircle}(t)$ first merge. |
| Integrability vs quantum chaos | `rmt.level_spacing_ratio(eigs)` / `rmt.classify_ensemble(eigs)` / `dynamics.conserved_quantities(H, basis)` | Distinguishes Poisson ($\langle r \rangle \approx 0.386$) from GOE/GUE/GSE ($\beta = 1, 2, 4$; reference spectra via `rmt.dyson_ensemble`) and searches blindly for commuting local charges. |
| Non-Hermitian open systems and exceptional points | `operator.probe(L_mv, D, hermitian=False)` / `free.brown_measure(L)` / `dynamics.exceptional_point(A0, Bs, bracket, pair)` | Certified Arnoldi Ritz values, complex-plane Brown measure via Hermitization $(1/2\pi)\Delta_z \log|\det(L - zI)|$, and phase-rigidity coalescence tracking. |

## Density of states, disorder averaging, and Burgers caustics

For smooth spectral traces ($\operatorname{Tr} e^{-\beta H}$, moment hierarchies, entanglement entropies), `operator.probe(H_mv, D)` defaults to stochastic Lanczos quadrature (`engine="lanczos"`). When you want a resolved curve $\rho(E)$ with sharp van Hove singularities or band edges, pass `engine="kpm"` to switch to Jackson-damped Chebyshev moments.

If your clean Hamiltonian $H_0$ is perturbed by mean-field or random-matrix disorder $\sigma W$ in the free-probability regime, you do not need to average over dozens of disorder realizations: pass the clean spectrum `spec` to `free.averaged_density(spec, sigma, xs)` to evaluate $\mu_{H_0} \boxplus \text{semicircle}(\sigma^2)$ directly through Pastur subordination. To find the critical disorder variance $t_c = \sigma_c^2$ at which an insulating gap closes, call `free.caustic_time(spec)` on a discrete or two-band `Spectrum` rather than scanning a density grid (`free.shock_time` measures empirical 2% midpoint fill on a grid, whereas `caustic_time` solves $\sum_i w_i / (u^* - \lambda_i)^3 = 0$ inside each open gap to machine precision; note that on a finite-size sample of a continuous band, `caustic_time` will see the $O(1/N)$ finite-size level spacings unless given the band measure).

## Typicality thermodynamics, symmetry sectors, and open quantum dynamics

`operator.thermal_expectation` and `dynamics.thermal_correlator` build unnormalized thermal states $|\psi_\beta\rangle = e^{-\beta H / 2} |r\rangle$ from Gaussian probe vectors $|r\rangle$ via Lanczos `apply`, giving unbiased trace ratios at Hilbert-space sizes ($D \sim 10^5$ to $10^6$) far beyond exact diagonalization. Because trace variance grows at low temperature ($\beta \gg 1$) when a few low-lying states dominate $e^{-\beta H}$, probing $-H$ with `deflate=K` splits off the $K$ lowest eigenstates exactly before running stochastic probes on the excited bulk.

When testing integrability with `rmt.level_spacing_ratio` or `rmt.classify_ensemble`, always project $H$ into a single symmetry sector (fixed total magnetization, momentum, and parity) first. Superposing independent GOE blocks destroys level repulsion and makes a chaotic Hamiltonian look artificially Poissonian. Pair level statistics with `dynamics.conserved_quantities(H, candidate_basis)`, which returns singular values of the commutator map $[H, \cdot]$ over a local operator basis so genuine conserved charges stand out at zero commutator norm.

For Lindbladians and PT-symmetric Hamiltonians, eigenvalues of a non-normal generator can shift violently under tiny perturbations. `operator.probe(A, hermitian=False).certify(tol)` filters out Arnoldi numerical-range ghosts at zero extra matvecs, `free.brown_measure` computes the stable two-dimensional spectral density via matrix-free Hermitization (pass `rmatvec` when `A` is a callable), and `dynamics.exceptional_point` locates branch-point coalescences by minimizing biorthogonal phase rigidity $|u^\dagger v| / (\|u\|\|v\|)$.

## Runnable example

```python
import numpy as np
from resona import operator, free, rmt, dynamics

# 1. Rice-Mele chain: KPM DOS, Pastur disorder-averaged DOS, and exact two-level Burgers caustic
N = 120
hop = np.where(np.arange(N - 1) % 2 == 0, 1.4, 0.6)
stag = 0.5 * ((-1.0) ** np.arange(N))
H = np.diag(stag) + np.diag(hop, 1) + np.diag(hop, -1)
spec = operator.probe(lambda v: H @ v, N, engine="kpm", krylov_dim=64, probes=8)
xs = np.array([0.0, 1.5])
dos_clean = spec.density(xs, eta=0.02)
dos_dis = free.averaged_density(spec, sigma=1.5, xs=xs)
tc = free.caustic_time(operator.HermitianSpectrum(np.array([-1.0, 1.0]), np.array([0.3, 0.7])))
print(f"DOS at [0.0, 1.5]: clean={np.round(dos_clean, 3).tolist()}, sigma=1.5={np.round(dos_dis, 3).tolist()}; caustic t_c={tc.t_c:.5f}")

# 2. Sublattice polarization <Z>_beta and dynamical correlator C(t) via quantum typicality
Z_op = np.diag((-1.0) ** np.arange(N))
pol_val, pol_err = operator.thermal_expectation(lambda v: H @ v, lambda v: Z_op @ v, beta=1.5, N=N, probes=6, k=36)
corr = dynamics.thermal_correlator(lambda v: H @ v, lambda v: Z_op @ v, beta=1.5, ts=np.array([0.0, 0.5, 1.0]), N=N, probes=4, k=36)
print(f"<Z>_beta={pol_val:+.4f} +/- {pol_err:.4f}, Re C(t)={np.round(corr.real, 3).tolist()}")

# 3. Dyson GUE level statistics and PT-symmetric exceptional point
gue = rmt.dyson_ensemble(beta=2, n=300, seed=3)
cls, _ = rmt.classify_ensemble(gue)
r_mean = rmt.level_spacing_ratio(gue)
A0 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
B_gain = np.array([[1j, 0.0], [0.0, -1j]], dtype=complex)
ep = dynamics.exceptional_point(A0, [B_gain], bracket=(0.2, 1.8), target_pair=(-1.0, 1.0), n_scan=81)
k_ep = ep["k_ep"]
print(f"GUE: <r>={r_mean:.3f}, class={cls}; PT exceptional point k_ep={k_ep:.6f} (exact 1.000000)")
```

```
DOS at [0.0, 1.5]: clean=[0.003, 0.358], sigma=1.5=[0.082, 0.152]; caustic t_c=1.05904
<Z>_beta=-0.2893 +/- 0.0042, Re C(t)=[1.0, -0.104, -0.584]
GUE: <r>=0.610, class=GUE; PT exceptional point k_ep=1.000000 (exact 1.000000)
```

## Further reading and examples

- Worked scripts: [`quantum/heisenberg_thermo.py`](../../examples/quantum/heisenberg_thermo.py), [`quantum/thermal_response.py`](../../examples/quantum/thermal_response.py), [`quantum/integrability_detector.py`](../../examples/quantum/integrability_detector.py), [`quantum/chern_from_noise.py`](../../examples/quantum/chern_from_noise.py), [`anderson_localization.py`](../../examples/anderson_localization.py), and [`showcase.py`](../../examples/showcase.py) (acts 5, 10, 11, 12).
- Full quantum gallery: [examples/quantum/README.md](../../examples/quantum/README.md).
- Subsystem guides: [solving-and-evolving](../solving-and-evolving.md), [reading-spectra](../reading-spectra.md), and [composing-operators](../composing-operators.md).

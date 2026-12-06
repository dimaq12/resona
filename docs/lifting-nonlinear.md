# Lifting Nonlinear Problems to Linear Ones

Many nonlinear evolution laws become linear once you write them in coordinates adapted to their geometry: a polynomial ordinary differential equation (`ODE`) is linear on powers of its state, viscous Burgers flow reduces to the heat equation under the Cole-Hopf map, a translating soliton has linear phase velocity in Fourier space, and any logic circuit over a finite field `GF(p)` expands into an exact finite polynomial.

Once a problem is lifted to a linear propagator, every spectral and Krylov solver in [solving-and-evolving](solving-and-evolving.md) applies directly. This guide covers the linearizing lifts in `resona.dynamics` alongside sequence commutator invariants in `resona.algebra`.

## Affine and denoised Koopman operators: `dynamics.koopman`

Given a `(n_features, n_times)` snapshot trajectory `W`, dynamic mode decomposition (`DMD`) fits a reduced linear propagator `M` on the leading `POD` subspace. Two practical traps break naive `DMD`:

1. **Nonzero equilibrium (`affine=True`, the default):** an iteration converging to `w* != 0` obeys `w_{t+1} = K w_t + c`. Fitting `w_{t+1} ≈ M w_t` conflates the constant offset `c` with an artificial eigenvalue near `1` (or slightly above `1`), falsely reporting instability. Fitting state increments `Δw_{t+1} = K Δw_t` cancels `c` identically.
2. **Observation noise (`denoise=True`):** noisy snapshots bias standard least-squares `DMD` multipliers inside the unit circle. Passing `denoise=True` (or `'optshrink'` / `'gavish_donoho'`) applies singular-value shrinkage before inversion and records `.r_mp`, the Marchenko-Pastur signal rank.

Every `KoopmanResult` carries a self-certificate (`.certificate`) checking basis orthogonality, normal-equation residuals, and an exact rational Schur-Cohn test (`km.schur_stable` and `km.certificate.schur_exact` for real dimension up to `24`) certifying whether all discrete-time multipliers lie strictly inside the unit disk.

```python
import itertools
from functools import reduce
import numpy as np
from resona import operator, algebra, dynamics

rng = np.random.default_rng(9)
d = 30
Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
H = Q @ np.diag(np.geomspace(0.06, 1.0, d)) @ Q.T
w_star = 2.0 * rng.standard_normal(d)
w = np.zeros(d); traj = [w]
for _ in range(50):
    w = w - 0.85 * H @ (w - w_star); traj.append(w)
W_clean = np.column_stack(traj)

km_aff = dynamics.koopman(W_clean, affine=True)
km_plain = dynamics.koopman(W_clean, affine=False)

t_osc = np.arange(80) * 0.1
S_true = np.outer(rng.standard_normal(40), np.cos(t_osc)) + np.outer(rng.standard_normal(40), np.sin(t_osc))
S_noisy = S_true + 0.08 * rng.standard_normal(S_true.shape)
km_den = dynamics.koopman(S_noisy, affine=False, denoise=True)

print(f"affine: radius={km_aff.spectral_radius:.4f}  stable={km_aff.schur_stable}  exact_schur={km_aff.certificate.schur_exact}")
print(f"plain:  radius={km_plain.spectral_radius:.4f}  stable={km_plain.schur_stable}")
print(f"denoised oscillator: r_mp={km_den.r_mp}  rank={km_den.rank}")
```

```text
affine: radius=0.9489  stable=True  exact_schur=True
plain:  radius=1.0194  stable=False
denoised oscillator: r_mp=2  rank=2
```

Notice how `affine=True` recovers the true contraction factor `1 - 0.85 * 0.06 = 0.9490` and certifies Schur stability, whereas `affine=False` hallucinates an unstable multiplier at `1.0194`. Caveat: in wide, heavy-noise datasets where noise approaches signal strength, shrinkage weight inversion can over-correct damping; pass `denoise=False, rank=r_mp` there instead.

## Separating periodic, KAM quasi-periodic, and chaotic orbits: `dynamics.birkhoff_probe`

Along a smooth quasi-periodic KAM torus, an unweighted time average `(1 / T) Σ x_t` converges at `O(1 / T)` because sharp window endpoints leak Fourier energy. `dynamics.birkhoff_probe(trajectory, *, max_period=None, rtol=1e-8)` windows both halves of a trajectory (`n_times >= 256`) with the smooth `C^∞` bump `w(s) = exp(-1 / (s (1 - s)))`, collapsing regular half-window disagreement (`drift_rel`) super-algebraically to machine roundoff while leaving chaotic orbits at `O(T^(-1/2))`. It classifies `'periodic'` (with integer `.period`), `'quasi_periodic'` (with `.rotation_number`), `'chaotic'`, `'undetermined'`, or `'constant'`:

```python
ns_bp = np.arange(512)
qp_sig = np.cos(2.0 * np.pi * ((np.sqrt(5.0) - 1.0) / 2.0) * ns_bp) + 0.3 * np.sin(4.0 * np.pi * ((np.sqrt(5.0) - 1.0) / 2.0) * ns_bp)
per_sig = np.cos(2.0 * np.pi * ns_bp / 5.0)
xl = 0.2; ch_sig = np.empty(512)
for k_bp in range(512):
    xl = 4.0 * xl * (1.0 - xl); ch_sig[k_bp] = xl

r_per = dynamics.birkhoff_probe(per_sig)
r_qp = dynamics.birkhoff_probe(qp_sig)
r_ch = dynamics.birkhoff_probe(ch_sig)
print(f"periodic: class={r_per.orbit_class} period={r_per.period} drift={r_per.drift_rel:.1e}")
print(f"KAM qp:   class={r_qp.orbit_class} rot={r_qp.rotation_number:.6f} drift={r_qp.drift_rel:.1e}")
print(f"logistic: class={r_ch.orbit_class} drift={r_ch.drift_rel:.2e}")
```

```text
periodic: class=periodic period=5 drift=1.6e-11
KAM qp:   class=quasi_periodic rot=0.381966 drift=4.3e-13
logistic: class=chaotic drift=1.45e-01
```

## Transport without mode explosion: `dynamics.reduced_order_model`

Standard `POD` struggles on advection and travelling waves: translating a narrow pulse across a domain excites every spatial Fourier phase, forcing `POD` rank to grow with travel distance. In Fourier modulus and unwrapped phase coordinates, however, a rigid wave has constant modulus and linearly growing phase.

`dynamics.reduced_order_model(snapshots, rank=2)` performs low-rank `SVD` separately on the spatial Fourier modulus and unwrapped phase, returning `(reconstruction, predict_at)` for out-of-sample forecasting:

```python
xg = np.linspace(0, 2 * np.pi, 128, endpoint=False)
wave = lambda t: 1.0 / np.cosh(3.0 * (((xg - 0.05 * t) + np.pi) % (2 * np.pi) - np.pi)) ** 2
U_w = np.column_stack([wave(t) for t in range(80)])

rec, predict_at = dynamics.reduced_order_model(U_w, rank=2)
U_s, s_v, Vt_s = np.linalg.svd(U_w, full_matrices=False)
pod2 = (U_s[:, :2] * s_v[:2]) @ Vt_s[:2]
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)

print(f"rank-2 error: modulus-phase={rel(rec, U_w):.1e}  POD={rel(pod2, U_w):.2f}")
print(f"out-of-sample forecast at t=100: {rel(predict_at(100), wave(100)):.1e}")
```

```text
rank-2 error: modulus-phase=2.9e-10  POD=0.74
out-of-sample forecast at t=100: 5.7e-10
```

Operating limit: temporal phase unwrapping requires the Courant phase shift per snapshot step to stay below `π` (`|k * c * dt| < π`) on every energetic wavenumber `k`. On purely diffusive fields without transport, standard `POD` is already optimal.

## Polynomial ODEs and finite-field logic: `carleman` and `carleman_generating_function`

For a scalar polynomial ODE `dx/dt = Σ c_k x^k`, the infinite monomial tower `z = (1, x, x², ...)` evolves linearly because `d(x^j)/dt = j x^(j-1) dx/dt`. `dynamics.carleman(coeffs, order)` builds the `(order + 1) x (order + 1)` truncated generator `M`. Re-lifting `z` at short steps keeps high monomials small and integrates bounded flows to machine precision via `operator.apply(..., hermitian=False)`.

Over a prime finite field `GF(p)`, Fermat's identity `x^p = x` closes the monomial tower *without* truncation error: every function `f: {0, ..., p-1}^n -> {0, ..., p-1}` has an exact `p^n`-term polynomial lift, returned by `dynamics.carleman_generating_function(p, n, func)` as `(coeffs, evaluator)`.

```python
M_carl = dynamics.carleman([0.0, 1.0, -1.0], order=10)
x_c, dt_c = 0.2, 0.1
for _ in range(15):
    z_c = np.array([x_c ** j for j in range(11)])
    z_c = operator.apply(lambda v: M_carl @ v, lambda l: np.exp(dt_c * l), z_c, k=11, hermitian=False)
    x_c = float(z_c[1].real)
exact_c = 1.0 / (1.0 + (1.0 / 0.2 - 1.0) * np.exp(-1.5))

coeffs_gf, eval_gf = dynamics.carleman_generating_function(3, 2, lambda u: (u[0] + u[1] ** 2) % 3)
errs_gf = sum(eval_gf(u) != (u[0] + u[1] ** 2) % 3 for u in itertools.product(range(3), repeat=2))

print(f"logistic ODE error at t=1.5: {abs(x_c - exact_c):.1e}")
print(f"GF(3)^2 exact lift terms={len(coeffs_gf)}  mismatches={errs_gf}")
```

```text
logistic ODE error at t=1.5: 2.1e-13
GF(3)^2 exact lift terms=9  mismatches=0
```

## Blind symmetry discovery (`conserved_quantities`) and gate schedules (`cross_similarity`)

When does a nonlinear or many-body system admit a structured invariant subspace? `dynamics.conserved_quantities(H, basis)` searches a user-supplied list of candidate operators for linear combinations `Q` that commute with `H` (`[H, Q] = 0`), returning `(charges, commutator_norms)` sorted from most conserved to least.

When you evolve a system by composing non-commuting steps `exp(h A_{s_1}) exp(h A_{s_2}) ...` along a discrete symbol schedule `seq`, the Baker-Campbell-Hausdorff (`BCH`) second-order commutator error is proportional to `K_{ab} [A_a, A_b]`, where `K` is the sequence order matrix computed in one linear scan by `algebra.cross_similarity(seq, whiten=False)`. Replacing an alternating `ABAB...` schedule (`K_{01} != 0`) with the recursive Thue-Morse sequence (`K_{01} = 0`) cancels the entire `O(h²)` commutator defect without changing the gate count.

```python
L_sp = 4
I2, Xp, Yp, Zp = np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])
site = lambda op, i: reduce(np.kron, [op if j == i else I2 for j in range(L_sp)])
H_xx = sum(site(Xp, i) @ site(Xp, i + 1) + site(Yp, i) @ site(Yp, i + 1) for i in range(L_sp - 1)).real
cand = [site(Zp, i) for i in range(L_sp)] + [site(Xp, i) for i in range(L_sp)]
charges, c_norms = dynamics.conserved_quantities(H_xx, cand)

L_seq = 512
abab = np.arange(L_seq) % 2
tm = np.array([bin(i).count("1") % 2 for i in range(L_seq)])
K_ab = algebra.cross_similarity(abab, whiten=False)[0][0, 1]
K_tm = algebra.cross_similarity(tm, whiten=False)[0][0, 1]

print("lowest 3 commutator norms on XX chain:", np.round(c_norms[:3], 4))
print(f"order matrix K_01: ABAB={K_ab}  Thue-Morse={K_tm}")
```

```text
lowest 3 commutator norms on XX chain: [0. 2. 2.]
order matrix K_01: ABAB=-256.0  Thue-Morse=0.0
```

## Related examples

- Cole-Hopf integration of viscous Burgers: [`examples/nonlinear_pde.py`](../examples/nonlinear_pde.py)
- Koopman dynamics on oscillators and chaotic flows: [`examples/science/koopman_dynamics.py`](../examples/science/koopman_dynamics.py)
- KAM tori, Poincare-Birkhoff islands, and chaos on the Chirikov map: [`examples/birkhoff_kam_torus.py`](../examples/birkhoff_kam_torus.py)
- Boolean and ternary Carleman circuits: [`examples/logic/boolean_carleman.py`](../examples/logic/boolean_carleman.py) and [`examples/logic/ternary_carleman.py`](../examples/logic/ternary_carleman.py)
- Conserved quantities vs chaotic spin chains: [`examples/quantum/integrability_detector.py`](../examples/quantum/integrability_detector.py)
- Soliton `ROM`, affine Koopman, and Thue-Morse Trotter schedules: [`examples/showcase.py`](../examples/showcase.py)

# Lifting nonlinear problems to linear ones

The core trick: *a shock / nonlinearity / hard composition is a **sum of
linearities** in the right coordinates.*  Lift to a linear operator, solve there
with [`apply`](solving-and-evolving.md), read back.  One move, three faces.

## 1. Nonlinear ODE → linear (Carleman)

A polynomial vector field `ẋ = Σ cₖ xᵏ` becomes linear on the monomials
`z = (1, x, x², …)` (since 3.2.0 the basis starts at x⁰, so `c₀` is kept; the
matrix is `(order+1)²` and `x` reads at index 1):

```python
import numpy as np, resona
M = resona.lift.carleman_scalar([0, 1, -1], order=12)   # ẋ = x − x²  (logistic)
# evolve as a small-step integrator: re-lift each step, exp(dt·M)·z0
x, dt = 0.2, 0.1
for _ in range(20):
    z0 = np.array([x**j for j in range(13)])
    x  = float(resona.apply(lambda v: M@v, lambda l: np.exp(dt*l), z0,
                            k=13, hermitian=False)[1].real)   # → logistic, ~2e-14 at t=2
```

Re-lifting each small step keeps the high monomials tiny, so a bounded solution
(logistic, Riccati, Bernoulli) tracks the exact trajectory to machine precision.

## 2. Nonlinear PDE → linear (Cole–Hopf / Carleman)

Viscous Burgers `u_t + u·u_x = ν·u_xx` becomes the **linear heat equation** under
`u = -2ν (ln φ)_x`; evolve `φ` with `apply`, map back.  Full recipe in
[`examples/nonlinear_pde.py`](../examples/nonlinear_pde.py).

## 3. Logic over GF(p) → linear polynomial (exact)

Any function `f:{0..p-1}ⁿ → {0..p-1}` becomes an **exact** linear combination of
monomials (since `x^p ≡ x`):

```python
coeffs, evaluate = resona.lift.carleman_gf(3, 2, lambda x: max(x))   # ternary max over GF(3)
# evaluate(x) reproduces f on every input — 0 errors
```

This is the same lift as above, over a finite field (Reed–Muller / algebraic
normal form for `p=2`).  Powers instant SAT / truth-table engines.

## 4. Free convolution → addition (the R / S transform)

Composition of operators linearizes too: `+` is linear in the **R-transform**
(`R_{A⊞B} = R_A + R_B`), `×` in the **S-transform**.  The R-transform is the
Cole–Hopf of free probability.

```python
resona.lift.r_transform(sA, w_grid)     # the additive linearizer
resona.lift.s_transform(sA, w_grid)     # the multiplicative one
```

See [composing-operators](composing-operators.md) and [`THEORY.md`](../THEORY.md) §4.

## 5. 4.0 — transport and affine iterations

**Transport → linear (`shadow_rom`).**  POD cannot compress a travelling wave
(the Kolmogorov n-width); in the Fourier modulus–phase lift a translation is
rank 1 in the modulus and rank 2 — linear in t — in the unwrapped phase:

```python
rec, predict_at = resona.lift.shadow_rom(U, rank=2)   # U: (n_space, n_times)
future = predict_at(n_times + 30)
```

Verified (`examples/v4_showcase.py`, act 1, travelling sech², 256 × 120): rank 2
**4.8e-15**, forecast +30 steps **9.7e-15**; POD rank 2: **87%**.  Honest: built
for transport — on a diffusing field it ties POD (5.8% vs 5.9%).

**Affine iteration → fixed point (`koopman(affine=True)`).**  DMD on increments:
the offset w* cancels, and `predict(np.inf)` is the fixed point — no gradients.

```python
mv, rmv, r, predict = resona.lift.koopman(trajectory, affine=True)
w_star = predict(np.inf)
```

Verified (act 2, gradient descent on a d = 40 quadratic, κ = 20): w* to
**9.5e-6**, 500 steps ahead 9.5e-6; plain DMD reports a spurious |λ| = 1.009
(the offset poses as a mode).  `lift.koopman` also keeps complex snapshots since
4.0 (was a float cast dropping the phase).

## How it works

Each instance turns a hard operation into addition in a basis of **powers /
monomials**: Cole–Hopf (analysis), Carleman/Koopman (dynamics), R/S-transform
(free probability), Reed–Muller (GF(p) logic).  The lift exists *finitely* exactly
when an associated rank saturates — see
[measuring-difficulty](measuring-difficulty.md).

## Gotchas (honest)

- **Carleman is a truncation** for general polynomial ODEs — use it as a
  small-step integrator (re-lift each step); valid for bounded trajectories.
- **`carleman_gf` is `O(pⁿ·³)`** — exponential in the number of variables; fine for
  `n ≲ 10`.
- **Cole–Hopf** is exact for Burgers but ill-conditioned at tiny viscosity (sharp
  shocks).

## Does a lift exist? — find the charges, blind

```python
charges, comm_norms = resona.lift.conserved_charge(H, basis)
# comm_norms[j] = ‖[H,Q_j]‖/‖Q_j‖ ascending;  < 1e-7 ⇒ a genuine conserved charge
```

A lift exists ⟺ enough conserved charges.  The commutator-Gram search FINDS
them with no prior knowledge (energy, total Z, free-fermion bilinears for an
integrable chain) and honestly returns none beyond H for a chaotic one.
Heavy tool: it forms `[H, O_a]` — `O(|basis|·dim²)`; see
[`examples/quantum/integrability_detector.py`](../examples/quantum/integrability_detector.py).

## Worked examples

- **Burgers (Cole–Hopf)** — [`examples/nonlinear_pde.py`](../examples/nonlinear_pde.py)
- **Exact GF(p) / Boolean logic lift** — [`examples/logic/`](../examples/logic/)
- **shadow ROM / affine Koopman head-to-heads** — [`examples/v4_showcase.py`](../examples/v4_showcase.py) (acts 1–2)
- **Exact affine flow for stiff ODEs** — [`examples/spectral_phenomena/affine_flow.py`](../examples/spectral_phenomena/affine_flow.py)

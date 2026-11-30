# Reading spectra (matrix-free)

Read any spectral functional of an operator you can only multiply by a vector —
no matrix formed, no `eig` called.  One probe, then read whatever you need.

```python
import numpy as np, resona
s = resona.of(matvec, N)        # PROBE once  (matvec: v → A·v ; N = dimension)
```

`s` is the **spectral response** — Ritz nodes (the "frequencies") + weights (the
"amplitudes") from stochastic Lanczos quadrature.  Everything below reads `s`.

## Recipes

```python
s.trace(np.log)                 # log|A|  — log-determinant (A positive definite)
s.trace(lambda l: 1/l)          # Tr A⁻¹
s.trace(lambda l: 1/(1+l))      # Tr (I+A)⁻¹  (GP / ridge effective d.o.f.)
s.moment(2)                     # Tr A²   (Schatten, Frobenius², variance)
s.density(np.linspace(a,b,200)) # ρ(x) — density of states / spectrum shape
s.extreme()                     # (λ_min, λ_max)
s.effective_rank()              # Φ₁ = Tr(A)²/Tr(A²)  (see measuring-difficulty)
```

## How it works

`of` runs `probes` random Lanczos chains of `k` steps and turns each into a tiny
quadrature rule for the spectral measure.  `trace(f)` is then `N·Σ wᵢ f(λᵢ)`; it
estimates `Tr f(A)` to a few percent at `O(probes·k)` matvecs — independent of the
dimension.  (Golub–Meurant / Ubaru–Saad stochastic Lanczos quadrature.)

## Tuning

- **Accuracy:** raise `probes` (variance ∝ 1/probes) and `k` (resolves more of the
  spectrum). `resona.of(matvec, N, k=80, probes=16)`.
- **Extreme eigenvalues** converge first and most reliably — `extreme()` is good
  with `probes=4`. **Interior / smooth functionals** want more probes.
- **Density** has a broadening `eta`: `s.density(xs, eta=0.05)` (smaller = sharper,
  noisier).

## Gotchas (honest)

- `trace(np.log)` needs a **positive-definite** A (log of a negative eigenvalue is
  NaN). For `Tr A⁻¹` the spectrum must avoid 0.
- `effective_rank()` (Φ₁) is meaningful for **PSD** operators (covariance, kernel,
  Hessian); for an indefinite/traceless A it is not a rank.
- These are **stochastic estimates** — report a band, not a last digit. For exact
  individual eigenvalues you need a different tool (Lanczos with restarts, or the
  inverse guides).

## 4.0 — typical LDOS on a block; cross-size Beta

```python
V = np.eye(N)[:, sites]                       # a block of probe vectors
rho_typ  = resona.local_density(H, V, xs, k=150, eta=0.01, typical=True)   # geometric mean
rho_mean = resona.local_density(H, V, xs, k=150, eta=0.01)                 # arithmetic mean
levels = resona.beta.beta_spectrum(E0, Emax, mu1, mu2, 1024, ref=(lam_D1, lam_D2))
```

- **`local_density` on a block** harvests all local densities in one block
  Lanczos (block vs per-site 9e-16); `typical=True` returns their geometric mean —
  Anderson's order parameter.  Verified (`examples/v4_showcase.py`, act 10, 3D
  Anderson, L = 8, 32 sites, η = 0.01): ρ_typ/ρ_mean **0.88 → 0.45 → 0.12 →
  0.02** at W = 0.5, 8, 16.5 (≈ W_c), 30.  Honest: η is a floor — resolve below
  the local level spacing.
- **`beta_spectrum/beta_from(ref=(λ_D1, λ_D2))`** adds the shape residual of the
  larger reference on top of the target Beta, attenuated by the decay γ measured
  between D₁ and D₂ (a lattice van Hove shape persists, a grid artifact dies).
  Verified (act 11, mean |error|/span at N = 1024, plain Beta → pair): TFIM
  0.542 → **0.328%**, 2D tight binding 2.61 → **0.83%**, oscillator β = 1e4
  0.012 → **0.002%**, β = 1e5 0.115 → **0.074%**.  Honest: the 2.5 in γ was set
  on these four; on 10 held-out systems/sizes: 9 wins, 1 tie, 0 losses.  A single
  `ref=λ_D2` is sometimes better on lattices but 10× worse on the oscillator.

## Worked examples

- **GP log-determinant, loss-Hessian spectrum, effective rank** —
  [`examples/killer_tasks.py`](../examples/killer_tasks.py)
- **Signal / image spectra** — [`examples/signals.py`](../examples/signals.py),
  [`examples/image_anomaly.py`](../examples/image_anomaly.py)
- **Detecting a planted signal (BBP threshold)** via `extreme()` —
  [`examples/spike_detection.py`](../examples/spike_detection.py)
- **Typical LDOS + cross-size Beta** — [`examples/v4_showcase.py`](../examples/v4_showcase.py) (acts 10, 11)
- **Quantum many-body DOS / spectrum from 2 moments** —
  [`examples/quantum/many_body_spectrum.py`](../examples/quantum/many_body_spectrum.py)

Cost: `O(probes·k·matvec)` — flat in N. See [`COMPLEXITY.md`](../COMPLEXITY.md).

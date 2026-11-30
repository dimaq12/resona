# Composing operators

Get the spectrum of `A+B`, `A·B`, or a disorder-averaged operator — without ever
forming the composite or calling `eig` on it.

## Two ways to compose

```python
import numpy as np, resona
sA = resona.of(A_matvec, N);  sB = resona.of(B_matvec, N)
```

### 1. Exact, via the matvec (you can apply both)

```python
(sA + sB).extreme()             # spectrum of A+B — never forms A+B, uses (A+B)x = Ax+Bx
(sA @ sB).density(xs)           # spectrum of A·B
```

`sA + sB` re-probes the combined operator `x → A·x + B·x`.  Exact (it is the real
A+B), matrix-free.  Use when you can apply both A and B.

### 2. From the spectra alone (free convolution — no joint matvec)

```python
moments = resona.lift.free_convolution(sA, sB, order=4)   # moments of A⊞B from μ_A, μ_B
```

When you only have the two **spectra** (measured separately, different times/
machines, or A+B too big to instantiate), free probability composes them —
*valid when A and B are free* (generic relative position).  Check with
`resona.free.freeness_defect(A_matvec, B_matvec, N)` (≈0 ⇒ free ⇒ the prediction
holds).  See [`THEORY.md`](../THEORY.md) §3.

## Disorder averaging (free addition with a semicircle)

Average over a random ensemble `H = A + σ·W` in **closed form** — no realization
loop, no `eig`:

```python
xs = np.linspace(lo, hi, 400)
rho = resona.subordination.averaged_dos(sA, sigma, xs)    # ⟨DOS⟩ of A + σ·GOE (Pastur)
```

The averaged density solves the self-consistent `g = G_A(z − σ²g)`.  Exact in the
large-N / free limit (`m₂ = m₂(A) + σ²`, …).

## Free convolution as a flow (the shock)

Push the noise variance as time `t` and you get the complex Burgers flow; two
bands collide into one at a critical time:

```python
resona.flow.shock_time(sA)                 # band-merger time from a 2%-fill scan
resona.flow.shock_time(sA, caustic=True)   # (4.0) EXACT time, Biane's criterion
```

**4.0 — `caustic=True`** solves Σ wᵢ/(u − λᵢ)³ = 0 for the root u* in the widest
gap and returns t_c = 1/Σ wᵢ/(u* − λᵢ)² — a 1-D root solve, ~0.2 ms.  Verified
(`examples/v4_showcase.py`, act 5): weights 0.2/0.8 at ±1 →
**1.1546191188149937** = (Δλ)²/(w₁^⅓ + w₂^⅓)³ exactly; the default fill scan
reads 0.415 there (64% off) and 0.876 for equal weights (exact 1).  Honest:
it reads the measure as given — an SLQ `of(A)` carries weights not exactly ½/½
(1.0002 instead of 1).

## 4.0 — order and cleaning

```python
K, counts = resona.free.order_matrix(seq, whiten=False)   # seq: ints 0..m−1
xi = resona.free.rie_clean(eigs, q=N/T)          # 4.0 default: leave-one-out
```

- **`order_matrix`** is K_ab, the Magnus Ω₂ coefficient of a word in
  non-commuting generators (`Ω₂ = (h²/2) Σ_{a<b} K_ab [A_a, A_b]`), in O(L·m);
  `whiten=True` (the default) divides by the exact Mann–Whitney null.  Verified
  (act 6): ABAB… has K₀₁ = −2048, Thue–Morse K ≡ 0 → Trotter error on (iX, iZ)
  **1.1e-7 vs 3.4e-4 — 3034× smaller** at the same 4096 gates.  Honest: the
  whitened Z tests ORDER, not size — ABAB reads Z = −0.03 (shuffle-typical)
  while its raw K sizes the commutator term.
- **`rie_clean`** (4.0 default, `loo=True`) is the leave-one-out, scale-covariant
  RIE with the self-term re-admitted by local density: a signal spike is no
  longer shrunk by its own self-term.  Verified (act 9, spikes 60/25/10 over a
  unit bulk, q = ½): top spike **56.8 vs oracle 59.5 (4.5%)**, 3.x RIE 18.6 (69%
  off); bulk 2.14 → 1.99 Frobenius; 84 held-out Wisharts: bulk better than 3.x
  in 77/84.  N < 30 warns; `loo=False` reproduces 3.x.

## How it works

Composition closes in the **free cumulants** (`κ_n(A⊞B)=κ_n(A)+κ_n(B)`) when the
operators are free — the spectrum itself does *not* compose (Horn's problem).
`sA + sB` sidesteps this by re-probing the true composite; `free_convolution`
uses the free-probability theorem on the measures.  See [`THEORY.md`](../THEORY.md).

## Gotchas (honest)

- **`free_convolution` needs the parts to be free** — `freeness_defect` tells you.
  High orders are sensitive to noisy input moments; keep `order ≲ 4` with SLQ input.
- **`sA + sB` requires both matvecs** on the same `Rᴺ`.
- **`averaged_dos`** is the semicircle (GOE-noise) case; structured/heterogeneous
  disorder needs the operator-valued (matrix-Dyson) extension.

## Worked examples

- **Spectrum of A+B at scale (Horn in practice)** — [`examples/killer_tasks.py`](../examples/killer_tasks.py)
- **Free convolution + Pastur DOS + the shock** — [`examples/spectral_phenomena/free_convolution_flow.py`](../examples/spectral_phenomena/free_convolution_flow.py)
- **Free cumulants & the freeness criterion** — [`examples/spectral_phenomena/free_probability.py`](../examples/spectral_phenomena/free_probability.py)
- **Exact caustic, order matrix, RIE-loo head-to-heads** — [`examples/v4_showcase.py`](../examples/v4_showcase.py) (acts 5, 6, 9)
- **Disorder-averaged Anderson DOS** — [`examples/anderson_localization.py`](../examples/anderson_localization.py)

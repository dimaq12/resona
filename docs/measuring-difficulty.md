# Measuring difficulty

How hard is a problem — *before* you solve it?  resona reads difficulty as a
spectral / analytic property: a single dial (`Φ₁`), a removable-vs-genuine
classifier, and the Extraction Law.

## 1. The cost dial Φ₁ (one number)

```python
import numpy as np, resona
phi1 = resona.of(matvec, N).effective_rank()     # Φ₁ = Tr(A)²/Tr(A²)
```

Low `Φ₁` ⇒ structured / cheap / dequantizable (few modes carry everything); high
`Φ₁` ⇒ near the genuine frontier (full-rank, no cheap handle).  It is the dial that
separates classical-tractable from quantum-frontier (low-rank QML dequantizes;
`aˣ mod N` reads as full-rank — Shor's wall).

## 2. Removable vs genuine wall (from a signal)

```python
ok, ranks = resona.cost.is_extractable(signal)   # True ⇒ extractable, False ⇒ a wall
```

Lift a signal to its trajectory (Hankel) operator at a growing window and watch the
effective rank.  **Saturates** ⇒ a finite linear model exists ⇒ extractable (most
apparent walls are just bad coordinates).  **Keeps growing** ⇒ no finite chart ⇒ a
genuine wall (random, `aˣ mod N`).  Same dial as Koopman-linearizability,
dequantization, and minimal realization order.

## 3. The Extraction Law (the cost field)

```python
resona.cost.extraction_cost(eps, dist, a, b)     # Cost ~ ε^{-a} · dist(z,Σ*)^{-b}
a, b, c = resona.cost.fit_law(costs, eps, dist)   # fit the exponents from measurements
```

The cost of extracting an answer near the non-removable singular set `Σ*` (edges,
branch points, shocks) follows a power law; the exponent `b` is set by the
**singularity type**.  Measured: pole `b≈0` (deflatable), √-edge `b≈½`, exceptional
point of order q `b≈1−1/q`.  See [`theory/hardness_exponents.py`](../theory/hardness_exponents.py)
and [`FRONTIER.md`](../FRONTIER.md) §3.

## How it works

`Φ₁` is the participation ratio of the response — the effective number of modes.
The lift-rank test is `Φ₁` of the trajectory operator (Kronecker/Prony: a sum of
`r` modes has Hankel rank `r`).  The Extraction Law ties extraction cost to the
analytic geometry of the resolvent's singularities.

## Caveats

- **`Φ₁` / `lift_rank` are SOFT ranks** (participation ratio) — monotone in the
  number of modes but **not** an exact counter. The binary extractable/wall split
  is sharp; the exact mode count needs a thresholded rank.
- **`Φ₁` is for PSD operators** (covariance/kernel/Hessian).
- The Extraction Law is a **research hypothesis** — exponents partly verified, the
  full catastrophe-stratification is open ([`FRONTIER.md`](../FRONTIER.md)).

## Two more dials

```python
resona.cost.level_spacing_ratio(eigenvalues)   # ⟨r⟩: 0.386 Poisson → a lift EXISTS
                                               #      0.531 GOE     → chaos, no lift
resona.of(mv, N).condition()                   # κ = λmax/λmin (PSD), matrix-free
```

`level_spacing_ratio` is the 3-line integrability detector — unfolding-free,
O(N log N).  **Resolve symmetry sectors first**: levels from different sectors
don't repel, and an unprojected chaotic H fakes Poisson (shown live in
[`examples/quantum/integrability_detector.py`](../examples/quantum/integrability_detector.py)).

## 4.0 — rank under noise, and a Weyl exponent through a Möbius map

```python
sketch_rank, eff_rank = resona.cost.mp_rank(A, probes=128)   # A: matvec or matrix, any symmetry
alpha, cr = resona.cost.weyl_exponent(levels, k=2)           # levels in index order
```

`mp_rank` sketches with `p` Gaussian probes: the sketch rank is exact when the
rank is < p (it saturates at p otherwise), and the participation ratio of `AAᵀ`
comes from U-statistics over distinct probe pairs — the naive `‖Y‖⁴/‖YᵀY‖²` is
inflated by the probes' self-contractions.  Verified (`examples/v4_showcase.py`,
act 9; N = 1000, rank 60, truth 42.8): **42.2 (1.5%) at p = 128**, 50.0 (17%) at
p = 32; naive sketch PR 56% off.  Note: unbiased, but its scatter shrinks
only with probes — at p = 32 expect ~17%.  For a data matrix X (rows =
samples) `mp_rank(X, center=True)` reads the centred covariance — the mean is
removed inside the sketch (5.0); without it a non-zero mean adds a rank-one
spike that drags the read toward 1.

`weyl_exponent` reads α of λ_n ~ n^α from a 4-point quantile cross-ratio,
`CR_k → 2 + 2cosh(α ln k)`, invariant under every Möbius map — an unknown energy
shift or a resolvent view leaves it unchanged.  Verified (act 4): n^1.5 seen
through `+1000` and a resolvent → **α = 1.500000000** (6.7e-16); the log-ratio
read gives −1.49 on the resolvent and 1.490 on the shift alone.  Note:
asymptotic — on a 2D lattice Weyl law at N = 4096 it reads 0.956 (log-ratio
0.993); the sub-leading boundary term biases it.

## Worked examples

- **The Φ₁ dial, dequantization, the Shor wall** — [`examples/quantum/dequantize.py`](../examples/quantum/dequantize.py), [`examples/quantum/shor_wall.py`](../examples/quantum/shor_wall.py)
- **Extractable vs genuine wall + the cost-law fit** — [`examples/spectral_phenomena/extraction_law.py`](../examples/spectral_phenomena/extraction_law.py)
- **mp_rank / weyl_exponent head-to-heads** — [`examples/v4_showcase.py`](../examples/v4_showcase.py) (acts 4, 9)
- **Hardness exponents `b_q = 1−1/q`** — [`theory/hardness_exponents.py`](../theory/hardness_exponents.py)

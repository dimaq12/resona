# resona — the frontier (what building it revealed)

A research log, in the same calibrated-honesty spirit as [`NOVELTY.md`](NOVELTY.md):
what emerged from *implementing* the whole theory as one library, the open
conjectures, and — including the failures — what is actually verified. Nothing
here is new mathematics; the candidates are **cross-field syntheses**, each
labelled with its honest status.

---

## 0. Milestones (the build arc)

1. **Scattered folders → one object.** Every branch of the program computes the
   same thing: the response measure `μ_B = Σ_i (v_iᵀ B v_i) δ(λ_i)`.
2. **The conjugate pair.** `W` (density, `∂λ/∂k`, expensive, *resolves* λ) ⟂ `Φ`
   (moments, matrix-free, *composes*); bridged by Lanczos, with a literal
   Heisenberg bound `(λ-resolution)·(moment order) ≳ 1`.
3. **Free probability underneath.** Composition closes ⟺ the parts are FREE ⟺
   mixed free cumulants vanish (Speicher). Semicircle = the free-Gaussian attractor.
4. **One locus, five names:** defect = Burgers shock = spectral edge = edge of
   chaos of the subordination fixed point = spectral phase boundary.
5. **The lift:** `R`-transform = the Cole–Hopf of free probability; "a shock is a
   sum of linearities."
6. **`Φ₁` as the dial:** cost / dequantizability / the classical↔quantum boundary;
   the lift-rank saturation test for removable-vs-genuine walls.
7. **The library.** `resona` v0.3 — 8 modules absorbing the whole theory, an
   example gallery, C++ profiling (BLAS-bound everywhere except `carleman_gf` →
   20× by numpy), API hygiene (36 functions, none dead), the `grand_tour`
   capstone, and a public `local_density` primitive (added when a tail exposed a
   real gap).  **v4.0** — 14 modules; new instruments with ground-truth checks
   (`Cloud.certify`, `defect_phase`, `wkernel.hessian`, `shock_time(caustic)`,
   `order_matrix`, `mp_rank`, `weyl_exponent`, `shadow_rom`, `koopman(affine)`,
   cross-size `beta` transfer, blind `hard_points`), and a habit worth keeping:
   roughly half of the claims in the 4.0 specs did NOT reproduce as written and
   were shipped with their measured numbers instead (see CHANGELOG / TASKS).

---

## 1. What implementation revealed

### ① "Tractable" is *literally a rank* — always (sharp synthesis)

Building the examples side by side made it concrete that the same dial reappears
as an actual rank, only the operator and the field change:

| domain | the rank that decides tractability |
|--------|------------------------------------|
| measurement-induced transition (`mipt`) | entanglement entropy = **GF(2) rank** across the cut |
| low-rank quantum ML (`dequantize`, Tang) | **rank of the matrix** |
| Koopman / realization (`cost.is_extractable`) | **Hankel rank** of the trajectory (Kronecker/Prony) |
| structured disorder (`subordination`) | rank of the **matrix-valued** resolvent |

*Ours:* the observation that these are one computation, exposed uniformly by
`effective_rank` / `lift_rank` / `local_density`. *Classical:* each rank is
standard (von Neumann entropy, Tang, Kronecker, operator-valued free prob).
*Status:* **sharp synthesis** — it is the same dial, not a metaphor.

### ② The dial is *soft*, not an exact dimension counter (tested, downgraded)

We were tempted to claim `lift_rank` reads the **exact** linear dimension (a
"Kronecker thermometer"). **Tested it and it is false:** `lift_rank` of a sum of
`r` sinusoids grows monotonically with `r` but is *not* `2r` (r=8 → 4.9, r=12 →
13.3). It is the participation ratio `(Σσ²)²/Σσ⁴` — a **soft** rank that
under-weights small/clustered modes. What *is* razor-sharp is the **binary**
split (saturates ⇒ extractable; grows ⇒ wall: periodic/3-tone vs aˣ mod N/noise).
*Status:* honest correction — soft dial + sharp classifier, **not** an exact counter.

*4.0 addendum — the dial from a sketch.* The participation ratio can be read
from `p` matvecs of a sketch `Y = AG`, but the naive `‖Y‖⁴/‖YᵀY‖²` is biased by
the probes' self-contractions (Marchenko–Pastur inflation: 56% off at p = 32).
U-statistics over distinct probe pairs remove it (`cost.mp_rank`: 1.5% at
p = 128). Still a soft dial — the same participation ratio, now unbiased.

### ③ The lift is ONE functor across three unrelated categories

Written next to each other, these are the same move — *a hard composition becomes
addition in a basis of monomials/powers*:

- `carleman_gf` — logic over GF(p) → linear polynomial (= Reed–Muller / ANF);
- `carleman_scalar` — nonlinear ODE → linear (= Koopman / Carleman / Cole–Hopf);
- `r_transform` / `s_transform` — free `⊞`/`⊠` → `+`/`×` (Voiculescu).

*Ours:* the identification of all four as one *linearizing lift*. *Classical:*
every instance (Cole–Hopf, Koopman, R-transform, ANF). *Status:* **organizing
principle**, not a theorem.

*4.0 — two more instances of the same move.* `lift.shadow_rom`: TRANSPORT is
nonlinear in a POD basis (the Kolmogorov n-width barrier) but linear on the
Fourier modulus–phase torus — rank 1 in the modulus, rank 2 (linear in t) in
the unwrapped phase; a travelling soliton at rank 2 to 5e-15 where POD is 87%
off (and a tie on a diffusing field — the lift fits transport, not mixing).
`lift.koopman(affine=True)`: an AFFINE map is linear on increments (the offset
cancels), and the fixed point is a resolvent of the fitted propagator.

### ④ The response is matrix-valued, read at three levels

Adding `local_density` exposed a ladder the library had only half-used:

```
trace  μ_B (random probes)  ⊂  local μ_v (one vector = LDOS)  ⊂  operator-valued G_ii (matrix Dyson)
```

A problem's cost is, in part, **how much of the matrix structure cannot be
collapsed to a scalar** — exactly why structured disorder needs the
operator-valued Dyson (4.7× over the scalar Pastur). *Status:* clean structural
realization; the operator-valued level is the genuinely richer, less-exploited object.

---

## 2. Experimental log (including what failed)

Calibrated honesty means recording the negative results too.

- **`lift_rank` exactness — REFUTED.** See ①②. Soft rank, not exact dimension.
- **Edge critical exponent — first attempt FAILED, second SUCCEEDED**
  (`theory/hardness_exponents.py`). The naïve subordination-iteration attempt
  broke (200k-cap artefact, `b≈0.9` discarded). Reframed onto two clean objects:
  - *Non-Hermitian, order-q EP* (companion `λ^q = s`): eigenvalue conditioning —
    an algorithm-independent lower bound — scales as `dist^{-(1-1/q)}`. Measured
    `b = 0.500 / 0.666 / 0.748 / 0.796` for `q = 2/3/4/5` (predicted `1-1/q`);
    splitting `s^{1/q}` confirms the order. **The hardness exponent IS quantized
    by the EP order.**
  - *Hermitian continuum edge*: actual Lanczos iterations to resolve an eigenvalue
    a gap `g` above a dense bulk scale as `g^{-0.43} ≈ g^{-1/2}` — the q=2 /
    square-root-edge class, by a different mechanism (Krylov, not conditioning).
  *Honest:* both exponents are CLASSICAL (Vishik–Lyusternik/Lidskii EP perturbation;
  Kaniel–Paige–Saad). What the experiment supports is the **unification** — one
  cost exponent set by the singularity type.
- **Catastrophe STRATIFICATION — DEMONSTRATED** (`theory/catastrophe_hardness.py`).
  The follow-up that was "still open" above. On a 2-parameter family (companion of
  `λ³+aλ+b`, discriminant the cuspoid `4a³+27b²=0`) the exponent is `½` at FIVE
  different generic points of the smooth fold edge and JUMPS to `⅔` at the cusp
  point — so `b` is an invariant of the catastrophe STRATUM, not the path. And the
  Arnold A-series ladder (companion of `λ^q+s`) realizes the full ladder
  `b = 1−1/q`: fold ½, cusp ⅔ (0.665), swallowtail ¾ (0.745), butterfly ⅘ (0.791).
  **Computational hardness inherits the Arnold A-series.** *Honest:* the per-stratum
  exponents are Lidskii, the stratification is Arnold — the *unified law* (hardness
  = catastrophe-stratum invariant) is the claim; still open: a rigorous
  algorithm-independent lower-bound theorem, the D/E series, large (non-companion)
  operators, and the bridge from conditioning to actual solver cost.
- **Verified (unchanged, in `tests/` and `theory/`):** W=Φ bridge (`1e-13`),
  freeness defect (free `1e-3` vs non-free `28`, ratio `6143×`), R-transform
  additivity (`1e-14`), free CLT (`κ₄·K≈−1`), shock at `t_c=1`, Pastur `m₂`
  matches Monte-Carlo, the binary extractable/wall classifier.

---

## 3. The boldest open conjecture — a thermodynamics of computation

> **Conjecture.** The cost of extracting an answer near the non-removable singular
> set `Σ*` obeys **critical scaling with an exponent set by the singularity TYPE**:
>
> | singularity | predicted `b` | meaning |
> |-------------|---------------|---------|
> | isolated pole | `≈ 0` | deflatable — cheap regardless of distance |
> | √-edge (band edge) | `≈ 1/2` | critical slowing |
> | exceptional point, order q | `1 − 1/q` | algebraic |
> | continuum (structureless) | extensive | a genuine wall (Shor) |
>
> If these exponents **cluster into classes** (rather than smearing), there are
> *universality classes of computational hardness* — a physics of how hard a
> problem is, **measurable a priori** from the operator, before solving.

*Ours:* the cross-field statement + the universality-class framing. *Classical:*
critical slowing of fixed-point iteration near a branch point; per-field cost laws
(Krylov gap-dependence, EP perturbation theory). *Status:* the **EP-order column is
now measured cleanly** — `b_q = 1−1/q` for `q=2..5`, and the Hermitian edge gives
the q=2 exponent `½` as a real Lanczos cost (§2, `theory/hardness_exponents.py`).
The exponents themselves are classical; what is supported is the **quantization of
hardness by singularity type**. The full Arnold catastrophe **stratification is now
DEMONSTRATED** (`theory/catastrophe_hardness.py`, see §2): on one 2-parameter
discriminant the exponent is `½` along the fold edge and jumps to `⅔` at the cusp,
and the A-series ladder gives `½, ⅔, ¾, ⅘` for fold/cusp/swallowtail/butterfly —
**computational hardness inherits the Arnold A-series**. Still **unproven**: a
rigorous algorithm-independent lower-bound theorem, the D/E series, large
(non-companion) operators, and the bridge to actual solver cost.

### What would turn this from rhetoric into a result

1. **Measure `b` cleanly for ≥4 singularity types** (pole, √-edge, EP of orders
   2–3, continuum) on controlled operators, with proper numerics — and show the
   exponents *cluster into classes*.
2. **Show the soft dial predicts real cost:** correlate `Φ₁` / `lift_rank` /
   `dist(z,Σ*)` against actual solver iterations (CG/Lanczos) across domains. If it
   does, the "complexity thermometer" is a measured fact, not a picture.

These two — *"tractable = a lift-rank"* and *"cost = criticality at Σ*"* — are the
only candidates here that could become a genuine paper, and only if the
universality experiment is carried out honestly.

## 4. Beyond catastrophe — the spectral monodromy, and a second hardness axis

The catastrophe stratification (§3) is the LOCAL picture.  Beneath it is one
object: the eigenvalues of a parameter family form a branched **Riemann surface**,
and its **MONODROMY** (how they permute around a branch point) carries both faces
of hardness.  Demonstrated in `theory/monodromy_galois.py`:

- **LOCAL = catastrophe.** Looping around an Arnold A_q stratum permutes the q
  colliding eigenvalues in a single **q-cycle** (fold→2-cycle, cusp→3-cycle,
  swallowtail→4-cycle, butterfly→5-cycle) — the same q whose conditioning is
  `dist^{-(1-1/q)}`.
- **GLOBAL = Galois.** The monodromy GROUP (all based loops) is the **Galois group**
  of the characteristic polynomial; by **Abel–Ruffini** it decides solvability.
  Measured: `λ⁵+b` → one 5-cycle → `C₅` → SOLVABLE (eigenvalues are radicals);
  generic `λ⁵+…+b` → four distinct transpositions spanning all 5 sheets → `S₅` →
  UNSOLVABLE (no closed form, you *must* iterate).

So spectral monodromy gives **two orthogonal axes of hardness**: SENSITIVITY (local
catastrophe / conditioning) and EXPRESSIBILITY (global Galois / solvability).

*Honest:* every ingredient is classical and deep (the braid-group monodromy of the
discriminant complement; the Galois group of the characteristic polynomial;
Abel–Ruffini).  The contribution is the *framing* — the spectral monodromy as the
single object behind both the catastrophe-hardness law and a solvability axis.  A
demonstration, not a theorem.  Open: tie the Galois axis to actual numerical cost
(unsolvable ⇏ ill-conditioned — they are genuinely orthogonal), and the D/E series.


## 5. The zeros of ζ on the bench — the ascent, the saturation law, the rigid operator

The synthesizer (`from_measure`) turned the Hilbert–Pólya question quantitative:
*existence* of a self-adjoint operator with the zeta-zero spectrum is trivial —
**structure** is the question.  Three measured results
(`examples/science/hilbert_polya.py`, `zeta_ascent.py`, `theory/zeta_saturation.py`,
on Odlyzko's published tables — first 100k zeros, zeros #10^12+…, #10^21+…):

- **The zeta operator is realized and lawful.**  The Jacobi (tridiagonal, 1-D
  local) operator with the first 200 zeros as spectrum exists to 2.8e-13; its
  smooth hopping profile is exactly the Riemann–von Mangoldt (Weyl) density
  (corr 0.9996 with the rigid pure-N̄ realization).
- **The ascent.**  At fixed window M=800 the operator's hopping fluctuations are
  SMOOTHER than density-matched GUE controls, and the excess decays monotonically
  up the critical line: 1.42× (t≈10²) → 1.29× (7.5·10⁴) → 1.18× (#10^12) →
  1.06× (#10^21) — the operator-coefficient face of Odlyzko's GUE convergence.
- **The saturation law.**  The number variance Σ²(L) departs from the exact GUE
  curve at  **L_sat ≈ ln(t/2π)**  mean spacings — measured 0.91 / 0.96 / 0.97 ×
  ln(t/2π) at δ=10% across **eighteen decades of height** (criterion-stable as a
  law; the absolute constant carries the δ-convention).  That is ln 2 × the
  wavelength of the prime-2 periodic orbit, Λ₂ = ln(t/2π)/ln 2 — Berry's
  saturation, recovered from public data with a 0.5-second script.  The plateau
  follows his (1/π²)·ln ln t to ±0.02.  **And the law interpolates** (EPIC3,
  zeros6 = the first 2,001,052 zeros): 14 sliding 50k-zero windows across
  t ≈ 2·10⁴ … 1.1·10⁶ fit  L_sat = 0.98·ln(t/2π) − 0.8  with R² = 0.945
  (ratio 0.904 ± 0.030) — a continuous band through the lowest historic
  point, same criterion, same constant: the law is a line, not three dots.

*Honest:* all three are numerical observations with controls and error bars on
classical objects (Berry 1988; Odlyzko 1987; Montgomery–Odlyzko) — the
contribution is making them *executable* against the library's dials, plus one
negative sub-result recorded in `theory/zeta_saturation.py`: the small-window
(M=64…512) Jacobi collapse in M/L* is statistically weak — the β-dial needs
M ≳ 800 to see the rigidity excess cleanly.  Open: does the zeta operator's
(α, β) fluctuation sequence itself encode the primes (the β-residuals as a
trace formula in Jacobi coordinates)?

---

*Everything above is synthesis of established results (Voiculescu, Speicher,
Biane; Kronecker/Prony; Tang; critical slowing). The contribution is the
cross-field framing — and the discipline of recording where it has been verified,
where it has been refuted, and where it remains an untested hope.*

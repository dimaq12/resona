# resona — matrix-free operator spectroscopy

<p align="center"><img src="https://raw.githubusercontent.com/dimaq12/resona/main/docs/assets/hero.png" alt="resona — matrix-free operator spectroscopy: probe, compose, read" width="820"></p>

<p align="center">
  <a href="https://pypi.org/project/resona/"><img src="https://img.shields.io/pypi/v/resona?color=007ec6&label=PyPI" alt="PyPI version"></a>
  <a href="https://github.com/dimaq12/resona/actions/workflows/wheels.yml"><img src="https://github.com/dimaq12/resona/actions/workflows/wheels.yml/badge.svg" alt="Wheels CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24735154"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24735154.svg" alt="Zenodo DOI"></a>
  <a href="https://pypi.org/project/resona/"><img src="https://img.shields.io/badge/python-%3E%3D3.10%20%C2%B7%20abi3-blue" alt="Python >=3.10 abi3"></a>
  <a href="https://github.com/dimaq12/resona/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/dependencies-numpy%20only-2ea44f" alt="Dependencies: NumPy only"></a>
  <a href="https://github.com/dimaq12/resona"><img src="https://img.shields.io/badge/GPU-CuPy%20%7C%20PyTorch-76b900" alt="GPU: CuPy | PyTorch"></a>
  <a href="https://github.com/dimaq12/resona/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/resona" alt="License: MIT"></a>
</p>

> **Matrix-free operator spectroscopy, free resolvent calculus, and defect
> geometry.** `resona.of(A)` needs only the action `v ↦ Av` and returns the
> spectral measure μ_A from O(k) matvecs per probe — no matrix is formed, `eig`
> is never called. Why a Fourier analogy holds, precisely: the Fourier transform
> turns convolution of *independent* variables into addition of cumulants; for
> *free* operators (Voiculescu) the R- and S-transforms do the same —
> `R_{A⊞B} = R_A + R_B`, `S_{A⊠B} = S_A·S_B`, solved via Biane–Pastur
> subordination — so A+B and A·B are read without forming them (freeness is
> the hypothesis, and `free.freeness_defect` measures it).

**In plain words:** you have a *thing that transforms vectors* — a matrix too
big to write down, a graph, a physics simulation, a neural network's Hessian, a
quantum Hamiltonian. `resona` listens to it, tells you everything about its
spectrum, lets you add and multiply such things without ever building them,
apply functions of them to vectors, measure how *hard* your problem truly is —
and even design new operators to order.

```bash
pip install resona          # numpy only; an optional C99 kernel builds when a compiler is present
```

## 60 seconds

```python
import numpy as np, resona

A = np.random.default_rng(0).standard_normal((3000, 3000)); A = A @ A.T / 3000
matvec = lambda v: A @ v        # ← all resona ever needs: v ↦ Av

s = resona.of(matvec, 3000)     # PROBE  — "ring" the operator, hear its spectrum
s.extreme()                     # smallest & largest eigenvalue
s.trace(np.log)                 # log-determinant — no Cholesky, no eig
s.density(np.linspace(0, 4, 200))   # the spectrum's shape
s.effective_rank()              # the cost dial: is this problem cheap or hard?

t = resona.of(lambda v: A @ (A @ v), 3000)
(s + t).extreme()               # spectrum of A + A², A + A² never formed

b = np.random.standard_normal(3000)
mv1 = lambda v: A @ v + v                        # A + I (well-conditioned)
x = resona.apply(mv1, lambda lam: 1/lam, b)      # solve (A+I)x = b, matrix-free
```

Every line above is matrix-free: the cost is the matvec, not `O(N³)`.

## Choose your door

🚶 **New to operators / numerics?** Take **[the tour](https://github.com/dimaq12/resona/blob/main/docs/tour.md)** — ten
stops from "what is a matvec" to designing your own operators, every stop in
plain words first, the math second.

<p align="center"><a href="https://github.com/dimaq12/resona/blob/main/docs/tour.md"><img src="https://raw.githubusercontent.com/dimaq12/resona/main/docs/assets/tour-map.svg" alt="the tour: ten stops" width="900"></a></p>

🎓 **Mathematician?** The library is a dictionary of theorems made executable —
each entry verified in `tests/` and `examples/` against dense ground truth:

| you call | which is | verified |
|----------|----------|----------|
| `resona.of(mv, N)` | stochastic Lanczos quadrature = Gauss quadrature of the spectral measure | moments vs dense, 35-operator suite |
| `s + t`, `s @ t` | exact closure `(A+B)x = Ax+Bx`; at the measure level: free convolution ⊞/⊠ (Voiculescu) | extreme eig of A+B to 1e-9 |
| `s.boxplus(t)` | `κₙ(A⊞B) = κₙ(A)+κₙ(B)` (Speicher, non-crossing partitions); `as_spectral=True` → Golub–Welsch | semicircle ⊞ semicircle exact |
| `s.r(w)` / `s.s(w)` | R-transform (linearizes ⊞ — "its Cole–Hopf") / S-transform (⊠) | additivity to 0.5% |
| `s.flow(t, xs)` | free heat flow = inviscid complex Burgers; `shock_time` = band merger | t_c ≈ 1 for atoms ±1 |
| `subordination.pastur_grid` | the Pastur subordination fixed point `g = G_A(z−σ²g)` | m₂ vs Monte-Carlo |
| `s.extreme()` | BBP transition & Tracy–Widom fluctuations live here | λ=θ+1/θ above θ_c; measured exp −0.65 (theory −⅔) |
| `defect.pseudospectrum_radius` | the ε^{1/q} bloom of an order-q Jordan defect; GMRES follows Λ_ε | exact on J_q, q=2…5 |
| `solve.catastrophe_solve` | Arnold A_{q−1} stratum ⇒ float64 keeps 16/q digits; budget dps = q·target | 4.9 → 17.0 digits |
| `cost.level_spacing_ratio` | ⟨r⟩: Poisson 0.386 (integrable) vs GOE 0.531 (chaotic) | 0.392 / 0.532 on XXZ±NNN |
| `lift.conserved_charge` | commutator-Gram eigenproblem: near-kernel = integrals of motion | finds H, ΣZ, bilinears blind |
| `lift.carleman_*` | Carleman linearization; over GF(p), x^p≡x makes ANY logic exactly linear | 0 errors on all pⁿ inputs |
| `from_measure` / `from_eigenbasis` | the inverse spectral problem (Stieltjes / Jacobi); synthesis of operators to order | eig = order to 5.6e-15 |
| `s.effective_rank()` | Φ₁ participation ratio; the Extraction-Law cost dial | dequantization boundary (Tang) |
| `free.rie_clean` | free DEconvolution: Ledoit–Péché / Bun–Bouchaud–Potters RIE | 95% of the oracle at q=1/2 |
| `s.trace(f, with_err=True)` | the stochastic estimate with its own standard error (probe scatter) | bars bracket truth, free |
| `quadform(..., certified=True)` | Gauss–Radau brackets (Golub–Meurant): the answer PROVABLY inside | GP variance certified, width 4e-4 at k=24 |
| `s.zoom(a, b)` | Chebyshev spectrum slicing: interior eigenvalues at full k-resolution | interior to 4e-16 of span |
| `of(deflate=K)` | Hutch++ at the measure level: exact top-K atoms + complement probes | variance −63× (Tr A²), −724× (Tr eᴬ) |
| `of(engine="kpm")` | Chebyshev/Jackson harvest, no reorthogonalization | 2.7× at k=256, same object out |
| `cloud(mv, N)` | non-Hermitian Arnoldi cloud; abscissa = NUMERICAL abscissa (transient growth) | Markov gap to 1e-3; ω−α gap measured |
| `lift.koopman(X)` | data → the DMD/Koopman propagator's action (one thin SVD) | rotation eigenvalues to 1e-6 |
| `thermal.correlator` | typicality: ⟨O(t)O⟩_β — one Lanczos basis per vector for the whole t-grid (4.0, if the a-posteriori Krylov error < 1e-12; else stepping) | vs dense to 0.014 (200 probes); L=8, t≤5: 10.9 → 0.16 s |
| `defect.generator_read` | the solver's defect IS the Koopman generator (BE: (t²/4n)·A²e^{−tA}u₀) | O(n⁻²) exact, incl. defective Grcar κ=∞ |
| `defect.defect_barycentres` | per-band barycentre of the defect power (BDS) — blind-zone-free | 35/35 PDEs; stable at 5% noise where the ratio dies at 1e-5 |
| `wkernel.track` | the spectral-flow line integral, crossing-safe by eigenvector continuation | 8.9e-15 vs 3.3 (sorted) at a crossing |
| `wkernel.kappa_w(modes=k)` / `track(modes=k)` | matrix-free SELECTED-mode flow (`eigsh` bottom/top-k) — closes the last O(N³) | 820× / 690× vs dense at N=4000; gapped rel.err 1.8e-5 |
| `subordination.contraction` | \|T′\| of the Pastur fixed point — the edge-of-chaos read | →0.9998 at the band edge, iters 90→12k |
| `defect.normality` | global departure-from-normality ‖[A,A*]‖²_F (Rademacher–Hutchinson) | 0 for normal; 1.25e8 triangular, 0.3% off dense |
| `defect.hard_points` | matrix-free avoided-crossing / EP locator (Φ_η peak = gap min), no eig | argmax Φ_η = argmin gap, Hutchinson+CG |
| `cost.rmt_class` | the Dyson universality class from R4 rigidity (companion to ⟨r⟩) | Poisson +0.21 > GOE +0.03 > GUE −0.06, ordered |
| `beta.beta_from(robust=True)` | the whole band from two trace numbers (μ₁, μ₂ + edges) | < 2% of span; N=10⁷ in ~90 s |
| `brown.brown_measure` | the BROWN MEASURE: stable eigenvalue density in the plane via hermitization | circular law 0.322 vs 1/π=0.318, mass 1.01 |
| `brown.brown_boxplus` | the Brown measure of a *-free sum A+B (non-Hermitian ⊞) in the plane | Belinschi–Bercovici subordination, no matrix |
| `cloud_flow.cloud_wkernel` / `exceptional_point` | non-Hermitian (biorthogonal) ∂λ=(u*Bv)/(u*v) + EP locator | EP to 2e-6; blow-up matches 1/(2√k) to <1e-4 |
| **4.0** `Cloud.certify(tol)` | free Arnoldi residual ‖(A−θ)u‖ = \|h_{m+1,m}\|·\|e_mᵀy\| — proves ε-pseudospectral membership | identity to 2e-15; Grcar+5: 96→44 nodes, all 5 modes |
| **4.0** `flow.shock_time(caustic=True)` | Biane's gap-closing time t_c = 1/Σwᵢ/(u*−λᵢ)², u*: Σwᵢ/(u−λᵢ)³=0 | unequal weights: exact closed form to the last digit |
| **4.0** `lift.shadow_rom` | Fourier modulus–phase lift: translation becomes linear (beats the Kolmogorov n-width) | soliton rank 2: 5e-15 vs POD 87% |
| **4.0** `lift.koopman(affine=True)` | DMD on increments: the offset w* cancels; predict(∞) = fixed point | GD fixed point 1e-5; plain DMD's spurious \|λ\|>1 gone |
| **4.0** `cost.weyl_exponent` | 4-point quantile cross-ratio → 2+2cosh(α ln k), PGL(2)-invariant | α through a shifted resolvent to 1e-15 |
| **4.0** `cost.mp_rank` | sketch rank + participation ratio from U-statistics (no Marchenko–Pastur bias) | 1.5% at p=128 vs naive 56% |
| **4.0** `free.order_matrix` | K_ab — the Magnus/BCH commutator coefficient of a word; Mann–Whitney null | Thue–Morse K≡0: Trotter error 3000× below ABAB |
| **4.0** `free.rie_clean(loo=True)` | leave-one-out, scale-covariant RIE: spikes are not self-shrunk | top spike 4.5% vs 69% off |
| **4.0** `defect.defect_phase` | λ = √((4n/t²)·D̂ₙ/P̂₂ₙ): damping AND signed dispersion from solver error | advection–diffusion modes to 4e-6 (Richardson) |
| **4.0** `wkernel.hessian` | Rayleigh–Schrödinger ∂²λ/∂k∂k from the eigenbasis, zero extra eigensolves | ±1/Δ at an avoided crossing (W=0) |
| **4.0** `from_measure(ref_measure=)` | Weyl-shifted tail completion of a truncated Jacobi measure | inverse Sturm–Liouville from 12/40 modes: 17× vs naive |
| **4.0** `local_density(V, typical=True)` | block LDOS; geometric mean = Anderson's typical DOS | ρ_typ/ρ_mean 0.88 → 0.02 across W_c |
| **5.0** numpy-only runtime | `resona._krylov`: Brent, Hungarian assignment, MINRES, GMRES, block CG, thick-restart Lanczos `eigsh`, shift-invert Arnoldi, Householder Hessenberg; the test suite needs no scipy either | each solver vs dense numpy, closed forms and optimality certificates |
| **5.0** `resona._accel` (optional C99) | first-row Golub–Welsch, free cumulants, Hessenberg log\|det\|, Beta quantile; numpy fallback with the same results | `brown` exact N=200: 4099 → 64 ms; Beta ppf 10⁷ points 3.1 s (scipy 6.9 s) |
| **5.0** `wkernel.hessian(λ[:m], V[:, :m], Bs, A0=)` | Sternheimer / Dalgarno–Lewis: second-order response from m eigenpairs, one MINRES per mode | 143× at N=4000, m=2; 2e-12 vs the full sum |
| **5.0** `cost.mp_rank(X, center=True)` | rank of the CENTRED covariance, mean removed inside the sketch (X never copied) | rank-8 + mean: 3.34 → 6.87 (exact 6.91) |
| **5.0** GPU (CuPy; the `spectral` reads also torch / array-API) | every Krylov entry point runs on the operator's device; only k-sized projections visit the host | RTX 5090: 22 cases agree with numpy to 1e-9; 7.5–8.4× SLQ, 31× `kappa_w` at N = 3·10⁴ |

🔧 **Have a task right now?** The **[cookbook](https://github.com/dimaq12/resona/blob/main/docs/README.md)**: find your task
in the "I want to…" table, copy the recipe.

## What it solves (matrix-free, one primitive)

Verified against dense ground truth in [`examples/`](https://github.com/dimaq12/resona/tree/main/examples/) — 65 gallery
scripts, every metric printed by the script itself:

| task | what | metric |
|------|------|--------|
| **GP log-determinant** | `log\|K\|` for hyperparameter learning at scale | 0.84% rel.err, no Cholesky |
| **Loss-Hessian spectrum** | sharpness & curvature from HVPs, no Hessian formed | λ_max 0.00%, Tr 0.30% |
| **Loss-landscape curvature** | effective curvature dimension + flat/sharp split from HVPs | eff-rank 15.8 vs 15.1, λ_max exact, 587/12 flat/sharp |
| **Effective degrees of freedom** | model complexity `Tr K(K+λI)⁻¹` matrix-free, sweep λ | DoF rel.err 0.9–1.6%, N=50k kernel |
| **Eigenvalues in the plane** | Brown measure of a non-normal A (the stable 2-D law) | circular law density ≈ 1/π, mass 1.01 |
| **Exceptional points** | where two eigenvalues coalesce, biorthogonal ∂λ→∞ | EP located to 2e-6, blow-up = 1/(2√k) |
| **Spectrum of A+B** | composed, matrix-free (Horn's problem in practice) | extreme eig to 1e-9 |
| **Deep-net trainability** | `cond(W_L…W_1)` predicted from init, no fwd/bwd | Gaussian explodes, orthogonal ≈1 |
| **Effective rank Φ₁** | the cost dial: structured/cheap vs full/frontier | 14 vs 466 |
| **Nonlinear PDE (Burgers)** | lift to linear (Cole–Hopf) → `exp(tK)·v` | residual 5e-9, matrix-free |
| **35 operators → spectra** | matrix-free Ritz seed → Rayleigh polish | seed 1e-4 → **1e-16**, 100% machine-zero |
| **Operator synthesis** | order a spectrum → get a working local matvec | eig = order to **5.6e-15** |
| **GMRES stall prediction** | same spectrum, opposite fates — the pseudospectrum knows | 14 iters vs stall, read from σ_min |
| **Is it integrable?** | ⟨r⟩ + blind conserved-charge search | 0.392/0.532; 4 charges vs 1 |
| **Signal in noise (BBP)** | does a spike detach from the bulk? | λ=θ+1/θ above θ_c=1 |
| **Anderson localization** | metal→insulator from disorder, matrix-free | Λ: 0.97→0.15 in 3.4s |
| **Tracy–Widom edge** | the universal fluctuation law of `extreme()` | std·N^⅔→1.27, measured exp −0.65 (theory −⅔) |
| **JWST image analysis** | structure map, source detection, denoising — straight from PyPI | corr 0.97 vs dense; front found |
| **Covariance cleaning (RIE)** | free deconvolution of Marchenko–Pastur noise | 1.84× closer to truth, 96% of oracle |
| **The zeta-zero operator** | Hilbert–Pólya computationally: built, verified, interrogated | eig = zeros to 2.8e-13; β-rigidity > GUE |

More broadly: density of states, `Tr f(A)` (log-det, `Tr A⁻¹`, partition
functions, Schatten norms), extreme eigenvalues & gaps, disorder-averaged
spectra, phase transitions, spectral clustering, operator design — anything that
is a spectral functional of an operator you can only matvec.

## The shape of the library

Three verbs on one object, everything else reads off the same hub:

```
  PROBE                       READ                          COMPOSE
  s = resona.of(matvec, N) →  s.trace(f) s.density(xs)      s + t   s @ t
                              s.extreme() s.moment(p)       s.boxplus(t)
                                   │
  the lifted coordinates:          │        the dials:
  s.cauchy(z) s.r(w) s.s(w)        │        s.effective_rank()  (Φ₁)
  s.cumulants()                    │        s.condition()
                                   │
  the flow:  s.flow(t, xs)  s.shock_time()      the closure:  s.levels(N)
             flow.shock_time(s, caustic=True)  exact band-merger time (4.0)

  APPLY      resona.apply(matvec, f, v)  →  f(A)·v   (solve / evolve / filter)
  INVERSE    resona.from_measure / from_eigenbasis   (measure → operator: SYNTHESIS)
  PRECISION  resona.solve.rayleigh_polish / catastrophe_solve  (digits, only where needed)
  LINEARIZE  lift.koopman(X, affine=True) → predict(np.inf)   lift.shadow_rom(U, rank)  (4.0)
  MOVE       wkernel.hessian(λ, V, Bs)   ∂²λ from the eigenbasis you have  (4.0)
  TRUST      defect.hard_points(..., E=None | "auto")   the transition, energy not given  (4.0)

  NON-HERMITIAN corner (same five verbs, the plane instead of the line):
  brown.brown_measure / brown_boxplus      eigenvalue DENSITY in C, *-free sum
  cloud_flow ∂λ=(u*Bv)/(u*v) / exceptional_point     biorthogonal MOVE + EP
  defect.normality ‖[A,A*]‖²_F             is the spectrum the whole story?
  cloud(...).certify(tol)                  drop Ritz ghosts, zero matvecs (proves Λ_ε, 4.0)
```

When the matvec also maps blocks (`A @ X`), probing rides one BLAS-3
block-Lanczos automatically (N ≥ 120) — 1.4–2.9× faster at N = 120…1000,
3–8× at N = 2000, agreeing to ~1e-14 (verified, then enabled; never assumed).

The deeper machinery is in plain modules — `wkernel` (spectral Jacobian
∂λ/∂k + design + matrix-free `modes=k` selected flow), `lift` (R/S transforms,
Carleman, conserved charges), `free` (cumulants, freeness), `subordination`
(Pastur), `flow` (Burgers), `beta` (max-entropy closure, `beta_from`), `defect`
(Richardson + pseudospectra + `normality` + `hard_points`), `cost` (Extraction
Law, ⟨r⟩, `rmt_class`), `solve` (precision on the defect) — each documented in
its docstring, each verified in `tests/`.

**Both corners are closed.** All five verbs — read / move / trust / compose /
synthesize — now run matrix-free for **non-Hermitian** operators too: `brown`
(the Brown measure — eigenvalue density in the plane, `brown_boxplus` for the
*-free sum) and `cloud_flow` (the biorthogonal ∂λ and the exceptional-point
locator) complete the self-adjoint line into the non-normal plane. With
`wkernel.kappa_w(modes=k)` the last O(N³) on the Hermitian side is gone:
selected-mode spectral flow is `eigsh`-cheap (820× over dense at N=4000).

## Numerical notes

- `condition()` is a lower bound read from the Krylov nodes.
- `boxplus` assumes freeness — check it with `free.freeness_defect`.
- Stochastic reads carry an error bar (`with_err=True`), typically 2–4 digits;
  `rayleigh_polish` refines individual eigenvalues to machine precision.

## Theory

The unified picture — the response measure as a conjugate pair, free
probability (closure, the freeness boundary, the semicircle attractor), the
defect = shock = edge identity, and the Extraction Law — is in
[`THEORY.md`](https://github.com/dimaq12/resona/blob/main/THEORY.md), with reproducible scripts in [`theory/`](https://github.com/dimaq12/resona/tree/main/theory/).
Open conjectures and the research log, including the failures, are in
[`FRONTIER.md`](https://github.com/dimaq12/resona/blob/main/FRONTIER.md).
The cost of every method is in [`COMPLEXITY.md`](https://github.com/dimaq12/resona/blob/main/COMPLEXITY.md).

## License

MIT © 2026 Dmitry Sierikov.  To cite resona, see [`CITATION.cff`](https://github.com/dimaq12/resona/blob/main/CITATION.cff).

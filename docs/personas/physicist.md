# resona for physicists (quantum & condensed matter)

Your Hamiltonian lives in a 2ⁿ-dimensional space and eigh died at n≈14.
Everything below is matrix-free — you supply `H @ v`, resona never forms or
diagonalizes anything.

Your first five tasks:

| task | call |
|---|---|
| full thermodynamics Z, E, S, Cv at any β | `resona.of(lambda v: -(H@v), D, deflate=24).trace(...)` — deflating −H makes the lowest levels EXACT |
| real-time dynamics e^{−iHt}ψ | `resona.apply(mv, lambda l: np.exp(-1j*t*l), psi)` — H Hermitian → the default Lanczos path keeps complex `f` (4.4e-16 vs `expm`); `hermitian=False` is only for non-symmetric operators |
| finite-T correlator ⟨O(t)O⟩_β / spectral function S(ω) | `resona.thermal.correlator(Hmv, Omv, beta, ts, D)` |
| ground state + gap | `resona.of(mv, D).extreme()`, polish with `resona.solve.rayleigh_polish` |
| a topological invariant from real space | Chebyshev projector chains — [`chern_from_noise.py`](../../examples/quantum/chern_from_noise.py) (C = +0.985 at L=20, seconds) |

New in 4.0:

| task | call |
|---|---|
| locate a phase transition without knowing its energy | `resona.defect.hard_points(lambda s: H0 + np.exp(s)*X, np.log(gs), None, E=None)` — periodic TFIM L = 10: scan in ln g → g* = 1.02, scan in g → 0.90 (finite-size drift; scan the scale parameter in ln g); a no-transition control peaks 4.3× lower. Honest: Ω₂ is global — it sees many-body reshaping, barely a single gap closing |
| Anderson's typical LDOS (localization order parameter) | `resona.local_density(Hmv, np.eye(N)[:, sites], xs, eta=0.01, typical=True)` — ρ_typ/ρ_mean 0.88 → 0.12 → 0.02 at W = 0.5, 16.5, 30 (3D, L = 8) |
| a large spectrum from two small ones | `resona.beta.beta_spectrum(E0, Emax, μ1, μ2, N, ref=(λ_D1, λ_D2))` — TFIM 0.542 → 0.328% of span at N = 1024; γ's constant 2.5 was tuned on 4 systems (held out: 9 wins, 1 tie, 0 losses) |

`thermal.correlator` is also faster in 4.0 when its Krylov check passes
(L = 8, t ≤ 5: 10.9 → 0.16 s; longer times fall back to stepping).

The trick worth stealing: thermal traces are dominated by the BOTTOM of the
spectrum, and `deflate` captures the TOP — so hand resona **−H**.  Its top-K
Ritz pairs are your K lowest levels, made exact atoms in the measure; the
random probes carry only the smooth bulk.  Measured on the Heisenberg chain:
max Z error 19.4% → 0.09% at L=8 for the same k.

Worked examples: [`v4_showcase.py`](../../examples/v4_showcase.py) (acts 10–12),
[`heisenberg_thermo.py`](../../examples/quantum/heisenberg_thermo.py)
(L=20, D=10⁶, full thermodynamics in seconds),
[`thermal_response.py`](../../examples/quantum/thermal_response.py),
[`many_body_spectrum.py`](../../examples/quantum/many_body_spectrum.py)
(the whole spectrum from two moments).  Guides:
[solving-and-evolving](../solving-and-evolving.md),
[reading-spectra](../reading-spectra.md).

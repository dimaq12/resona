# Quantum examples

These fourteen scripts apply `resona` to quantum many-body chains, disordered lattices, and open or chaotic spin systems. Almost every script works matrix-free: it passes a sparse matrix or a `v -> H @ v` callable to `resona.probe` (stochastic Lanczos quadrature or Jackson-damped Chebyshev KPM) or `resona.apply` (Krylov evaluation of $f(H)v$), avoiding $O(D^3)$ dense diagonalization. Two scripts (`entanglement_transition.py` and `dequantize.py`) run purely classical stabilizer or row-sampling baselines to illustrate where quantum advantage does and does not survive.

A recurring diagnostic across the directory is the effective rank or participation ratio $\Phi_1 = (\operatorname{Tr} A)^2 / \operatorname{Tr}(A^2)$ (`HermitianSpectrum.effective_rank`, or `solve.lift_rank` on sequential observables). When a small number of modes carry the response, matrix-free Krylov or classical sampling methods extract the answer quickly; when $\Phi_1$ grows exponentially with system size and lacks smoothness, classical shortcuts hit a genuine wall.

Run any script from the repository root (`numpy` and `scipy` required, no GPU needed):

```bash
python3 examples/quantum/heisenberg_thermo.py
```

## Spectra and thermodynamics without full diagonalization

| Script | Physical problem | resona entry points | Measured output |
|---|---|---|---|
| [`many_body_spectrum.py`](many_body_spectrum.py) | Approximate all $2^n$ levels of the critical transverse-field Ising chain ($h = 1$) from spectral bounds and two moments | `operator.probe(...).extreme()`, `.moment(1)`, `.moment(2)`, `rmt.beta_levels` | Mean absolute error 0.48% of bandwidth at $n = 12$ ($D = 4096$, vs 6.40% at $n = 4$) |
| [`laptop_quantum.py`](laptop_quantum.py) | Ground-state energy per site and trace moments of the frustrated $J_1$-$J_2$ Heisenberg chain up to $L = 16$ ($D = 65536$) | `operator.probe(...).extreme()`, `.moment(p)` | Matches exact small-$L$ $E_0 / L$ benchmarks and evaluates $\operatorname{Tr}(H^2)/D$, $\operatorname{Tr}(H^4)/D$ at $L = 16$ in ~2 s |
| [`heisenberg_gap.py`](heisenberg_gap.py) | Estimate the low-energy crossover scale of the antiferromagnetic Heisenberg chain from specific-heat curvature without symmetry projection | `HermitianSpectrum.trace` for $Z(\beta)$, $\langle H \rangle_\beta$, $\langle H^2 \rangle_\beta$ | Crossover temperature $1/\beta^*$ lands within $0.86\times$ to $1.29\times$ of the true gap at $L = 6, 8, 10$; $E_0$ accurate to 5 digits |
| [`heisenberg_thermo.py`](heisenberg_thermo.py) | Partition function, free energy, internal energy, entropy, and specific heat of the periodic Heisenberg ring up to $L = 20$ ($D = 1{,}048{,}576$) | `operator.probe` on $-H$ with `deflate=24` (making the 24 lowest levels exact atoms), followed by `.trace(...)` | Relative energy error < 0.6% against exact `eigvalsh` at $L = 8, 10, 12$; full temperature sweep at $L = 20$ in seconds |
| [`hubbard_mott.py`](hubbard_mott.py) | Track the 1D Fermi-Hubbard Mott crossover through depletion of the mid-spectrum density of states | `operator.probe(...).density`, `.extreme`, `.moment` | Mid-band density drops by 79% ($0.114 \to 0.024$) as interaction $U/t$ increases |
| [`thermal_response.py`](thermal_response.py) | Finite-temperature dynamical spin structure factor $S(\omega)$ via canonical quantum typicality | `dynamics.thermal_correlator`, `operator.thermal_expectation` | Verified against dense diagonalization at $L = 8$, then computes $C(t)$, $S(\omega)$, and the $C(0) = \langle O^2 \rangle_\beta$ sum rule at $L = 13$ ($D = 8192$) |

Practical caveats for this group:

- `many_body_spectrum.py` uses maximum-entropy Beta closure, which works well on local many-body Hamiltonians whose coarse-grained density of states is smooth and unimodal, not on gapped multi-band insulators.
- `heisenberg_gap.py` extracts an order-of-magnitude thermal scale rather than a spectroscopic gap; for high-precision spin gaps, run `solve.eigsh` inside fixed magnetization and momentum sectors.

## Phase transitions, quantum chaos, scars, and topology

| Script | Physical problem | resona entry points | Measured output |
|---|---|---|---|
| [`phase_transition.py`](phase_transition.py) | Locate the transverse-field Ising quantum critical point ($h_c = 1$) without diagonalizing $H(h)$ | `operator.probe(...).extreme()`, `defect.hard_points` | At $n = 12$ and broadening $\eta = 0.5$: steepest resolvent-susceptibility rise at $h = 0.85$, peak at $h = 1.10$ |
| [`entanglement_transition.py`](entanglement_transition.py) | Measurement-induced entanglement phase transition in projective random Clifford circuits | Classical $\mathrm{GF}(2)$ tableau simulation (NumPy baseline) | Volume-law half-chain entropy up to measurement rate $p = 0.16$, area-law saturation above $p = 0.30$ (literature $p_c \approx 0.16$) |
| [`integrability_detector.py`](integrability_detector.py) | Separate integrable XXZ/Heisenberg chains from chaotic perturbed spin chains | `rmt.level_spacing_ratio`, `rmt.classify_ensemble`, `dynamics.conserved_quantities` | $\langle r \rangle = 0.392$ (Poisson reference $0.386$, 4 commuting local charges) vs $\langle r \rangle = 0.532$ (GOE reference $0.531$, 1 charge) |
| [`syk_chaos.py`](syk_chaos.py) | Compare free Majorana fermions ($\text{SYK}_2$) against maximally chaotic four-body $\text{SYK}_4$ | `operator.probe(...).moment(p)` | Measures disorder-to-disorder moment variance and Gaussian vs semicircle kurtosis shift |
| [`chern_from_noise.py`](chern_from_noise.py) | Compute the real-space Chern marker of the disordered Haldane honeycomb lattice without Bloch $k$-space | Chebyshev-filtered Fermi projector applied to random or localized probes; cross-checked with `operator.apply` | Marker equals $0.0000$ in the trivial mass phase and approaches $\pm 1$ ($\pm 0.92 \to \pm 0.97$ with lattice size $L$) in topological phases |
| [`golden_quantum_scars.py`](golden_quantum_scars.py) | Non-ergodic quantum many-body scars in the PXP Rydberg blockade ring and golden-ratio edges in the Harper chain | `operator.local_spectrum`, `operator.apply`, `operator.probe(..., engine="kpm")` | $E^2 = 1, 3, 7$ in 6-site momentum sectors; Neel fidelity revival $F = 0.776$ at $t = 4.8$ ($4484\times$ above $1/D$ floor); Harper band edges $1 + \sqrt{3}$ and $\varphi^2$ to $\le 8.9 \times 10^{-16}$ |

Practical caveats for this group:

- In `integrability_detector.py`, level-spacing statistics must be computed inside a single symmetry sector. Combining levels from distinct parity or momentum sectors destroys level repulsion and makes a chaotic GOE system appear Poissonian (the script demonstrates both).
- In `phase_transition.py`, finite-size broadening at $n = 12$ shifts the susceptibility peak by one to two grid steps ($\Delta h = 0.1$).

## Classical dequantization vs genuine hardness

| Script | Physical / algorithmic problem | resona entry points | Measured output |
|---|---|---|---|
| [`dequantize.py`](dequantize.py) | Tang-style classical length-squared sampling on low-rank recommendation/kernel matrices | `operator.probe(...).effective_rank()` | Subspace overlap $1.0000$ while inspecting $0.0060\%$ of rows at $n = 10^6$ ($\Phi_1 = 3.28$ on a rank-5 matrix) |
| [`shor_wall.py`](shor_wall.py) | Hankel lift-rank scaling of modular exponentiation $3^x \bmod N$ vs periodic dynamics | `solve.lift_rank`, `solve.is_extractable` | $\Phi_1 = 19.4$ vs $2.0$ for a period-7 control; lift rank grows continuously with window length ($1.5, 6.1, 24.7, 40.3$) instead of saturating |

Together, these two scripts illustrate why structural rank matters: low-rank linear algebra, stabilizer circuits, and smooth thermodynamic traces admit polynomial matrix-free or sampling algorithms, whereas period-finding over large multiplicative groups and volume-law state evolution exhibit full-rank growth with no classical compression handle.

## Scope and references

All numerical algorithms used here (stochastic Lanczos quadrature, deflated Hutchinson trace estimation, Jackson-damped Chebyshev KPM, canonical thermal typicality, Gottesman-Knill tableau updates, and length-squared sampling) are established classical methods; full literature references live in [`THEORY.md`](../../THEORY.md). Wall-clock runtimes vary with CPU cache and thread count, while the $O(D)$ memory and matvec scaling (versus $O(D^3)$ time and $O(D^2)$ storage for dense diagonalization) is structural.

```bash
for f in examples/quantum/*.py; do python3 "$f"; done
```

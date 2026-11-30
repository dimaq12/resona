# resona 4.0.0 — release notes

**Matrix-free operator spectroscopy, free resolvent calculus, and defect geometry.**
`resona` needs only the action `v ↦ Av` of an operator. From it, it reads the
spectral measure, composes free operators through the R/S-transforms, linearizes
nonlinear and transport dynamics, and certifies what it reports.

Every number below is printed by a test, by `examples/v4_showcase.py`, or by a
measurement recorded in `TASKS.md`. Nothing is a target.

## 1. The release in three lines

- **Fourteen new instruments with ground-truth checks.**
  - `Cloud.certify`, `defect_phase`, `hard_points(E=None | "auto")`.
  - `weyl_exponent`, `mp_rank`, `order_matrix`.
  - `shadow_rom`, `koopman(affine=True)`, `wkernel.hessian`.
  - `shock_time(caustic=True)`, the cross-size `beta` transfer, `from_measure(ref_measure=)`, the typical LDOS.
  - A leave-one-out `rie_clean` default.
- **Faster core, same numbers.** Up to 450× faster (`free_cumulants`). Results agree bit for bit, or to ~1e-14 where the arithmetic order changed.
- **Fixes and seams.** Both GitHub issues (#1 `koopman` complex, #2 `rie_clean` spikes) are fixed in code. Several silent-wrong-number bugs are fixed. `__all__` and capability introspection are added. The lifted reads get `with_err=True`.

**Gallery ratchet** (`.audit/`, restored from a backup), 3.2.0 vs 4.0 on a second machine:
- all 63/64 stands exit 0; 36 identical, 11 differ only in timing;
- of 16 flagged: 9 are timing columns or ~1e-15 rounding, 5 are intended changes (`shock_time` bisection, the new RIE, more accurate tracking stands), 2 are pre-existing non-determinism (`edge_weight_recovery`'s scipy FD baseline varies between runs of 3.2.0 itself; `inverse_spectral`'s regularized column moves under 1e-15 noise);
- convergence gate: 4/4 certificates pass, 0 new discarded solver flags.

## 2. Twelve head-to-heads — `python3 examples/v4_showcase.py`

| primitive | resona 4.0 vs truth | textbook baseline |
|---|---|---|
| `lift.shadow_rom` — travelling soliton, rank 2 | 4.8e-15 (forecast +30 steps 9.7e-15) | POD 87% |
| `lift.koopman(affine=True)` — GD fixed point w* | 9.5e-6 | plain DMD: spurious \|λ\| = 1.009 |
| `Cloud.certify` — Grcar(200) ⊕ 5 planted modes | 5 modes to 8.9e-15; 96 → 44 Ritz values | raw Arnoldi cloud |
| `cost.weyl_exponent` — n^1.5 through +1000 and a resolvent | 6.7e-16 | log-ratio −1.49 / 1.490 |
| `flow.shock_time(caustic=True)` — weights 0.2/0.8 | exact (1.1546191188149937) | 2%-fill scan 64% off |
| `free.order_matrix` — Thue–Morse vs ABAB, 4096 gates | Trotter error 1.1e-7 | ABAB 3.4e-4 (3034×) |
| `defect.defect_phase` — advection–diffusion | λ_R + iλ_I to 3.6e-6, signed | \|D_n\| is blind to the sign |
| `from_measure(ref_measure=)` — Sturm–Liouville, 12/40 modes | potential error 13.6% | unshifted tail 236% |
| `cost.mp_rank` — rank 60, N = 1000 | 1.5% (p = 128); 17% (p = 32) | naive sketch PR 56% |
| `free.rie_clean` (4.0 default) — top spike | 4.5% | 3.x RIE 69% |
| `wkernel.hessian` — avoided-crossing apex, W = 0 | ∓1/Δ to 7.1e-15 | W = 0: first order is blind |
| `local_density(typical=True)` — 3D Anderson | ρ_typ/ρ_mean 0.88 → 0.02 (W 0.5 → 30) | the mean alone has no order parameter |
| `beta_spectrum(ref=(λ_D1, λ_D2))` | TFIM 0.33%, TB2D 0.83%, HO 0.002% / 0.074% | Beta 0.54 / 2.61 / 0.012 / 0.115% |
| `hard_points(E=None)` — periodic TFIM | g* = 1.00 (ln g, step 0.02) | control without transition 4.3× lower |
| `hard_points(E="auto")` — SSH shifted by an unknown μ | k* = 0.00 | E = 0: k* = −0.60 (blind) |

## 3. New primitives by module — with their limits

- **`cloud`**
  - `c = resona.cloud(A); c.certify(tol)`. Free Arnoldi residuals `|h_{m+1,m}|·|e_mᵀy|`.
  - *Limit:* certifies ε-pseudospectrum membership, not closeness to an eigenvalue. On Grcar, certified points can sit 0.8 away from one.
- **`defect`**
  - `defect_phase(P_n, P_2n, t, n, P_4n=, P_0=)`. *Limit:* asymptotic in \|tλ\|²/n.
  - `hard_points(..., E=None)` (blind Ω₂ curvature, no CG). *Limit:* it reads global, many-body reshaping; one gap closing in a single band barely moves it (contrast 1.2). A scale parameter is best scanned in ln g.
  - `hard_points(..., E="auto")` (resolvent at the barycentre Tr H/N). *Limit:* assumes the closing is at the band centre.
- **`cost`**
  - `weyl_exponent(levels, k=2)`. *Limit:* asymptotic; on a 2D Weyl law at N = 4096 it reads 0.956.
  - `mp_rank(A, probes)`. *Limit:* a participation ratio, not an exact rank.
- **`free`**
  - `order_matrix(seq, whiten=)`. The whitened Z tests ORDER; the raw K sizes the commutator.
  - `rie_clean(λ, q)` is now leave-one-out with density-weighted self-term.
    - 84 held-out Wisharts: Frobenius 62.0 → 6.2; bulk better than 3.x in 77/84.
    - Warns at N < 30; clips to [0, max λ]. `loo=False` gives 3.x.
- **`flow`**
  - `shock_time(caustic=True)`: Biane's criterion, root of Σw/(u−λ)³ = 0.
  - *Limit:* it reads the measure as given; SLQ weights are not exactly ½/½.
- **`lift`**
  - `shadow_rom(U, rank)`. *Limit:* built for transport; it ties POD on diffusion (5.8% vs 5.9%).
  - `koopman(X, affine=True)` → `predict(steps)`.
  - Complex snapshots are kept.
- **`wkernel`**
  - `hessian(λ, V, Bs)`. *Limit:* needs simple λ_i.
- **`beta`**
  - `beta_spectrum / beta_from(..., ref=(λ_D1, λ_D2))`, with γ-attenuated residual transfer.
  - *Limit:* the 2.5 in γ was tuned on four systems. Held out on ten more: 9 wins, 1 tie, 0 losses.
- **`spectral`**
  - `from_measure(..., ref_measure=)`: Weyl-shifted tail completion.
  - `local_density(H, V(N,S), xs, typical=)`: block LDOS and its geometric mean.
  - `apply(A, f, V(N,p))`: block right-hand sides.

## 4. Speed — before vs after (same machine, best-of runs)

| call | before | after | speed-up | agreement |
|---|---|---|---|---|
| `free.free_cumulants` (N = 30) | 99 ms | 0.22 ms | 450× | identical |
| `free.moments_from_cumulants` | 108 ms | 0.93 ms | 115× | identical |
| `thermal.correlator` (L = 8, t ≤ 5) | 10.9 s | 0.16 s | 70× | 8e-15 (falls back if the Krylov check fails) |
| `wkernel.wkernel` (N = 1500, m = 200) | 555 ms | 28 ms | 20× | identical |
| `grad_trace` (N = 2000, 16 probes) | 1187 ms | 253 ms | 4.7× | identical |
| `apply` on a block of 16 RHS | 845 ms | 239 ms | 3.5× | 6e-15 |
| `Spectral.of`, N = 120…1000 / 2000 | — | — | 1.4–2.9× / 3–8× | ~1e-14 |
| `brown.brown_boxplus` | 8.60 s | 4.12 s | 2.1× | 2.4e-14 |
| `brown.log_potential(exact=True)` 41×41 | 4045 ms | 2059 ms | 2.0× | identical |
| matrix-free `log_potential`: operator calls | 4620 | 2310 | 2× fewer calls | identical |
| `flow.shock_time` (±2) | 6388 ms | 1319 ms | 4.8× | resolution, not bias |
| `flow.shock_time(caustic=True)` | — | ~0.2–0.3 ms | — | exact |

## 5. Fixed and sealed

**Silently wrong numbers**
- **GitHub #1.** `lift.koopman` dropped the imaginary part of complex snapshots.
- **GitHub #2.** `free.rie_clean` annihilated isolated spikes and was not scale-covariant. The issue's case 0.008 now comes back as 55647.
- **`lift.cauchy` with an array `z`.** It returned one wrong scalar when `len(z)` equalled the number of nodes, and crashed otherwise.
- **`wkernel.track`.** Bijective (Hungarian) mode matching; deterministic ARPACK start vector.
- **`cloud`.** Exact conjugate pairs for real operators.
- **`brown._free_add_dos`.** The fixed point now converges; the 54 non-convergence warnings in `brown_boxplus` are gone.
- **Docs.** Two Carleman doc snippets that had crashed since 3.2.0. The stale advice that `exp(-iHt)` needs `hermitian=False`.

**API seams**
- `__all__` in all 14 modules.
- `Spectral.capabilities`.
- `Spectral(N=None)` `repr` no longer crashes.
- The complex-node guard.
- `with_err=True` on `cauchy`, `r`, `s`, `freeness_defect` and `cross_moment`.

**What did NOT reproduce from the 4.0 specs** — not shipped, or shipped with the measured number instead:
- Krylov-subspace recycling for matrix-free Brown and pseudospectrum: worse than SLQ at equal time.
- The einsum re-orthogonalisation: slower than the loop.
- A universal Beta edge-correction constant: −10% max error, not 35×.
- DCT coherence for the beta pair: worse in 11 of 15 systems.
- Claimed figures such as "25 000× more accurate `shock_time`", "precision 1.0 ghost certificate" and "472× contrast".

## 6. Check it yourself

```bash
pip install -e ".[test,exact]"
pytest -q                                           # 263 passed, 7 skipped
python3 examples/v4_showcase.py                     # 12 acts + scoreboard, ~6–8 s
python3 examples/quantum/golden_quantum_scars.py    # PXP Rydberg scars (L=6, 18) & golden Harper edges
```

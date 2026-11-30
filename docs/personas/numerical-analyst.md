# resona for numerical analysts

You care about what's *provable*: certified enclosures, convergence orders,
where precision dies and why.  resona's epistemics are built for you — every
stochastic read offers an error bar, every theorem-backed read a certificate,
and the discretization error of a legacy solver is treated as a SIGNAL.

Your first five tasks:

| task | call |
|---|---|
| certified enclosure of vᵀf(A)v (Gauss–Radau, provable) | `resona.quadform(mv, "inv", v, certified=True, support=(a, None))` |
| separate k-truncation error from Monte-Carlo error in a trace | `s.trace_certified("log", support=…)` vs `s.trace("log", with_err=True)` |
| read the GENERATOR out of a solver's defect (D_n = P_n − P_2n) | `resona.defect.generator_read(P_n, P_2n, t, n)` — the Richardson gap as spectroscopy |
| follow eigenvalues through crossings along a parameter path | `resona.wkernel.track(A0, Bs, path)` (continuation: 8.9e-15 where sorting breaks by O(1)) |
| solve to full precision near a defective cluster (ε^{1/q} catastrophe) | `resona.solve.catastrophe_solve(coeffs_exact, target_digits=15)` — auto-budgets dps = q×target |

New in 4.0:

| task | call |
|---|---|
| certify Arnoldi Ritz values from the Arnoldi relation | `resona.cloud(A, k=48, probes=2).certify(0.02)` — Grcar ⊕ 5 planted modes: 96 → 44 values, all 5 inside to 8.9e-15. Honest: proves θ ∈ Λ_ε(A), not eigenvalue proximity (certified points can sit 0.8 away) |
| complex dispersion (damping AND sign) from the BE defect | `resona.defect.defect_phase(P_n, P_2n, t, n, P_4n=P_4n)` — advection–diffusion modes \|k\| ≤ 8 to 3.6e-6; asymptotic in \|tλ\|²/n |
| the second-order (commutator) coordinate of a splitting schedule | `resona.free.order_matrix(seq, whiten=False)` — Thue–Morse K ≡ 0: Trotter error 1.1e-7 vs ABAB 3.4e-4 at 4096 gates |

The defect-calculus stance: when a solver at resolution n disagrees with
itself at 2n, that disagreement has the exact form (t²/4n)·A²e^{−tA}u₀ —
an *observable* of the operator.  resona reads it instead of merely
extrapolating it away.

Worked examples: [`v4_showcase.py`](../../examples/v4_showcase.py) (acts 3, 6, 7),
[`certified_logdet.py`](../../examples/certified_logdet.py),
[`defect_spectroscopy.py`](../../examples/defect_spectroscopy.py),
[`spectra_to_machine_precision.py`](../../examples/spectra_to_machine_precision.py)
(machine precision on ALL eigenvalues, matrix-free).  Guides:
[precision-and-defects](../precision-and-defects.md),
[inverse-problems](../inverse-problems.md).

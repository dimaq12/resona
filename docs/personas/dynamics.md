# resona for dynamics & data people

You have trajectories — sensors, simulations, markets — and you want the
*operator* behind them: frequencies, damping, stability, predictability.

Your first five tasks:

| task | call |
|---|---|
| turn a time series into an operator (Koopman/DMD) | `mv, rmv, r = resona.lift.koopman(delay_stack(sig, d))` |
| its frequencies & damping (complex spectrum) | `resona.cloud(mv, r).nodes` — on the unit circle = conservative, inside = decaying |
| is the dynamics linearizable AT ALL? | `resona.cost.is_extractable(sig)` + the `lift_rank` growth curve |
| stability of a non-Hermitian system (transient growth) | `resona.cloud(mv, N).abscissa()` — the NUMERICAL abscissa, the honest transient read |
| evolve / filter with the operator you found | `resona.apply(mv, f, x)` |

New in 4.0:

| task | call |
|---|---|
| reduce / forecast TRANSPORT (travelling waves, fronts) | `rec, predict_at = resona.lift.shadow_rom(U, rank=2)` — travelling sech²: 4.8e-15 at rank 2, forecast +30 steps 9.7e-15, POD rank 2 87%. Honest: on a diffusing field it ties POD (5.8% vs 5.9%) |
| fixed point of an affine iteration, no gradients | `resona.lift.koopman(X, affine=True)` → `predict(np.inf)` (w* to 9.5e-6) |
| keep only trustworthy Ritz values of the cloud | `resona.cloud(mv, N).certify(tol)` — zero extra matvecs; proves ε-pseudospectral membership, not proximity to an eigenvalue |

Calibration you can quote: on a Van der Pol limit cycle the Koopman base
frequency lands within 3×10⁻⁴ Hz of the FFT peak — **finer than the FFT's own
1×10⁻³ bin**; on Lorenz the same dials honestly refuse (all modes decay, the
delay-embedding rank grows without closing — chaos has no finite linear
chart, and resona says so instead of hallucinating one).

Worked examples: [`v4_showcase.py`](../../examples/v4_showcase.py) (acts 1–3),
[`science/koopman_dynamics.py`](../../examples/science/koopman_dynamics.py),
[`science/lorenz_control.py`](../../examples/science/lorenz_control.py),
[`signals.py`](../../examples/signals.py).  Guides:
[lifting-nonlinear](../lifting-nonlinear.md),
[measuring-difficulty](../measuring-difficulty.md).

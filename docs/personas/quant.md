# resona for quants & statisticians

You have covariance/kernel matrices too large to factor, eigenvalues
contaminated by sampling noise, and risk numbers that need to be *defensible*.
resona reads spectral quantities from matvecs alone — and tells you how much
to trust each read.

Your first five tasks:

| task | call |
|---|---|
| log-det of a kernel/covariance, no Cholesky | `resona.of(mv, N, deflate=64).trace("log")` |
| …with a PROVABLE bracket (audit-grade) | `s.trace_certified("log", support=(jitter, None))` |
| clean a noisy sample covariance (RIE, the Ledoit–Péché estimator) | `resona.free.rie_clean(eigs, q=N/T)` |
| detect real factors vs noise (the BBP threshold) | `resona.of(mv, N).extreme()[1]` — outliers above the bulk edge are real; see [`spike_detection.py`](../../examples/spike_detection.py) |
| effective number of factors (participation) | `s.effective_rank(with_err=True)` |

New in 4.0:

| task | call |
|---|---|
| clean a covariance WITHOUT shrinking its factor spikes | `resona.free.rie_clean(eigs, q=N/T)` (4.0 default) — top spike 56.8 vs oracle 59.5 (4.5%), 3.x RIE 18.6 (69% off); bulk 2.14 → 1.99 Frobenius |
| rank + effective rank of a factor operator from p matvecs | `sketch_rank, eff_rank = resona.cost.mp_rank(A, probes=128)` — 1.5% at p = 128, 17% at p = 32 (rank-60 test); the naive sketch PR is 56% off |

The two keywords that pay your bills: `deflate=K` makes the top-K eigenpairs
(your factor spikes) **exact atoms** — variance on spiked traces drops orders
of magnitude; `trace_certified` returns a Gauss–Radau bracket the true value
provably lives in (truncation error, separated from sampling error).

Worked examples: [`v4_showcase.py`](../../examples/v4_showcase.py) (act 9),
[`covariance_cleaning.py`](../../examples/covariance_cleaning.py)
(RIE beats both the raw sample and naive shrinkage, measured),
[`killer_tasks.py`](../../examples/killer_tasks.py) task 1 (GP log-det, 0.5%
matvec-only).  Guides: [reading-spectra](../reading-spectra.md),
[composing-operators](../composing-operators.md).

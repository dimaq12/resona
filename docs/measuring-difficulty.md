# Measuring Difficulty, Signal Rank, and Spectral Structure

Before committing hours of compute to diagonalize an operator, fit a reduced model, or invert a noisy matrix, it pays to measure how much genuine dimensionality or dynamical complexity the problem actually carries. Across `operator`, `rmt`, and `solve`, `resona` exposes cheap structural diagnostics that separate low-rank or integrable problems from genuinely full-rank, chaotic, or ill-conditioned ones.

## Effective rank and unbiased sketch rank (`effective_rank` and `rmt.mp_rank`)

For a positive semidefinite operator `A`, `HermitianSpectrum.effective_rank()` computes the participation ratio `(Tr A)² / Tr(A²)`, which acts as a continuous count of active modes between `1` (rank-one spike) and `N` (flat identity).

When `A` is rectangular, non-Hermitian, or a raw `(n_samples, n_features)` data matrix `X` (use `center=True` to remove column means implicitly), `rmt.mp_rank(A, probes=64)` applies `p` random Gaussian sketch vectors and returns `(sketch_rank, participation_ratio)`. Crucially, the participation ratio of `A Aᵀ` is estimated from unbiased `U`-statistics over distinct probe pairs; computing a naive Frobenius ratio directly on `A G` would be biased upward by probe self-contractions.

```python
import numpy as np
from resona import operator, rmt, solve

rng = np.random.default_rng(15)
N = 250
U = rng.standard_normal((N, 8))
A_low = U @ U.T / N
X_f = rng.standard_normal((N, N))
A_full = X_f @ X_f.T / N + 0.5 * np.eye(N)

er_low = operator.probe(lambda v: A_low @ v, N, probes=6, seed=1).effective_rank()
er_full = operator.probe(lambda v: A_full @ v, N, probes=6, seed=1).effective_rank()
sk_r, mp_pr = rmt.mp_rank(A_low, probes=48, seed=1)

print(f"low-rank effective_rank={er_low:.2f}  full-rank effective_rank={er_full:.1f}")
print(f"mp_rank: exact_sketch_rank={sk_r:.0f}  unbiased_pr={mp_pr:.2f}")
```

```text
low-rank effective_rank=7.09  full-rank effective_rank=174.5
mp_rank: exact_sketch_rank=8  unbiased_pr=7.48
```

## Signal spikes, singular shrinkage, and conditional covariance (`resona.rmt`)

On an `m x n` noisy data matrix `X = S + σ Z`, three `resona.rmt` routines separate genuine low-rank structure from finite-sample bulk noise:

- **`rmt.spikes(X)`:** estimates the noise standard deviation `.noise_sigma` and Marchenko-Pastur `.bulk_edge` from the median singular value and counts `.spikes` clearing the Baik-Ben Arous-Peche (`BBP`) phase-transition edge (alongside `.gd_rank`, the Gavish-Donoho rank).
- **`rmt.shrink_singular(X, method="optshrink")`:** applies optimal nonlinear singular-value shrinkage (`'optshrink'`, `'gavish_donoho'`, `'hard'`, or `'soft'`) to reconstruct `S` cleanly.
- **`rmt.conditional_covariance_spikes(X, y)`:** implements sliced average variance estimation (`SAVE`), whitening features `X` and testing quantile slices of response `y` against permutation nulls to uncover second-moment feature directions (such as `y = x_0² - x_1²`) whose linear correlation with `y` is zero.

```python
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
rng_s = np.random.default_rng(15)
m_s, n_s = 250, 100
U_sig, _ = np.linalg.qr(rng_s.standard_normal((m_s, 3)))
V_sig, _ = np.linalg.qr(rng_s.standard_normal((n_s, 3)))
S_clean = (U_sig * np.array([18.0, 12.0, 8.0])) @ V_sig.T
X_noisy = S_clean + 0.25 * rng_s.standard_normal((m_s, n_s))

sp = rmt.spikes(X_noisy)
X_shr = rmt.shrink_singular(X_noisy, method="optshrink")

X_feat = rng_s.standard_normal((500, 10))
y_quad = X_feat[:, 0] ** 2 - X_feat[:, 1] ** 2
cs = rmt.conditional_covariance_spikes(X_feat, y_quad, seed=1)

print(f"spikes={sp.spikes}  noise_sigma={sp.noise_sigma:.3f}  noisy_err={rel(X_noisy, S_clean):.3f} -> optshrink={rel(X_shr, S_clean):.3f}")
print(f"second-moment active directions on y = x0^2 - x1^2: {cs.spikes}")
```

```text
spikes=3  noise_sigma=0.251  noisy_err=1.724 -> optshrink=0.337
second-moment active directions on y = x0^2 - x1^2: 2
```

## Level statistics, universality classes, and Mobius-invariant Weyl laws

Given an ordered sequence of eigenvalues, local spacing fluctuations diagnose whether the underlying generator is integrable (uncorrelated Poisson levels that admit conserved quantities) or quantum-chaotic (repelling Wigner-Dyson levels):

- **`rmt.dyson_ensemble(beta, n)`:** generates semicircle-normalized reference eigenvalues for any Dyson index `beta > 0` (`1` for `GOE`, `2` for `GUE`, `4` for `GSE`, or general Dumitriu-Edelman tridiagonal ensembles).
- **`rmt.level_spacing_ratio(ev)`:** computes Oganesyan-Huse's unfolding-free consecutive ratio `<min(s_n, s_{n+1}) / max(s_n, s_{n+1})>` (`≈ 0.386` Poisson, `≈ 0.531` `GOE`, `≈ 0.600` `GUE`, `≈ 0.674` `GSE`).
- **`rmt.classify_ensemble(ev)`:** unfolds a smooth single-band spectrum and classifies it into `'Poisson'`, `'GOE'`, `'GUE'`, or `'GSE'` from tail-spacing rigidity.
- **`rmt.weyl_exponent(ev)`:** extracts the asymptotic growth exponent `α` of `λ_n ~ c * n^α` from four-point quantile cross-ratios. Because cross-ratios are projective invariants under every Mobius transformation `(a λ + b) / (c λ + d)`, `weyl_exponent` recovers `α` unchanged even when levels are observed through an unknown energy offset and a shift-invert resolvent `(σ - (λ + E_0))⁻¹`!

```python
ev_pois = np.cumsum(rng.exponential(1.0, 600))
ev_goe = rmt.dyson_ensemble(1, 300, seed=1)
ev_gue = rmt.dyson_ensemble(2, 300, seed=1)

r_vals = (rmt.level_spacing_ratio(ev_pois), rmt.level_spacing_ratio(ev_goe), rmt.level_spacing_ratio(ev_gue))
classes = (rmt.classify_ensemble(ev_pois)[0], rmt.classify_ensemble(ev_goe)[0], rmt.classify_ensemble(ev_gue)[0])

lev_mobius = 1.0 / (-3.0 - (np.arange(1, 2001.0) ** 1.5 + 500.0))
alpha_w, _ = rmt.weyl_exponent(lev_mobius)

print(f"spacing ratios: Poisson={r_vals[0]:.3f}  GOE={r_vals[1]:.3f}  GUE={r_vals[2]:.3f}")
print(f"classified ensembles: {classes}")
print(f"Weyl exponent through shift + resolvent (true 1.5): {alpha_w:.6f}")
```

```text
spacing ratios: Poisson=0.370  GOE=0.528  GUE=0.605
classified ensembles: ('Poisson', 'GOE', 'GUE')
Weyl exponent through shift + resolvent (true 1.5): 1.500000
```

Crucial caveat for spin chains and symmetric PDEs: always project onto a single symmetry sector before calling `level_spacing_ratio` or `classify_ensemble`. Superposing independent `GOE` blocks from different parity or momentum sectors destroys level repulsion and mimics Poisson statistics.

## Trajectory lift rank and Krylov complexity (`resona.solve`)

How do you tell from a scalar time series `s_0, s_1, ...` whether it comes from a finite-dimensional linearizable system or an irreducible wall?

- **`solve.lift_rank(signal, k=50)`:** builds the `k`-lag Hankel trajectory matrix and returns its participation ratio. By Kronecker's theorem, a sum of `r` complex exponentials has finite Hankel rank.
- **`solve.is_extractable(signal)`:** evaluates `lift_rank` across growing lag windows `(20, 40, 80, 120)` and returns `(extractable, ranks)`. Quasiperiodic dynamics saturate (`True`), whereas modular exponentiation `3^k mod p` grows linearly with the window (`False`).
- **`solve.extraction_cost(eps, dist, a, b)`** (paired with `solve.fit_cost_law`) evaluates power-law singular resolution scaling `c * eps^(-a) * dist^(-b)` near spectral edges or branch points.
- **`solve.spectral_complexity(spectrum, eps=1e-8)`:** predicts from a spectrum (or probed quadrature measure) its condition number, distinct level count, definiteness, and the classical `CG` or `MINRES` Krylov step bound `.['krylov_steps']` needed to reduce residuals by `eps`.

```python
t_sig = np.arange(300, dtype=float)
sig_quasi = np.cos(0.2 * t_sig) + 0.5 * np.sin(0.37 * t_sig)
sig_mod = np.array([pow(3, int(k), 65537) / 65537.0 for k in range(300)])

lr_q = solve.lift_rank(sig_quasi, k=50)
lr_m = solve.lift_rank(sig_mod, k=50)
ok_q, _ = solve.is_extractable(sig_quasi)
ok_m, _ = solve.is_extractable(sig_mod)

c_grid = solve.extraction_cost(np.array([1e-3, 1e-6]), np.array([0.1, 0.01]), a=0.5, b=0.5)
comp = solve.spectral_complexity(np.linalg.eigvalsh(A_full), eps=1e-8)

print(f"lift_rank (k=50): quasiperiodic={lr_q:.2f} (extractable={ok_q})  modular={lr_m:.1f} (extractable={ok_m})")
print(f"cost scaling={np.round(c_grid, 1)}  predicted_krylov_steps={comp['krylov_steps']}  condition={comp['condition']:.2f}")
```

```text
lift_rank (k=50): quasiperiodic=2.71 (extractable=True)  modular=17.4 (extractable=False)
cost scaling=[  100. 10000.]  predicted_krylov_steps=28  condition=8.75
```

## Related examples

- Spike detection and Tracy-Widom edge scaling: [`examples/spike_detection.py`](../examples/spike_detection.py) and [`examples/tracy_widom_edge.py`](../examples/tracy_widom_edge.py)
- Integrability vs quantum chaos: [`examples/quantum/integrability_detector.py`](../examples/quantum/integrability_detector.py) and [`examples/quantum/syk_chaos.py`](../examples/quantum/syk_chaos.py)
- Classical dequantization vs modular walls: [`examples/quantum/dequantize.py`](../examples/quantum/dequantize.py), [`examples/quantum/shor_wall.py`](../examples/quantum/shor_wall.py), and [`examples/spectral_phenomena/extraction_law.py`](../examples/spectral_phenomena/extraction_law.py)
- Unbiased `mp_rank` and Mobius-invariant `weyl_exponent`: [`examples/showcase.py`](../examples/showcase.py)

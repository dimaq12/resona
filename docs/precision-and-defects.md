# Precision, Defects, and Certificates

Floating-point algorithms fail quietly in three classic ways: a quadrature or Krylov truncation stops early with no rigorous error bound, a multiple or tightly clustered root wipes out half the digits of double precision, or a non-normal matrix misleads you with calm eigenvalues while its transient growth or `GMRES` residual stalls by orders of magnitude.

`resona` provides deterministic brackets, exact rational root isolation, randomized factorization witnesses, discretization defect observables, and a strict exception hierarchy so you never have to guess how many digits are real.

## Deterministic Gauss-Radau brackets: `quadform` and `trace`

For smooth spectral functions whose high-order derivatives have constant sign on `(0, ∞)`, namely `"inv"` (`1/x`), `"log"`, `"sqrt"`, and `"exp"`, Golub-Meurant quadrature turns the Lanczos recurrence into a pair of one-sided bounds. Ordinary Gauss quadrature provides one side of the bracket; Gauss-Radau quadrature with one node pinned at a known spectral lower bound `a > 0` (`support=(a, None)`) provides the opposite side.

In `operator.quadform(..., certified=True)`, there are no random probe vectors, so `[lo, hi]` is a deterministic mathematical bracket around `vᵀ f(A) v` (up to rounding in the Lanczos basis). On a `HermitianSpectrum`, `s.trace("log", certified=True, support=(a, None))` brackets the Krylov `k`-truncation error of the probe average; combine it with `s.trace("log", with_err=True)` when you also want the Monte Carlo sampling standard error across probes.

```python
import numpy as np
from fractions import Fraction
import resona
from resona import operator, algebra, defect, solve
from resona._core import freivalds

rng = np.random.default_rng(6)
N = 250
X = rng.standard_normal((N, N))
A = X @ X.T / N + 0.5 * np.eye(N)
v = rng.standard_normal(N)
exact_qf = float(v @ np.linalg.solve(A, v))

for k_step in (6, 16):
    lo, hi = operator.quadform(lambda u: A @ u, "inv", v, k=k_step, certified=True, support=(0.5, None))
    print(f"quadform k={k_step:2d}: [{lo:.8f}, {hi:.8f}]  contains_exact={lo <= exact_qf <= hi}")

for kd in (8, 20):
    s = operator.probe(lambda u: A @ u, N, krylov_dim=kd, probes=6, seed=1)
    t_lo, t_hi = s.trace("log", certified=True, support=(0.5, None))
    print(f"trace truncation kd={kd:2d}: [{t_lo:.6f}, {t_hi:.6f}]  width={t_hi - t_lo:.2e}")
```

```text
quadform k= 6: [218.70268007, 218.91706308]  contains_exact=True
quadform k=16: [218.77609777, 218.77609794]  contains_exact=True
trace truncation kd= 8: [45.802293, 45.804005]  width=1.71e-03
trace truncation kd=20: [45.803482, 45.803482]  width=1.97e-11
```

## Eigenvalue polishing and certified polynomial roots

When `operator.probe` or `s.zoom` locates an approximate eigenvalue to three digits and you need all fifteen digits of standard float64, pass that seed to `solve.rayleigh_polish(A, sigma, N=...)`. Rayleigh-quotient iteration converges cubically on Hermitian operators and returns a `RayleighResult` (a `float` subclass carrying `.iterations`, `.residual`, and `.converged`).

For algebraic polynomials `p(x) = 0`, a root of multiplicity `q` or a tight cluster of `q` nearby roots acts as a `q`-th root extractor on perturbations: standard float64 companion-matrix eigenvalues lose `(1 - 1/q)` of their digits and split real clusters into spurious complex rings. `solve.polynomial_roots_exact(coeffs)` accepts exact integer or `Fraction` coefficients (built from roots if needed via `solve.exact_polynomial`), computes Yun's exact square-free decomposition over the integers, isolates real roots with Sturm sequences, detects the cluster order `.q`, escalates decimal working precision to `.dps`, and certifies every root via Krawczyk interval contraction. Calling `result.certifies(claimed, multiplicity)` tests any candidate root list against those isolating intervals and exact multiplicities.

```python
ev = np.linalg.eigvalsh(A)
pol_eig = solve.rayleigh_polish(lambda u: A @ u, 2.0, N=N)
print(f"polished={float(pol_eig):.12f}  iters={pol_eig.iterations}  res={pol_eig.residual:.1e}  err={np.min(np.abs(ev - float(pol_eig))):.1e}")

c_mult = solve.exact_polynomial([1, 1, 1, 2, 3])
rm = solve.polynomial_roots_exact(c_mult)
print("multiple roots:", rm.roots, "mult:", rm.multiplicity,
      "valid:", rm.certifies([1, 2, 3], [3, 1, 1]), "wrong_mult:", rm.certifies([1, 2, 3], [2, 1, 1]))

c_clust = solve.exact_polynomial([1 - Fraction(1, 10**5), 1, 1 + Fraction(1, 10**5), 5])
rc = solve.polynomial_roots_exact(c_clust)
print(f"cluster q={rc.q}  dps={rc.dps}  roots={rc.roots}")
```

```text
polished=1.999413076480  iters=5  res=5.7e-16  err=8.9e-16
multiple roots: [1. 2. 3.] mult: [3 1 1] valid: True wrong_mult: False
cluster q=2  dps=45  roots=[0.99999 1.      1.00001 5.     ]
```

Remember the information limit: `polynomial_roots_exact` defeats *algorithmic* precision loss when the polynomial itself is known exactly. If the coefficients were already rounded to float64 before calling the solver, the cluster digits are gone at the input boundary; for complex roots, install `mpmath` (`pip install "resona[exact]"`), otherwise `PrecisionLoss` is raised rather than returning uncertified approximations.

## Freivalds `(V, s)` certificates on `algebra.polar`

Given a rectangular or square matrix `M`, `algebra.polar(M)` computes `M = Q P` with isometric `Q` and positive semidefinite `P`. Verifying `‖M - Q P‖` alone is unsound: flipping one singular vector's sign in both `Q` and `P` leaves the product `Q_bad P_bad == M` exact while making `P_bad` indefinite!

To seal that loophole in `O(m n)` operations without re-running an `SVD`, `PolarResult` stores an eigen-witness `(V, s)` for `P = V diag(s) Vᴴ` and runs a 30-vector Freivalds check (`pol.certificate`, also callable directly via `resona._core.freivalds(M, Q, V, s)`):
1. `psd`: checks `s >= 0`.
2. `orthogonality` and `isometry`: checks `Vᴴ V = I` and `Qᴴ Q = I` on random probes.
3. `identity`: checks `M (V r) == Q (V (s * r))` on random probes against machine-rounding bounds.

```python
M_p = rng.standard_normal((90, 60))
pr = algebra.polar(M_p)

U_s, s_s, Vt_s = np.linalg.svd(M_p, full_matrices=False)
Q_bad = pr.factor - 2.0 * np.outer(U_s[:, -1], Vt_s[-1])
s_bad = s_s.copy(); s_bad[-1] = -s_bad[-1]

c_indef = freivalds(M_p, Q_bad, Vt_s.T, s_bad)
c_forged = freivalds(M_p, Q_bad, Vt_s.T, np.abs(s_bad))

print("valid polar certificate:", pr.certificate.accept)
print("flipped sign (honest s): accept=", c_indef.accept, "psd_ratio=", round(c_indef.ratios["psd"], 1))
print("flipped sign (forged |s|): accept=", c_forged.accept, "identity_ratio=", round(c_forged.ratios["identity"], 1))
```

```text
valid polar certificate: True
flipped sign (honest s): accept= False psd_ratio= 2977018488537.0
flipped sign (forged |s|): accept= False identity_ratio= 56003482952.8
```

## Discretization defects as observables

When a time-stepper or quadrature rule runs at step count `n` and `2n`, their difference `D_n = P_n - P_{2n}` (`defect.discretization_defect`) is more than throwaway truncation error:

- **`defect.richardson_extrapolate(P_n, P_2n, p=...)`** cancels the `O(n^-p)` leading error term (`defect.richardson_limit` extrapolates a sequence of resolutions).
- **`defect.generator_symbol(P_n, P_2n, t, n, converged=True, P_4n=P_4n)`** extracts the generator action `A² exp(-t A) u_0` directly from three backward-Euler runs at `n, 2n, 4n`, returning `(symbol_estimate, rel_discrepancy)` so you know whether `n` has entered the asymptotic regime.
- **`defect.band_barycentres(power, bands, coords=...)`** compresses the modal defect power `|D̂_n|²` in each frequency shell into an energy-weighted wavenumber barycentre and total amplitude `(kbar, signal)`, avoiding the zero-divide instabilities of pointwise ratio estimators.

```python
nx_d = 64
ks_d = np.fft.fftfreq(nx_d, 1.0 / nx_d)
lam_d = 0.05 * ks_d ** 2
x_grid = np.linspace(0, 2 * np.pi, nx_d, endpoint=False)
u0_d = np.cos(2 * x_grid) + 0.5 * np.cos(5 * x_grid)

def be_heat(n_steps, t=1.0):
    dt = t / n_steps
    return np.fft.ifft(np.fft.fft(u0_d) / (1.0 + dt * lam_d) ** n_steps).real

P1, P2, P4 = be_heat(128), be_heat(256), be_heat(512)
u_exact = np.fft.ifft(np.fft.fft(u0_d) * np.exp(-lam_d)).real
D_be = defect.discretization_defect(P1, P2)
R_be = defect.richardson_extrapolate(P1, P2, p=1)

sym_conv, rel_dev = defect.generator_symbol(P1, P2, 1.0, 128, converged=True, P_4n=P4)
sym_true = np.fft.ifft(np.fft.fft(u0_d) * (lam_d ** 2) * np.exp(-lam_d)).real

power = np.abs(np.fft.rfft(D_be)) ** 2
kbar, amp = defect.band_barycentres(power, [np.arange(1, 4), np.arange(4, 8)], coords=np.arange(len(power), dtype=float))

print(f"BE error={np.linalg.norm(P2 - u_exact):.2e} -> Richardson={np.linalg.norm(R_be - u_exact):.2e}")
print(f"generator_symbol rel_err={np.linalg.norm(sym_conv - sym_true) / np.linalg.norm(sym_true):.2e}  cert_dev={rel_dev:.2e}")
print("active mode barycentres:", np.round(kbar, 3), "amplitudes:", np.round(amp, 4))
```

```text
BE error=2.50e-03 -> Richardson=8.51e-06
generator_symbol rel_err=1.22e-05  cert_dev=2.56e-03
active mode barycentres: [2. 5.] amplitudes: [0.002  0.0139]
```

Both excited Fourier modes (`k = 2` and `k = 5`) are recovered cleanly from the solver's truncation error alone.

When testing a general time-stepping routine `step(u, dt)` of nominal order `p`, checking three-grid convergence `log2(‖U_n - U_{2n}‖ / ‖U_{2n} - U_{4n}‖) ≈ p` alone cannot catch a bug that converges smoothly at order `p` to the *wrong* generator `L`. `defect.semigroup_certificate(step, u0, t, n_steps, *, nominal_order=1, rtol=0.1, safety=2.0, generator=None)` runs `n, 2n, 4n` steps and, when `generator=L` is given, extrapolates `(step(u0, h) - u0) / h - L u0` as `h -> 0` by Neville's tableau, classifying `'accept'`, `'roundoff'`, `'pre_asymptotic'`, `'unstable'`, or `'inconsistent'`:

```python
V_pot = 0.4 + 0.3 * np.cos(x_grid)
L_gen = lambda u: np.fft.ifft(-lam_d * np.fft.fft(u)).real - V_pot * u
step_good = lambda u, dt: np.exp(-0.5 * dt * V_pot) * np.fft.ifft(np.exp(-dt * lam_d) * np.fft.fft(np.exp(-0.5 * dt * V_pot) * u)).real
step_wrong = lambda u, dt: np.exp(-0.25 * dt * V_pot) * np.fft.ifft(np.exp(-dt * lam_d) * np.fft.fft(np.exp(-0.25 * dt * V_pot) * u)).real

sc_ok = defect.semigroup_certificate(step_good, u0_d, 1.0, 16, nominal_order=2, generator=L_gen)
sc_bad = defect.semigroup_certificate(step_wrong, u0_d, 1.0, 16, nominal_order=2, generator=L_gen)
print(f"good Strang: verdict={sc_ok.verdict} p_obs={sc_ok.p_obs:.3f} E_est={sc_ok.E_est:.2e}")
print(f"wrong 0.5*V: verdict={sc_bad.verdict} p_obs={sc_bad.p_obs:.3f} cons_limit={sc_bad.consistency_limit:.3f}")
```

```text
good Strang: verdict=accept p_obs=2.000 E_est=1.45e-06
wrong 0.5*V: verdict=inconsistent p_obs=2.000 cons_limit=0.242
```

## Pseudospectra and `smallest_singular_value`

For non-normal operators (`A A* != A* A`, quantified matrix-free by `defect.normality_defect`), transient growth and `GMRES` convergence depend on the `ε`-pseudospectrum `Λ_ε(A) = {z : σ_min(A - z I) < ε}` rather than on eigenvalues alone:

- **`defect.smallest_singular_value(A, z)`** evaluates `σ_min(A - z I)` (via dense `SVD` on arrays, or thick-restart Lanczos on `(A - z I)*(A - z I)` when given `A` and `rmatvec`).
- **`defect.pseudospectrum(A, zs, eps)`** returns a boolean mask testing `σ_min(A - z I) < eps` across points `zs`.
- **`defect.pseudospectral_radius(A, eps, z0=...)`** bisects along a ray from `z0` to measure the bloom radius (`~ eps^(1/q)` near an order-`q` Jordan block).

```python
J3 = np.diag([1.0, 1.0], 1)
zs = np.array([0.0, 0.005, 0.02])
mask = defect.pseudospectrum(J3, zs, eps=1e-6)
smin_shift = defect.smallest_singular_value(J3 + 0.1 * np.eye(3), 0.0)
rad = defect.pseudospectral_radius(J3, 1e-6, iters=30)

print(f"in 1e-6 pseudospectrum at {zs}: {mask}")
print(f"smallest_sv(J3 + 0.1 I)={smin_shift:.2e}  bloom_radius={rad:.6f}")
```

```text
in 1e-6 pseudospectrum at [0.    0.005 0.02 ]: [ True  True False]
smallest_sv(J3 + 0.1 I)=9.90e-04  bloom_radius=0.010000
```

Even though `J3 + 0.1 I` has triple eigenvalue `0.1`, its smallest singular value at `0` is `9.9e-4` (roughly `0.1³`), warning you immediately of severe ill-conditioning near the origin.

## The `ResonaError` taxonomy

Every intentional input or contract rejection raises `resona.ResonaError`, which subclasses Python's `ValueError` and carries `.code` naming one of eleven mutually exclusive leaf classes:

| Error code | Meaning |
|---|---|
| `NonFiniteInput` | `NaN` or `inf` in an array, scalar parameter, or `matvec` output |
| `InvalidArgument` | Parameter outside its valid range or an incompatible option pair |
| `ShapeError` | Mismatched dimensions, array ranks, or empty inputs |
| `OperatorAccessError` | Missing dimension `N`, missing `rmatvec`, or non-matrix where dense is required |
| `BackendMismatch` | Mixing arrays across incompatible device namespaces (e.g. NumPy and CuPy) |
| `PrecisionLoss` | Working precision cannot certify the result (also an `ArithmeticError`) |
| `UnsupportedType` | Unsupported dtype or object type (also a `TypeError`) |
| `DomainError` | Well-formed input outside the mathematical domain of the transform |
| `ModeNotSupported` | Documented option not implemented for the supplied input class |
| `NotHermitian` | Dense matrix passed with `hermitian=True` fails symmetry beyond rounding |
| `DemandViolated` | Matrix-free callable violates a declared property such as self-adjointness |

```python
for bad_call in [
    lambda: operator.probe(np.array([[1.0, 2.0], [0.0, 1.0]])),
    lambda: resona.rmt.clean_covariance(np.eye(3), 1.5, inverse=True),
]:
    try:
        bad_call()
    except resona.ResonaError as exc:
        print(exc.code, "| is ValueError:", isinstance(exc, ValueError))
```

```text
NotHermitian | is ValueError: True
DomainError | is ValueError: True
```

Iterative routines hitting `max_iter` do not raise `ResonaError`; instead, check `.converged`, `.stop_reason`, `.stalled`, or the solver's `info` integer.

## Related examples

- Certified log-determinants and quadratic forms: [`examples/certified_logdet.py`](../examples/certified_logdet.py)
- Generator symbols and dispersion from defects: [`examples/defect_spectroscopy.py`](../examples/defect_spectroscopy.py)
- Lax-Richtmyer semigroup certificates and checkpointed Duhamel adjoints: [`examples/semigroup_cert_and_duhamel.py`](../examples/semigroup_cert_and_duhamel.py)
- Pseudospectra and `GMRES` convergence: [`examples/spectral_phenomena/nonnormal_convergence.py`](../examples/spectral_phenomena/nonnormal_convergence.py)
- Machine-precision eigenvalues and root clusters: [`examples/spectra_to_machine_precision.py`](../examples/spectra_to_machine_precision.py) and [`examples/wild/certifying_catastrophe.py`](../examples/wild/certifying_catastrophe.py)

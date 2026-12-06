# Guided Tour of `resona 6.0.0`

<p align="center"><img src="assets/tour-map.svg" alt="Guided tour across the resona subsystems" width="950"></p>

Most numerical linear algebra libraries begin by asking you for the entries of an `N x N` matrix. When `N` is a hundred thousand (a graph Laplacian, a discretized partial differential equation, a neural-network Hessian, or a quantum spin chain), forming that matrix is already too expensive, and calling a dense eigensolver is out of the question.

`resona` works from a lighter contract: if you can multiply your operator by a vector, you can read its spectrum, evaluate matrix functions, bracket quadratic forms, compose operators, and diagnose numerical trouble. This eight-stop tour introduces each of the seven `resona 6.0.0` subsystems through short, runnable examples. Every block below shares one Python session and runs in about a second on a laptop.

```python
import numpy as np
from fractions import Fraction
import resona
from resona import operator, free, rmt, algebra, dynamics, defect, solve

rng = np.random.default_rng(7)
```

---

## Stop 1: Probing an operator from its `matvec`

Suppose we have a positive-definite operator `A` of dimension `N = 200`, exposed only through a function `mv(v)` that returns `A @ v`. Calling `operator.probe` runs stochastic Lanczos quadrature: it applies `mv` along a small batch of random starting vectors and builds a quadrature approximation to the spectral measure of `A`.

Passing `certify=True` adds one extra Lanczos pass to attach a `KrylovCert`, which checks the Frobenius-Paige residual of the three-term recurrence and measures any loss of orthogonality.

```python
N = 200
X = rng.standard_normal((N, N))
A = X @ X.T / N + 0.5 * np.eye(N)
mv = lambda v: A @ v

s = operator.probe(mv, N, probes=6, certify=True, seed=1)
lo, hi = s.extreme()
val, err = s.trace(np.log, with_err=True)
exact_logdet = np.linalg.slogdet(A)[1]
cert = s.krylov_cert

print(f"support=[{lo:.3f}, {hi:.3f}]  logdet={val:.2f} +/- {err:.2f} (exact {exact_logdet:.2f})")
print(f"certified={cert.certified}  residual={cert.residual_bound:.1e}  orth_loss={cert.orthogonality_loss:.1e}")
```

```text
support=[0.500, 4.418]  logdet=37.95 +/- 4.02 (exact 37.72)
certified=True  residual=1.0e-15  orth_loss=2.9e-15
```

From one `HermitianSpectrum` object you can evaluate any smooth spectral trace (`s.trace`), inspect spectral edges (`s.extreme`), plot a broadened density of states (`s.density`), or slice interior intervals (`s.zoom`). The standard error from `with_err=True` measures the Monte Carlo scatter across probes; see [reading-spectra](reading-spectra.md) for variance reduction via `deflate`.

---

## Stop 2: Certified quadratic forms and operator functions

Often we do not need the full trace of `f(A)`, only its action on a single vector `b`: either the scalar quadratic form `bᵀ f(A) b` (for example, a Gaussian-process posterior variance `bᵀ A⁻¹ b`) or the vector `f(A) b` (solving `A x = b`, diffusing heat `exp(-t A) b`, or evolving a quantum state `exp(-i t H) b`).

For functions whose derivatives have known sign (`"inv"`, `"log"`, `"sqrt"`, `"exp"`), Golub-Meurant quadrature pairs standard Gauss nodes with Gauss-Radau nodes pinned at a known lower bound of the spectrum. Because `operator.quadform` uses `b` directly without random probes, `certified=True` returns a deterministic interval `[lo, hi]` guaranteed to contain `bᵀ f(A) b` in exact arithmetic. Meanwhile, `operator.apply` evaluates `f(A) b` on the Krylov subspace directly.

```python
b = rng.standard_normal(N)
lo_q, hi_q = operator.quadform(mv, "inv", b, k=16, certified=True, support=(0.5, None))
exact_q = float(b @ np.linalg.solve(A, b))

x = operator.apply(mv, lambda l: 1.0 / l, b, k=48)
u = operator.apply(mv, lambda l: np.exp(-0.2 * l), b, k=32)

print(f"bracket=[{lo_q:.8f}, {hi_q:.8f}]  contains_exact={lo_q <= exact_q <= hi_q}")
print(f"solve_residual={np.linalg.norm(A @ x - b) / np.linalg.norm(b):.1e}  diffused_norm={np.linalg.norm(u):.3f}")
```

```text
bracket=[148.14948703, 148.14948710]  contains_exact=True
solve_residual=2.5e-15  diffused_norm=9.488
```

Sixteen Lanczos steps pin down `bᵀ A⁻¹ b` to seven decimal places, and 48 steps solve `A x = b` to machine precision. More details are in [precision-and-defects](precision-and-defects.md) and [solving-and-evolving](solving-and-evolving.md).

---

## Stop 3: Composing spectra with free probability

Suppose you know the spectra of two operators `A` and `B`, measured separately, and want the spectrum of `A + B`. If their eigenbases are in generic relative position (asymptotically free, as happens when `B` is rotated by a random orthogonal matrix), Voiculescu's free additive convolution `free.boxplus` predicts the moments of `A + B` from the individual spectral measures alone, without ever applying `A + B` jointly.

Because freeness is a strong geometric assumption rather than an automatic property, `free.freeness_defect` tests it from matrix-vector products by estimating the alternating centered trace `|τ(Å B̊ Å B̊)|`. Within the same subsystem, `free.caustic_time` solves Biane's algebraic equation for the exact variance `t_c` at which two separated spectral bands merge under semicircular disorder (`A + sqrt(t) W`).

```python
Q, _ = np.linalg.qr(rng.standard_normal((N, N)))
B = Q @ np.diag(np.linspace(-0.5, 0.5, N)) @ Q.T
sB = operator.probe(lambda v: B @ v, N, probes=6, seed=2)

m_free = free.boxplus(s, sB, order=3)
ev_sum = np.linalg.eigvalsh(A + B)
m_true = np.array([np.mean(ev_sum ** p) for p in (1, 2, 3)])

d_free = free.freeness_defect(mv, lambda v: B @ v, N, probes=12)
d_corr = free.freeness_defect(mv, lambda v: A @ (A @ v), N, probes=12)
tc = free.caustic_time((np.array([-1.0, 1.0]), np.array([0.25, 0.75]))).t_c

print("boxplus moments:", np.round(m_free, 3), "true:", np.round(m_true, 3))
print(f"defect(A, B)={d_free:.1e}  defect(A, A^2)={d_corr:.1f}  caustic_t={tc:.6f}")
```

```text
boxplus moments: [1.48  3.173 8.354] true: [1.491 3.291 9.079]
defect(A, B)=5.5e-03  defect(A, A^2)=63.3  caustic_t=1.098373
```

`A` and `B` have a near-zero freeness defect (`5.5e-3`), so `boxplus` tracks the true moments closely; `A` and `A²` share an eigenbasis, and `freeness_defect` immediately flags them (`63.3`). See [composing-operators](composing-operators.md).

---

## Stop 4: Separating signal from finite-sample noise

When you form a sample covariance `C = Rᵀ R / T` from `T = 200` observations of `p = 80` variables, finite-sample fluctuations spread a unit-variance bulk across the Marchenko-Pastur interval `[(1 - sqrt(p/T))², (1 + sqrt(p/T))²]` and severely bias `C⁻¹`.

`rmt.spikes` fits the noise floor and counts how many singular values of `R` clear the Baik-Ben Arous-Peche threshold. `rmt.clean_covariance` applies the leave-one-out rotation-invariant estimator to shrink noisy bulk eigenvalues while preserving genuine spikes; passing `inverse=True` returns a cleaned precision matrix that avoids the eigenvalue blow-up of naive matrix inversion.

```python
p, T = 80, 200
Sigma = np.diag(np.r_[25.0, 12.0, 6.0, np.ones(p - 3)])
R = np.random.default_rng(2).standard_normal((T, p)) @ np.sqrt(Sigma)

sp_mod = rmt.spikes(R)
C = R.T @ R / T
P_true = np.linalg.inv(Sigma)
P_clean = rmt.clean_covariance(C, p / T, inverse=True).matrix
rel = lambda M, M0: np.linalg.norm(M - M0) / np.linalg.norm(M0)

print(f"detected_spikes={sp_mod.spikes}  bulk_edge={sp_mod.bulk_edge:.2f}")
print(f"precision relative error: naive={rel(np.linalg.inv(C), P_true):.3f} -> cleaned={rel(P_clean, P_true):.3f}")
```

```text
detected_spikes=3  bulk_edge=2.53
precision relative error: naive=1.428 -> cleaned=0.102
```

All three planted factors (`25, 12, 6`) stand clear of the bulk edge at `2.53`, and rotation-invariant precision cleaning cuts the relative Frobenius error of the inverse covariance from `143%` down to `10.2%`. Read more in [composing-operators](composing-operators.md) and [measuring-difficulty](measuring-difficulty.md).

---

## Stop 5: Certified matrix factorizations and subspace geometry

Standard library routines ask you to trust their output blindly. In `resona.algebra`, factorizations carry fast, independently verifiable certificates.

`algebra.polar(M)` factors `M = Q P` into an isometric polar factor `Q` and a positive semidefinite factor `P`. Checking `‖M - Q P‖` alone cannot catch a sign flip that makes `P` indefinite, so `PolarResult` exposes an eigensystem witness `(V, s)` for `P = V diag(s) Vᴴ` and verifies `s >= 0`, `Vᴴ V = I`, and `M (V r) = Q (V (s * r))` on 30 random Freivalds probes. Similarly, `algebra.joint_diag` finds an orthogonal or unitary basis that approximately diagonalizes a family of commuting operators and certifies stationarity and orthogonality.

```python
M5 = rng.standard_normal((60, 40))
pol = algebra.polar(M5)

U_jd, _ = np.linalg.qr(rng.standard_normal((10, 10)))
ops = [U_jd @ np.diag(rng.uniform(-2, 2, 10)) @ U_jd.T for _ in range(3)]
jd = algebra.joint_diag(ops)

print(f"polar_accept={pol.certificate.accept}  witness_shapes=({pol.V.shape}, {pol.s.shape})")
print(f"joint_diag: off_F={jd.off_F:.1e}  converged={jd.converged}  accept={jd.certificate.accept}")
```

```text
polar_accept=True  witness_shapes=((40, 40), (40,))
joint_diag: off_F=5.9e-15  converged=True  accept=True
```

---

## Stop 6: Learning linear dynamics from nonlinear data

Nonlinear or affine evolution laws become tractable when expressed in coordinates where the propagator is linear. `resona.dynamics` provides three complementary tools:

1. `dynamics.koopman` fits a reduced linear operator to trajectory snapshots. With `affine=True` (the default), it works on state increments so a nonzero equilibrium `w*` does not masquerade as an unstable mode, and decides discrete-time stability via an exact rational Schur-Cohn test.
2. `dynamics.reduced_order_model` decomposes space-time fields into Fourier modulus and unwrapped phase, compressing translating solitons to rank 2 where standard proper orthogonal decomposition (`POD`) requires dozens of modes.
3. `dynamics.track_branches` follows eigenvalues of `A(k) = A0 + Σ k_j B_j` along a parameter path by eigenvector continuation, keeping branch labels consistent right through exact crossings.

```python
d = 20
Qh, _ = np.linalg.qr(rng.standard_normal((d, d)))
H6 = Qh @ np.diag(np.geomspace(0.08, 1.0, d)) @ Qh.T
w_star = rng.standard_normal(d)
w = np.zeros(d); snaps = [w]
for _ in range(35):
    w = w - 0.8 * H6 @ (w - w_star); snaps.append(w)
km = dynamics.koopman(np.column_stack(snaps))

xg = np.linspace(0, 2 * np.pi, 96, endpoint=False)
sol = lambda t: 1.0 / np.cosh(3.0 * (((xg - 0.05 * t) + np.pi) % (2 * np.pi) - np.pi)) ** 2
U_sol = np.column_stack([sol(t) for t in range(50)])
rec, predict_at = dynamics.reduced_order_model(U_sol, rank=2)

A0 = np.diag([-1.0, 1.0]); B1 = np.diag([1.0, -1.0])
lams, _ = dynamics.track_branches(A0, [B1], np.linspace(0.0, 2.0, 15)[:, None], steps=2)

print(f"koopman: radius={km.spectral_radius:.4f}  schur_stable={km.schur_stable}")
print(f"soliton forecast error at t=70: {rel(predict_at(70), sol(70)):.1e}")
print(f"tracked branches at k=2 (crossed at k=1): {lams[-1].round(3)}")
```

```text
koopman: radius=0.9353  schur_stable=True
soliton forecast error at t=70: 9.7e-11
tracked branches at k=2 (crossed at k=1): [ 1. -1.]
```

Notice the last line: naive eigenvalue sorting would report `[-1., 1.]` at both ends and hide the crossing at `k = 1`, whereas `track_branches` follows the first branch cleanly from `-1` to `+1`. See [lifting-nonlinear](lifting-nonlinear.md) and [inverse-problems](inverse-problems.md).

---

## Stop 7: Pseudospectra and discretization defects

Numerical errors carry geometric structure when you measure them directly instead of ignoring them:

- For a non-normal matrix such as a `3 x 3` Jordan block `J` with eigenvalue `0`, perturbations of size `ε = 1e-6` move eigenvalues onto a disk of radius `ε^(1/3) = 0.01`. `defect.pseudospectral_radius` measures this pseudospectral bloom directly from singular values of `J - z I`.
- When a quadrature rule or PDE solver runs at grid sizes `n` and `2n`, `defect.discretization_defect(P_n, P_2n)` isolates the leading asymptotic error term, and `defect.richardson_extrapolate` cancels it to boost accuracy by orders of magnitude.

```python
J = np.diag([1.0, 1.0], 1)
r_ps = defect.pseudospectral_radius(J, 1e-6, iters=30)

trap = lambda n: (np.exp(np.linspace(0, 1, n + 1)).sum() - 0.5 * (1.0 + np.e)) / n
T16, T32 = trap(16), trap(32)
D16 = defect.discretization_defect(T16, T32)
R32 = defect.richardson_extrapolate(T16, T32, p=2)

print(f"Jordan eps=1e-6 pseudospectral radius: {r_ps:.6f}")
print(f"defect={D16:.2e}  raw_err={abs(T32 - (np.e - 1)):.2e} -> richardson_err={abs(R32 - (np.e - 1)):.2e}")
```

```text
Jordan eps=1e-6 pseudospectral radius: 0.010000
defect=4.19e-04  raw_err=1.40e-04 -> richardson_err=9.10e-09
```

---

## Stop 8: Eigenvalue polishing, exact polynomial roots, and nonsmooth ravines

Our final stop visits `resona.solve` for problems where standard double-precision solvers lose digits or stall on kinks:

1. `solve.rayleigh_polish` refines an approximate Ritz value from Stop 1 to machine precision in a handful of Rayleigh-quotient iterations.
2. `solve.polynomial_roots_exact` takes exact rational coefficients (`Fraction` or `int`), detects root clusters of order `q`, escalates internal decimal precision to `dps`, and certifies real roots with Sturm sequences and Krawczyk intervals.
3. `solve.nonsmooth_ravine` minimizes nonsmooth objectives with sharp V-shaped valleys via a limited-memory space-dilation (`L-Shor`) metric.

```python
ev_A = np.linalg.eigvalsh(A)
lam_pol = solve.rayleigh_polish(mv, hi, N=N)

coeffs = solve.exact_polynomial([1 - Fraction(1, 10**5), 1, 1 + Fraction(1, 10**5), 4])
rt = solve.polynomial_roots_exact(coeffs)

def ravine_fn(z):
    d = z[1] - z[0]
    s_d = 25.0 * np.sign(d)
    return float((z[0] - 1.0) ** 2 + 25.0 * abs(d)), np.array([2.0 * (z[0] - 1.0) - s_d, s_d])

rav = solve.nonsmooth_ravine(ravine_fn, np.array([-2.0, 3.0]))

print(f"polished_eig={float(lam_pol):.12f}  error={np.min(np.abs(ev_A - float(lam_pol))):.1e}")
print(f"cluster q={rt.q}  dps={rt.dps}  roots={rt.roots}")
print(f"ravine minimum f={rav.f:.2e}  converged={rav.converged}  calls={rav.calls}")
```

```text
polished_eig=4.417683139351  error=1.1e-14
cluster q=2  dps=45  roots=[0.99999 1.      1.00001 4.     ]
ravine minimum f=1.44e-15  converged=True  calls=229
```

## Where to go next

- Browse the **[task index](README.md)** or **[`COOKBOOK.md`](../COOKBOOK.md)** to jump directly to a specific call.
- Dive into any of the seven topic guides:
  - [Reading spectra](reading-spectra.md)
  - [Composing operators](composing-operators.md)
  - [Precision and defects](precision-and-defects.md)
  - [Lifting nonlinear dynamics](lifting-nonlinear.md)
  - [Solving and evolving](solving-and-evolving.md)
  - [Inverse problems](inverse-problems.md)
  - [Measuring difficulty](measuring-difficulty.md)
- Run the thirteen head-to-head benchmarks in **[`examples/showcase.py`](../examples/showcase.py)**.

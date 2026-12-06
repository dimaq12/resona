# Solving, Evolving, and Minimizing

Once a problem is cast in terms of an operator `A` (or a nonsmooth objective with sharp ravines), you want to compute states, solutions, eigenpairs, thermal averages, or minimizers without forming dense matrices. This guide covers `operator.apply`, the matrix-free Krylov solvers and nonsmooth optimizer in `resona.solve`, and quantum typicality thermodynamics in `operator` and `dynamics`.

## Matrix-function actions: `operator.apply`

`operator.apply(matvec, f, v, k=48, hermitian=True)` computes `f(A) v` directly on a `k`-step Krylov subspace (symmetric Lanczos when `hermitian=True`, Arnoldi when `hermitian=False`). One routine handles linear solves (`1 / l`), parabolic diffusion (`exp(-t * l)`), fractional powers (`np.sqrt`), and unitary Schrodinger evolution (`exp(-1j * t * l)`):

```python
from functools import reduce
import numpy as np
from resona import operator, dynamics, solve

rng = np.random.default_rng(12)
N = 180
X = rng.standard_normal((N, N))
A = X @ X.T / N + 0.5 * np.eye(N)
b = rng.standard_normal(N)

x_app = operator.apply(lambda v: A @ v, lambda l: 1.0 / l, b, k=48)
psi_t = operator.apply(lambda v: A @ v, lambda l: np.exp(-1j * 0.5 * l), b, k=48)

print(f"apply solve residual: {np.linalg.norm(A @ x_app - b) / np.linalg.norm(b):.1e}")
print(f"unitary norm conservation: {abs(np.linalg.norm(psi_t) - np.linalg.norm(b)):.1e}")
```

```text
apply solve residual: 3.1e-15
unitary norm conservation: 8.9e-15
```

Important rule of thumb: `hermitian` describes `A`, never `f`. For unitary evolution `exp(-i t H) psi` with Hermitian `H`, keep the default `hermitian=True` so `apply` stays on the fast three-term Lanczos recurrence while retaining complex scalar weights `f(θ_i)`. Pass an `(N, p)` matrix `V` instead of a 1D vector `v` to evaluate `f(A) V` in a single block Krylov run.

## Dedicated Krylov linear and eigen solvers (`resona.solve`)

When you want adaptive stopping tolerances (`rtol`), restarts, multiple right-hand sides, or converged eigenvectors rather than a fixed `k`-step polynomial projection, use the matrix-free solvers in `resona.solve`:

- **`solve.minres(op, b, rtol=1e-12)`:** Paige-Saunders `MINRES` for symmetric or Hermitian *indefinite* systems (`info=0` verified against the true residual `‖b - A x‖`, `1` maxiter, `2` rounding stagnation).
- **`solve.gmres(op, b, restart=32, rtol=1e-12)`:** restarted `GMRES(m)` for general non-Hermitian operators.
- **`solve.block_cg(op, B, rtol=1e-7)`:** block conjugate gradients solving `A X = B` across all columns simultaneously while deflating columns as they converge.
- **`solve.eigsh(op, N, k=1, which="SA")`:** deterministic Wu-Simon thick-restart Lanczos with deflated multiplicity completion (no `ARPACK` randomness) for smallest (`"SA"`) or largest (`"LA"`) Hermitian eigenpairs.
- **`solve.shift_invert_eigs(solve_op, matvec, N, sigma, nev)`:** restarted Arnoldi on `(A - σ I)⁻¹` to extract interior or complex eigenpairs closest to `sigma`.

```python
A_indef = np.diag(np.r_[np.linspace(-3.0, -0.5, 80), np.linspace(0.5, 3.0, 80)])
b_in = rng.standard_normal(160)
x_mr, info_mr = solve.minres(lambda v: A_indef @ v, b_in, rtol=1e-11)

A_ns = A + 0.2 * np.diag(np.ones(N - 1), 1)
x_gm, info_gm = solve.gmres(lambda v: A_ns @ v, b, restart=32, rtol=1e-11)

B_blk = rng.standard_normal((N, 4))
X_bcg, n_unc = solve.block_cg(lambda V: A @ V, B_blk, rtol=1e-10)

vals_eh, _ = solve.eigsh(lambda v: A @ v, N, k=3, which="SA")
true_eh = np.linalg.eigvalsh(A)[:3]

sigma_si = 1.5
vals_si, _ = solve.shift_invert_eigs(
    lambda v: np.linalg.solve(A - sigma_si * np.eye(N), v),
    lambda v: A @ v, N, sigma=sigma_si, nev=2,
)
ev_all = np.linalg.eigvalsh(A)
true_si = ev_all[np.argsort(np.abs(ev_all - sigma_si))[:2]]

print(f"minres info={info_mr} res={np.linalg.norm(A_indef @ x_mr - b_in) / np.linalg.norm(b_in):.1e}")
print(f"gmres  info={info_gm} res={np.linalg.norm(A_ns @ x_gm - b) / np.linalg.norm(b):.1e}")
print(f"block_cg unconverged={n_unc} res={np.linalg.norm(A @ X_bcg - B_blk) / np.linalg.norm(B_blk):.1e}")
print(f"eigsh max_err={np.max(np.abs(vals_eh - true_eh)):.1e}  shift_invert max_err={np.max(np.abs(np.sort(vals_si.real) - np.sort(true_si))):.1e}")
```

```text
minres info=0 res=8.0e-12
gmres  info=0 res=9.7e-12
block_cg unconverged=0 res=6.7e-11
eigsh max_err=2.4e-15  shift_invert max_err=1.3e-15
```

## Nonsmooth ravines and escaping Clarke saddles: `solve.nonsmooth_ravine`

Piecewise-smooth objectives (exact `L_1` or `L_∞` penalties, spectral radius envelopes, difference-of-convex losses) form narrow, kinked ravines where standard subgradient descent zigzags endlessly and `L-BFGS` breaks down because secant curvature is undefined across kinks.

`solve.nonsmooth_ravine(func, x0, memory_rank=32, verify_quasidiff=...)` implements a limited-memory version of Shor's space-dilation `r`-algorithm (`L-Shor`), maintaining an `O(memory_rank * d)` orthonormal dilation basis. Even better, on nonconvex difference-of-convex (`DC`) functions such as `f(x) = |u_1ᵀ x| - |u_2ᵀ x| + 0.5 ‖x‖²`, the origin `x = 0` is a Clarke stationary saddle (`0` lies in the Clarke subdifferential, yet `±u_2` lowers `f` to `-0.5`). Supplying a `.quasidiff(x, kink_tol)` method and setting `verify_quasidiff=True` checks Demyanov-Rubinov optimality conditions at suspected stationary points, extracts an exact descent direction when Clarke stationarity is false, and escapes to the global minimum:

```python
class DCAbs:
    def __init__(self, u1, u2):
        self.u1, self.u2 = u1, u2

    def __call__(self, x):
        a, b_v = self.u1 @ x, self.u2 @ x
        return float(abs(a) - abs(b_v) + 0.5 * (x @ x)), np.sign(a) * self.u1 - np.sign(b_v) * self.u2 + x

    def quasidiff(self, x, kink_tol):
        a, b_v = self.u1 @ x, self.u2 @ x
        tol = kink_tol * max(1.0, float(np.linalg.norm(x)))
        cl = x + (np.sign(a) * self.u1 if abs(a) > tol else 0.0)
        Gl = self.u1[:, None] if abs(a) <= tol else np.zeros((len(x), 0))
        cu = -np.sign(b_v) * self.u2 if abs(b_v) > tol else np.zeros(len(x))
        Gu = self.u2[:, None] if abs(b_v) <= tol else np.zeros((len(x), 0))
        return cl, Gl, cu, Gu

Qs, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((16, 2)))
dc_obj = DCAbs(Qs[:, 0], Qs[:, 1])

r_plain = solve.nonsmooth_ravine(dc_obj, np.zeros(16))
r_qd = solve.nonsmooth_ravine(dc_obj, np.zeros(16), verify_quasidiff=True)

print(f"plain:      f={r_plain.f:+.6f}  stop={r_plain.stop_reason}")
print(f"quasidiff:  f={r_qd.f:+.10f}  cert={r_qd.quasidiff['cert_level']}  refuted={r_qd.quasidiff['refuted']}")
```

```text
plain:      f=+0.000000  stop=zero_subgradient
quasidiff:  f=-0.5000000000  cert=dc  refuted=False
```

## Quantum typicality thermodynamics: `thermal_state`, `thermal_expectation`, `thermal_correlator`

Diagonalizing a quantum spin chain of `L = 20` sites (`N = 1,048,576`) to evaluate finite-temperature Gibbs traces `Tr(O exp(-β H)) / Z` is infeasible. Quantum typicality replaces the trace over `N` eigenstates with a handful of random pure states evolved in imaginary time:

- **`operator.thermal_state(Hmv, beta, N)`:** applies `exp(-β H / 2)` to a random vector `r`, returning `(psi_beta, weight)` where `N * E[weight]` estimates the partition function `Z`.
- **`operator.thermal_expectation(Hmv, Omv, beta, N, probes=8)`:** averages `<psi_beta | O | psi_beta>` weighted by probe partition shares, returning `(value, stderr)`.
- **`dynamics.thermal_correlator(Hmv, Omv, beta, ts, N, probes=4)`:** computes dynamical two-point functions `C(t) = <O(t) O>_β` across an entire time grid `ts`, reusing a single Lanczos basis whenever the a-posteriori Krylov bound stays below `1e-12` (and falling back to step-by-step propagation automatically at long times).

```python
L_th = 5
D_th = 2 ** L_th
I2, Xp, Zp = np.eye(2), np.array([[0, 1], [1, 0]]), np.diag([1.0, -1.0])
site5 = lambda op, i: reduce(np.kron, [op if j == i else I2 for j in range(L_th)])
H_tf = -sum(site5(Zp, i) @ site5(Zp, i + 1) for i in range(L_th - 1)) - 0.8 * sum(site5(Xp, i) for i in range(L_th))
O_z = site5(Zp, 0)

psi_b, _ = operator.thermal_state(lambda v: H_tf @ v, beta=1.0, N=D_th, k=32, seed=1)
exp_E, err_E = operator.thermal_expectation(lambda v: H_tf @ v, lambda v: H_tf @ v, beta=1.0, N=D_th, probes=12, k=32, seed=1)
ev_tf = np.linalg.eigvalsh(H_tf)
bw = np.exp(-1.0 * (ev_tf - ev_tf[0]))
exact_E = float(np.sum(ev_tf * bw) / np.sum(bw))

corr = dynamics.thermal_correlator(lambda v: H_tf @ v, lambda v: O_z @ v, beta=1.0, ts=np.linspace(0, 2.0, 5), N=D_th, probes=6, k=32, seed=1)

print(f"state_norm={np.linalg.norm(psi_b):.6f}  <H>={exp_E:.3f} +/- {err_E:.3f} (exact {exact_E:.3f})")
print("Re C(t):", np.round(corr.real, 3))
```

```text
state_norm=1.000000  <H>=-4.502 +/- 0.182 (exact -4.439)
Re C(t): [1.    0.721 0.258 0.13  0.262]
```

## Related examples

- Reusable Krylov solves: [`examples/spectral_phenomena/universal_solver.py`](../examples/spectral_phenomena/universal_solver.py)
- Exponential integrators on stiff systems: [`examples/spectral_phenomena/affine_flow.py`](../examples/spectral_phenomena/affine_flow.py)
- Heisenberg thermodynamics and dynamical structure factors: [`examples/quantum/heisenberg_thermo.py`](../examples/quantum/heisenberg_thermo.py) and [`examples/quantum/thermal_response.py`](../examples/quantum/thermal_response.py)
- Quasidifferential escape from Clarke points: [`examples/showcase.py`](../examples/showcase.py)

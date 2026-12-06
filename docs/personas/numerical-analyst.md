# Numerical linear algebra and scientific computing

Floating-point algorithms fail quietly in three classic places: Krylov recurrences drift when an implicit matvec is stateful or non-self-adjoint, clustered roots of multiplicity $q$ lose $(1 - 1/q)$ of double-precision digits, and non-normal operators stall iterative solvers despite benign eigenvalues. `resona` pairs matrix-free Krylov routines with explicit a-posteriori certificates, interval-enclosed algebraic root solvers, pseudospectral diagnostics, quasidifferential stationarity checks, and a strict eleven-code error hierarchy.

## Common tasks at a glance

| Task | Entry point | Practical notes |
|---|---|---|
| Stochastic Lanczos with Frobenius-Paige certificate | `operator.probe(A, N, certify=True)` | Attaches `s.krylov_cert` (`residual_bound`, `orthogonality_loss`, `hidden_spike_alert`, `certified`) and snapshots closed-over arrays (`snapshot=True`). |
| Provable Gauss-Radau enclosure of $v^\mathsf{H} f(A) v$ | `operator.quadform(A, "inv", v, certified=True, support=(a, b))` | Returns `[lo, hi]` guaranteed to bracket the exact quadratic form for analytic families (`"inv"`, `"log"`, `"sqrt"`, `"exp"`); `s.trace_certified` does the same for traces. |
| Matrix-free Krylov linear and eigen solvers | `solve.minres`, `solve.gmres`, `solve.block_cg`, `solve.eigsh`, `solve.shift_invert_eigs` | Conjugate-aware Paige-Saunders `minres` for Hermitian indefinite systems, Givens `gmres(restart)`, block CG, and thick-restart / shift-invert Lanczos. |
| Polish one eigenvalue to machine precision | `solve.rayleigh_polish(A, sigma, max_iter=6)` | Cubic-rate Rayleigh-quotient iteration returning a `RayleighResult` float with scale-free `residual`, `iterations`, and `converged`. |
| Exact square-free Yun + Sturm / Krawczyk polynomial roots | `solve.polynomial_roots_exact(coeffs, target_digits=15)` | Arbitrary-precision integer Yun square-free decomposition, Sturm real root isolation, Krawczyk interval enclosures, and `RootsResult.certifies(claimed, multiplicity)`. |
| Pseudospectra and smallest singular values | `defect.smallest_singular_value(A, z)` / `defect.pseudospectrum(A, zs, eps)` | Measures $\sigma_{\min}(A - zI)$ via realified $(A - zI)^*(A - zI)$ Lanczos or SVD; `NonHermitianSpectrum.certify(tol)` drops Arnoldi ghosts at zero extra matvecs. |
| Polar factorization with eigen-witness certificate | `algebra.polar(X)` | Returns `factor`, PSD factor `P`, witness `(V, s)`, and a `FreivaldsCertificate` ($k = 30$ Gaussian projections) that catches sign flips and rank drops in $O(m n k)$. |
| Nonsmooth ravine minimization with quasidifferentials | `solve.nonsmooth_ravine(func, x0, verify_quasidiff=True)` | Limited-memory Shor space dilation ($O(\text{memory\_rank} \cdot d)$) with Demyanov-Rubinov $-\bar{\partial} f \subseteq \underline{\partial} f$ verification or Clarke-saddle refutation. |

## Krylov certificates, closure safety, and Gauss-Radau bounds

Calling `operator.probe(A, N, hermitian=True)` enforces self-adjointness before running Lanczos: a dense array failing $\|A - A^\mathsf{H}\|_F \le 8 \varepsilon \sqrt{n} \|A\|_F$ raises `NotHermitian`, while a matrix-free callable failing the two-vector adjoint check $|\langle y, Ax\rangle - \langle Ay, x\rangle|$ raises `DemandViolated`. By default (`snapshot=True`), arrays closed over inside a Python lambda or bound method are privately copied so subsequent in-place mutations by caller code cannot corrupt the operator mid-read.

With `certify=True`, one two-pass Gram-Schmidt (`cgs2`) Lanczos run measures $\|A V_m - V_m T_m - \beta_m v_{m+1} e_m^\mathsf{T}\|_F / \|T_m\|_2$ and $\|V_m^\mathsf{H} V_m - I\|_F$ directly rather than assuming Paige's rounding bound holds, catching stateful or drifting matvecs. Simultaneously, a Kaniel-Paige-Saad bound evaluates the probability that all Gaussian probes missed an outlier 1% beyond the Ritz hull and sets `hidden_spike_alert=True` if that miss probability exceeds $10^{-3}$.

When you need a deterministic bound on $v^\mathsf{H} f(A) v$ with zero Monte Carlo sampling error, pass `certified=True` and a spectral enclosure `support=(a, b)` (or `(a, None)` when only a lower bound is known) to `operator.quadform`. Because Gauss-Radau remainder signs depend on the sign of $f^{(2k+1)}$ across the support interval, `f` must be one of the four verified families `"inv"`, `"log"`, `"sqrt"`, or `"exp"`; passing an arbitrary Python callable raises `OperatorAccessError`.

## Exact algebraic roots, pseudospectra, and quasidifferential stationarity

Near a root of multiplicity $q$ or a tight cluster of $q$ roots, backward-stable companion-matrix eigenvalues scatter on a ring of radius $O(\varepsilon_{\text{mach}}^{1/q})$. `solve.polynomial_roots_exact` promotes every input coefficient (integers, `Fraction`, or exact binary floats) to arbitrary-precision rationals from step one:

1. Exact Yun square-free factorization strips multiplicities cleanly before any numerical step, turning multiple roots into simple roots of exact factors.
2. When `cluster_tol="auto"`, Mirkin additive clustering on overlapping inclusion discs (checked by Pellet's test) determines the cluster order $q$ without tuning parameters and budgets `dps = q * target_digits + 15` decimal digits.
3. Real roots are isolated by exact Sturm sequences and enclosed by Krawczyk intervals with outward `nextafter` float rounding; complex roots are enclosed in exact Gerschgorin-Weierstrass discs (requires `mpmath` via `resona[exact]`). Calling `rr.certifies(claimed_roots, claimed_mult)` verifies both locations and exact multiplicities.

On non-smooth optimization problems, a zero vector inside the Clarke subdifferential does not imply local optimality when $f$ is nonconvex (for example, difference-of-convex objectives with upward and downward kinks meeting at one point). With `verify_quasidiff=True`, `solve.nonsmooth_ravine` tests Demyanov-Rubinov inclusion $-\bar{\partial} f(x) \subseteq \underline{\partial} f(x)$: an oracle exposing `quasidiff(x, kink_tol)` zonotopes or `(f, g_lower, g_upper)` hull generators receives a `"dc"` or `"quasidiff_oracle"` certificate, while a standard `(f, g)` subgradient oracle gets `"refute_only"` directional-quotient screening that escapes false Clarke stationary points along a descent witness.

## The eleven-code `ResonaError` taxonomy

Every deliberate exception raised by `resona` inherits from `resona.ResonaError` (itself a `ValueError` subclass) and carries an exact string `err.code` matching its leaf class name:

| Code | Meaning | Built-in base classes |
|---|---|---|
| `NonFiniteInput` | An input array, coefficient, or operator output contains `NaN` or `±inf`. | `ResonaError`, `ValueError` |
| `InvalidArgument` | A scalar option, flag, or parameter combination lies outside its documented domain. | `ResonaError`, `ValueError` |
| `ShapeError` | Array rank, matrix dimensions, or batch axes are incompatible (including non-Hermitian square input to `clean_covariance`). | `ResonaError`, `ValueError` |
| `OperatorAccessError` | The routine needs matrix entries (or `rmatvec`, `N`, or a named analytic family) that the supplied operator lacks. | `ResonaError`, `ValueError` |
| `BackendMismatch` | Operands live on different array namespaces or compute devices. | `ResonaError`, `ValueError` |
| `PrecisionLoss` | Working precision cannot close the requested certificate (or complex exact roots requested without `mpmath`). | `ResonaError`, `ValueError`, `ArithmeticError` |
| `UnsupportedType` | An operand dtype or container type is not accepted by the routine. | `ResonaError`, `ValueError`, `TypeError` |
| `DomainError` | Well-formed input falls outside the mathematical domain (for example, singular precision cleaning at $q \ge 1$ or degree-0 polynomial). | `ResonaError`, `ValueError` |
| `ModeNotSupported` | A valid mode flag is not defined for the chosen input class (such as `inverse=True` with `mode="additive"`). | `ResonaError`, `ValueError` |
| `NotHermitian` | Dense square array passed to `hermitian=True` violates Hermiticity beyond rounding tolerance. | `ResonaError`, `ValueError` |
| `DemandViolated` | Matrix-free operator broke a documented structural demand (such as failing the randomized adjoint test). | `ResonaError`, `ValueError` |

Iterative non-convergence is never raised as an exception: solver results report `converged`, `stop_reason`, and `stalled` as ordinary fields. The sole raise site outside `ResonaError` is `numpy.linalg.LinAlgError` when an interior banded shift-invert factorization hits an exact singular shift $M - \sigma I$.

## Runnable example

```python
import numpy as np
import resona
from resona import operator, algebra, defect, solve

rng = np.random.default_rng(11)

# 1. Frobenius-Paige Krylov certificate + provable Gauss-Radau enclosure of v^T A^{-1} v
N = 200
Q, _ = np.linalg.qr(rng.standard_normal((N, N)))
lam = np.linspace(0.5, 8.0, N)
A = (Q * lam) @ Q.T
v = rng.standard_normal(N); v /= np.linalg.norm(v)

spec = operator.probe(lambda x: A @ x, N, krylov_dim=36, probes=8, certify=True)
lo, hi = operator.quadform(lambda x: A @ x, "inv", v, k=12, certified=True, support=(0.5, 8.0))
exact_qf = float(v @ np.linalg.solve(A, v))
kc = spec.krylov_cert
print(f"KrylovCert: paige={kc.residual_bound:.1e}, orth={kc.orthogonality_loss:.1e}, certified={kc.certified}")
print(f"Gauss-Radau: [{lo:.8f}, {hi:.8f}] contains {exact_qf:.8f} -> {lo <= exact_qf <= hi}")

# 2. Indefinite MINRES + Rayleigh polish + Yun/Sturm/Krawczyk certified multiple & clustered roots
x_mr, info_mr = solve.minres(lambda x: (A - 2.0 * np.eye(N)) @ x, v, rtol=1e-12)
pol_eig = solve.rayleigh_polish(lambda x: A @ x, 3.12, N=N)
poly = solve.exact_polynomial([1, 1, 1, 2])                # (x - 1)^3 (x - 2)
rr = solve.polynomial_roots_exact(poly, target_digits=15)
print(f"minres info={info_mr}, polish eig={float(pol_eig):.12f} (res={pol_eig.residual:.1e})")
print(f"roots={rr.roots.tolist()}, mult={rr.multiplicity.tolist()}, certifies={rr.certifies([1, 2], [3, 1])}, wrong_mult={rr.certifies([1, 2], [2, 2])}")

# 3. Smallest singular value + certified polar witness + ResonaError taxonomy
smin = defect.smallest_singular_value(A, 0.5)
pol = algebra.polar(rng.standard_normal((60, 40)))
try:
    operator.probe(np.array([[1.0, 2.0], [0.0, 1.0]]), hermitian=True)
except resona.ResonaError as err:
    err_code = err.code
print(f"smallest_sv(A - 0.5I)={smin:.2e}, polar_cert={pol.certificate.accept}, error_code={err_code}")
```

```
KrylovCert: paige=9.0e-16, orth=2.2e-15, certified=True
Gauss-Radau: [0.34598352, 0.34598809] contains 0.34598576 -> True
minres info=0, polish eig=3.138190954774 (res=4.2e-14)
roots=[1.0, 2.0], mult=[3, 1], certifies=True, wrong_mult=False
smallest_sv(A - 0.5I)=1.89e-16, polar_cert=True, error_code=NotHermitian
```

## Further reading and examples

- Worked scripts: [`certified_logdet.py`](../../examples/certified_logdet.py), [`certified_polar_and_roots.py`](../../examples/certified_polar_and_roots.py), [`spectra_to_machine_precision.py`](../../examples/spectra_to_machine_precision.py), [`defect_spectroscopy.py`](../../examples/defect_spectroscopy.py), [`nonsmooth_ravine_eremin.py`](../../examples/nonsmooth_ravine_eremin.py), [`spectral_phenomena/nonnormal_convergence.py`](../../examples/spectral_phenomena/nonnormal_convergence.py), and [`showcase.py`](../../examples/showcase.py) (acts 3, 8, 13).
- Subsystem guides: [precision-and-defects](../precision-and-defects.md), [solving-and-evolving](../solving-and-evolving.md), and [inverse-problems](../inverse-problems.md).

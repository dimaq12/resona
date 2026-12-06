# Inverse Spectral Problems and Parameter Flows

Forward spectral methods map an operator `A` to its eigenvalues, spectral measure, or dynamical response. Inverse problems go in the opposite direction: reconstructing a Jacobi operator from spectral data, inverting free transforms to hit a target spectrum, tuning system parameters `k` so that `A(k) = A_0 + Σ k_j B_j` achieves prescribed eigenvalues, tracking branches across crossings, or locating non-Hermitian exceptional points.

A helpful rule governs every routine on this page: *the conditioning of an inverse spectral problem is determined by how much eigenvector information you keep*.

## Reconstructing Jacobi operators: `from_eigenbasis` and `from_measure`

Every symmetric operator paired with a cyclic starting vector `e_0` is unitarily equivalent to a symmetric tridiagonal (Jacobi) matrix with main diagonal `alpha` and positive off-diagonal `beta`:

- **`operator.from_eigenbasis(eigenvalues, eigenvectors)`:** given all `N` eigenvalues and the full orthogonal eigenvector matrix `V` (`O(N²)` numbers), reads `(alpha, beta)` of `V diag(λ) Vᵀ` directly to machine precision on any smooth or discontinuous operator.
- **`operator.from_measure(nodes, weights, ref_measure=...)`:** given only the `N` eigenvalues and the boundary weights `w_i = |V[0, i]|²` (`O(N)` numbers, as returned by `operator.local_spectrum`), runs Stieltjes orthogonal-polynomial reconstruction. When an experiment observes only the lowest `M < N` modes of a discrete Sturm-Liouville problem, passing `ref_measure=(nodes_0, weights_0)` completes the missing high-energy tail using a Weyl-shifted reference operator rather than leaving the operator rank-deficient.

```python
import numpy as np
from resona import operator, free, dynamics

N8, M8 = 30, 10
hh = np.pi / (N8 + 1)
xs8 = np.arange(1, N8 + 1) * hh
H0 = (2.0 * np.eye(N8) - np.eye(N8, k=1) - np.eye(N8, k=-1)) / hh ** 2
q_pot = 2.0 + 0.8 * np.cos(2.0 * xs8)
H_sl = H0 + np.diag(q_pot)

l0, V0 = np.linalg.eigh(H0); w0 = V0[0] ** 2
l1, V1 = np.linalg.eigh(H_sl); w1 = V1[0] ** 2

al_eb, be_eb = operator.from_eigenbasis(l1, V1)
al_full, _ = operator.from_measure(l1, w1)
al_ref, _ = operator.from_measure(l1[:M8], w1[:M8], ref_measure=(l0, w0))
al_0, _ = operator.from_measure(l0, w0)

T_rec = np.diag(al_eb) + np.diag(be_eb, 1) + np.diag(be_eb, -1)
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)

print(f"from_eigenbasis eigenvalue error: {np.max(np.abs(np.linalg.eigvalsh(T_rec) - l1)):.1e}")
print(f"from_measure (all 30 modes) diag error: {np.max(np.abs(al_full - np.diag(H_sl))):.1e}")
print(f"Weyl-completed potential error from 10 of 30 modes: {rel(al_ref - al_0, q_pot):.3f}")
```

```text
from_eigenbasis eigenvalue error: 2.3e-13
from_measure (all 30 modes) diag error: 9.7e-13
Weyl-completed potential error from 10 of 30 modes: 0.136
```

Intrinsic ill-conditioning warning: for localized or sharply discontinuous operators, boundary weights `V[0, i]²` can underflow below `1e-300`, making single-boundary `from_measure` genuinely ill-posed past `N ~ 40`; use `from_eigenbasis` or Tikhonov-regularized parameter design there instead.

## Inverting free transforms: `free.r_inverse` and `free.s_inverse`

When designing random-matrix or free-convolution models where `R(w)` (additive) or `S(w)` (multiplicative, positive support) must hit a target value, `free.r_inverse(s, value, w_max=...)` and `free.s_inverse(s, value, w_max=...)` verify monotonicity on `(0, w_max]` and bisect to machine precision:

```python
s_unif = operator.HermitianSpectrum(np.linspace(0.5, 2.5, 50), np.full(50, 1.0 / 50))
w_r = free.r_inverse(s_unif, 1.6, w_max=0.3)
w_s = free.s_inverse(s_unif, 0.65, w_max=0.5)

print(f"w_r={w_r:.6f} -> R(w_r)={free.r_transform(s_unif, w_r):.6f}")
print(f"w_s={w_s:.6f} -> S(w_s)={free.s_transform(s_unif, w_s):.6f}")
```

```text
w_r=0.289920 -> R(w_r)=1.600000
w_s=0.170700 -> S(w_s)=0.650000
```

## Parametric perturbations, curvature, and branch tracking (`resona.dynamics`)

Consider an affine family `A(k) = A_0 + Σ_{j=1}^M k_j B_j`. Five functions in `resona.dynamics` govern first- and second-order eigenvalue sensitivity and continuation:

1. **`dynamics.response_kernel_from_eigenbasis(eigvecs, perturbations)`:** forms the Hellmann-Feynman Jacobian `W[i, j] = ∂λ_i / ∂k_j = v_iᴴ B_j v_i`.
2. **`dynamics.spectral_hessian(eigvals, eigvecs, perturbations, A0=...)`:** computes the second-order Rayleigh-Schrodinger curvature tensor `H[i, j, l] = ∂²λ_i / ∂k_j ∂k_l` (exact sum from a full eigenbasis, or matrix-free Sternheimer `MINRES` solves when only `m < N` eigenpairs and `A0` are given). At an avoided-crossing apex where `W = 0`, `H` carries the entire local response `±1 / gap`.
3. **`dynamics.design_perturbation(W, target_shift, reg=...)`:** solves `W dk ≈ Δλ` with Tikhonov damping `reg` to steer eigenvalues toward a target shift.
4. **`dynamics.kernel_condition(A0, perturbations, k0)`:** estimates the local Lipschitz curvature `κ_W` of `W(k)` across random parameter directions, sizing a safe trust-region step `dk` before `W` needs refreshing.
5. **`dynamics.track_branches(A0, perturbations, path, hermitian=...)`:** integrates branches along `path` via eigenvector overlap matching (`hermitian=True`) or complex continuation (`hermitian=False`), preventing eigenvalue sorting from scrambling branches at crossings.

```python
A_base = np.diag([1.0, 2.5, 4.0])
B_list = [
    np.array([[1.0, 0.2, 0.0], [0.2, 0.0, 0.1], [0.0, 0.1, 0.0]]),
    np.array([[0.0, 0.1, 0.0], [0.1, 1.0, 0.2], [0.0, 0.2, 0.0]]),
    np.diag([0.0, 0.0, 1.0]),
]
lam0, V_b = np.linalg.eigh(A_base)

W_j = dynamics.response_kernel_from_eigenbasis(V_b, B_list)
H_j = dynamics.spectral_hessian(lam0, V_b, B_list)
dk = dynamics.design_perturbation(W_j, np.array([0.1, -0.1, 0.05]), reg=1e-6)
A_step = A_base + sum(dk[j] * B_list[j] for j in range(3))
kw = dynamics.kernel_condition(A_base, B_list, np.zeros(3))

A_cross = np.diag([-1.0, 1.0]); B_cross = [np.diag([1.0, -1.0])]
lams_tr, _ = dynamics.track_branches(A_cross, B_cross, np.linspace(0.0, 2.0, 21)[:, None], steps=2)

print("achieved shift:", np.round(np.linalg.eigvalsh(A_step) - lam0, 4))
print(f"hessian_shape={H_j.shape}  kernel_condition={kw:.3f}  crossed_end={lams_tr[-1].round(3)}")
```

```text
achieved shift: [ 0.0999 -0.1     0.0501]
hessian_shape=(3, 3, 3)  kernel_condition=0.094  crossed_end=[ 1. -1.]
```

## Non-Hermitian sensitivity (`response_kernel`) and `exceptional_point`

In non-Hermitian systems (open cavities, damped mechanics, `PT`-symmetric waveguides), left and right eigenvectors differ (`u_i* A = λ_i u_i*`, `A v_i = λ_i v_i`). `dynamics.response_kernel(A0, Bs, targets, k=...)` computes the biorthogonal Jacobian `W[i, j] = (u_i* B_j v_i) / (u_i* v_i)` around complex `targets`.

As a parameter approaches an exceptional point (`EP`), two eigenvalues and their eigenvectors coalesce simultaneously, driving the phase rigidity `|u_i* v_i| / (‖u_i‖ ‖v_i‖)` to zero and making `W` diverge as `(k - k_ep)^(-1/2)`. `dynamics.exceptional_point(A0, Bs, bracket, target_pair)` scans `bracket` and golden-section refines the phase-rigidity minimum to pinpoint `k_ep`:

```python
A_ep = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
B_ep = [np.diag([1j, -1j])]

W_nh = dynamics.response_kernel(A_ep, B_ep, targets=[-1.0, 1.0], k=[0.5])
ep = dynamics.exceptional_point(
    A_ep, B_ep, bracket=(0.2, 1.5), target_pair=(-np.sqrt(1 - 0.04), np.sqrt(1 - 0.04)), n_scan=81
)

print("biorthogonal W at k=0.5:", np.round(W_nh.ravel(), 4))
print(f"k_ep={ep['k_ep']:.6f}  min_rigidity={ep['rig_min']:.2e}  min_gap={ep['gap_min']:.2e}")
```

```text
biorthogonal W at k=0.5: [ 0.5774-0.j -0.5774+0.j]
k_ep=1.000000  min_rigidity=6.53e-07  min_gap=1.31e-06
```

For the `2 x 2` `PT`-symmetric dimer `[[i k, 1], [1, -i k]]` with eigenvalues `±sqrt(1 - k²)`, `exceptional_point` recovers the exact branch point `k_ep = 1.000000` to six digits.

## Related examples

- Full inverse conditioning hierarchy: [`examples/inverse_spectral.py`](../examples/inverse_spectral.py)
- Designing Jacobi operators from prescribed band densities: [`examples/spectral_phenomena/operator_synthesis.py`](../examples/spectral_phenomena/operator_synthesis.py)
- Iterative Laplacian edge-weight design and recovery: [`examples/graphs/inverse_graph_design.py`](../examples/graphs/inverse_graph_design.py) and [`examples/graphs/edge_weight_recovery.py`](../examples/graphs/edge_weight_recovery.py)
- Sturm-Liouville tail completion and avoided-crossing Hessians: [`examples/showcase.py`](../examples/showcase.py)

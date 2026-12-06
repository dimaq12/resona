"""
Effective degrees of freedom of a ridge or kernel fit, matrix-free.

A ridge or kernel regression with regularization lambda does not use all its
nominal parameters. Its effective degrees of freedom is

    DoF(lambda) = Tr( K (K + lambda I)^-1 ) = sum_i sigma_i / (sigma_i + lambda),

where sigma_i are the eigenvalues of the kernel (Gram) matrix K. This is the model
complexity that enters AIC and GCV.

Computed densely, DoF needs the eigenvalues of K, which costs O(n^3). It is also a
spectral trace Tr f(K) with f(sigma) = sigma / (sigma + lambda), so stochastic
Lanczos quadrature reads it from kernel matvecs alone. One probe of K gives the
whole curve over lambda, including on a kernel too large to diagonalize.

resona.probe(Kv, n).trace(lambda x: x / (x + lam)) gives DoF(lam). Part A checks it
against the dense sum at n = 2000; part B runs it at n = 50,000.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import time
import numpy as np
import resona


def make_kernel(n, p, strong=10, seed=0):
    """Linear (Gram) kernel K = XXᵀ/p with a few dominant feature directions,
    so DoF has a clear knee. Kv = X(Xᵀv)/p is matrix-free, O(n·p)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    X[:, :strong] *= 3.0                       # a handful of strong directions
    return (lambda v: (X @ (X.T @ v)) / p), X


def hline(c="="):
    print(c * 74)


def main():
    hline()
    print("  How many parameters does a ridge fit use? Effective DoF, matrix-free")
    hline()

    # (A) ground truth at n=2000, where a dense eigendecomposition is affordable
    n, p = 2000, 300
    Kv, X = make_kernel(n, p, seed=0)
    K = X @ X.T / p
    ev = np.linalg.eigvalsh(K)
    s = resona.probe(Kv, n, krylov_dim=80, probes=24, seed=1)

    print(f"\n[A] kernel K = XXᵀ/p,  n={n} points, p={p} features   (verify vs dense)")
    print(f"    {'λ (ridge)':>10} {'DoF resona':>11} {'DoF dense':>10} {'rel-err':>8}")
    for lam in (10.0, 1.0, 0.1, 0.01):
        dof_mf = s.trace(lambda x, l=lam: x / (x + l))
        dof_d = float((ev / (ev + lam)).sum())
        print(f"    {lam:>10} {dof_mf:>11.1f} {dof_d:>10.1f} {abs(dof_mf-dof_d)/dof_d:>8.1%}")
    print(f"    DoF is the effective number of parameters: λ→0 gives the rank of K")
    print(f"    (at most p = {p} here), λ→∞ gives 0. The knee is the regularization that matters.")

    # (B) scale: a kernel too large to diagonalize
    print(f"\n[B] scale: the same DoF curve where a dense n×n kernel is infeasible")
    n2, p2 = 50_000, 400
    Kv2, X2 = make_kernel(n2, p2, seed=2)
    t = time.time()
    s2 = resona.probe(Kv2, n2, krylov_dim=70, probes=16, seed=3)
    gb = n2 * n2 * 8 / 1e9
    print(f"    n={n2:,} points  (a dense {n2}×{n2} kernel would be {gb:.0f} GB, O(n³) to eig)")
    for lam in (10.0, 1.0, 0.1):
        dof = s2.trace(lambda x, l=lam: x / (x + l))
        print(f"      λ={lam:<5}: effective DoF ≈ {dof:7.1f}")
    print(f"    probe and reads took {time.time()-t:.1f}s, from matvecs only.")

    hline()
    print("  The effective degrees of freedom of a regularized model is a spectral")
    print("  trace. It can be read from kernel matvecs alone, on a kernel far too")
    print("  large to diagonalize.")
    hline()


if __name__ == "__main__":
    main()

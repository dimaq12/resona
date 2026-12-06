"""
The inverse spectral problem: recovering a Jacobi operator from its spectral data.

`resona.probe` is the forward map, operator → spectral measure (Lanczos).
`operator.from_measure` is its inverse: from a spectral measure (eigenvalues
and weights) it builds the Jacobi (tridiagonal) operator with that measure, by
running Lanczos on diag(nodes) from √weights (the Stieltjes / Gauss quadrature
construction).

The test problems are 1D conductivity operators A(k), one per initial
condition of a set of PDEs; the task is to recover the conductivity field k,
that is the operator, from spectral data.  Three parts:

  [1] from_measure inverts the forward map: a well-conditioned operator is
      recovered from its measure (absolute errors below 1e-6 on entries of
      size about 1e4).
  [2] Eigenvalues alone do not determine the operator (isospectral operators
      exist).  The full spectral measure, eigenvalues together with the
      boundary amplitudes |⟨e₀|ψ_i⟩|², does.
  [3] Three inverses, ordered by how much data they use.  With the full
      eigenbasis (operator.from_eigenbasis reads the band of VΛVᵀ) every
      operator is recovered to about 1e-14.  With the boundary measure only
      (from_measure) smooth k is exact but sharp k is ill-conditioned.  With
      eigenvalues only (plus Tikhonov regularisation through
      dynamics.design_perturbation) the error stays bounded but k is smoothed.
      The difficulty of the inverse problem tracks how much data is discarded.

Run:  python3 examples/inverse_spectral.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from resona import operator, dynamics

rng = np.random.default_rng(3)
N = 65; dx = 1.0 / (N + 1); x = np.linspace(0, 1, N, endpoint=False)


def tridiag(k):
    off = 0.5 * (k[:-1] + k[1:]) / dx ** 2
    A = np.diag(-off, 1) + np.diag(-off, -1); d = np.zeros(N)
    d[0] = -off[0]; d[-1] = -off[-1]; d[1:-1] = -(off[:-1] + off[1:])
    A[np.diag_indices(N)] = d
    return A


def s2k(sig, c=0.2):
    s = sig.std(); xn = (sig - sig.mean()) / (s + 1e-12)
    return np.exp(c * xn) / np.exp(c * xn).mean()


if __name__ == "__main__":
    print("=" * 74)
    print("Inverse spectral problem: recover the operator from its spectral data")
    print("=" * 74)

    # [1] from_measure inverts the forward map on a smooth operator
    g = lambda m, s: np.exp(-((x - m) ** 2) / s)
    A = tridiag(s2k(g(.3, .04) + g(.7, .04)))                      # smooth conductivity
    diag_true = np.diag(A); off_true = -np.diag(A, 1)              # off = -A[j,j+1] > 0
    lam, V = np.linalg.eigh(A); w = V[0, :] ** 2                    # spectral measure from e₀
    al, be = operator.from_measure(lam, w)
    print("\n  [1] from_measure inverts the forward map (smooth operator):")
    print(f"      diagonal err = {np.max(np.abs(al-diag_true)):.1e}   |off-diagonal| err = "
          f"{np.max(np.abs(be-off_true)):.1e}")

    # [2] eigenvalues alone vs the full measure
    al_w, be_w = operator.from_measure(lam, np.ones(N) / N)         # wrong (uniform) weights
    err_eig = np.max(np.abs(be_w - off_true)) / np.max(np.abs(off_true))
    err_meas = np.max(np.abs(be - off_true)) / np.max(np.abs(off_true))
    print("\n  [2] eigenvalues alone vs the full spectral measure:")
    print(f"      eigenvalues only (uniform weights): |off| rel.err = {err_eig:.2f}  (ill-posed)")
    print(f"      full measure (with boundary amplitudes): |off| rel.err = {err_meas:.1e}")

    # [3] three inverses, ordered by the data they use
    g = lambda m, s: np.exp(-((x - m) ** 2) / s); sn = lambda k: np.sin(k * np.pi * x)
    ics = {"Burgers (saw)": 2 * (x % 1.0) - 1, "Gauss spike": g(.5, .015),
           "step": np.where(x > .5, 1.0, -1.0), "sine-1 (smooth)": sn(1),
           "two bumps": g(.3, .04) + g(.7, .04), "chirp": np.sin(2 * np.pi * (2 * x + 6 * x ** 2))}
    dA = [tridiag((np.arange(N) == j).astype(float)) for j in range(N)]    # ∂A/∂k_j

    def k_from_offdiag(off):                                        # off = 0.5(k_j+k_{j+1})/dx²
        c = off * 2 * dx ** 2; M = np.zeros((N, N)); r = np.zeros(N)
        for j in range(N - 1):
            M[j, j] = 1; M[j, j + 1] = 1; r[j] = c[j]
        return M, r

    def full_inverse(ktrue):                                        # full eigenbasis
        A = tridiag(ktrue); lam, V = np.linalg.eigh(A)
        _, off = operator.from_eigenbasis(lam, V)                   # exact band of VΛVᵀ
        M, r = k_from_offdiag(-off); M[N-1, :] = 1.0/N; r[N-1] = ktrue.mean()
        return np.linalg.norm(np.linalg.solve(M, r) - ktrue) / np.linalg.norm(ktrue)

    def boundary_inverse(ktrue):                                    # one boundary probe
        A = tridiag(ktrue); lam, V = np.linalg.eigh(A); w = V[0, :] ** 2
        _, be = operator.from_measure(lam, w)
        M, r = k_from_offdiag(be); M[N-1, :] = 1.0/N; r[N-1] = ktrue.mean()
        return np.linalg.norm(np.linalg.solve(M, r) - ktrue) / np.linalg.norm(ktrue)

    def regularized_inverse(ktrue, iters=12, reg=1e-4):            # ∂λ/∂k + Tikhonov, iterated
        lam_obs = np.sort(np.linalg.eigvalsh(tridiag(ktrue))); k = np.ones(N)
        for _ in range(iters):
            w, V = np.linalg.eigh(tridiag(k))
            W = dynamics.response_kernel_from_eigenbasis(V, dA)
            k = np.clip(k + 0.7 * dynamics.design_perturbation(W, lam_obs - np.sort(w), reg=reg),
                        1e-6, None)
        return np.linalg.norm(k - ktrue) / np.linalg.norm(ktrue)

    print("\n  [3] three inverses, ordered by how much spectral data they use:")
    print(f"      {'initial condition':>18}  {'full eigenbasis':>15}  {'boundary (1 probe)':>18}  {'regularized':>12}")
    print("      " + "─" * 72)
    for name, ic in ics.items():
        kt = s2k(ic)
        ef, eb, er = full_inverse(kt), boundary_inverse(kt), regularized_inverse(kt)
        tb = "ok" if eb < 1e-3 else ("~" if eb < 0.2 else "bad")
        print(f"      {name:>18}  {ef:>15.1e}  {eb:>15.1e} {tb:<3}  {er:>11.1e}")

    print("\n" + "=" * 74)
    print("  With the full eigenbasis, operator.from_eigenbasis recovers every")
    print("  operator, smooth or sharp, to machine precision.  It needs every")
    print("  eigenvector.  With less data the inverse gets harder:")
    print("    full eigenbasis (all v_i[j])      machine precision for all")
    print("    boundary measure (only v_i[0])    exact for smooth k, unstable for sharp k")
    print("    eigenvalues only (+ regularize)   bounded for all, but smoothed")
    print("  All three are in the library: operator.from_eigenbasis,")
    print("  operator.from_measure, dynamics.design_perturbation(reg=...).")
    print("=" * 74)

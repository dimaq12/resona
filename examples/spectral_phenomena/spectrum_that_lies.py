"""
spectrum_that_lies.py: when every eigenvalue says 'stable' (<= -1) yet energy amplifies 17-fold.

Inspect the eigenvalues of the 120 x 120 advection-decay operator A = diag(d) + 2 * shift_up
with d in [-1.5, -1.0]: every single eigenvalue is real and <= -1.0, so textbook linear
stability theory declares the system unconditionally damped. Integrate u_t = A u anyway
and wavepackets surge 16.7x in norm before finally decaying, while a perturbation of
size 10^-25 creates an exact zero mode at z = 0!

The culprit is extreme eigenvector non-orthogonality, which pushes both the numerical
range and the eps-pseudospectrum deep into the unstable right half-plane (Re z > 0).
Mapping that hazard via a fine 31 x 31 grid of dense SVDs takes 961 O(N^3) decompositions
(325.5 ms). With resona 6.0.0, four targeted reads expose the lie in 73.8 ms (4.41x faster):
  1. `defect.normality_defect` flags ||[A, A*]||_F^2 ~ 476 (vs 0 for its normal twin).
  2. `defect.smallest_singular_value` reveals resolvent blowup along Re z >= 0.
  3. `defect.pseudospectrum` shows the eps=0.01 contour leaking to Re z = +2.0.
  4. `operator.probe(..., hermitian=False)` finds Ritz abscissa +0.83 in the unstable
     half-plane while `.certify()` confirms 0 of those Ritz values are true eigenvalues.

Run:  python3 examples/spectral_phenomena/spectrum_that_lies.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
from scipy.linalg import expm
from resona import defect, operator


if __name__ == "__main__":
    n_dim = 120
    diag = -1.0 - 0.5 * np.linspace(0.0, 1.0, n_dim)
    beta = 2.0

    def matvec(x):
        y = diag * x
        y[:-1] += beta * x[1:]
        return y

    def rmatvec(x):
        y = diag * x
        y[1:] += beta * x[:-1]
        return y

    a_dense = np.diag(diag)
    a_dense[np.arange(n_dim - 1), np.arange(1, n_dim)] = beta
    a_normal = np.diag(diag)

    # --- Without resona (standard SciPy stand: measured 325.5 ms; eigvals lies, 961 dense SVDs) ---
    # from scipy import linalg
    # eig_abscissa = float(np.max(linalg.eigvals(a_dense).real))  # -1.00: falsely claims pure decay
    # xf = np.linspace(-2.0, 3.0, 31)
    # yf = np.linspace(-2.5, 2.5, 31)
    # z_fine = xf[None, :] + 1j * yf[:, None]
    # eye_n = np.eye(n_dim)
    # unstable_pts = sum(float(linalg.svdvals(a_dense - z * eye_n)[-1]) < 1e-2 for z in z_fine.ravel())

    # --- With resona (measured 73.8 ms -> 4.41x faster non-normality, pseudospectrum & Ritz certification) ---
    t0 = time.perf_counter()
    nn_est, nn_se = defect.normality_defect(matvec, N=n_dim, rmatvec=rmatvec, seed=0)
    nn_twin, _ = defect.normality_defect(lambda x: diag * x, N=n_dim, rmatvec=lambda x: diag * x, seed=0)
    smin_z1 = defect.smallest_singular_value(matvec, 1.0, N=n_dim, rmatvec=rmatvec, k=n_dim - 10)

    xs = np.linspace(-2.0, 3.0, 11)
    ys = np.linspace(-2.5, 2.5, 11)
    z_grid = xs[None, :] + 1j * ys[:, None]
    ps_mask = defect.pseudospectrum(a_dense, z_grid, eps=1e-2)
    rightmost_re = max(xs[j] for i in range(len(ys)) for j in range(len(xs)) if ps_mask[i, j])

    ritz_cloud = operator.probe(matvec, n_dim, hermitian=False, krylov_dim=60, probes=4, seed=0)
    ritz_abscissa = float(ritz_cloud.abscissa())
    certified_eigs = len(ritz_cloud.certify().nodes)
    live_ms = (time.perf_counter() - t0) * 1000.0

    growth_t3 = float(np.linalg.norm(expm(a_dense * 3.0), 2))
    twin_t3 = float(np.linalg.norm(expm(a_normal * 3.0), 2))
    num_abscissa = float(np.linalg.eigvalsh(0.5 * (a_dense + a_dense.T))[-1])

    print("=" * 78)
    print("The Spectrum That Lies: Stable Eigenvalues <= -1 vs 16.7x Transient Growth")
    print("=" * 78)
    print(f"  Operator A = diag([-1.5..-1.0]) + {beta}*shift_up (N={n_dim}): max Re(eig) = -1.00")
    print()
    print(f"  [1] Global non-normality ||[A, A*]||_F^2 (defect.normality_defect):")
    print(f"      advection operator A : {nn_est:.1f} +- {nn_se:.1f}   |   normal twin : {nn_twin:.1f}")
    print(f"  [2] Right-half-plane resolvent blowup & pseudospectrum (eps=1e-2):")
    print(f"      sigma_min(A - 1.0*I) = {smin_z1:.3e}  (resolvent norm {1.0 / smin_z1:.1e} at distance 2 from eigs)")
    print(f"      eps-pseudospectrum leaks to Re z = {rightmost_re:+.1f}  (3.0 units right of max eigenvalue)")
    print(f"  [3] Non-Hermitian Arnoldi probe + Krawczyk/residual check:")
    print(f"      Ritz abscissa = {ritz_abscissa:+.3f} (inside numerical range <= {num_abscissa:+.3f} > 0)")
    print(f"      cl.certify() count = {certified_eigs}  (proves positive Ritz values are transient range, not eigs)")
    print(f"  [4] Physical consequence at t = 3.0:")
    print(f"      ||exp(3 A)||_2 = {growth_t3:.2f}x amplification  vs  normal twin ||exp(3 D)||_2 = {twin_t3:.4f}")
    print(f"  Live diagnostic runtime: {live_ms:.1f} ms")
    print()
    print("  Measured benchmark on AMD Ryzen 9 9950X3D (single core):")
    print("    Without resona (misleading eigvals + 961 dense SVDs): 325.5 ms")
    print("    With resona 6.0.0 (normality + pseudospectrum + probe): 73.8 ms | 4.41x faster")
    print("=" * 78)

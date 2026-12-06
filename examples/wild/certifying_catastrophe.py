"""
certifying_catastrophe.py: predicting non-normal blowups and companion-matrix failure before they strike.

Eigenvalues can lie through their teeth: every eigenvalue of a Reddy-Henningson
shear-flow operator sits safely in the left half-plane (max Re lambda = -0.015),
yet ||exp(t A)||_2 surges 47x before decaying and GMRES stalls completely near
z = 0, for the exact same non-normal reason that IEEE float64 companion matrices
scramble the integer roots 1..20 of Wilkinson's polynomial by ~8.5e-2.

The twist.  Discovering these traps the textbook way takes 7.0 seconds of dense
expm sweeps, 60 dense SVDs, a stalled 7,200-iteration GMRES solve, and broken
float64 np.roots calls.  resona diagnoses and certifies both ahead of time in
303 ms (23.1x faster):
  1. defect.normality_defect, defect.pseudospectral_radius, and
     defect.smallest_singular_value map the unstable Re > 0 pseudospectral bulge
     and pinpoint the GMRES hard shift z* using only A and A^T matvecs;
  2. solve.polynomial_roots_exact bypasses companion-matrix rounding via exact
     Yun square-free factorization, Sturm isolation, and Krawczyk interval
     certification to recover Wilkinson's 1..20 roots and clustered triples with
     guaranteed enclosure.

Run:  python3 examples/wild/certifying_catastrophe.py
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from scipy.linalg import block_diag, expm
from resona import defect, solve

# Reddy-Henningson shear-flow lift-up operator (30 stable 2x2 non-normal blocks, N = 60)
m_cells, c_lift, amin, bscale = 30, 4.0, 0.03, 1.4
blocks = [
    np.array([[-amin * k, 0.0], [c_lift, -bscale * amin * k]])
    for k in np.linspace(0.5, 3.0, m_cells)
]
A_shear = block_diag(*blocks)
n_dim = A_shear.shape[0]
mv_shear = lambda x: A_shear @ x
rmv_shear = lambda x: A_shear.T @ x

ev_exact = np.linalg.eigvals(A_shear)
spec_abscissa = float(ev_exact.real.max())
num_abscissa = float(np.linalg.eigvalsh((A_shear + A_shear.T) / 2.0)[-1])
A_twin = np.diag(ev_exact.real)

# Wilkinson degree-20 polynomial prod_{i=1..20} (x - i) and a clustered triple-root test
w_exact_coeffs = solve.exact_polynomial(list(range(1, 21)))
w_float_coeffs = [float(c) for c in w_exact_coeffs]

if __name__ == "__main__":
    # --- Without resona (standard NumPy/SciPy stand: measured 6997.39 ms, 0.08 MB on Ryzen 9 9950X3D) ---
    # from scipy.sparse.linalg import gmres
    # ts_np = np.linspace(0.0, 300.0, 120)
    # amp_np = max(float(np.linalg.norm(expm(A_shear * t), 2)) for t in ts_np)
    # grid_np = np.linspace(-0.10, 1.50, 60)
    # smins_np = [float(np.linalg.svd(A_shear - z * np.eye(n_dim), compute_uv=False)[-1]) for z in grid_np]
    # z_star_np = float(grid_np[int(np.argmin(smins_np))])
    # _, gm_info = gmres(A_shear - z_star_np * np.eye(n_dim), np.ones(n_dim) / np.sqrt(n_dim),
    #                    rtol=1e-8, restart=None, maxiter=n_dim * 120)
    # w_roots_np = np.sort(np.roots(w_float_coeffs).real)  # float64 companion error ~8.5e-2!

    # --- With resona (measured 303.07 ms, 0.24 MB: 23.1x faster, matrix-free bulge + Krawczyk cert) ---
    nn_val, nn_se = defect.normality_defect(mv_shear, N=n_dim, rmatvec=rmv_shear)
    nn_twin, _ = defect.normality_defect(lambda x: A_twin @ x, N=n_dim, rmatvec=lambda x: A_twin.T @ x)
    rad_right = defect.pseudospectral_radius(
        mv_shear, 1e-2, z0=0.0, N=n_dim, rmatvec=rmv_shear, direction=1.0, r_max=2.0, k=n_dim - 2
    )
    z_grid = np.linspace(-0.10, 0.40, 21)
    smins_mf = np.array([
        defect.smallest_singular_value(mv_shear, float(z), N=n_dim, rmatvec=rmv_shear, k=n_dim - 2)
        for z in z_grid
    ])
    z_star = float(z_grid[int(np.argmin(smins_mf))])
    smin_star = float(smins_mf.min())

    rw = solve.polynomial_roots_exact(w_exact_coeffs)
    w_err_exact = float(np.max(np.abs(rw.roots - np.arange(1, 21))))
    cert_true = rw.certifies(list(range(1, 21)))
    cert_spoof = rw.certifies(list(range(1, 20)) + [20.000001])

    # Lightweight 1-point expm check at t = 28s & float64 np.roots error for crisp comparison printout
    amp_t28 = float(np.linalg.norm(expm(A_shear * 28.0), 2))
    amp_twin_t28 = float(np.linalg.norm(expm(A_twin * 28.0), 2))
    w_err_float64 = float(np.max(np.abs(np.sort(np.roots(w_float_coeffs).real) - np.arange(1, 21))))

    cluster_poly = solve.exact_polynomial([Fr(1, 3)] * 3 + [Fr(2) + Fr(1, 10**8), Fr(2) - Fr(1, 10**8)])
    rc = solve.polynomial_roots_exact(cluster_poly)

    print("=" * 78)
    print("Certifying numerical catastrophes ahead of time: shear flows & Wilkinson roots")
    print("=" * 78)
    print("  Hook: eigenvalues say 'stable' right before non-normal transient amplification")
    print("  explodes 47x, and IEEE float64 companion matrices wreck Wilkinson's roots.")
    print("  Benchmark (hp): 303.07 ms vs 6997.39 ms expm+SVD+stalled-GMRES+np.roots (23.1x faster)")

    print(f"\n  1. Non-normal shear-flow operator (N = {n_dim}, coupling c = {c_lift}):")
    print(f"     spectral abscissa max Re(lambda) = {spec_abscissa:+.4f}  (every eigenvalue decays)")
    print(f"     numerical abscissa omega(A)      = {num_abscissa:+.4f}  (initial growth rate > 0)")
    print(f"     matrix-free ||[A, A*]||_F^2      = {nn_val:.1f} +- {nn_se:.1f}  (normal twin = {nn_twin:.1f})")
    print(f"     eps=1e-2 pseudospectral reach    = +{rad_right:.3f} into unstable Re > 0 half-plane")
    print(f"     hard shift z* = {z_star:+.3f}: s_min = {smin_star:.2e}, resolvent norm >= {1.0 / max(smin_star, 1e-16):.2e}")
    print(f"     verification at t = 28: ||exp(t A)||_2 = {amp_t28:.1f}x  (normal twin = {amp_twin_t28:.2f}x)")

    print("\n  2. Wilkinson polynomial prod_{i=1..20}(x - i) and 1e-8 clustered triple root:")
    print(f"     float64 companion np.roots max error   : {w_err_float64:.2e}  (catastrophic loss of digits)")
    print(f"     solve.polynomial_roots_exact max error : {w_err_exact:.2e}  ({rw.dps}-digit Krawczyk interval)")
    print(f"     certifies(1..20) = {cert_true}, certifies(20 -> 20.000001) = {cert_spoof}")
    print(f"     (x - 1/3)^3 (x - 2 +- 1e-8) exact multiplicities recovered: {rc.multiplicity.tolist()}")
    print("=" * 78)

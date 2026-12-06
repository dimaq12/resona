"""
Removing Marchenko–Pastur noise from a sample covariance matrix.

The problem.  You estimate the covariance of N assets from T observations.
When T is not much larger than N, the sample covariance E is the true
covariance C distorted by Marchenko–Pastur noise: its eigenvalues are spread
out, and a portfolio optimised on E underestimates its own risk.

The method.  E is, asymptotically, the free multiplicative convolution of C
with Marchenko–Pastur noise of ratio q = N/T.  The rotationally invariant
estimator of Ledoit–Péché and Bun–Bouchaud–Potters inverts this at the
eigenvalue level, using the Stieltjes transform of E:

    ξ_i = λ_i / |1 − q + q·λ_i·G_E(λ_i − iη)|²       rmt.clean_covariance

One formula per eigenvalue, with no fitting, no cross-validation and no prior.

What the script measures, against the known C:
  * Frobenius distance of the raw, cleaned and oracle estimates (the oracle is
    the best estimator that keeps E's eigenvectors);
  * predicted and realised risk of the minimum-variance portfolio built on E
    and on the cleaned matrix;
  * the additive case A + σ·GOE, via mode='additive'.

Limits.  The estimator is optimal given E's eigenvectors; it cannot repair the
basis.  The guarantees are asymptotic (N, T → ∞ with q fixed).  Cleaning helps
when q is sizable; for T ≫ N it tends to the identity map, as it should.

Run:  python3 examples/covariance_cleaning.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from resona import rmt

rng = np.random.default_rng(0)


def min_var_portfolio(M):
    w = np.linalg.solve(M, np.ones(len(M)))
    return w / w.sum()


if __name__ == "__main__":
    print("=" * 74)
    print("Covariance cleaning: removing Marchenko-Pastur noise")
    print("=" * 74)

    # the market: 3 factors and a sector ladder, N=300 assets, T=600 days
    N, T = 300, 600
    q = N / T
    lam_true = np.concatenate([[15.0, 8.0, 4.0], np.linspace(2.0, 0.5, N - 3)])
    U = np.linalg.qr(rng.standard_normal((N, N)))[0]
    C = (U * lam_true) @ U.T
    X = rng.multivariate_normal(np.zeros(N), C, size=T)
    E = X.T @ X / T                                    # the sample covariance
    le, Ue = np.linalg.eigh(E)

    xi = rmt.clean_covariance(le, q).eigenvalues       # cleaned eigenvalues
    Xi = (Ue * xi) @ Ue.T
    xi_oracle = np.array([Ue[:, i] @ C @ Ue[:, i] for i in range(N)])
    Or = (Ue * xi_oracle) @ Ue.T

    err = lambda M: np.linalg.norm(M - C)
    print(f"\n  N={N} assets, T={T} observations (q={q}); distance to the true C:")
    print(f"    raw sample covariance   ‖E−C‖  = {err(E):7.2f}")
    print(f"    cleaned                 ‖Ξ−C‖  = {err(Xi):7.2f}   "
          f"({err(E)/err(Xi):.2f}x closer)")
    print(f"    oracle (same basis)     ‖O−C‖  = {err(Or):7.2f}   "
          f"(cleaning reaches {err(Or)/err(Xi)*100:.0f}% of the oracle)")

    # minimum-variance portfolio: predicted vs realised risk
    w_E = min_var_portfolio(E)
    w_Xi = min_var_portfolio(Xi)
    w_C = min_var_portfolio(C)                          # the unreachable ideal
    pred_E = w_E @ E @ w_E
    real_E = w_E @ C @ w_E
    pred_Xi = w_Xi @ Xi @ w_Xi
    real_Xi = w_Xi @ C @ w_Xi
    real_C = w_C @ C @ w_C
    print(f"\n  minimum-variance portfolio (realised risk = wᵀCw):")
    print(f"    {'built on':>12} {'predicts':>10} {'realises':>10} {'realised/pred':>15}")
    print(f"    {'raw E':>12} {pred_E:10.4f} {real_E:10.4f} {real_E/pred_E:14.2f}x")
    print(f"    {'cleaned Ξ':>12} {pred_Xi:10.4f} {real_Xi:10.4f} {real_Xi/pred_Xi:14.2f}x")
    print(f"    {'true C':>12} {real_C:10.4f} {real_C:10.4f} {'1.00x':>15}")
    print(f"    The raw portfolio underestimates its own risk {real_E/pred_E:.1f}x;")
    print(f"    the cleaned one predicts its risk correctly and realises a lower one.")

    # the additive case: E = A + σ·GOE
    N2, sigma = 400, 0.7
    A = np.diag(np.linspace(-2, 2, N2))
    W = rng.standard_normal((N2, N2)); W = (W + W.T) / np.sqrt(2 * N2)
    le2, Ue2 = np.linalg.eigh(A + sigma * W)
    xi2 = rmt.clean_covariance(le2, mode="additive", noise_sigma=sigma).eigenvalues
    errA = lambda lam: np.linalg.norm((Ue2 * lam) @ Ue2.T - A)
    print(f"\n  additive case (A + {sigma}·GOE), semicircle noise removed:")
    print(f"    raw  ‖E−A‖ = {errA(le2):7.2f}    cleaned ‖Ξ−A‖ = {errA(xi2):7.2f}   "
          f"({errA(le2)/errA(xi2):.2f}x)")

    print("\n" + "=" * 74)
    print("  Free convolution composes spectra; free deconvolution undoes it,")
    print("  one Stieltjes transform and one formula per eigenvalue.")
    print("  See rmt.clean_covariance (modes 'multiplicative' and 'additive').")
    print("=" * 74)

"""
Cleaning a precision matrix: rmt.clean_covariance(..., inverse=True).

The problem.  Many methods need the inverse covariance (precision) Σ⁻¹ rather
than Σ: minimum-variance portfolios, Mahalanobis distances, Gaussian
graphical models, linear discriminants.  With N variables and T observations
the sample inverse E⁻¹ is biased: the smallest sample eigenvalues are pushed
toward zero (Marchenko–Pastur), so E⁻¹ overweights exactly the directions that
are least well estimated.  At q = N/T = 0.9 it is useless.

The estimators.  `rmt.clean_covariance(E, q, inverse=True)` keeps the sample
eigenvectors and replaces the eigenvalues of the inverse:

  precision='reciprocal' (default)  ζ_i = 1/ξ_i, the reciprocal of the
                                    rotationally invariant cleaned covariance
                                    eigenvalues (trace preserved);
  precision='zeta'                  the direct formula
                                    ζ_i = (1 − q + 2qλ_i Re g(λ_i − iη))/λ_i.

The library documents 'zeta' as better only at small q (≲ 0.25), and the
reciprocal as better for larger q.  The oracle is the best estimator that keeps
the sample eigenvectors: ζ_i = u_iᵀ Σ⁻¹ u_i.

What the script measures, in three regimes q = 0.125, 0.5 and 0.9, against
the known Σ: the relative Frobenius error of each precision estimate, the mean
squared error of its eigenvalues against the oracle, and the minimum-variance
portfolio w ∝ Ω·1 built from it: its realised variance wᵀΣw (out of sample,
relative to the best achievable) and the ratio realised / predicted, where
the prediction is 1/(1ᵀΩ1).

Limits.  Like every rotationally invariant estimator, these keep the sample
eigenvectors and cannot fix them; the theory is asymptotic in N and T with
q fixed; inverse=True needs q < 1.

Run:  python3 examples/precision_matrix_cleaning.py        (a few seconds)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from resona import rmt


def regime(N, T, seed=0):
    rng = np.random.default_rng(seed)
    lam = np.concatenate([[25.0, 10.0, 5.0], rng.uniform(0.3, 2.0, N - 3)])   # 3 factors + bulk
    U, _ = np.linalg.qr(rng.standard_normal((N, N)))
    Sigma, Prec = (U * lam) @ U.T, (U / lam) @ U.T
    X = rng.standard_normal((T, N)) @ ((U * np.sqrt(lam)) @ U.T)
    E = X.T @ X / T                                            # sample covariance
    q = N / T
    le, Ue = np.linalg.eigh(E)
    zeta_oracle = np.einsum("ni,nm,mi->i", Ue, Prec, Ue)

    rec = rmt.clean_covariance(E, q, inverse=True)
    zet = rmt.clean_covariance(E, q, inverse=True, precision="zeta", preserve_trace=False)
    ests = [("sample inverse E⁻¹", np.linalg.inv(E), 1.0 / le),
            ("reciprocal (default)", rec.matrix, np.linalg.eigvalsh(rec.matrix)),
            ("precision='zeta'", zet.matrix, np.linalg.eigvalsh(zet.matrix)),
            ("oracle (same basis)", (Ue * zeta_oracle) @ Ue.T, zeta_oracle)]

    one = np.ones(N)
    w_opt = Prec @ one / (one @ Prec @ one)
    best = w_opt @ Sigma @ w_opt
    print(f"\n  N = {N}, T = {T}, q = N/T = {q:.3f}")
    print(f"    {'estimator':<22} {'‖Ω−Σ⁻¹‖/‖Σ⁻¹‖':>15} {'eig MSE':>9} {'realised/best':>14} {'realised/pred':>14}")
    for name, Om, z in ests:
        rel = np.linalg.norm(Om - Prec) / np.linalg.norm(Prec)
        mse = np.mean((np.sort(z) - np.sort(zeta_oracle)) ** 2)
        w = Om @ one / (one @ Om @ one)
        realised, predicted = w @ Sigma @ w, 1.0 / (one @ Om @ one)
        print(f"    {name:<22} {rel:>15.3f} {mse:>9.3g} {realised / best:>14.3f} {realised / predicted:>14.2f}")


if __name__ == "__main__":
    print("=" * 78)
    print("Precision matrix cleaning: rmt.clean_covariance(E, q, inverse=True)")
    print("=" * 78)
    print("  Σ: 3 factors (25, 10, 5) and a bulk uniform on [0.3, 2]; Gaussian data.")
    print("  realised/best: variance of the min-variance portfolio under the true Σ,")
    print("  divided by the best achievable; realised/pred: how much the estimate")
    print("  underestimates its own risk (1.00 is honest).")
    regime(100, 800)
    regime(200, 400)
    regime(300, 330)
    print("\n  At q = 0.125 all cleaned estimates are close to the oracle and 'zeta' is")
    print("  marginally better.  At q = 0.5 and 0.9 the default reciprocal estimator")
    print("  is the better choice; at q = 0.9 'zeta' degrades badly near the hard edge,")
    print("  and the sample inverse underestimates the portfolio risk by two orders of")
    print("  magnitude.")
    print("=" * 78)

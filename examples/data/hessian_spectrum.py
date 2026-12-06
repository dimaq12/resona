"""
The Hessian spectrum of a loss, matrix-free.

Problem: how many directions of a model's loss Hessian carry real curvature, and
how many are flat? We answer from Hessian-vector products alone, without forming
the d x d Hessian.

The spectrum of H = d^2 L / d theta^2 has a well-known shape (Sagun et al.;
Ghorbani, Krishnan and Xiao): a large bulk of near-zero eigenvalues, the flat
directions the optimizer ignores, plus a few large outliers that set the step size
and the conditioning. The dense Hessian costs O(d^2) memory and O(d^3) to
diagonalize. A Hessian-vector product costs one extra backward pass, or here one
pair of data matvecs, and that is all resona needs.

resona.probe(hvp, d) runs stochastic Lanczos quadrature on the HVP and returns a
HermitianSpectrum. From it we read the effective rank (the curvature dimension),
the largest eigenvalue and the flat/sharp split, and compare with a dense
eigendecomposition at d = 600, where that is still affordable.

Model: logistic regression, H = (1/n) X^T diag(p(1-p)) X + lambda I (the exact loss
Hessian, no autodiff needed); HVP = (1/n) X^T (w * (X v)) + lambda v.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import time
import numpy as np
import resona


def make_logreg(n, d, n_factors=12, lam=1e-2, seed=0):
    """Correlated features from a latent-factor model (no d×d matrix, O(n·d)):
    X = Z·Fᵀ + noise, with Z latent (n×k) and F loadings (d×k). A few shared
    factors give the Hessian its handful of sharp directions."""
    rng = np.random.default_rng(seed)
    F = rng.standard_normal((d, n_factors)) / np.sqrt(n_factors)   # loadings
    Z = rng.standard_normal((n, n_factors))                        # latent factors
    X = Z @ F.T + 0.3 * rng.standard_normal((n, d))                # correlated features
    w_true = rng.standard_normal(d) / np.sqrt(d)
    p = 1.0 / (1.0 + np.exp(-(X @ w_true)))
    reweight = p * (1.0 - p)                       # diag of the loss curvature

    def hvp(v):                                    # H v, matrix-free
        return (X.T @ (reweight * (X @ v))) / n + lam * v

    return hvp, X, reweight, lam


def hline(c="="):
    print(c * 76)


def main():
    hline()
    print("  The shape of a loss landscape: Hessian spectrum, matrix-free")
    hline()

    # (A) ground truth at d=600, where the dense Hessian is still affordable
    n, d, lam = 8000, 600, 1e-2
    hvp, X, rw, lam = make_logreg(n, d, lam=lam, seed=0)
    s = resona.probe(hvp, d, krylov_dim=90, probes=30, seed=1)
    H = (X.T * rw) @ X / n + lam * np.eye(d)
    ev = np.linalg.eigvalsh(H)
    er_true = (ev.sum() ** 2) / (ev ** 2).sum()
    sharp = int((ev > 0.1).sum())

    print(f"\n[A] logistic Hessian, d={d} params, n={n} samples   (λ={lam})")
    print(f"    effective_rank (curvature dimension): resona {s.effective_rank():5.1f}  "
          f"vs dense {er_true:5.1f}")
    print(f"    sharpest curvature λ_max            : resona {s.extreme()[1]:7.3f}  "
          f"vs dense {ev.max():7.3f}")
    print(f"    sharp directions (λ > 0.1)          : {sharp} of {d}")
    print(f"    ⇒ {100 * (ev <= 0.1).mean():.0f}% of the {d}-dimensional loss landscape is flat;")
    print(f"      the curvature lives in ~{sharp}–{round(er_true)} directions, read from HVPs without a d×d matrix.")

    # Counting function N(t) = #{λ < t}: the robust density read. A histogram is
    # meaningless for a near-degenerate bulk, but the count past the bulk is exact.
    eps = 0.03
    def N_mf(t):                                   # Σ smooth-step(λ_i < t) = Tr of f(H)
        return s.trace(lambda x, t=t: 1.0 / (1.0 + np.exp((x - t) / eps)))
    flat_mf, flat_d = N_mf(0.3), int((ev < 0.3).sum())
    sharp_mf, sharp_d = d - N_mf(1.0), d - int((ev < 1.0).sum())
    print(f"    counting function N(t)=#{{λ<t}}, matrix-free vs dense:")
    print(f"      flat bulk  (λ<0.3): resona {flat_mf:6.1f}  vs dense {flat_d}   (the spike: counted, not resolved)")
    print(f"      outliers   (λ>1.0): resona {sharp_mf:6.1f}  vs dense {sharp_d}    (the sharp directions: exact)")

    # (B) scale: a d where the dense Hessian is out of reach
    print(f"\n[B] scale: the same read where a dense Hessian is out of reach")
    for d2 in [20_000]:
        hvp2, X2, rw2, lam2 = make_logreg(3000, d2, lam=lam, seed=2)
        t = time.time()
        s2 = resona.probe(hvp2, d2, krylov_dim=70, probes=12, seed=3)
        er = s2.effective_rank(); lo, hi = s2.extreme()
        gb = d2 * d2 * 8 / 1e9
        print(f"    d={d2:>6,}: curvature dim ≈ {er:5.1f}, λ_max ≈ {hi:6.2f}, "
              f"read in {time.time()-t:4.1f}s  (a dense {d2}×{d2} Hessian would be {gb:.0f} GB)")

    hline()
    print("  The loss landscape is mostly flat with a few sharp directions. Both are")
    print("  read matrix-free from Hessian-vector products, accurately on the sharpest")
    print("  curvature, at a width no dense eigendecomposition reaches.")
    hline()


if __name__ == "__main__":
    main()

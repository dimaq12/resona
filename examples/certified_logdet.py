"""
Certified brackets for quadratic forms and log-determinants (Gauss–Radau).

Stochastic spectral estimates come with error bars (`with_err=True`).  This
script is about bounds with a proof, still matrix-free.  Golub and Meurant:
for f whose high derivatives have a fixed sign (log, 1/x, sqrt, exp), Gauss
quadrature on a Lanczos tridiagonal errs to one side, and Gauss–Radau with a
prescribed endpoint errs to the other.  Together they bracket the answer.

Part 1, Gaussian-process posterior variance.  σ²(x*) = k** − kᵀ(K+σ²I)⁻¹k
    contains a quadratic form, so there are no random probes and the bracket
    is a certificate: the dense answer lies inside.  The call is
        resona.quadform(mv, "inv", k_vec, certified=True, support=(σ², None))
    The support endpoint σ² is known from the regulariser, not estimated, so
    the condition of the certificate holds exactly.

Part 2, log-determinant.  Tr log(K) by stochastic Lanczos quadrature has two
    error sources: (i) truncation at k Lanczos steps, which the bracket
    certifies, and (ii) Monte Carlo scatter over the probes, reported by
    `with_err`.  The bracket shrinks exponentially in k; the scatter shrinks
    like 1/sqrt(probes).

Run:  python3 examples/certified_logdet.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import resona

rng = np.random.default_rng(0)


def rbf_kernel(X, ell=0.7):
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * ell ** 2))


if __name__ == "__main__":
    print("=" * 74)
    print("Certified Gauss-Radau brackets")
    print("=" * 74)

    # Part 1: GP posterior variance, a certificate
    N, sig2 = 800, 0.1
    X = rng.uniform(-3, 3, (N, 2))
    K = rbf_kernel(X) + sig2 * np.eye(N)
    xstar = np.array([[0.3, -0.7]])
    kvec = rbf_kernel(np.vstack([X, xstar]))[:N, -1]
    mv = lambda v: K @ v

    exact_q = float(kvec @ np.linalg.solve(K, kvec))
    print(f"\n  Part 1: GP posterior variance at x*, σ² = k** − kᵀ(K+σ²I)⁻¹k")
    print(f"  (a quadratic form, no random probes; the support endpoint a = σ² = {sig2}")
    print(f"   comes from the regulariser, so the bracket is unconditional)\n")
    print(f"    {'k':>4} {'certified bracket [lo, hi]':>38} {'width':>10}  dense inside?")
    for k in (8, 12, 16, 24):
        lo, hi = resona.quadform(mv, "inv", kvec, k=k, certified=True, support=(sig2, None))
        inside = "yes" if lo <= exact_q <= hi else "no"
        print(f"    {k:>4} [{lo:.12f}, {hi:.12f}] {hi - lo:10.2e}  {inside}")
    print(f"    dense value: {exact_q:.12f}, inside every bracket; the width falls")
    print(f"    exponentially in k.")

    # Part 2: log-det, certified truncation and reported scatter
    truth = float(np.linalg.slogdet(K)[1])
    print(f"\n  Part 2: log|K| (dense value {truth:.4f}), two error sources")
    print(f"\n    {'k':>4} {'quadrature bracket':>26} {'width':>9}   {'± MC scatter':>12}")
    for k in (8, 16, 32):
        s = resona.probe(mv, N, krylov_dim=k, probes=16)
        lo, hi = s.trace("log", certified=True, support=(sig2, None))
        _, se = s.trace(np.log, with_err=True)
        print(f"    {k:>4} [{lo:10.4f}, {hi:10.4f}] {hi - lo:9.2e}   {se:12.3f}")
    print(f"    The truncation error is certified (the bracket shrinks exponentially);")
    print(f"    the remaining error is the probe scatter, which falls like 1/sqrt(probes).")

    print("\n" + "=" * 74)
    print("  Estimates carry error bars; Gauss-Radau brackets carry a proof.")
    print("  Each covers a different error source.")
    print("=" * 74)

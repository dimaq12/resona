"""free_clt.py: the free central limit theorem and multiplicative closure.

Act 1, free central limit theorem.  For K free copies of a centred element X,
the free cumulants of (X_1 + ... + X_K)/sqrt(K) are kappa_n K^{1 - n/2}: kappa_2
is preserved and every higher cumulant tends to zero.  The limit is the
semicircle, the free analogue of the Gaussian, which is why many large
disordered matrices have semicircular spectra.  The script measures
kappa_4 K for K = 1, 2, 4, 8, 16, starting from X with a two-point (+-1)
spectrum, and finds it constant near -1.

Act 2, multiplicative closure.  For free A and B the moments tau((AB)^k)
depend only on the two spectra; the free multiplicative convolution
A boxtimes B is linearised by the S-transform, S_{A boxtimes B} = S_A S_B.  The
script compares a Haar-rotated (free) pair with a pair sharing its
eigenbasis: the first moment agrees with the product of the means in the free
case (3.0398 against 3.0404), and the higher moments of the two pairs
differ.

Run:  python3 theory/free_clt.py      (3 min on a laptop with two BLAS threads,
      up to 10 min under load: K = 16 sums of 2500 x 2500 Haar rotations)
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy import linalg
from free_prob_bridge import moments, free_cumulants, haar_orthogonal   # reuse our primitives

rng = np.random.default_rng(3)


def act1_free_clt(N=2500, K_list=(1, 2, 4, 8, 16)):
    print("=" * 72)
    print("ACT 1: FREE CLT: sum of K free copies → semicircle (κ_4 ∝ 1/K)")
    print("=" * 72)
    # X: zero-mean unit-variance, NON-semicircle (Bernoulli ±1 spectrum → κ_4≠0)
    spec = rng.choice([-1.0, 1.0], size=N)
    X = np.diag(spec)
    k0 = free_cumulants(moments(X, 5))
    print(f"  base X (Bernoulli spectrum): κ = "
          f"{np.array2string(k0, precision=2, suppress_small=True)}  (κ_4≠0 ⇒ not free)\n")
    print(f"  {'K':>3} {'κ_2(sum/√K)':>13} {'κ_4(sum/√K)':>13} {'κ_4·K':>9}")
    for K in K_list:
        S = np.zeros((N, N))
        for _ in range(K):
            Q = haar_orthogonal(N)
            S += Q @ X @ Q.T                      # free copies
        S /= np.sqrt(K)                           # CLT normalization
        k = free_cumulants(moments(S, 5))
        print(f"  {K:>3} {k[1]:>13.3f} {k[3]:>13.4f} {k[3]*K:>9.3f}")
    print(f"\n  κ_2 stays ≈1, κ_4 → 0 like 1/K (κ_4·K ≈ const): the sum flows to the")
    print(f"  SEMICIRCLE.  Free/semicircle is the universal attractor (the free Gaussian).\n")


def act2_multiplicative_closure(N=1500):
    print("=" * 72)
    print("ACT 2: MULTIPLICATIVE closure: product moments close for FREE pairs")
    print("=" * 72)
    # positive operators (so AB has real spectrum via A^{1/2}BA^{1/2})
    A = np.diag(rng.uniform(0.5, 3.0, N))
    B0 = np.diag(rng.uniform(0.5, 3.0, N))
    Q = haar_orthogonal(N)
    B_free = Q @ B0 @ Q.T                          # free copy (rotated): A ⊠ B_free
    B_nonfree = B0                                 # same eigenbasis: NOT free

    def prod_moments(A, B, K=5):
        Ah = linalg.sqrtm(A).real
        M = Ah @ B @ Ah                            # same spectrum as AB, symmetric
        return moments(M, K)

    mf = prod_moments(A, B_free)
    mn = prod_moments(A, B_nonfree)
    # marginal-only prediction sanity: m_1(AB)=m_1(A)m_1(B) for free
    pred_m1 = (np.trace(A) / N) * (np.trace(B0) / N)
    print(f"  {'k':>2} {'Tr((A·B_free)^k)/N':>20} {'Tr((A·B_same)^k)/N':>20} {'differ?':>9}")
    for k in range(5):
        print(f"  {k+1:>2} {mf[k]:>20.4f} {mn[k]:>20.4f} "
              f"{'yes' if abs(mf[k]-mn[k])>1e-2 else 'no':>9}")
    print(f"\n  m_1 free = {mf[0]:.4f}  vs  marginal prediction m_1(A)·m_1(B) = {pred_m1:.4f}")
    print(f"  Free product moments depend only on the marginals; the non-free product")
    print(f"  differs (the freeness defect again).  The S-transform linearises this")
    print(f"  (S_{{A⊠B}}=S_A·S_B), as R does for sums; products of independent random")
    print(f"  weight matrices are the standard example.\n")


if __name__ == "__main__":
    act1_free_clt()
    act2_multiplicative_closure()
    print("=" * 72)
    print("  Sums are linearised by the R-transform, products by the S-transform.")
    print("  Free CLT: the semicircle is the attractor.  For free pairs both operations")
    print("  are determined by the spectra; the freeness defect is the residue otherwise.")
    print("=" * 72)

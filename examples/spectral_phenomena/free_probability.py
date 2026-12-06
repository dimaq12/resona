"""
free_probability.py: free cumulants, the freeness test and R-transform additivity.

Free probability (Voiculescu, 1985) plays for large random matrices the role
that the Fourier transform plays for independent random variables.  For two
matrices A and B whose eigenbases are in general position (asymptotically
free), the spectrum of A + B is the free additive convolution A ⊞ B, and two
coordinates linearise it:

  * the free cumulants κ_n (defined through non-crossing partitions):
    κ_n(A ⊞ B) = κ_n(A) + κ_n(B);
  * the R-transform R(w) = G⁻¹(w) − 1/w, where G is the Cauchy transform of the
    spectral measure: R_{A⊞B} = R_A + R_B.

Four checks against dense ground truth (explicit Wigner and rotated diagonal
matrices):

  1. The free cumulants of a Wigner matrix: κ₂ ≈ 1 and all others ≈ 0 (the
     semicircle law is the free analogue of the Gaussian).  `free.cumulants`.
  2. Free cumulants add for a free pair (B = Q A Qᵀ with Haar Q) and fail to
     add for a non-free pair (B = A, same eigenbasis).
  3. `free.freeness_defect`, a Hutchinson estimate of an alternating centred
     moment, is near 0 for the free pair and O(1) for the non-free pair.
  4. `free.r_transform` is additive for the free pair and not for the
     non-free pair.

Run:   python3 examples/spectral_phenomena/free_probability.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
from resona import free

rng = np.random.default_rng(7)

# shared dimensions
N = 1200      # matrix size: large enough for a small O(1/√N) freeness floor
K = 6         # number of free cumulants to compute
PROBES = 32   # Hutchinson probes for freeness_defect


def haar_orthogonal(n, rng=rng):
    """Haar-distributed orthogonal matrix via QR of Gaussian."""
    Q, R = np.linalg.qr(rng.standard_normal((n, n)))
    return Q * np.sign(np.diag(R))


def moments_exact(M, K):
    """Exact normalized moments m_k = Tr(M^k)/N, k=1..K, via repeated mat-mul."""
    out = []
    P = np.eye(N)
    for _ in range(K):
        P = P @ M
        out.append(float(np.trace(P)) / N)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Part 1: free cumulants of a Wigner matrix (κ₂ ≈ 1, the rest ≈ 0)
# ─────────────────────────────────────────────────────────────────────────────

def act1_semicircle():
    print("=" * 72)
    print("Part 1. Wigner free cumulants: only κ₂ ≈ 1 (the semicircle)")
    print("=" * 72)

    # real symmetric Wigner matrix, entry variance 1/N
    G = rng.standard_normal((N, N))
    W = (G + G.T) / np.sqrt(2.0 * N)   # eigenvalues → semicircle on [-2,2]

    # exact moments via matrix powers
    m_exact = moments_exact(W, K)

    # free cumulants from the exact moments
    kappa = free.cumulants(m_exact)

    print(f"\n  Wigner matrix, N={N} (semicircle law, support ≈[-2,2]).")
    print(f"  Exact moments m_1..m_{K} used; κ computed by free.cumulants.\n")
    print(f"  {'n':>3}  {'m_n':>10}  {'κ_n':>10}  verdict")
    for n in range(K):
        verdict = "κ₂≈1" if n == 1 else ("≈0" if abs(kappa[n]) < 0.05 else "large")
        print(f"  {n+1:>3}  {m_exact[n]:>10.4f}  {kappa[n]:>10.4f}  {verdict}")

    ok_k2 = abs(kappa[1] - 1.0) < 0.05
    ok_higher = all(abs(kappa[n]) < 0.05 for n in [0, 2, 3, 4, 5])
    flag = "PASS" if (ok_k2 and ok_higher) else "FAIL"
    print(f"\n  [{flag}] κ₂ = {kappa[1]:.4f} ≈ 1 ;  max|κ_n| (n≠2) = "
          f"{max(abs(kappa[n]) for n in [0,2,3,4,5]):.4f} ≈ 0.")
    print(f"  The semicircle is the free analogue of the Gaussian: only κ₂ is nonzero.\n")
    return kappa


# ─────────────────────────────────────────────────────────────────────────────
# Part 2: free cumulant additivity, free pair vs non-free pair
# ─────────────────────────────────────────────────────────────────────────────

def act2_additivity():
    print("=" * 72)
    print("Part 2. κ_n(A+B) = κ_n(A)+κ_n(B): holds for a free pair, fails otherwise")
    print("=" * 72)

    # A: diagonal with a 3-point spectrum (non-trivial higher cumulants)
    spec_A = rng.choice([-1.5, 0.3, 1.4], size=N)
    A = np.diag(spec_A)

    # free pair: B = Q A Qᵀ with Haar Q, so A and B are asymptotically free
    Q = haar_orthogonal(N)
    B_free = Q @ A @ Q.T

    # non-free pair: B = A (same eigenbasis)
    B_nonfree = A.copy()

    # exact moments and free cumulants
    kA = free.cumulants(moments_exact(A, K))
    kBf = free.cumulants(moments_exact(B_free, K))
    kBn = free.cumulants(moments_exact(B_nonfree, K))

    kSf = free.cumulants(moments_exact(A + B_free, K))
    kSn = free.cumulants(moments_exact(A + B_nonfree, K))

    print(f"\n  A: 3-point spectrum {{-1.5, 0.3, 1.4}}, N={N}.")
    print(f"  Free pair:     B = Q A Qᵀ (Haar Q), so A + B ≈ A ⊞ B (asymptotically free).")
    print(f"  Non-free pair: B = A (same eigenbasis), so A + B = 2A.\n")

    print(f"  Free pair: prediction κ_n(A)+κ_n(B) vs actual κ_n(A+B):")
    print(f"  {'n':>3}  {'κ_n(A)':>9}  {'κ_n(B)':>9}  {'sum':>9}  {'actual':>9}  {'|err|':>9}")
    err_free = []
    for n in range(K):
        pred = kA[n] + kBf[n]
        err = abs(pred - kSf[n])
        err_free.append(err)
        print(f"  {n+1:>3}  {kA[n]:>9.4f}  {kBf[n]:>9.4f}  {pred:>9.4f}  {kSf[n]:>9.4f}  {err:>9.2e}")
    max_err_free = max(err_free[1:])   # skip κ₁ (the mean, exact by linearity)

    print(f"\n  Non-free pair: prediction κ_n(A)+κ_n(A)=2κ_n(A) vs actual κ_n(2A)=2^n κ_n(A):")
    print(f"  {'n':>3}  {'2·κ_n(A)':>10}  {'actual':>10}  {'|err|':>10}")
    err_nonfree = []
    for n in range(K):
        pred = 2 * kA[n]
        err = abs(pred - kSn[n])
        err_nonfree.append(err)
        print(f"  {n+1:>3}  {pred:>10.4f}  {kSn[n]:>10.4f}  {err:>10.4f}")
    max_err_nonfree = max(err_nonfree[2:])   # κ_1 and κ_2 coincide; higher differ

    flag_free = "PASS" if max_err_free < 0.05 else "FAIL"
    flag_nonfree = "PASS" if max_err_nonfree > 0.1 else "FAIL"
    print(f"\n  [{flag_free}] free pair, additivity: max|κ_n(A+B)−κ_n(A)−κ_n(B)| = {max_err_free:.2e}  (finite-N error)")
    print(f"  [{flag_nonfree}] non-free pair, additivity fails: max deviation = {max_err_nonfree:.2f}  (O(1))")
    print(f"  In free-cumulant coordinates, addition of free matrices is addition of cumulants.\n")
    return A, B_free, kA, kBf


# ─────────────────────────────────────────────────────────────────────────────
# Part 3: the freeness test free.freeness_defect
# ─────────────────────────────────────────────────────────────────────────────

def act3_freeness_defect(A, B_free):
    print("=" * 72)
    print("Part 3. freeness_defect ≈ 0 for the free pair, O(1) for the non-free pair")
    print("=" * 72)
    B_nonfree = A.copy()

    Amv = lambda v: A @ v
    Bfmv = lambda v: B_free @ v
    Bnmv = lambda v: B_nonfree @ v

    # freeness_defect uses Hutchinson trace estimates of alternating centered products
    d_free = free.freeness_defect(Amv, Bfmv, N, word="ABAB", probes=PROBES, seed=42)
    d_nonfree = free.freeness_defect(Amv, Bnmv, N, word="ABAB", probes=PROBES, seed=42)

    floor = 1.0 / np.sqrt(N)   # expected O(1/√N) floor for a free pair

    flag_free = "PASS" if d_free < 10 * floor else "FAIL"
    flag_nonfree = "PASS" if d_nonfree > 0.05 else "FAIL"

    print(f"\n  N={N};  word = ABAB;  Hutchinson probes = {PROBES}.")
    print(f"  Expected floor for free pair ≈ 1/√N = {floor:.4f}.\n")
    print(f"  freeness_defect(A, B_free)    = {d_free:.4f}   (O(1/√N) = free)  [{flag_free}]")
    print(f"  freeness_defect(A, B_nonfree) = {d_nonfree:.4f}   (O(1)   = not free) [{flag_nonfree}]")
    print(f"  Ratio: {d_nonfree/max(d_free, 1e-12):.1f}×  (non-free defect >> free floor)")
    print(f"\n  One scalar detects correlation between the two eigenbases.\n")


# ─────────────────────────────────────────────────────────────────────────────
# Part 4: R-transform additivity, R_{A+B}(w) ≈ R_A(w)+R_B(w) for the free pair
# ─────────────────────────────────────────────────────────────────────────────

def act4_r_transform(A, B_free, kA, kBf):
    print("=" * 72)
    print("Part 4. R_(A+B)(w) = R_A(w)+R_B(w): holds for the free pair, fails otherwise")
    print("=" * 72)
    B_nonfree = A.copy()

    # Build (nodes, weights) spectral measures from exact eigenvalues
    # (dense ground truth: full diagonalization of the symmetric matrices)
    lam_A = np.linalg.eigvalsh(A)
    lam_Bf = np.linalg.eigvalsh(B_free)
    lam_Bn = B_nonfree.diagonal()           # diagonal matrix: eigenvalues = diagonal

    lam_SumF = np.linalg.eigvalsh(A + B_free)
    lam_SumN = np.linalg.eigvalsh(A + B_nonfree)

    w_unif = np.ones(N) / N                 # uniform weights (normalized empirical measure)

    # evaluation points for R (positive w)
    w_pts = np.array([0.05, 0.10, 0.20, 0.40, 0.60])

    # R-transform of each (nodes, weights) measure
    RA = free.r_transform((lam_A, w_unif), w_pts)
    RBf = free.r_transform((lam_Bf, w_unif), w_pts)
    RBn = free.r_transform((lam_Bn, w_unif), w_pts)
    RSf = free.r_transform((lam_SumF, w_unif), w_pts)
    RSn = free.r_transform((lam_SumN, w_unif), w_pts)

    pred_free = RA + RBf
    pred_nonfree = RA + RBn

    print(f"\n  Dense ground truth (eigvalsh of explicit N={N} matrices).")
    print(f"  R-transform evaluated at w ∈ {{0.05, 0.10, 0.20, 0.40, 0.60}}.")
    print(f"  Additivity claim: R_(A+B)(w) = R_A(w) + R_B(w).\n")

    print(f"  Free pair (B=QAQᵀ):")
    print(f"  {'w':>6}  {'R_A':>9}  {'R_B':>9}  {'R_A+R_B':>9}  {'R_(A+B)':>9}  {'|err|':>9}")
    err_free_R = []
    for i, w in enumerate(w_pts):
        err = abs(pred_free[i] - RSf[i])
        err_free_R.append(err)
        print(f"  {w:>6.2f}  {RA[i]:>9.4f}  {RBf[i]:>9.4f}  {pred_free[i]:>9.4f}  "
              f"{RSf[i]:>9.4f}  {err:>9.2e}")

    print(f"\n  Non-free pair (B=A):")
    print(f"  {'w':>6}  {'R_A':>9}  {'R_B=R_A':>9}  {'R_A+R_B':>9}  {'R_(A+B)':>9}  {'|err|':>9}")
    err_nonfree_R = []
    for i, w in enumerate(w_pts):
        err = abs(pred_nonfree[i] - RSn[i])
        err_nonfree_R.append(err)
        print(f"  {w:>6.2f}  {RA[i]:>9.4f}  {RBn[i]:>9.4f}  {pred_nonfree[i]:>9.4f}  "
              f"{RSn[i]:>9.4f}  {err:>9.2e}")

    max_err_free_R = max(err_free_R)
    max_err_nonfree_R = max(err_nonfree_R)
    flag_free = "PASS" if max_err_free_R < 0.05 else "FAIL"
    flag_nonfree = "PASS" if max_err_nonfree_R > 0.05 else "FAIL"

    print(f"\n  [{flag_free}] free pair:     max|R_(A+B)−R_A−R_B| = {max_err_free_R:.3e}")
    print(f"  [{flag_nonfree}] non-free pair: max|R_(A+B)−R_A−R_B| = {max_err_nonfree_R:.3f}  (fails)")
    print(f"\n  The R-transform linearises free addition: R_(A⊞B) = R_A + R_B.\n")


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print()
    print("=" * 72)
    print("Free probability with resona.free (Voiculescu, 1985)")
    print("=" * 72)
    print(f"  N={N}  K={K} cumulants  probes={PROBES}  numpy/scipy/resona only.")
    print(f"  Ground truth: dense eigenvectors of explicit N×N matrices.\n")

    act1_semicircle()

    A, B_free, kA, kBf = act2_additivity()

    act3_freeness_defect(A, B_free)

    act4_r_transform(A, B_free, kA, kBf)

    print("=" * 72)
    print("Summary of the four checks:")
    print("  (1)  Wigner → semicircle: only κ₂≈1 (free.cumulants)")
    print("  (2)  κ_n(A⊞B) = κ_n(A)+κ_n(B) for free pair; fails for non-free")
    print("  (3)  freeness_defect ≈0 (free) vs O(1) (non-free) (free.freeness_defect)")
    print("  (4)  R_{A+B}=R_A+R_B for free pair; fails for non-free (free.r_transform)")
    print()
    print("  Free cumulants and the R-transform turn free addition into ordinary addition.")
    print("  freeness_defect tests whether that applies to a given pair.")
    print("=" * 72)

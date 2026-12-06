"""freeness_criterion.py: alternating centred moments as the freeness defect.

Definition (Voiculescu).  A and B are free if and only if
tau(X_1 Y_1 X_2 Y_2 ...) = 0 for every alternating product of centred elements
X = p(A) - tau(p(A)), Y = q(B) - tau(q(B)).  Equivalently, all mixed free
cumulants vanish (Speicher).

The size of these alternating centred moments is therefore a computable
measure of how far a pair is from free, and it is zero exactly for free pairs.

The script compares, at N = 2000:
  a free pair (B = Q A^2 Q^T with Haar Q): moments of order N^{-1/2};
  a non-free pair (B = A^2, shared eigenbasis): moments of order one.

Run:  python3 theory/freeness_criterion.py      (under 1 min)
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from free_prob_bridge import haar_orthogonal

rng = np.random.default_rng(2)


def phi(M):
    return float(np.trace(M)) / M.shape[0]


def center(M):
    return M - phi(M) * np.eye(M.shape[0])


def alt_centered_moment(Ac, Bc, L):
    """φ of the alternating centered word  Ac Bc Ac Bc …  of length L."""
    P = Ac.copy()
    for i in range(1, L):
        P = P @ (Bc if i % 2 == 1 else Ac)
    return phi(P)


if __name__ == "__main__":
    N = 2000
    A = np.diag(rng.standard_normal(N))
    Asq = A @ A                                  # a genuine second operator (commutes with A)
    Q = haar_orthogonal(N)

    Ac = center(A)
    Bc_free = center(Q @ Asq @ Q.T)              # FREE copy (rotated)
    Bc_nonfree = center(Asq)                      # SAME eigenbasis → NOT free

    print("=" * 72)
    print("FREENESS DEFECT = alternating centered moments = the non-closable residue")
    print("=" * 72)
    print(f"  N={N}.  A and B=A² ;  free pair rotates B by Haar Q.")
    print(f"  φ(Ȧ Ḃ Ȧ Ḃ …): must vanish for a FREE pair (Voiculescu/Speicher).\n")
    print(f"  {'word length L':>14} {'FREE  |φ|':>14} {'NON-free  |φ|':>16}")
    df, dn = 0.0, 0.0
    for L in range(2, 7):
        f = abs(alt_centered_moment(Ac, Bc_free, L))
        n = abs(alt_centered_moment(Ac, Bc_nonfree, L))
        df, dn = max(df, f), max(dn, n)
        print(f"  {L:>14} {f:>14.2e} {n:>16.2e}")
    print(f"\n  FREE: all alternating centered moments ≈ 0 (worst {df:.1e}, the O(1/√N) floor)")
    print(f"  NON-free: large (worst {dn:.1e}): the freeness defect, made a number.")
    print(f"  ratio non-free/free = {dn/df:.0f}×")
    print("\n" + "=" * 72)
    print("THEOREM (boundary → theorem)")
    print("=" * 72)
    print("  The spectra of A and B determine those of their sums and products exactly")
    print("  when A and B are free, i.e. when all mixed free cumulants (equivalently the")
    print("  alternating centred moments) vanish.  The residue is the freeness defect,")
    print("  computable and zero exactly for free pairs (Speicher's vanishing criterion).")
    print("=" * 72)

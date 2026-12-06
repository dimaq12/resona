"""
quantum/dequantize.py
==============================================================================
Dequantizing low-rank quantum linear algebra by length-squared sampling.

Background.  Several proposed exponential quantum speedups for linear algebra
(quantum recommendation systems, quantum PCA, low-rank linear solvers in the
line of Kerenidis and Prakash) rely on the input matrix having low rank.  Ewin
Tang (2018) showed that low rank can also be exploited classically: sampling
rows with probability proportional to their squared norm recovers the dominant
singular subspace at a cost that does not depend on the number of rows.  For
this class of problems the quantum advantage shrinks to at most a polynomial
one.

What resona measures.  The participation ratio Phi_1 = Tr(A)^2 / Tr(A^2)
(HermitianSpectrum.effective_rank) counts how many modes carry the response.
A small Phi_1 means a few modes dominate, which is the situation in which
length-squared sampling works.

The demo.  A = U.B has n rows and rank r and is never formed.  We sample only
s rows, with probability proportional to the squared row norm, and recover the
top-r right singular subspace.  As n grows by a factor of 500 with s fixed, the
subspace overlap stays at 1 while the fraction of rows touched goes to zero:
the cost follows the rank, not the dimension.

Run:  python3 examples/quantum/dequantize.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from scipy import linalg
import resona

rng = np.random.default_rng(0)


def true_subspace(U, B, r):
    """Top-r right singular vectors of A = U.B from the r x m structure (cheap)."""
    M = B.T @ (U.T @ U) @ B                                # = A^T A  (m x m, rank r)
    return linalg.eigh(M)[1][:, -r:]                       # m x r orthonormal


def length_squared_sample(U, B, s, r):
    """Sample s rows with probability ~ squared row norm and recover the top-r right subspace."""
    rownorm2 = np.einsum('ir,rs,is->i', U, B @ B.T, U)     # |U[i] B|^2, A is never formed
    p = rownorm2 / rownorm2.sum()
    idx = rng.choice(len(U), size=s, p=p)
    R = (U[idx] @ B) / np.sqrt(s * p[idx])[:, None]        # s x m rescaled sketch
    return linalg.svd(R, full_matrices=False)[2][:r].T     # m x r approximate subspace


def overlap(Va, Vb):
    """Subspace overlap in [0, 1]; 1 means identical (both orthonormal m x r)."""
    return float(np.linalg.norm(Va.T @ Vb) ** 2 / Va.shape[1])


if __name__ == "__main__":
    print("=" * 72)
    print("Dequantization: a low-rank subspace recovered by row sampling")
    print("=" * 72)
    m, r, s = 400, 5, 60
    print(f"  implicit low-rank A = U.B, rank r={r}, m={m} columns, s={s} sampled rows.")
    print(f"  Goal: the top-{r} singular subspace at a cost set by the rank, not by n.\n")
    print(f"  {'n (rows)':>10} {'rows sampled':>13} {'data touched':>14} {'subspace overlap':>18}")
    print("  " + "-" * 58)
    for n in [2_000, 20_000, 200_000, 1_000_000]:
        U = rng.standard_normal((n, r)) @ np.diag([5, 4, 3, 2, 1][:r])
        B = rng.standard_normal((r, m))
        ov = overlap(length_squared_sample(U, B, s, r), true_subspace(U, B, r))
        print(f"  {n:>10,} {s:>13} {s/n*100:>13.4f}% {ov:>18.4f}")
    print(f"\n  The same s={s} serves n growing 500x: the overlap stays near 1 while the")
    print("  fraction of rows touched vanishes.  For low-rank inputs the proposed")
    print("  exponential quantum advantage reduces to classical sampling.")

    # The participation ratio of A^T A, computed matrix-free from the matvec
    # B^T (U^T (U (B v))); A = U.B is never formed.
    Us = rng.standard_normal((2_000, r)) @ np.diag([5, 4, 3, 2, 1][:r])
    Bs = rng.standard_normal((r, m))
    AtA = lambda v: Bs.T @ (Us.T @ (Us @ (Bs @ v)))
    phi1 = resona.probe(AtA, m, krylov_dim=40).effective_rank()
    print(f"  Phi_1 = effective_rank(A^T A) = {phi1:.2f} for rank r={r} (the singular values are")
    print("  unequal, so fewer than r modes carry most of the weight).")

    print("\n" + "=" * 72)
    print("Where this applies and where it does not")
    print("=" * 72)
    print("  Dequantizable (low Phi_1 or other exploitable structure):")
    print("    low-rank linear algebra (recommendation, PCA, low-rank solves), after Tang;")
    print("    Clifford circuits (Gottesman-Knill, see entanglement_transition.py);")
    print("    free fermions; area-law states and low-entanglement dynamics (tensor networks);")
    print("    noisy circuits.  Any quantum speedup here is at most polynomial.")
    print("  Not dequantizable, as far as is known:")
    print("    Shor factoring and discrete logarithm (see shor_wall.py); volume-law")
    print("    entanglement growth in real time; full-rank or ill-conditioned problems;")
    print("    generic random-circuit sampling.")
    print("\n  A low Phi_1 indicates that sampling can replace the quantum algorithm; a high")
    print("  Phi_1 marks problems where this argument gives no classical shortcut.")
    print("=" * 72)

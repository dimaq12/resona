"""manifold_extraction.py: removable against genuine walls, by lift rank.

Claim.  A singularity that a finite lift makes linear is only an apparent
wall: in the lifted coordinate the answer can be computed through it.  This
holds for removable singularities (a Burgers shock in R-coordinates, an
exceptional point in the coordinate lambda^q, an isolated pole by deflation).
It fails for a structureless sequence such as a^x mod N, where no finite lift
linearises the data and the effective rank of the lift keeps growing with
its order.

Act 1: A(z) = [[0, 1], [z, 0]] has eigenvalues +-sqrt(z), with an exceptional
       point at z = 0 where d lambda/dz is infinite.  In the lift u = lambda^2
       the map is u = z, linear, and z is recovered exactly from a target
       lambda.
Act 2: the Hankel (trajectory) matrix of a signal at window k.  For three
       cosines the numerical rank saturates at 7 (six exponential modes plus
       the constant left by centring a finite sample) and the participation
       ratio Phi_1 at about 6.  For 3^x mod N the rank grows with k.  Note that
       3^x mod N is a pure exponential until 3^x exceeds N (about x = 42), so
       its rank is 2 at k = 10, and Phi_1 separates the two signals only from
       k = 80 on (6.0 against 24.7); at k = 40 the two values are 5.9 and 6.1.
Act 3: the dial is soft.  `resona.solve.lift_rank` (the participation ratio of
       the Hankel singular values) for a sum of r cosines with random
       frequencies, at three windows.  A sum of r cosines has exact linear
       dimension 2r, but the participation ratio under-weights small and
       clustered modes: it stays below 2r, depends on the window, and at a
       short window is not monotone in r (12.8 at r = 8, 8.5 at r = 12 for
       k = 20).  The binary question (saturates or grows) is reliable; the
       value is not a count.

Run:  python3 theory/manifold_extraction.py      (a few seconds)
"""
import numpy as np
from scipy.linalg import hankel, svdvals

rng = np.random.default_rng(0)


def act1_extract_through_EP():
    print("=" * 72)
    print("ACT 1: REMOVABLE: extract the eigenvalue THROUGH an exceptional point")
    print("=" * 72)
    print("  A(z)=[[0,1],[z,0]], eig=±√z.  at z=0 (EP) the bare eig has ∞ derivative:")
    print("  'seems' un-extractable.  the lift u=λ²=z is LINEAR → extract exactly.\n")
    print(f"  {'z':>7} {'eig=√z (bare, singular)':>24} {'u=λ²=z (lifted, linear)':>24}")
    for z in [-0.04, -0.02, 0.0, 0.02, 0.04]:
        lam = np.sqrt(complex(z))
        print(f"  {z:>7.3f} {str(np.round(lam,4)):>24} {np.round((lam*lam).real,4):>24}")
    # extraction: target a spectral value, recover z THROUGH the EP, one lifted step
    lam_t = 0.3
    z_rec = (lam_t ** 2)                     # one step in the lift, exact at the EP
    print(f"\n  extract z from target λ={lam_t}:  lifted one-step z = {z_rec:.4f} "
          f"(exact, through the wall)")
    print("  the apparent singularity is a coordinate artifact; the lift removes it.\n")


def eff_rank(seq, k):
    seq = np.asarray(seq, float); seq = (seq - seq.mean()) / (seq.std() + 1e-12)
    H = hankel(seq[:k], seq[k - 1:2 * k - 1])
    s = svdvals(H)
    num_rank = int(np.sum(s > 1e-9 * s[0]))           # numerical rank
    phi1 = float((s ** 2).sum() ** 2 / (s ** 4).sum())  # effective rank Φ₁
    return num_rank, phi1


def act2_removable_vs_genuine():
    print("=" * 72)
    print("ACT 2: the dial: does a finite lift linearize it?  (rank saturates or not)")
    print("=" * 72)
    L = 400
    x = np.arange(L)
    removable = np.cos(0.3 * x) + np.cos(0.7 * x) + np.cos(1.1 * x)   # 3 cosines: 6 exponential modes
    N = 100003 * 100019
    structureless = np.array([pow(3, int(i), N) for i in x], float)    # a^x mod N (Shor)

    print(f"  Hankel rank / Φ₁ vs lift window k:\n")
    print(f"  {'k':>5} {'REMOVABLE rank':>16} {'Φ₁':>7}   {'STRUCTURELESS rank':>20} {'Φ₁':>7}")
    for k in [10, 20, 40, 80]:
        r1, p1 = eff_rank(removable, k)
        r2, p2 = eff_rank(structureless, k)
        print(f"  {k:>5} {r1:>16} {p1:>7.1f}   {r2:>20} {p2:>7.1f}")
    print(f"\n  REMOVABLE: rank saturates at 7 (six modes plus the centring constant),")
    print(f"  Φ₁ at about 6: a finite chart exists and the answer is extractable.")
    print(f"  STRUCTURELESS: rank grows with k (no finite chart): a genuine wall.\n")


def act3_soft_dial():
    from resona import solve
    print("=" * 72)
    print("ACT 3: the dial is soft: lift_rank of r cosines against 2r")
    print("=" * 72)
    g = np.random.default_rng(0)
    t = np.arange(800)
    print(f"  {'r':>3} {'2r':>4} {'lift_rank k=20':>15} {'k=40':>7} {'k=80':>7}")
    for r in (1, 2, 4, 8, 12):
        f = g.uniform(0.05, 3.0, r)
        x = sum(np.cos(fi * t + g.uniform(0, 6.28)) for fi in f)
        lr = [solve.lift_rank(x, k=k) for k in (20, 40, 80)]
        print(f"  {r:>3} {2 * r:>4} {lr[0]:>15.1f} {lr[1]:>7.1f} {lr[2]:>7.1f}")
    print("\n  The participation ratio stays below 2r, depends on the window, and at a")
    print("  short window is not even monotone in r: it is a soft rank.  Use it to")
    print("  decide saturates-or-grows, not to count modes.\n")


if __name__ == "__main__":
    act1_extract_through_EP()
    act2_removable_vs_genuine()
    act3_soft_dial()
    print("=" * 72)
    print("VERDICT")
    print("=" * 72)
    print("  The answer is extractable through an apparent wall whenever the")
    print("  singularity is removable: a finite lift makes it linear (shock→R,")
    print("  EP→λ^q, pole→deflate).  Where the lift rank never saturates")
    print("  (structureless sequences), no finite chart exists and the wall is")
    print("  genuine.  Test: rank saturates ⇒ extractable; rank grows ⇒ wall.")
    print("=" * 72)

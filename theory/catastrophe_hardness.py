"""catastrophe_hardness.py: eigenvalue conditioning near the strata of a discriminant.

Claim.  Near a singular point of a parameter family, the condition number of an
eigenvalue (an algorithm-independent lower bound on the cost of computing it to
fixed accuracy) diverges as dist^{-b}.  The exponent b depends only on the
Arnold stratum of the discriminant (the eigenvalue-collision locus) that is
approached:

      A_{q-1} stratum (q eigenvalues coalesce)   =>   b = 1 - 1/q

      fold (A_2, double)  -> 1/2      cusp (A_3, triple)  -> 2/3
      swallowtail (A_4)   -> 3/4      butterfly (A_5)     -> 4/5

Two measurements on companion matrices of the catastrophe normal forms:

  Part 1, the A-series ladder: companion of lambda^q + s, approached along
          s -> 0 (q-fold coalescence), for q = 2..5.

  Part 2, the jump on one discriminant: the two-parameter family
          lambda^3 + a lambda + b, whose discriminant is the cuspoid
          4a^3 + 27b^2 = 0.  The exponent is 1/2 at five generic points of the
          smooth fold edge and 2/3 at the cusp point, so b is a property of
          the stratum and not of the direction of approach.

Status.  The per-stratum exponents (q-fold splitting s^{1/q}, conditioning
s^{-(1-1/q)}) are classical perturbation theory (Vishik and Lyusternik,
Lidskii).  The stratification of discriminants is classical (Arnold).  What is
measured here is the combination: the conditioning exponent follows the
Arnold A-series, with a clean jump between strata.  Open: a rigorous lower
bound on solver cost, the D and E series, large non-companion operators, and
the link from conditioning to iteration counts of actual solvers.

Run:  python3 theory/catastrophe_hardness.py      (about 1 s)
"""
import numpy as np


def companion(coeffs):
    """Companion matrix of the monic polynomial with the given lower coefficients:
    λⁿ + coeffs[n-1]·λⁿ⁻¹ + … + coeffs[0]  (here the λⁿ⁻¹ term is 0)."""
    n = len(coeffs); C = np.zeros((n, n))
    for i in range(n - 1):
        C[i, i + 1] = 1.0
    C[n - 1, :] = -np.asarray(coeffs, float)
    return C


def max_condition(M):
    """Worst eigenvalue condition number κ = ‖x_i‖·‖y_i‖ (Wilkinson), the
    algorithm-independent cost of extracting the eigenvalue to fixed accuracy."""
    lam, X = np.linalg.eig(M); Xi = np.linalg.inv(X)
    return max(np.linalg.norm(X[:, i]) * np.linalg.norm(Xi[i, :]) for i in range(len(lam)))


def exponent(approach, lo=1e-2, hi=1e-8, n=14):
    """Fit κ ~ dist^{-b} as the parameter approaches the singular stratum."""
    ds = np.geomspace(lo, hi, n)
    ks = [max_condition(approach(d)) for d in ds]
    return -np.polyfit(np.log(ds), np.log(ks), 1)[0]


if __name__ == "__main__":
    print("=" * 74)
    print("COMPUTATIONAL HARDNESS IS STRATIFIED BY ARNOLD'S CATASTROPHE THEORY")
    print("=" * 74)

    print("\n  PART 1: the A-series ladder (companion of λ^q + s, q-fold coalescence):")
    print(f"      {'catastrophe':>16} {'q-fold':>8} {'measured b':>12} {'1−1/q':>8}")
    names = {2: "A₂ fold", 3: "A₃ cusp", 4: "A₄ swallowtail", 5: "A₅ butterfly"}
    for q in (2, 3, 4, 5):
        b = exponent(lambda d, q=q: companion([d] + [0.0] * (q - 1)))
        print(f"      {names[q]:>16} {q:>8} {b:>12.3f} {1 - 1/q:>8.3f}")

    print("\n  PART 2: the JUMP on ONE discriminant (λ³ + aλ + b, cuspoid 4a³+27b²=0):")
    b_cusp = exponent(lambda d: companion([d, 0.0, 0.0]))            # approach the cusp (0,0)
    print(f"      {'cusp point (0,0)':>26}:  b = {b_cusp:.3f}   [⅔ = 0.667]")
    print(f"      {'fold edge, generic points':>26}:")
    for a in (-0.75, -1.5, -3.0, -6.0, -12.0):
        bstar = np.sqrt(-4 * a ** 3 / 27)                           # on the discriminant
        bf = exponent(lambda d, a=a, bstar=bstar: companion([bstar + d, a, 0.0]))
        print(f"        a={a:>6.2f}, b*={bstar:>7.3f} →  b = {bf:.3f}   [½ = 0.500]")

    print("\n" + "=" * 74)
    print("  The exponent is ½ at every generic point of the smooth fold edge and ⅔")
    print("  at the cusp: it depends on the stratum, not on the path.  The Arnold A_k")
    print("  ladder (k+1-fold coalescence) gives the exponents 1 − 1/(k+1): ½, ⅔, ¾, ⅘.")
    print("  (The exponents are classical (Lidskii), the stratification is classical")
    print("   (Arnold).  A lower-bound theorem, the D and E series, large operators and")
    print("   actual solver cost remain open; see FRONTIER.md.)")
    print("=" * 74)

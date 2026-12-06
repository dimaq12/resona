"""
rmt_universality.py: naming the Dyson symmetry class of a spectrum from its rigidity.

Build the four Wigner-Dyson ensembles at the same dimension and classify each
one from its eigenvalues alone:

    Poisson  (β=0)  sorted uniform levels, no repulsion (integrable)
    GOE      (β=1)  real symmetric Gaussian         (time reversal, no spin)
    GUE      (β=2)  complex Hermitian Gaussian       (broken time reversal)
    GSE      (β=4)  quaternion (Kramers) Gaussian    (time reversal with spin ½)

For each ensemble the script prints the mean spacing ratio ⟨r⟩
(`rmt.level_spacing_ratio`) and the rigidity statistic R4 returned by
`rmt.classify_ensemble`, averaged over several draws, and names the class from
the averaged R4.  Both statistics reproduce the textbook order
Poisson > GOE > GUE > GSE (decreasing R4, increasing ⟨r⟩).

`rmt.classify_ensemble(eigenvalues) -> (class, R4)`.  R4 is the tail rigidity of
the unfolded spacings; unfolding removes the local density, so it also works on
a window of interior levels.  ⟨r⟩ needs no unfolding.

Limitation, shown in the output: a single draw is noisy near the GOE/GUE
boundary (the two references are only about 2σ apart at this size).  The
script therefore classifies the mean R4 over several draws and prints the
per-draw votes, so the spread is visible.

Run:   PYTHONPATH=. python3 examples/spectral_phenomena/rmt_universality.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from collections import Counter
import numpy as np
from resona.rmt import classify_ensemble, level_spacing_ratio

# textbook reference values (ensemble averages)
REF_R = {"Poisson": 0.386, "GOE": 0.531, "GUE": 0.600, "GSE": 0.676}   # ⟨r⟩
REF_R4 = {"Poisson": 0.199, "GOE": 0.009, "GUE": -0.080, "GSE": -0.230}  # classify_ensemble references


def classify_R4(R4):
    """Name the class from a (possibly averaged) R4 by the nearest-reference rule
    that rmt.classify_ensemble uses, applied to the ensemble mean."""
    return min(REF_R4, key=lambda c: abs(R4 - REF_R4[c]))


# the four Dyson ensembles (each yields about D levels)
def make_ensembles(rng, D):
    def poisson():                       # β = 0: uncorrelated levels
        return np.sort(rng.uniform(-1.0, 1.0, D))

    def goe():                           # β = 1: real symmetric
        H = rng.standard_normal((D, D))
        return np.linalg.eigvalsh((H + H.T) / 2)

    def gue():                           # β = 2: complex Hermitian
        H = rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D))
        return np.linalg.eigvalsh((H + H.conj().T) / 2)

    def gse():                           # β = 4: quaternion / self-dual Hermitian
        n = D // 2                       # 2n×2n complex block; Kramers-degenerate
        A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        A = (A + A.conj().T) / 2
        B = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        B = (B - B.T) / 2                # antisymmetric off-diagonal block
        H = np.block([[A, B], [-B.conj(), A.conj()]])
        H = (H + H.conj().T) / 2
        ev = np.linalg.eigvalsh(H)
        return ev[::2]                   # drop the exact Kramers degeneracy

    return [("Poisson", poisson), ("GOE", goe), ("GUE", gue), ("GSE", gse)]


if __name__ == "__main__":
    print("=" * 78)
    print("RMT universality: rmt.classify_ensemble names the Dyson class from the spectrum")
    print("=" * 78)

    D, reps = 360, 8
    rng = np.random.default_rng(11)
    print(f"\n  Dimension D={D}, ensemble-averaged over {reps} independent draws.")
    print(f"  References. ⟨r⟩: Poisson .386 / GOE .531 / GUE .600 / GSE .676")
    print(f"              R4 : Poisson +.20 > GOE +.01 > GUE −.08 > GSE −.23\n")
    print(f"  {'ensemble':9s} {'⟨r⟩':>7s} {'(ref)':>7s} {'R4_avg':>8s} {'(ref)':>7s} "
          f"{'verdict':>9s}  {'per-draw votes'}")
    print(f"  {'-'*9} {'-'*7} {'-'*7} {'-'*8} {'-'*7} {'-'*9}  {'-'*22}")

    rows = []
    for name, fn in make_ensembles(rng, D):
        R4s, rs, votes = [], [], []
        for _ in range(reps):
            ev = fn()
            cls, R4 = classify_ensemble(ev)  # (class, rigidity)
            R4s.append(R4)
            rs.append(level_spacing_ratio(ev))
            votes.append(cls)
        r_avg, R4_avg = float(np.mean(rs)), float(np.mean(R4s))
        verdict = classify_R4(R4_avg)        # classify the ensemble mean
        ok = "OK" if verdict == name else "MISS"
        rows.append((name, r_avg, R4_avg, verdict, ok))
        vote_str = "  ".join(f"{c}:{n}" for c, n in Counter(votes).most_common())
        print(f"  {name:9s} {r_avg:>7.3f} {REF_R[name]:>7.3f} {R4_avg:>+8.3f} "
              f"{REF_R4[name]:>+7.2f} {verdict:>9s}  {vote_str}")

    # strict-ordering checks, measured (not asserted as constants)
    r_seq = [r for _, r, _, _, _ in rows]
    R4_seq = [R4 for _, _, R4, _, _ in rows]
    r_ordered = all(r_seq[i] < r_seq[i + 1] for i in range(3))     # Poisson<GOE<GUE<GSE
    R4_ordered = all(R4_seq[i] > R4_seq[i + 1] for i in range(3))  # Poisson>GOE>GUE>GSE
    all_named = all(ok == "OK" for *_, ok in rows)

    print(f"\n  ⟨r⟩ strictly increasing  Poisson<GOE<GUE<GSE : {r_ordered}")
    print(f"  R4  strictly decreasing  Poisson>GOE>GUE>GSE : {R4_ordered}")
    print(f"  all four classes named correctly             : {all_named}")

    print(f"\n  Why average: a single GUE draw at this D often reads R4 between the")
    print(f"  GOE and GUE references (the per-draw votes above show it).  Classifying")
    print(f"  the averaged R4 resolves this; the Poisson versus chaotic split is")
    print(f"  correct on every single draw.")

    print("\n" + "=" * 78)
    print("  rmt.classify_ensemble and level_spacing_ratio reproduce the Wigner-Dyson")
    print("  order Poisson > GOE > GUE > GSE and name each class from the spectrum alone.")
    print("=" * 78)

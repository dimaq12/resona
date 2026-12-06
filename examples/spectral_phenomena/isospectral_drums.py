"""
isospectral_drums.py: two graphs with the same spectrum, told apart by a local read.

Kac asked in 1966 whether one can hear the shape of a drum.  The answer is no:
non-isomorphic objects can have exactly the same spectrum.  This script shows
both halves of the statement on the smallest classical cospectral pair
(Schwenk):

    G1 = the star K(1,4)        G2 = the cycle C4 plus an isolated vertex

Both adjacency matrices have spectrum {-2, 0, 0, 0, +2}, so every global read
agrees: density, moments, the trace of any function.  The local spectral
measure seen from one vertex v, μ_v = Σ |⟨v|ψ_i⟩|² δ(λ_i), does differ.  This is
`operator.local_spectrum`, the vector-resolved measure that the trace averages
away.  The spectrum is invariant under a change of basis; the local measure
depends on where the probe vector sits in that basis.

Run:  python3 examples/spectral_phenomena/isospectral_drums.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from resona import operator

# the classical cospectral pair (Schwenk): star K(1,4) vs C4 ∪ {v}
A1 = np.zeros((5, 5)); A1[0, 1:] = 1; A1[1:, 0] = 1          # star, hub = 0
A2 = np.zeros((5, 5))
for i in range(4):
    A2[i, (i + 1) % 4] = A2[(i + 1) % 4, i] = 1              # C4; vertex 4 isolated

if __name__ == "__main__":
    print("=" * 72)
    print("Isospectral drums: global reads agree, the local response does not")
    print("=" * 72)
    e1 = np.sort(np.linalg.eigvalsh(A1)); e2 = np.sort(np.linalg.eigvalsh(A2))
    print(f"\n  spectra (dense check):  star {np.round(e1, 10)}")
    print(f"                          C4+v {np.round(e2, 10)}")
    print(f"  max |difference| = {np.max(np.abs(e1 - e2)):.1e}  (isospectral to rounding)")

    # every global read agrees
    xs = np.linspace(-2.5, 2.5, 7)
    f = lambda x: np.exp(0.3 * x)
    tr = [float(np.sum(f(e))) for e in (e1, e2)]
    print(f"\n  global reads:  Tr e^{{0.3A}}: {tr[0]:.6f} vs {tr[1]:.6f}  (equal)")
    print(f"  no trace functional, density, moment or extreme can separate them.")

    # the local response seen from each vertex
    print(f"\n  local_spectrum (the vector-resolved measure), per vertex:")
    print(f"    {'vertex':>7} {'star: weight on λ=±2':>22} {'C4+v: weight on λ=±2':>22}")
    rows = []
    for v in range(5):
        ws = []
        for A in (A1, A2):
            e = np.zeros(5); e[v] = 1.0
            th, w = operator.local_spectrum(lambda x: A @ x, e, k=5)
            ws.append(float(w[np.abs(np.abs(th) - 2.0) < 1e-9].sum()))
        rows.append(ws)
        print(f"    {v:>7} {ws[0]:>22.4f} {ws[1]:>22.4f}")
    star_prof = sorted(r[0] for r in rows)
    c4_prof = sorted(r[1] for r in rows)
    print(f"\n  sorted local profiles: star {np.round(star_prof, 3)}")
    print(f"                         C4+v {np.round(c4_prof, 3)}")
    assert star_prof != c4_prof
    print(f"  The profiles differ: the star's hub holds weight 1.0 on the band edges,")
    print(f"    each leaf 0.25; the cycle spreads 0.5 evenly; the isolated vertex")
    print(f"    holds 0.  One Lanczos run from one chosen vector separates what")
    print(f"    the whole spectrum cannot.")

    print("\n" + "=" * 72)
    print("  The spectrum is invariant under a change of basis; local_spectrum")
    print("  depends on the probe vector and therefore on the basis.  That is")
    print("  enough to distinguish two cospectral graphs.")
    print("=" * 72)

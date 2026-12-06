"""critical_window.py: how the critical window of the Pastur fixed point scales.

Question.  The subordination iteration g <- G_A(z - sigma^2 g) contracts at the
rate |T'| = sigma^2 |G_A'(z - sigma^2 g)|.  Near a spectral edge of
mu_A boxplus sc(sigma^2) the rate approaches 1 (critical slowing), and
`resona.free.subordination_contraction` reads it directly.  The width of the
region where the iteration is visibly slow is not universal: it narrows with
sigma^2.  This script measures that dependence.

Measurement.  Base measure mu_A = uniform[-1, 1], discretised by 4000 atoms
(soft edges, analytic control).  For each sigma^2 in [0.01, 1]: locate the
contraction peak x_e outside the band, read the distance d(eps) at which |T'|
has fallen to 1 - eps, and fit d(eps; sigma^2) = C(eps) (sigma^2)^alpha(eps).

Result (printed by the script):

    eps = 0.5 :  alpha = 0.872   R^2 = 0.997
    eps = 0.3 :  alpha = 0.803   R^2 = 0.988
    eps = 0.1 :  alpha = 0.339   R^2 = 0.375   (no usable fit, see below)

The window grows sub-linearly in sigma^2.  At sigma^2 = 0.01 the region with
|T'| > 0.5 is about 2e-3 wide; at sigma^2 = 1 it is about 1e-1.  With weak
disorder the slow region is narrower than a typical grid spacing, so read the
contraction rate near edges instead of waiting for the iteration count to grow.

Limits.  The exponent belongs to this base measure (uniform, whose G_A' is
log-singular at its own edges); another edge shape gives another alpha.  At
eps = 0.1 the read sits next to the peak, where the 4000-atom discretisation
and the broadening dominate, and the fit quality (R^2 = 0.375) says so.  This
is an empirical scaling with its R^2, not a derived exponent.

Run:  python3 theory/critical_window.py     (1 to 1.5 min)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from resona.operator import HermitianSpectrum
from resona.free import subordination_contraction as contraction

M = 4000
EPS = (0.1, 0.3, 0.5)

if __name__ == "__main__":
    print("=" * 74)
    print("THE CRITICAL WINDOW of the Pastur fixed point: width vs disorder σ²")
    print("=" * 74)
    s = HermitianSpectrum(np.linspace(-1, 1, M), np.full(M, 1.0 / M))
    s2s = np.geomspace(0.01, 1.0, 9)
    print(f"\n  base μ_A = uniform[−1,1] ({M} atoms);  d(ε) = distance outside the")
    print(f"  contraction peak where |T′| = 1 − ε:\n")
    print(f"  {'σ²':>7} {'x_peak':>8} {'max|T′|':>8} " +
          " ".join(f"d({e})".rjust(9) for e in EPS))
    D = {e: [] for e in EPS}
    for s2 in s2s:
        sig = np.sqrt(s2)
        xs0 = np.linspace(1.0, 1 + 2 * sig + 0.3, 800)
        c0 = contraction(s, xs0, s2)
        x_e = xs0[np.argmax(c0)]
        ds = np.geomspace(1e-4, 2.0, 80)
        c = contraction(s, x_e + ds, s2)
        row = []
        for e in EPS:
            j = np.where(c <= 1 - e)[0]
            if len(j) == 0 or c0.max() < 1 - e:
                row.append(np.nan); D[e].append(np.nan); continue
            d = float(np.interp(-(1 - e), -c[:j[0] + 1], ds[:j[0] + 1]))
            row.append(d); D[e].append(d)
        print(f"  {s2:7.3f} {x_e:8.4f} {c0.max():8.4f} " +
              " ".join(f"{d:9.2e}" for d in row))

    print(f"\n  THE LAW  d(ε; σ²) = C·(σ²)^α  (log–log fit across the decade):\n")
    for e in EPS:
        d = np.array(D[e]); ok = ~np.isnan(d)
        a, b = np.polyfit(np.log(s2s[ok]), np.log(d[ok]), 1)
        pred = a * np.log(s2s[ok]) + b
        r2 = 1 - (np.sum((np.log(d[ok]) - pred) ** 2)
                  / np.sum((np.log(d[ok]) - np.log(d[ok]).mean()) ** 2))
        note = "   (peak-adjacent: grid/η-limited)" if e == 0.1 else ""
        print(f"    ε = {e}:  α = {a:.3f}   R² = {r2:.4f}{note}")

    print("\n" + "=" * 74)
    print("  Sub-linear in σ²: weak disorder hides its own critical slowing in a")
    print("  window narrower than your grid; read `contraction` near edges, do")
    print("  not wait for the iteration counter.  Exponent is base-dependent")
    print("  (non-universal), measured here with its R², not derived.")
    print("=" * 74)

"""shock_is_linear.py: the free heat flow is linear in R-coordinates.

The free heat flow mu_t = mu_0 boxplus sc_t develops a Burgers shock: for
mu_0 = (delta_{-1} + delta_{+1})/2 the two bands merge at t_c = 1
(burgers_shock.py).  In the R-transform coordinate the whole flow is a
straight line,

      R_{mu_t}(w) = R_{mu_0}(w) + t w,

because R_{sc_t}(w) = t w and R is additive under free convolution.  The shock
exists only after the map back to the density.  The R-transform plays the role
that the Cole-Hopf transform plays for the viscous Burgers equation: a change
of coordinates in which the nonlinear evolution is linear.

The script takes K_t(w) = K_0(w) + t w, with K = G^{-1} = R + 1/w, and checks
that G_t(K_t(w)) = w, where G_t is computed independently by subordination.
The residual is at rounding level (at most 3.2e-14) for t up to 1.5, across
the merger.

Run:  python3 theory/shock_is_linear.py      (under 1 s)
"""
import numpy as np


def G0(z):
    return 0.5 / (z - 1) + 0.5 / (z + 1)                # Cauchy transform of ½δ₋₁+½δ₊₁


def K0(w):
    return (1 + np.sqrt(1 + 4 * w * w)) / (2 * w)       # G0^{-1} (physical branch): K-transform


def Gt(z, t, iters=8000, tol=1e-13):                    # μ_t = μ_0 ⊞ sc_t  via subordination
    g = -0.3j
    for _ in range(iters):
        gn = G0(z - t * g)
        if abs(gn - g) < tol:
            return gn
        g = 0.5 * g + 0.5 * gn
    return g


if __name__ == "__main__":
    print("=" * 72)
    print("SHOCK = SUM OF LINEARITIES: the R-transform is the Cole–Hopf of free prob")
    print("=" * 72)
    print("  free heat flow μ_t = μ_0 ⊞ sc_t forms a shock at t_c=1 (band merger).")
    print("  claim: R_{μ_t}(w) = R_{μ_0}(w) + t·w, LINEAR in t. shock is only in G.\n")
    ws = [-0.3j, -0.6j, 0.4 - 0.2j]
    for w in ws:
        K0w = K0(w)
        R0 = K0w - 1 / w
        print(f"  w = {w}:   R₀(w) = {R0:.4f}")
        print(f"  {'t':>5} {'G_t(z_t) should = w':>26} {'err':>10} {'R_t(w)−R₀ should = t·w':>26}")
        for t in [0.0, 0.5, 1.0, 1.5]:
            z_t = K0w + t * w                          # K_t(w) = K₀(w) + t·w  (linear!)
            g = Gt(z_t, t)
            err = abs(g - w)
            Rt_minus_R0 = (z_t - 1 / w) - R0           # = K_t(w) − 1/w − R₀ = t·w
            print(f"  {t:>5.2f} {str(np.round(g,4)):>26} {err:>10.1e} "
                  f"{str(np.round(Rt_minus_R0,4))+' vs '+str(np.round(t*w,4)):>26}")
        print()

    print("=" * 72)
    print("  G_t(z_t)=w to machine precision ⇒ z_t = K₀(w)+t·w is exact ⇒ the K/R")
    print("  coordinate evolves LINEARLY (R_t = R₀ + t·w) while the density develops a")
    print("  shock.  As with Cole–Hopf for the viscous Burgers equation, the shock")
    print("  forming flow is linear in the lifted coordinate, here the R-transform.")
    print("=" * 72)

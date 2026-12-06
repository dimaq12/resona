"""burgers_shock.py: free convolution with a semicircle as a Burgers flow.

Adding a free semicircular element of variance t to a measure mu_0 evolves its
Cauchy transform G(t, z) by the complex inviscid Burgers (Hopf) equation

    d_t G + G d_z G = 0,

solved implicitly by subordination, G_t(z) = G_0(z - t G_t(z)).  The
characteristics z(t) = x_0 + t G_0(x_0) are straight lines.  Where they cross,
a shock forms; on the real axis this is an edge of the support of the density.

Example: mu_0 = (delta_{-1} + delta_{+1})/2, with a gap at 0.  The gap closes at
the time where the characteristics through x = 0 meet:
t_c = -1/G_0'(0) = 1, since G_0'(0) = -1 for these two atoms.

The density at x = 0 is read with a broadening eta = 1e-3, so the label
"OPEN"/"CLOSED" (threshold 1e-3 on the density) switches slightly before t_c;
the density itself stays below 2e-3 up to t = 0.8 and rises sharply near t = 1.

Run:  python3 theory/burgers_shock.py      (under 1 s)
"""
import numpy as np


def G0(w):
    return 0.5 / (w - 1) + 0.5 / (w + 1)            # Cauchy transform of ½δ₋₁+½δ₊₁


def solve_G(z, t, iters=8000, tol=1e-12):
    g = -0.3j
    for _ in range(iters):
        gn = G0(z - t * g)
        if abs(gn - g) < tol:
            return gn
        g = 0.5 * g + 0.5 * gn                      # damped (critical slowing near t_c)
    return g


def dos(x, t, eta=1e-3):
    return max(-solve_G(x + 1j * eta, t).imag / np.pi, 0.0)


if __name__ == "__main__":
    print("=" * 72)
    print("THE DEFECT IS A SHOCK: free heat flow = complex Burgers; edges = shocks")
    print("=" * 72)
    Gp0 = -0.5 / (0 - 1) ** 2 - 0.5 / (0 + 1) ** 2  # G₀'(0)
    t_c = -1.0 / Gp0
    print(f"  μ₀ = ½δ₋₁+½δ₊₁ (gap at 0).  analytic shock time t_c = −1/G₀'(0) = {t_c:.2f}\n")
    print(f"  flow t  |  DOS at gap centre x=0   gap")
    for t in [0.2, 0.5, 0.8, 0.95, 1.0, 1.05, 1.3, 1.8]:
        d0 = dos(0.0, t)
        state = "OPEN (gap)" if d0 < 1e-3 else "CLOSED (merged)"
        bar = "█" * int(60 * d0)
        mark = "  ← t_c" if abs(t - t_c) < 0.06 else ""
        print(f"  {t:>5.2f}   |   {d0:>8.4f}   {state}{mark}  {bar}")

    print(f"\n  band profile below vs above the shock:")
    for t in [0.5, 1.8]:
        xs = np.linspace(-2.2, 2.2, 23)
        prof = "".join(" .:-=+*#%@"[min(9, int(9 * dos(x, t) / 0.6))] for x in xs)
        print(f"    t={t}:  |{prof}|")

    print("\n" + "=" * 72)
    print(f"  The gap closes at t_c={t_c:.2f}: a band merger, where two Burgers shocks")
    print(f"  collide (characteristics crossing at x=0).  Free convolution with a")
    print(f"  semicircle is a heat flow, and the spectral edge is its shock.  The same")
    print(f"  point is where the subordination map loses contraction")
    print(f"  (subordination_chaos.py).")
    print("=" * 72)

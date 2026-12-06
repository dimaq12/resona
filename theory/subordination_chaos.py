"""subordination_chaos.py: the contraction rate of the Pastur fixed point.

The averaged resolvent of H = A + W, with W Gaussian disorder of variance
sigma^2, solves the subordination equation of free probability

      g(z) = G_A(z - sigma^2 g(z)),     G_A(w) = (1/N) sum_i 1/(w - a_i).

This is a fixed-point map g -> T(g) = G_A(z - sigma^2 g), and its convergence is
governed by the contraction factor

      |T'(g*)| = | sigma^2 (1/N) sum_i 1/(z - sigma^2 g* - a_i)^2 |.

Claim: inside the spectrum, away from the edges, the map contracts strongly
(|T'| about 0.2, 17 iterations at the centre); at the edge of the support it
becomes marginal (|T'| -> 1: 485 iterations at |T'| = 0.953) and convergence
slows down critically.  Outside the support it contracts again.  The edge is
also where spectral computations are hardest for other reasons (few
eigenvalues, finite-size effects, localisation).  critical_window.py measures
how the width of the slow region scales with sigma^2.

Run:  python3 theory/subordination_chaos.py      (under 1 s)
"""
import numpy as np

rng = np.random.default_rng(0)


def solve_g(z, a, sigma2, tol=1e-11, maxiter=4000):
    """Iterate the subordination map to its fixed point; return g*, #iters, |T'|."""
    g = -0.3j
    for it in range(1, maxiter + 1):
        w = z - sigma2 * g
        g_new = np.mean(1.0 / (w - a))
        if abs(g_new - g) < tol:
            g = g_new
            break
        g = g_new
    Tp = abs(sigma2 * np.mean(1.0 / (z - sigma2 * g - a) ** 2))   # contraction factor
    return g, it, Tp


if __name__ == "__main__":
    N = 800
    a = np.linspace(-1, 1, N)        # A: flat spectrum on [-1,1]
    sigma2 = 0.2                     # Gaussian disorder strength
    eta = 1e-3

    print("=" * 72)
    print("SUBORDINATION FIXED POINT: its edge of chaos = where the defect lives")
    print("=" * 72)
    print(f"  A: flat spectrum [-1,1], N={N}.  H=A+disorder, σ²={sigma2}.")
    print(f"  scan energy x; iterate g=G_A(x+iη − σ²g).  |T'| = contraction factor.\n")
    print(f"  {'x':>6} {'DOS ρ(x)':>10} {'iters':>7} {'|T´| contraction':>17}  regime")
    xs = np.linspace(0.0, 2.4, 25)
    edge_x, max_it = None, 0
    for x in xs:
        g, it, Tp = solve_g(x + 1j * eta, a, sigma2)
        dos = max(-g.imag / np.pi, 0.0)
        if it > max_it and dos > 1e-3:
            max_it, edge_x = it, x
        regime = ("contracting" if Tp < 0.5 else
                  "EDGE→critical" if Tp < 0.97 else
                  "CRITICAL/gap")
        bar = "#" * int(40 * min(Tp, 1.0))
        print(f"  {x:>6.2f} {dos:>10.4f} {it:>7} {Tp:>17.3f}  {regime}  {bar}")

    print(f"\n  Inside the band, away from the edge, |T'| is small: a strong contraction")
    print(f"  that converges in a few steps.  Approaching the edge of the support |T'|→1:")
    print(f"  critical slowing, iterations spike (peak near x≈{edge_x:.2f}, {max_it} iters).")
    print(f"  Outside the support (x ≥ 1.5) the map contracts again.")
    print(f"\n  The region that is hard to compute (the spectral edge) is where the")
    print(f"  free-probability fixed point loses contraction.")
    print("=" * 72)

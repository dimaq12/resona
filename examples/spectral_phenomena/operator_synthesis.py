"""
operator_synthesis.py: design a spectral measure, then realise it as a working matvec.

`resona.probe` reads a measure from an operator.  The inverse map
`operator.from_measure` goes the other way: it returns the Jacobi
(tridiagonal) operator whose spectral measure is the one you specify.  Measures
can be designed with the usual operations (atoms, bands, free convolution,
free heat flow), and the resulting tridiagonal matvec can be passed to any
other routine.

    design the measure           realise                      use it
    ρ(x): bands, ⊞, flow(t)  ->  from_measure -> (α, β)  ->  probe / apply / GMRES

Three parts, each checked:

  1. A gapped two-band density is written down as a formula, turned into N
     levels by the inverse CDF and realised as a tridiagonal operator.  Its
     eigenvalues match the requested levels to about 1e-14.

  2. The same density is requested as the spectral measure seen from the
     first basis vector e0 (a boundary response) and checked with
     `operator.local_density` from e0.  Eigenvalue density and boundary
     response are different measures, so each has its own construction.

  3. The two-band spectrum is evolved by free heat flow (`free.burgers_flow`,
     Pastur subordination, no sampled realisations).  `free.shock_time` gives
     the band-merger time, and the flowed measure is realised below and above
     t_c as two new operators: one gapped, one gapless.

Limitations: `from_measure` returns the tridiagonal representative of the
isospectral class.  The spectrum does not fix the eigenbasis (cross-moments
are exactly what a measure discards).  Sharp or atomic measures make the long
recurrence ill-conditioned (see `examples/inverse_spectral.py`).

Run:  python3 examples/spectral_phenomena/operator_synthesis.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import numpy as np
from numpy import trapezoid
import resona
from resona import free, operator

XS = np.linspace(0.0, 5.5, 900)


def two_band_density(xs, b1=(1.0, 2.0), b2=(3.0, 4.0)):
    """Target density: semicircular bands on b1 and b2 (a gapped spectrum)."""
    rho = np.zeros_like(xs)
    for a, b in (b1, b2):
        c, r = 0.5 * (a + b), 0.5 * (b - a)
        m = np.abs(xs - c) < r
        rho[m] += np.sqrt(r ** 2 - (xs[m] - c) ** 2)
    return rho / trapezoid(rho, xs)


def realize_levels(levels):
    """Levels -> tridiagonal operator with exactly these eigenvalues
    (from_measure with equal weights), returned as (matvec, M, (α, β))."""
    M = len(levels)
    al, be = operator.from_measure(levels, np.full(M, 1.0 / M), k=M)

    def mv(x):
        y = al * x
        y[:-1] += be * x[1:]
        y[1:] += be * x[:-1]
        return y
    return mv, M, (al, be)


def levels_from_density(rho, xs, M):
    cdf = np.cumsum(rho); cdf /= cdf[-1]
    return np.interp((np.arange(M) + 0.5) / M, cdf, xs)


if __name__ == "__main__":
    print("=" * 74)
    print("Operator synthesis: design the measure, realise the matvec")
    print("=" * 74)

    # Part 1: request an eigenvalue density, realise it, verify
    M = 300
    rho = two_band_density(XS)
    levels = levels_from_density(rho, XS, M)
    mv, M, (al, be) = realize_levels(levels)

    T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1)        # ground truth only
    ev = np.sort(np.linalg.eigvalsh(T))
    err = float(np.max(np.abs(ev - np.sort(levels))))
    s = resona.probe(mv, M, krylov_dim=64, probes=24)
    lo, hi = s.extreme()
    rb = s.density(XS, eta=0.06); rb /= trapezoid(rb, XS)
    corr = float(np.corrcoef(rho, rb)[0, 1])
    gap_dip = s.density(np.array([2.5]), eta=0.08)[0] / s.density(np.array([1.5]), eta=0.08)[0]
    print(f"\n  Part 1. Target: two semicircular bands [1,2]∪[3,4] (a gapped spectrum)")
    print(f"    realised: tridiagonal {M}x{M} (local operator), βₖ ∈ "
          f"[{be.min():.2f}, {be.max():.2f}]")
    print(f"    [verify] max|eig − ordered levels| = {err:.1e}   (machine precision)")
    print(f"    [verify] probe of the matvec: corr(ρ_target, ρ_read) = {corr:.4f}, "
          f"support [{lo:.2f},{hi:.2f}] (target [1,4])")
    print(f"    [verify] density in the gap / in the band = {gap_dip:.3f}  (the gap is present)")

    # Part 2: request a boundary response (the e0 measure) instead
    al2, be2 = operator.from_measure(XS, rho / rho.sum(), k=M)

    def mv2(x):
        y = al2 * x
        y[:-1] += be2 * x[1:]
        y[1:] += be2 * x[:-1]
        return y
    e0 = np.zeros(M); e0[0] = 1.0
    rho_e0 = operator.local_density(mv2, e0, XS, k=M // 2, eta=0.05)
    rho_e0 /= trapezoid(rho_e0, XS)
    corr2 = float(np.corrcoef(rho, rho_e0)[0, 1])
    print(f"\n  Part 2. The same curve requested as the e0 response (boundary measure):")
    print(f"    [verify] local_density(e0) vs target: corr = {corr2:.4f}")
    print(f"    (eigenvalue density and boundary response are different measures:")
    print(f"     requesting one and checking the other fails by design; see parts 1 and 2)")

    # Part 3: free heat flow, then realise the flowed measures
    tc = free.shock_time(s, t_max=2.0, eta=4e-3)
    print(f"\n  Part 3. Close the gap by free heat flow (Pastur, no sampled realisations):")
    print(f"    band-merger (shock) time of the target spectrum: t_c = {tc:.3f}")
    mids = np.array([2.5])
    for t, tag in [(0.3 * tc, "below t_c (still gapped)"), (1.6 * tc, "above t_c (gap closed)")]:
        rho_t = free.burgers_flow(s, t, XS, eta=5e-3)
        lv = levels_from_density(np.maximum(rho_t, 0) + 1e-15, XS, M)
        mv_t, _, _ = realize_levels(lv)                       # a new operator
        s_t = resona.probe(mv_t, M, krylov_dim=64, probes=16)
        dip = (s_t.density(mids, eta=0.08)[0]
               / s_t.density(np.array([1.5 + 0.4 * t]), eta=0.08)[0])
        print(f"    t = {t:.2f} ({tag}):  realised and re-probed, "
              f"gap/band density = {dip:.3f}")
    print(f"    Two operators (matvecs) built from one design by varying t.")

    print("\n" + "=" * 74)
    print("  probe reads a measure from an operator; from_measure writes one.")
    print("  Design the measure (bands, ⊞, flow), realise it as a local tridiagonal")
    print("  matvec and pass it to probe, apply or GMRES.  The eigenvalues match the")
    print("  requested levels to machine precision (part 1).")
    print("=" * 74)

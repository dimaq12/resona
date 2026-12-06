"""
Eigenvalues of 35 operators to machine precision: Ritz seeds plus Rayleigh polish.

Each operator is a 1D conductivity operator A(k), with k built from one of 35
initial conditions of common PDEs.  `resona.probe(A)` gives Ritz values
(approximate eigenvalues, matrix-free), and `solve.rayleigh_polish` refines a
chosen eigenvalue by shifted inverse iteration with Rayleigh-quotient updates
(cubic convergence) to machine precision.

Part 2 treats a clustered spectrum, where float64 polynomial roots lose digits,
with the exact solver `solve.polynomial_roots_exact`.  Part 3 reads interior
eigenvalues with `HermitianSpectrum.zoom` and polishes them, using dense eig
only to verify.

Richardson extrapolation (`defect.richardson_extrapolate`) is not used here: it
needs the same quantity at two resolutions n and 2n with error ~ n^{-p}, whereas
each eigenvalue here is refined from a single Ritz seed.

Run:  python3 examples/spectra_to_machine_precision.py
"""
import sys, os, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from numpy.linalg import eigvalsh, solve, norm
from collections import OrderedDict
import resona
from resona import solve as rsolve

N = 128
dx = 1.0 / (N + 1)
x = np.linspace(0, 1, N, endpoint=False)
rng = np.random.default_rng(0)


def make_ics():
    g = lambda m, s: np.exp(-((x - m) ** 2) / s)
    sn = lambda k: np.sin(k * np.pi * x); cs = lambda k: np.cos(k * np.pi * x)
    saw = 2 * (x % 1.0) - 1; chirp = np.sin(2 * np.pi * (2 * x + 6 * x ** 2))
    sd = lambda s, sc=0.7: rng.standard_normal(N) * sc + 0.3 * np.sin(2 * np.pi * 3 * x)
    sech = 1.0 / np.cosh((x - 0.5) * 8.0); tri = 1 - 2 * np.abs(x - 0.5)
    return OrderedDict([
        ("Keller-Segel", g(.4, .02) + g(.6, .03)), ("Perona-Malik", sn(1) * 1.1),
        ("Thin Film", 1 + .12 * cs(2)), ("Benjamin-Ono", chirp), ("Burgers", saw),
        ("KdV", g(.5, .015)), ("KS", sd(101)), ("Allen-Cahn", sn(2) * .9),
        ("Sine-Gordon", sn(3) * .7 + sn(7) * .3), ("Porous Medium", g(.3, .04) + g(.7, .04)),
        ("ODE exp", g(.5, .04) * .3), ("ODE f^5", tri), ("CGL", sn(4) * .8),
        ("Swift-Hohenberg", cs(1) * .9), ("Chen-Lee-Liu", chirp * .7),
        ("Sasa-Satsuma", sn(1) * .6 + sn(5) * .4), ("Nikolaevskiy", g(.3, .02) - g(.7, .03)),
        ("Kundu-Eckhaus", sn(2) * .5 + cs(3) * .5), ("Generalized KS", sd(102)),
        ("Camassa-Holm", 1 - np.abs(x - .5) * 2), ("Degasperis-Procesi", g(.5, .06)),
        ("Fokas-Lenells", saw * .7), ("Hirota mKdV", sech), ("Frac Heat 0.5", g(.5, .03) * 1.5),
        ("Frac Heat 1.0", sn(1) + sn(3) * .5), ("Frac Heat 2.0", cs(2) * .8),
        ("Fokker-Planck", tri * 1.2), ("Orr-Sommerfeld", chirp * .5), ("NLS Soliton", g(.5, .05)),
        ("GL K3", g(.4, .03) + g(.6, .04)), ("KS Chaos", sd(99, 1.0)),
        ("Cahn-Hilliard", cs(3) * .6), ("Boussinesq", sn(2) + cs(4) * .4),
        ("Whitham", sech * .8), ("Ostrovsky", g(.45, .02) - g(.55, .02)),
    ])


def s2k(sig, c=0.2):
    s = sig.std()
    xn = (sig - sig.mean()) / (s + 1e-12) if s > 1e-12 else sig - sig.mean()
    k = np.exp(c * xn); return k / k.mean()


def tridiag(k):
    face = 0.5 * (k[:-1] + k[1:]); off = face / dx ** 2
    A = np.diag(-off, 1) + np.diag(-off, -1)
    d = np.zeros(N); d[0] = -off[0]; d[-1] = -off[-1]; d[1:-1] = -(off[:-1] + off[1:])
    A[np.diag_indices(N)] = d
    return A


# the polish step is the library routine solve.rayleigh_polish
# (shifted inverse iteration with Rayleigh-quotient shifts, cubic convergence)


if __name__ == "__main__":
    ics = make_ics()
    # Targets spread across the spectrum: extremes (easy for Lanczos) and interior
    # eigenvalues (where the Ritz seed is coarse and the polish matters).
    targets = [0, N // 16, N // 8, N // 4, N // 2, 3 * N // 4]
    print("=" * 70)
    print(f"{len(ics)} operators: eigenvalues to machine precision (Ritz seed, Rayleigh polish)")
    print("=" * 70)
    print(f"  N={N}, {len(targets)} eigenvalues each across the spectrum (extreme and interior).")
    print(f"  resona.probe gives the matrix-free seed; shifted inverse iteration polishes it.\n")
    seed_errs, final_errs, neighbours = [], [], 0
    for name, ic in ics.items():
        A = tridiag(s2k(ic))
        ev = np.sort(eigvalsh(A))
        ritz = np.sort(resona.probe(lambda v: A @ v, N, krylov_dim=70, probes=4).nodes)
        for idx in targets:
            t = ev[idx]
            seed = ritz[np.argmin(np.abs(ritz - t))]        # Ritz seed (shift)
            seed_errs.append(abs(seed - t) / abs(t))
            # rayleigh_polish warns (RuntimeWarning) when it lands on a neighbour of
            # the seed's nearest eigenvalue; we count those cases instead of printing them
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                lam = rsolve.rayleigh_polish(A, seed, max_iter=6)    # a true eigenvalue
            neighbours += any(issubclass(c.category, RuntimeWarning) for c in caught)
            final_errs.append(np.min(np.abs(ev - lam)) / abs(lam))   # dist to nearest true λ
    seed_errs, final_errs = np.array(seed_errs), np.array(final_errs)
    mz = int(np.sum(final_errs < 1e-13))
    print(f"  Ritz seed:              median rel.err = {np.median(seed_errs):.2e}")
    print(f"  + Rayleigh polish:      median rel.err = {np.median(final_errs):.2e}")
    print(f"  machine zero (<1e-13):  {mz}/{len(final_errs)} eigenvalues "
          f"({mz/len(final_errs)*100:.0f}%)")
    print(f"  ({neighbours} of them converged to an eigenvalue next to the seed's target;")
    print(f"   the error above is the distance to the nearest true eigenvalue)")

    # Part 2: a clustered spectrum, where float64 roots lose digits.
    # Near an order-q cluster float64 keeps only about 16/q digits.  The exact
    # solver works in integer arithmetic (square-free factorisation, Sturm
    # isolation, Krawczyk certification) and returns isolating intervals.
    from fractions import Fraction as Fr
    a = Fr(1, 10 ** 5)
    truth = [1 - a, 1, 1 + a, 5, -3]                    # 3 roots within 1e-5, exact
    coeffs = rsolve.exact_polynomial(truth)
    res = rsolve.polynomial_roots_exact(coeffs)
    naive = np.roots([float(c) for c in coeffs])
    dig = lambda rs: -np.log10(max(min(abs(complex(t) - r) for r in rs) for t in truth) + 1e-17)
    width = max(hi - lo for lo, hi in res.isolating_intervals)
    print(f"\n  clustered case (3 roots within 1e-5, exact coefficients):")
    print(f"    float64 np.roots:          {dig(naive):>5.1f} correct digits")
    print(f"    polynomial_roots_exact:    {dig(res.roots):>5.1f} correct digits  "
          f"(q={res.q}, {res.dps} dps, widest isolating interval {width:.1e})")
    print(f"    res.certifies(truth) = {res.certifies(truth)}")

    # Part 3: interior eigenvalues without a dense seed, via s.zoom.
    # Plain Lanczos resolves the extremes; zoom spends the Krylov budget inside a
    # window.  The window comes from s.extreme(); dense eig is used only to verify.
    name, ic = next(iter(ics.items()))
    A = tridiag(s2k(ic))
    ev = np.sort(eigvalsh(A))                            # reference only
    s = resona.probe(lambda v: A @ v, N, krylov_dim=40, probes=4)
    lo_s, hi_s = s.extreme()
    a, b = lo_s + 0.475 * (hi_s - lo_s), lo_s + 0.525 * (hi_s - lo_s)
    z = s.zoom(a, b, k=32, probes=6, degree=600)
    picked = np.unique(np.round(
        z.nodes[(z.nodes >= a) & (z.nodes <= b) & (z.weights > 1e-6)], 8))
    errs3 = [np.min(np.abs(ev - rsolve.rayleigh_polish(A, nd, max_iter=5)))
             for nd in picked]
    span = hi_s - lo_s
    print(f"\n  Part 3: interior window ({name}, central 5% of the span, no dense seed):")
    print(f"    zoom gives {len(picked)} nodes, then rayleigh_polish: max err = "
          f"{max(errs3):.1e}  ({max(errs3)/span:.0e} of the span)")

    print("\n" + "=" * 70)
    print("  Matrix-free Ritz values seed the spectrum, and a few Rayleigh-quotient")
    print("  iterations (cubic convergence) polish each eigenvalue to machine precision.")
    print("=" * 70)

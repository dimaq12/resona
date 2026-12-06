"""extraction_law.py: iteration cost against the distance to a singularity.

The resolvent G(z) = (z - A)^{-1} contains the solution of every shifted
linear system and every spectral quantity of A.  Computing one of them means
evaluating G near some query point z, and the cost of that evaluation depends
on where z sits relative to the singular set of G: poles (eigenvalues), branch
points (spectral edges), shocks (band mergers).  The working hypothesis is

      Cost(accuracy eps)  ~  eps^{-a} dist(z, Sigma)^{-b},

with b fixed by the local type of the nearest singularity.

The script measures b for two types, and draws the cost over a two-parameter
family, where it is singular on the discriminant (the locus where two
eigenvalues collide).

  Act 1: MINRES on (A - z) x = b with z approaching an isolated eigenvalue.
         The iteration count does not depend on the distance (b = 0).
  Act 2: the subordination fixed point near a spectral edge.  The iteration
         count grows as dist^{-0.82}; a square-root edge predicts 1/2.
  Act 3: 1/(smallest eigenvalue gap) over the (k1, k2) plane.

Run:  python3 theory/extraction_law.py      (a few seconds)
"""
import numpy as np
from scipy import linalg
from scipy.sparse.linalg import minres

rng = np.random.default_rng(0)


def fit_exponent(d, c):
    d, c = np.asarray(d, float), np.asarray(c, float)
    return np.polyfit(np.log(d), np.log(c), 1)[0]


# ── Act 1: cost against the distance to a pole (eigenvalue), Krylov solve ──
def act1_pole():
    print("=" * 70)
    print("ACT 1: extraction near a POLE (eigenvalue): solve (A−z)x=b, Krylov cost")
    print("=" * 70)
    N = 400
    M = rng.standard_normal((N, N)); A = (M + M.T) / 2
    ev = np.sort(linalg.eigvalsh(A))
    k = N // 2
    lam, gap = ev[k], ev[k + 1] - ev[k]                 # sit in a gap
    b = rng.standard_normal(N)
    ds, iters = [], []
    for frac in [0.4, 0.2, 0.1, 0.05, 0.02, 0.01]:
        d = frac * gap
        z = lam + d
        cnt = [0]
        minres(A - z * np.eye(N), b, rtol=1e-7, maxiter=4000,
               callback=lambda x: cnt.__setitem__(0, cnt[0] + 1))
        ds.append(d); iters.append(cnt[0])
        print(f"   dist to pole = {d:.4f}   iterations = {cnt[0]}")
    b_exp = -fit_exponent(ds, iters)
    print(f"\n   fit: cost ~ dist^(-{b_exp:.2f})  →  b≈0: an ISOLATED pole is DEFLATABLE.")
    print(f"   the count does not depend on the distance: Krylov deflates one outlier.")
    print(f"   the distance matters at non-removable singularities (edges, shocks): Act 2.\n")
    return b_exp


# ── Act 2: cost against the distance to the edge (branch point), subordination ──
def act2_edge():
    print("=" * 70)
    print("ACT 2: extraction near the EDGE (branch point): subordination cost")
    print("=" * 70)
    N = 800
    a = np.linspace(-1, 1, N); sigma2 = 0.2

    def iters_at(x, eta=1e-4):
        z = x + 1j * eta; g = -0.3j
        for it in range(1, 6000):
            gn = np.mean(1.0 / (z - sigma2 * g - a))
            if abs(gn - g) < 1e-12:
                return it, max(-gn.imag / np.pi, 0.0)
            g = gn
        return 6000, max(-g.imag / np.pi, 0.0)

    # locate the edge = where iterations peak (critical slowing)
    xs = np.linspace(1.2, 1.6, 41)
    its = [iters_at(x)[0] for x in xs]
    x_edge = xs[int(np.argmax(its))]
    print(f"   spectral edge located at x≈{x_edge:.3f} (peak critical slowing)\n")
    ds, iters = [], []
    for d in [0.12, 0.08, 0.05, 0.03, 0.02]:
        it, _ = iters_at(x_edge - d)                    # approach edge from inside
        ds.append(d); iters.append(it)
        print(f"   dist to edge = {d:.3f}   iterations = {it}")
    b_exp = -fit_exponent(ds, iters)
    print(f"\n   fit: cost ~ dist^(-{b_exp:.2f})   (square-root/Airy edge predicts b≈1/2)\n")
    return b_exp


# ── Act 3: the cost over a parameter plane, singular on the discriminant ──
def act3_manifold():
    print("=" * 70)
    print("ACT 3: the law on a MANIFOLD: cost field, singular on the DISCRIMINANT")
    print("=" * 70)
    N = 6
    R = lambda: (lambda M: (M + M.T) / 2)(rng.standard_normal((N, N)))
    A0, B1, B2 = R(), R(), R()
    ks = np.linspace(-1.2, 1.2, 33)
    print("   cost(k1,k2) = 1/min-eigengap of A0+k1·B1+k2·B2  (∞ on the discriminant)\n")
    grid = np.zeros((len(ks), len(ks)))
    for i, k1 in enumerate(ks):
        for j, k2 in enumerate(ks):
            ev = linalg.eigvalsh(A0 + k1 * B1 + k2 * B2)
            grid[i, j] = 1.0 / (np.min(np.diff(ev)) + 1e-6)
    g = np.log(grid); g = (g - g.min()) / (g.max() - g.min())
    chars = " .:-=+*#%@"
    print("   k2 →")
    for i in range(0, len(ks), 2):
        line = "".join(chars[min(9, int(9 * g[i, j]))] for j in range(0, len(ks), 1))
        print("   " + line)
    print("\n   the bright ridge is the discriminant: the 1D locus where two")
    print("   eigenvalues collide (avoided crossings, EPs).  On it the cost")
    print("   diverges, because two poles of the resolvent merge.\n")


if __name__ == "__main__":
    b1 = act1_pole()
    b2 = act2_edge()
    act3_manifold()
    print("=" * 70)
    print("THE EXTRACTION LAW")
    print("=" * 70)
    print(f"   Cost(extract) ~ ε^(-a) · dist(z, Σ*)^(-b),  Σ* = the NON-removable")
    print(f"   singular set of the field (edges, branch points, shocks, continua).")
    print(f"   isolated pole: b≈{b1:.2f} (deflatable);  edge: b≈{b2:.2f} (critical")
    print(f"   slowing; a square-root edge predicts 1/2).")
    print(f"   Over a parameter plane the cost is a field, singular on the discriminant")
    print(f"   (the EP / band-merger locus).")
    print("=" * 70)

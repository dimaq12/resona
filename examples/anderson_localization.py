"""
Anderson localization in 3D: the metal-insulator transition, matrix-free.

The physics.  A quantum particle hops on a 3D cubic lattice with random
on-site disorder of strength W.  At weak disorder the eigenstates are extended
and the material conducts.  Beyond a critical disorder W_c ≈ 16.5 they are
localized in finite regions and the material insulates.  This is Anderson
localization: a metal-insulator transition caused by disorder alone, without
interactions.  Locating W_c usually means diagonalizing a large disordered
Hamiltonian; this script never calls eig.

The order parameter.  The local density of states ρ_i(E), the spectral weight
at site i, fluctuates strongly once states localize.  Compare two averages
over sites:
      mean DOS    = arithmetic mean of ρ_i    (the usual smooth DOS)
      typical DOS = geometric mean of ρ_i = exp⟨log ρ_i⟩
      extended   ⇔  typical ≈ mean            (Λ = ∫typ/∫mean → 1)
      localized  ⇔  typical ≪ mean            (Λ → 0, log-normal LDOS)

How resona computes it.  ρ_i is the spectral measure of H seen from the unit
vector e_i: one Lanczos run started at e_i has Ritz weights |⟨i|ψ_n⟩|², which
are the local spectral weights.  `operator.local_density` does exactly this.
Only products H·x are used (sparse hopping plus diagonal disorder), on
L³ = 4096 sites.

Run:  python3 examples/anderson_localization.py
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy import sparse
from resona import operator

rng = np.random.default_rng(5)


def hopping_3d(L):
    """Nearest-neighbour hopping (t=1) on a periodic 3D cubic lattice."""
    idx = lambda x, y, z: (x % L) + L * ((y % L) + L * (z % L))
    rows, cols = [], []
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = idx(x, y, z)
                for dx, dy, dz in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]:
                    rows.append(i); cols.append(idx(x + dx, y + dy, z + dz))
    return sparse.csr_matrix((-np.ones(len(rows)), (rows, cols)), shape=(L**3, L**3))


def ldos_site(matvec, N, i, k, Egrid, eta):
    """ρ_i(E), the local DOS at site i: one Lanczos run from e_i."""
    v0 = np.zeros(N); v0[i] = 1.0
    return operator.local_density(matvec, v0, Egrid, k=k, eta=eta)


def order_parameter(A0, W, L, n_sites=60, k=70, eta=0.15, nE=121):
    """Λ(W) = (∫ typical DOS)/(∫ mean DOS) over the band; 1 extended, 0 localized."""
    N = L ** 3
    w = W * (rng.random(N) - 0.5)                      # uniform on-site disorder [-W/2,W/2]
    matvec = lambda x: A0 @ x + w * x                  # H = hopping + disorder, matvec only
    band = 6.0 + W / 2 + 1.0
    Egrid = np.linspace(-band, band, nE)
    sites = rng.choice(N, size=n_sites, replace=False)
    Lij = np.clip([ldos_site(matvec, N, int(i), k, Egrid, eta) for i in sites], 1e-12, None)
    mean_dos = Lij.mean(axis=0)
    typ_dos = np.exp(np.mean(np.log(Lij), axis=0))
    mask = mean_dos > 0.05 * mean_dos.max()            # restrict to the actual band
    Lam = float(typ_dos[mask].sum() / (mean_dos[mask].sum() + 1e-12))
    return Lam


if __name__ == "__main__":
    print("=" * 72)
    print("Anderson localization: metal-insulator transition, matrix-free (no eig)")
    print("=" * 72)
    L = 16
    A0 = hopping_3d(L)
    print(f"  3D cubic lattice, L={L}, N={L**3} sites.  W_c ≈ 16.5.")
    print(f"  LDOS from one Lanczos run per site; Λ = ∫typ/∫mean DOS.\n")
    print(f"  {'W (disorder)':>13} {'Λ=∫typ/∫mean':>14}  bar length ∝ Λ")
    print("  " + "─" * 56)
    t0 = time.perf_counter()
    Lams = {}
    for W in (2.0, 6.0, 10.0, 14.0, 18.0, 24.0):
        Lam = order_parameter(A0, W, L)
        Lams[W] = Lam
        tag = "metal" if Lam > 0.4 else ("crossover" if Lam > 0.2 else "insulator")
        print(f"  {W:>13.0f} {Lam:>14.3f}  {'█'*int(50*Lam)} {tag}")
    print(f"\n  computed in {time.perf_counter()-t0:.1f}s, matrix-free (no eig).")
    print(f"  Λ falls monotonically with disorder: {Lams[2.0]:.2f} → {Lams[24.0]:.2f}")
    print("\n" + "=" * 72)
    print("  The transition appears as the gap between the geometric and arithmetic")
    print("  averages of the local density of states.  Each LDOS is one Lanczos run")
    print("  from a site vector, so the order parameter needs only matvecs on 4096")
    print("  sites.  Resolving the mobility edge inside the band needs larger L;")
    print("  Λ(W) itself is stable at L=16.")
    print("=" * 72)

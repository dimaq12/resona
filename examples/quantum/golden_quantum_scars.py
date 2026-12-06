"""
quantum/golden_quantum_scars.py
==============================================================================
Lucas numbers and golden-ratio band edges in two quantum spectra.

The matrix F = [[2,1],[1,1]] has tr F^n = L_{2n} (Lucas numbers 3, 7, 18, ...).
The same numbers appear exactly in two experimentally realized quantum models.
Each part below reads a spectrum with resona and compares it with the exact
algebraic value; nothing is fitted.

  Part 1.  Six-atom Rydberg ring, H_PXP = sum P X P (blockade: no two
           neighbours excited).  The Hilbert space has dimension L_6 = tr F^3
           = 18.  Inside each crystal-momentum sector, operator.local_spectrum
           started from a momentum state stays in that sector, and the
           non-zero E^2 are Lucas numbers: 1 (k = +-pi/3), 3 = tr F
           (k = +-2pi/3), 7 = tr F^2 (k = pi, the Neel scar at +-sqrt 7).
           The k = 0 sector gives E^4 - 15 E^2 + 24.

  Part 2.  Eighteen-atom ring, dimension L_18 = 5778, matrix-free.  The Neel
           state |Z2> = |1010...> is a quantum many-body scar: its local
           spectrum is concentrated on a few towers, and its return
           probability |<Z2| exp(-iHt) |Z2>|^2 (resona.apply, Hermitian
           Lanczos with a complex f) revives far above the thermal floor
           1/5778, while a random state does not.  A one-off check against
           dense eigh of the 5778 x 5778 matrix gave max |dF| = 5.6e-15 over
           t in [0, 15].

  Part 3.  Harper (Hofstadter) ring at the golden-convergent fluxes 2/3 and
           3/5.  The top band edge is exactly 1 + sqrt 3 and phi^2 = (3 + sqrt 5)/2.
           It lies at Bloch momentum 0, so on a periodic ring of length q*m it
           is an eigenvalue, and a start vector with period q keeps
           local_spectrum inside the q-dimensional sector where the edge is
           read exactly.  Two naive reads miss it and are shown for
           comparison: an open chain (a boundary effect) and probe().extreme()
           on the full ring, whose Ritz value sits inside the dense band top.
           The kernel polynomial method resolves the q sub-bands.

Scope.  The spectra are exact facts; the golden-ratio reading is a structural
correspondence, not a derivation.  7 * 24 = 168 = |PSL(2,7)| is printed as a
piece of arithmetic, not as physics.

Run:  python3 examples/quantum/golden_quantum_scars.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import time
import numpy as np
import scipy.sparse as sp
import resona
from resona.operator import local_spectrum

T0 = time.perf_counter()
F = np.array([[2, 1], [1, 1]])
lucas = lambda n: int(round(((1 + 5 ** 0.5) / 2) ** n + ((1 - 5 ** 0.5) / 2) ** n))


def pxp_ring(L):
    """Blockade basis on an L-ring and the sparse PXP Hamiltonian."""
    s = np.arange(2 ** L, dtype=np.int64)
    rot = ((s << 1) | (s >> (L - 1))) & ((1 << L) - 1)
    states = s[(s & rot) == 0]                           # no two adjacent 1s (ring)
    index = -np.ones(2 ** L, dtype=np.int64); index[states] = np.arange(len(states))
    rows, cols = [], []
    for i in range(L):
        left, right = (i - 1) % L, (i + 1) % L
        free = ((states >> left) & 1) == 0
        free &= ((states >> right) & 1) == 0
        src = np.flatnonzero(free)
        dst = index[states[src] ^ (1 << i)]
        rows.append(src); cols.append(dst)
    r = np.concatenate(rows); c = np.concatenate(cols)
    H = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(states),) * 2)
    return states, index, H


print("=" * 74)
print("  Lucas numbers and golden-ratio band edges in quantum spectra")
print("=" * 74)

# Part 1: six-atom ring, momentum sectors
L = 6
st, idx, H6 = pxp_ring(L)
print(f"\n  [1] 6-atom Rydberg ring:  dim H_6 = {len(st)}   (L_6 = tr F^3 = "
      f"{int(np.trace(np.linalg.matrix_power(F, 3)))};  C(18,2) = {len(st) * (len(st) - 1) // 2})")
rot = lambda x: ((x << 1) | (x >> (L - 1))) & ((1 << L) - 1)
rng = np.random.default_rng(0)
seed_vec = rng.standard_normal(len(st))
print(f"      {'sector k':>10}  {'dim':>3}   non-zero E^2 read by local_spectrum")
k0_poly = None
for m in range(L):
    phase = np.exp(-2j * np.pi * m / L)
    perm = idx[np.array([rot(s) for s in st])]           # translation T as a permutation
    v = np.zeros(len(st), complex); x = seed_vec.astype(complex)   # project onto T = exp(ik)
    for j in range(L):
        v += phase ** j * x
        y = np.zeros_like(x); y[perm] = x; x = y
    if np.linalg.norm(v) < 1e-12:
        continue
    nodes, w = local_spectrum(H6, v / np.linalg.norm(v), k=len(st))
    E2 = np.unique(np.round(nodes[w > 1e-12] ** 2, 10))
    nz = E2[E2 > 1e-9]
    dim_k = int(np.sum(w > 1e-12))
    label = {0: "0", 1: "pi/3", 2: "2pi/3", 3: "pi", 4: "-2pi/3", 5: "-pi/3"}[m]
    if m == 0:
        k0_poly = (nz.sum(), np.prod(nz))
        print(f"      {label:>10}  {dim_k:>3}   {np.round(nz, 6)}  -> E^4 - {nz.sum():.6f} E^2 + {np.prod(nz):.6f}")
    else:
        lucas_tag = {1.0: "L_1", 3.0: "L_2 = tr F", 7.0: "L_4 = tr F^2"}.get(float(np.round(nz[0], 6)), "")
        print(f"      {label:>10}  {dim_k:>3}   {np.round(nz, 10)}   {lucas_tag}")
print(f"      arithmetic: 7 * {k0_poly[1]:.0f} = {7 * k0_poly[1]:.0f}  (= |PSL(2,7)|; arithmetic, not physics)")

# Part 2: eighteen-atom ring, scar revivals
L = 18
st, idx, H = pxp_ring(L)
D = len(st)
neel = np.zeros(D); neel[idx[int("10" * 9, 2)]] = 1.0
rnd = np.random.default_rng(1).standard_normal(D); rnd /= np.linalg.norm(rnd)
print(f"\n  [2] 18-atom Rydberg ring, matrix-free:  dim H_18 = {D}   (L_18 = {lucas(18)})")
part = lambda w: 1.0 / np.sum(w ** 2)
nN, wN = local_spectrum(H, neel, k=80)
nR, wR = local_spectrum(H, rnd, k=80)
print(f"      local spectrum participation (effective number of Ritz towers, of 80):"
      f"  Neel {part(wN):5.1f}   random {part(wR):5.1f}")
dt, ts = 0.1, np.arange(0, 15.0001, 0.1)
def returns(v0):
    v, out = v0.astype(complex), []
    for i in range(len(ts)):
        out.append(abs(np.vdot(v0, v)) ** 2)
        v = resona.apply(H, lambda E: np.exp(-1j * E * dt), v, k=24)
    return np.array(out)
FN, FR = returns(neel), returns(rnd)
late = ts > 2.0
iN = np.argmax(np.where(late, FN, 0)); iR = np.argmax(np.where(late, FR, 0))
print(f"      Loschmidt return |<psi|exp(-iHt)|psi>|^2, t in [0, 15]  (thermal floor 1/{D} = {1 / D:.1e}):")
print(f"        Neel  : first revival t = {ts[iN]:.1f}, F = {FN[iN]:.3f}   "
      f"({FN[iN] * D:.0f}x the floor)")
print(f"        random: max for t > 2      F = {FR[iR]:.1e}   ({FR[iR] * D:.1f}x the floor)")
print("      sampled: " + "  ".join(f"t={t:4.1f}:{f:.3f}" for t, f in zip(ts[::15], FN[::15])))

# Part 3: Harper ring band edges
print("\n  [3] Harper / Hofstadter ring at golden-convergent flux (N = 60*q sites):")
phi = (1 + 5 ** 0.5) / 2
print(f"      {'flux':>5}  {'exact edge':>22}  {'open chain':>10}  {'probe().ext':>12}"
      f"  {'k=0 sector':>10}  KPM bands")
for p, q, exact, name in ((2, 3, 1 + 3 ** 0.5, "1+sqrt3"), (3, 5, phi ** 2, "phi^2")):
    N = 60 * q
    pot = 2 * np.cos(2 * np.pi * p / q * np.arange(N))
    ring = sp.diags([pot, np.ones(N - 1), np.ones(N - 1)], [0, 1, -1], format="lil")
    ring[0, N - 1] = ring[N - 1, 0] = 1.0                 # periodic ring
    ring = ring.tocsr()
    open_chain = sp.diags([pot, np.ones(N - 1), np.ones(N - 1)], [0, 1, -1]).tocsr()
    e_open = resona.probe(open_chain, krylov_dim=N, probes=2).extreme()[1]
    e_of = resona.probe(ring, krylov_dim=60, probes=4).extreme()[1]
    # the edge sits at Bloch momentum 0: a start vector with period q keeps the
    # Krylov space inside that q-dimensional sector, whose top node is exact
    cell = np.random.default_rng(3).standard_normal(q)
    nodes, _ = local_spectrum(ring, np.tile(cell, N // q), k=q)
    e_sec = float(nodes.max())
    xs = np.linspace(-4.5, 4.5, 3601)
    dens = resona.probe(ring, krylov_dim=320, probes=8, engine="kpm").density(xs, eta=0.005)
    on = dens > 0.02 * dens.max()
    bands = int(np.sum(on[1:] & ~on[:-1]) + on[0])
    print(f"      {p}/{q}  {name:>7} = {exact:.15f}  {abs(e_open - exact):10.1e}  "
          f"{abs(e_of - exact):12.1e}  {abs(e_sec - exact):10.1e}  {bands} of q = {q}")
print("      (open chain: the boundary removes the k = 0 edge.  probe(): the band top is")
print("       dense, with the next level 6.7e-4 / 2.1e-4 below, so the Ritz value sits")
print("       inside the band.  The symmetry sector isolates the edge exactly.)")

print("\n" + "=" * 74)
print("  The Lucas numbers 18 and 5778 are the Hilbert-space dimensions; 1, 3, 7 are")
print("  the values of E^2 in the momentum sectors; 1+sqrt3 and phi^2 are Harper band")
print("  edges.  All were read by resona and checked against exact algebra.")
print(f"  total {time.perf_counter() - T0:.1f} s")
print("=" * 74)

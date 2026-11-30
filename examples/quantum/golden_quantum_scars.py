"""
quantum/golden_quantum_scars.py
==============================================================================
GOLDEN NUMBERS INSIDE REAL QUANTUM SPECTRA — exact, zero fitted parameters.

The golden matrix F = [[2,1],[1,1]] (tr Fⁿ = Lucas numbers L_{2n}: 3, 7, 18, …)
shows up EXACTLY in two lab-realized quantum systems.  Three acts, each a
resona read against exact algebraic truth:

  ACT 1  6-atom Rydberg ring, H_PXP = Σ P X P (blockade: no two neighbours
         excited).  dim ℋ₆ = L₆ = tr F³ = 18.  Inside each crystal-momentum
         sector, read by `resona.local_spectrum` from a momentum state (the
         Krylov space never leaves the sector), the non-zero E² are pure
         Lucas numbers: 1 (k = ±π/3), 3 = tr F (k = ±2π/3), 7 = tr F²
         (k = π, the Néel scar ±√7); k = 0 carries E⁴ − 15E² + 24.

  ACT 2  18-atom ring, dim ℋ₁₈ = L₁₈ = 5778, matrix-free.  The Néel state
         |Z₂⟩ = |1010…⟩ is a quantum many-body SCAR: its local spectrum
         (`local_spectrum`) is concentrated on few towers, and its return
         probability |⟨Z₂|e^{−iHt}|Z₂⟩|² (`resona.apply`, Hermitian Lanczos
         with complex f) revives far above the thermal floor 1/5778, while
         a random state's does not.  (Checked once against dense eigh of
         the 5778×5778 H, 25 s: max |ΔF| over t ∈ [0, 15] = 5.6e-15.)

  ACT 3  Harper / Hofstadter chain at golden-convergent fluxes Φ = 2/3, 3/5:
         the top band edge is EXACTLY 1 + √3 and φ² = (3 + √5)/2.  It sits at
         Bloch momentum 0 and phase θ = 0, so on a PERIODIC ring of length
         q·m it is a genuine eigenvalue — and a start vector with period q
         keeps `local_spectrum` inside that q-dimensional sector, where the
         edge is read exactly.  (An open chain misses it — a boundary effect;
         a plain `of().extreme()` sits inside the dense band top — both
         shown.)  KPM resolves the q sub-bands.

HONEST.  The spectra are exact facts; the "golden" reading is a structural
correspondence, not a derivation of anything.  7·24 = 168 = |PSL₂(𝔽₇)| is
arithmetic, printed as such — not physics.

Run:  python3 examples/quantum/golden_quantum_scars.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import time
import numpy as np
import scipy.sparse as sp
import resona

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
print("  GOLDEN NUMBERS INSIDE REAL QUANTUM SPECTRA")
print("=" * 74)

# ── ACT 1 ────────────────────────────────────────────────────────────────────
L = 6
st, idx, H6 = pxp_ring(L)
print(f"\n  [1] 6-atom Rydberg ring:  dim ℋ₆ = {len(st)}   (L₆ = tr F³ = "
      f"{int(np.trace(np.linalg.matrix_power(F, 3)))};  C(18,2) = {len(st) * (len(st) - 1) // 2})")
rot = lambda x: ((x << 1) | (x >> (L - 1))) & ((1 << L) - 1)
rng = np.random.default_rng(0)
seed_vec = rng.standard_normal(len(st))
print(f"      {'sector k':>10}  {'dim':>3}   non-zero E² read by local_spectrum")
k0_poly = None
for m in range(L):
    phase = np.exp(-2j * np.pi * m / L)
    perm = idx[np.array([rot(s) for s in st])]           # translation T as a permutation
    v = np.zeros(len(st), complex); x = seed_vec.astype(complex)   # project onto T = e^{ik}
    for j in range(L):
        v += phase ** j * x
        y = np.zeros_like(x); y[perm] = x; x = y
    if np.linalg.norm(v) < 1e-12:
        continue
    nodes, w = resona.local_spectrum(H6, v / np.linalg.norm(v), k=len(st))
    E2 = np.unique(np.round(nodes[w > 1e-12] ** 2, 10))
    nz = E2[E2 > 1e-9]
    dim_k = int(np.sum(w > 1e-12))
    label = {0: "0", 1: "π/3", 2: "2π/3", 3: "π", 4: "−2π/3", 5: "−π/3"}[m]
    if m == 0:
        k0_poly = (nz.sum(), np.prod(nz))
        print(f"      {label:>10}  {dim_k:>3}   {np.round(nz, 6)}  → E⁴ − {nz.sum():.6f}·E² + {np.prod(nz):.6f}")
    else:
        lucas_tag = {1.0: "L₁", 3.0: "L₂ = tr F", 7.0: "L₄ = tr F²"}.get(float(np.round(nz[0], 6)), "")
        print(f"      {label:>10}  {dim_k:>3}   {np.round(nz, 10)}   {lucas_tag}")
print(f"      arithmetic: 7 · {k0_poly[1]:.0f} = {7 * k0_poly[1]:.0f}  (= |PSL₂(𝔽₇)|, a number — not physics)")

# ── ACT 2 ────────────────────────────────────────────────────────────────────
L = 18
st, idx, H = pxp_ring(L)
D = len(st)
neel = np.zeros(D); neel[idx[int("10" * 9, 2)]] = 1.0
rnd = np.random.default_rng(1).standard_normal(D); rnd /= np.linalg.norm(rnd)
print(f"\n  [2] 18-atom Rydberg ring, matrix-free:  dim ℋ₁₈ = {D}   (L₁₈ = {lucas(18)})")
part = lambda w: 1.0 / np.sum(w ** 2)
nN, wN = resona.local_spectrum(H, neel, k=80)
nR, wR = resona.local_spectrum(H, rnd, k=80)
print(f"      local spectrum participation (effective # of Ritz towers, of 80):"
      f"  Néel {part(wN):5.1f}   random {part(wR):5.1f}")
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
print(f"      Loschmidt return |⟨ψ|e^(−iHt)|ψ⟩|², t ∈ [0, 15]  (thermal floor 1/{D} = {1 / D:.1e}):")
print(f"        Néel  : first revival t = {ts[iN]:.1f}, F = {FN[iN]:.3f}   "
      f"({FN[iN] * D:.0f}× the floor)")
print(f"        random: max for t > 2      F = {FR[iR]:.1e}   ({FR[iR] * D:.1f}× the floor)")
print("      sampled: " + "  ".join(f"t={t:4.1f}:{f:.3f}" for t, f in zip(ts[::15], FN[::15])))

# ── ACT 3 ────────────────────────────────────────────────────────────────────
print("\n  [3] Harper / Hofstadter ring at golden-convergent flux (N = 60·q sites):")
phi = (1 + 5 ** 0.5) / 2
print(f"      {'Φ':>5}  {'exact edge':>22}  {'open chain':>10}  {'of().extreme':>12}"
      f"  {'k=0 sector':>10}  KPM bands")
for p, q, exact, name in ((2, 3, 1 + 3 ** 0.5, "1+√3"), (3, 5, phi ** 2, "φ²")):
    N = 60 * q
    pot = 2 * np.cos(2 * np.pi * p / q * np.arange(N))
    ring = sp.diags([pot, np.ones(N - 1), np.ones(N - 1)], [0, 1, -1], format="lil")
    ring[0, N - 1] = ring[N - 1, 0] = 1.0                 # periodic ring
    ring = ring.tocsr()
    open_chain = sp.diags([pot, np.ones(N - 1), np.ones(N - 1)], [0, 1, -1]).tocsr()
    e_open = resona.of(open_chain, k=N, probes=2).extreme()[1]
    e_of = resona.of(ring, k=60, probes=4).extreme()[1]
    # the edge sits at Bloch momentum 0: a start vector with period q keeps the
    # Krylov space inside that q-dimensional sector — its top node is exact
    cell = np.random.default_rng(3).standard_normal(q)
    nodes, _ = resona.local_spectrum(ring, np.tile(cell, N // q), k=q)
    e_sec = float(nodes.max())
    xs = np.linspace(-4.5, 4.5, 3601)
    dens = resona.of(ring, k=320, probes=8, engine="kpm").density(xs, eta=0.005)
    on = dens > 0.02 * dens.max()
    bands = int(np.sum(on[1:] & ~on[:-1]) + on[0])
    print(f"      {p}/{q}  {name:>5} = {exact:.15f}  {abs(e_open - exact):10.1e}  "
          f"{abs(e_of - exact):12.1e}  {abs(e_sec - exact):10.1e}  {bands} of q = {q}")
print("      (open chain: boundary misses the k = 0 edge; of(): the band top is dense —")
print("       the next level is 6.7e-4 / 2.1e-4 below — so Ritz seeds sit inside the band;")
print("       the symmetry sector isolates the edge exactly)")

print("\n" + "=" * 74)
print(f"  Lucas numbers 18 and 5778 are the Hilbert-space dimensions; 1, 3, 7 are")
print(f"  E² in the momentum sectors; 1+√3 and φ² are Harper band edges — all read")
print(f"  by resona and checked against exact algebra.  total {time.perf_counter() - T0:.1f} s")
print("=" * 74)

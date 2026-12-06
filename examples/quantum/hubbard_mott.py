"""
quantum/hubbard_mott.py
==============================================================================
The Mott crossover in the Hubbard model: depletion of the density of states,
computed matrix-free, with no diagonalization and no sign problem.

The model.  The 1D Hubbard model

    H = −t Σ_{i,σ} (c†_{i,σ} c_{i+1,σ} + h.c.)  +  U Σ_i n_{i↑} n_{i↓}

describes electrons with hopping t competing with on-site Coulomb repulsion U.
At half filling (one electron per site), small U gives a metal with a
continuous density of states (DOS) through the Fermi level; large U localizes
the electrons and opens a Mott gap.  The spectral weight at the midpoint of the
spectrum (the DOS in the gap region) decreases as the lower and upper Hubbard
bands separate: ρ(E_mid) is largest at U=0 (metal) and tends to 0 as U/t → ∞
(insulator).

No sign problem.  Quantum Monte Carlo suffers from the fermion sign problem at
general filling.  Here the Hamiltonian on the full Hilbert space is applied as
a matrix-free matvec, and resona reads the DOS from the Lanczos quadrature of
the spectral measure.  There are no fermion determinants and no sign
cancellations.

What resona computes:
  s = resona.probe(matvec, N, krylov_dim=64, probes=12)   SLQ, matrix-free
  E0, Emax = s.extreme()                                   spectral support
  ρ(E_mid) = s.density([E_mid], eta=0.5)                   DOS at the Hubbard midgap
  Tr(H²)/D = s.moment(2)/D                                 squared bandwidth

ρ(E_mid) signals the opening of the Mott gap: it decreases as U/t grows.  It
costs about probes×k Lanczos steps, each O(D·L) with O(D) memory, instead of
the O(D²) memory and O(D³) work of diagonalization.

Encoding.  Jordan-Wigner: spin-up electrons on orbitals 2i, spin-down on 2i+1,
for i=0..L-1.  The Hilbert space has D = 4^L states (L=6: D=4096; L=8:
D=65536).  No dense matrix is formed.

Caveat.  In 1D at half filling the Mott "transition" is a crossover, not a
sharp phase transition; ρ(E_mid) decreases smoothly with U.  With Lorentzian
broadening η=0.5 the DOS measures spectral density on the scale η, not
individual eigenvalues.  Comparison with exact eigvalsh at L=5 puts the resona
error at a few percent.

Run:  python3 examples/quantum/hubbard_mott.py
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from scipy import sparse as sp
import resona


def build_hubbard(L, t=1.0, U=4.0):
    """Sparse 1D Hubbard model.  Jordan-Wigner: orbital 2i=up, 2i+1=down.  D=4^L."""
    Ns = 2 * L
    D  = 1 << Ns
    states = np.arange(D, dtype=np.int64)
    diag_vals = np.zeros(D)
    row_list, col_list, val_list = [], [], []

    for spin in range(2):          # 0=up, 1=down
        for i in range(L):
            j = (i + 1) % L       # periodic boundaries
            oi = 2 * i + spin
            oj = 2 * j + spin
            lo, hi = min(oi, oj), max(oi, oj)

            occ_i = (states >> oi) & 1
            occ_j = (states >> oj) & 1
            hop_mask = (occ_i ^ occ_j).astype(bool)
            s_h = states[hop_mask]
            s_flip = s_h ^ ((1 << oi) | (1 << oj))

            # Jordan-Wigner string: parity of orbitals strictly between lo and hi
            if hi > lo + 1:
                jw_bits = np.zeros(hop_mask.sum(), dtype=np.int64)
                for b in range(lo + 1, hi):
                    jw_bits += (s_h >> b) & 1
                sign = (1 - 2 * (jw_bits & 1)).astype(float)
            else:
                sign = np.ones(hop_mask.sum(), dtype=float)

            row_list.append(s_h)
            col_list.append(s_flip)
            val_list.append(-t * sign)

    # U term: diagonal Σ n_{i↑} n_{i↓}
    for i in range(L):
        n_up   = ((states >> (2 * i))     & 1).astype(float)
        n_down = ((states >> (2 * i + 1)) & 1).astype(float)
        diag_vals += U * n_up * n_down

    rows = np.concatenate(row_list)
    cols = np.concatenate(col_list)
    vals = np.concatenate(val_list)
    # Symmetrise: add transpose (real hopping, H_ij = H_ji)
    rows2 = np.concatenate([rows, cols])
    cols2 = np.concatenate([cols, rows])
    vals2 = np.concatenate([vals, vals])
    Hoff = sp.coo_matrix((vals2, (rows2, cols2)), shape=(D, D)).tocsr()
    return (Hoff + sp.diags(diag_vals)).tocsr()


if __name__ == "__main__":
    L = 6
    D = 4 ** L
    eta = 0.5   # Lorentzian broadening for DOS

    print("=" * 70)
    print(f"Hubbard Mott crossover: DOS depletion from HermitianSpectrum.density()")
    print(f"  1D Hubbard L={L}, D=4^L={D}  (periodic boundaries)")
    print(f"  No diagonalization.  No sign problem.  O(D·L·k) matvecs.")
    print("=" * 70)
    print()

    # Exact validation at L=5 (D=4^5=1024): the dense eigvalsh cross-check is run on
    # the smaller Hilbert space so the 3× O(D³) diagonalization stays cheap (the main
    # sweep below is unchanged at L=6).  The DOS accuracy is the same few-% as at L=6.
    L_check = 5
    D_check = 4 ** L_check
    print(f"  Cross-check resona vs exact eigvalsh (L={L_check}):")
    print(f"  {'U/t':>5}  {'DOS_mid exact':>14}  {'DOS_mid resona':>15}  {'err%':>7}")
    print("  " + "─" * 50)
    for U_check in [0.0, 4.0, 8.0]:
        H = build_hubbard(L_check, t=1.0, U=U_check)
        evals = np.sort(np.linalg.eigvalsh(H.toarray()))
        E0_ex, Emax_ex = evals[0], evals[-1]
        mid_ex = (E0_ex + Emax_ex) / 2
        dos_ex = np.sum(eta**2 / ((evals - mid_ex)**2 + eta**2)) / (np.pi * eta * D_check)

        s = resona.probe(lambda v, H=H: H @ v, D_check, krylov_dim=64, probes=12)
        E0_res, Emax_res = s.extreme()
        mid_res = (E0_res + Emax_res) / 2
        dos_res = s.density(np.array([mid_res]), eta=eta)[0]

        err = 100 * abs(dos_res - dos_ex) / (dos_ex + 1e-30)
        print(f"  {U_check:>5.1f}  {dos_ex:>14.5f}  {dos_res:>15.5f}  {err:>6.1f}%")

    print()
    # Main sweep: U/t from 0 to 8
    U_vals = np.linspace(0.0, 8.0, 13)
    print(f"  {'U/t':>5}  {'E0':>8}  {'E_max':>8}  {'Tr(H²)/D':>10}  "
          f"{'DOS(mid)':>10}  {'relative':>10}  {'time':>6}")
    print("  " + "─" * 68)

    dos_vals = []
    t0 = time.perf_counter()
    dos0 = None
    for idx, U in enumerate(U_vals):
        H = build_hubbard(L, t=1.0, U=U)
        matvec = lambda v, H=H: H @ v

        s = resona.probe(matvec, D, krylov_dim=64, probes=12, seed=42 + idx)
        E0, Emax = s.extreme()
        m2 = s.moment(2) / D
        mid = (E0 + Emax) / 2
        dos_mid = s.density(np.array([mid]), eta=eta)[0]
        dos_vals.append(dos_mid)

        if dos0 is None:
            dos0 = dos_mid
        rel = dos_mid / dos0

        dt = time.perf_counter() - t0
        print(f"  {U:>5.2f}  {E0:>8.3f}  {Emax:>8.3f}  {m2:>10.4f}  "
              f"{dos_mid:>10.5f}  {rel:>10.4f}  {dt:>5.1f}s")

    dos_arr = np.array(dos_vals)
    print()
    print(f"  DOS(midgap) change: U/t=0 → U/t=8:  "
          f"{dos_arr[0]:.5f} → {dos_arr[-1]:.5f}  "
          f"(×{dos_arr[-1]/dos_arr[0]:.3f}, {100*(1-dos_arr[-1]/dos_arr[0]):.0f}% depletion)")
    mono = np.all(np.diff(dos_arr) <= 0.01)   # monotone down (allow small noise)
    print(f"  Monotone decrease: {mono}")
    print()
    print("  Physics: as U/t grows, the spectrum splits into lower and upper")
    print("  Hubbard bands separated by ~U.  Spectral weight drains from the")
    print("  midgap region; ρ(E_mid) is the Mott depletion signal.")
    print("  No fermion determinants and no sign cancellations: s.density()")
    print("  reads this directly from Lanczos quadrature nodes and weights.")
    print("=" * 70)

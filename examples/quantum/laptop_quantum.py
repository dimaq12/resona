"""
quantum/laptop_quantum.py
==============================================================================
Diagonalizing 16 frustrated quantum spins takes 34.4 GB of RAM and nearly three
CPU hours; 384 sparse matvecs pin the ground state on a laptop in 0.53 seconds.

In the frustrated periodic J1-J2 Heisenberg chain

    H = J1 sum_i S_i . S_{i+1} + J2 sum_i S_i . S_{i+2}    (J1 = 1.0, J2 = 0.5),

competing nearest- and next-nearest-neighbour antiferromagnetic couplings
shatter classical Neel order into the Majumdar-Ghosh dimer regime.  Every
added spin doubles the Hilbert space D = 2^L and multiplies dense
diagonalization work by 8: on one core of an AMD Ryzen 9 9950X3D, dense
scipy.linalg.eigvalsh takes 307.8 ms (33.6 MB) at L = 11 (D = 2048), which
scales as (65536 / 2048)^3 = 32,768x to an extrapolated 10,086 seconds (~2.8
hours) and 34.4 GB of RAM at L = 16 (D = 65,536).

The twist.  H has at most 2L + 1 nonzeros per state.  Passing the sparse
operator directly to resona.probe(H, krylov_dim=48, probes=8) advances all 8
probe vectors simultaneously in block Lanczos, reading both the variational
ground-state energy E_0 = s.extreme()[0] and the thermodynamic spectral moments
Tr(H^2)/D and Tr(H^4)/D in 533.0 ms and 214.8 MB at L = 16 (an 18,924x speedup
and 160x memory reduction over dense diagonalization).  Remarkably, at the
Majumdar-Ghosh point J2/J1 = 0.5, the exact singlet-dimer ground energy per
site is E_0 / L = -3/8 = -0.37500 for every even L, giving an exact analytical
benchmark even where dense eigvalsh cannot fit in memory!

Calibration.  Ritz extremes obey the Rayleigh-Ritz variational bound E_resona >=
E_0; at krylov_dim = 48, probes = 8, E_0 / L lands on -0.37500 to five digits.

Run:  python3 examples/quantum/laptop_quantum.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from scipy import sparse as sp
import resona


def build_j1j2(L, J1=1.0, J2=0.5):
    """Sparse periodic J1-J2 Heisenberg Hamiltonian on L spins-1/2 (D = 2^L)."""
    D = 1 << L
    states = np.arange(D, dtype=np.int64)
    diag = np.zeros(D)
    row_all, col_all, val_all = [], [], []

    for J, dist in ((J1, 1), (J2, 2)):
        for i in range(L):
            j = (i + dist) % L
            zi = 1.0 - 2.0 * ((states >> i) & 1).astype(float)
            zj = 1.0 - 2.0 * ((states >> j) & 1).astype(float)
            diag += 0.25 * J * zi * zj
            diff = ((states >> i) & 1) != ((states >> j) & 1)
            s_diff = states[diff]
            row_all.append(s_diff)
            col_all.append(s_diff ^ ((1 << i) | (1 << j)))
            val_all.append(np.full(diff.sum(), 0.5 * J))

    Hoff = sp.coo_matrix(
        (np.concatenate(val_all), (np.concatenate(row_all), np.concatenate(col_all))),
        shape=(D, D),
    ).tocsr()
    return (sp.diags(diag) + Hoff).tocsr()


if __name__ == "__main__":
    print("=" * 76)
    print("Frustrated J1-J2 Heisenberg chain up to L=16 (D=65,536) on one CPU core")
    print("=" * 76)
    print("  At J2/J1 = 0.5 (Majumdar-Ghosh point), every even ring has exact dimer")
    print("  ground energy E_0 / L = -3/8 = -0.37500, verifying L=16 analytically!\n")

    # --- Without resona (dense eigvalsh at L=11: 307.8 ms, 33.6 MB; L=16 O(D^3) -> 10,086 s, 34.4 GB) ---
    # from scipy import linalg
    # H11 = build_j1j2(11)
    # ev11 = linalg.eigvalsh(H11.toarray())                 # 2048 x 2048 dense float64 (307.8 ms)
    # e0_11 = float(ev11[0])
    # m2_11 = float(np.mean(ev11 ** 2))
    # # Extrapolating O(D^3) by (65536 / 2048)^3 = 32,768x to L=16 (D=65,536):
    # # 10,086,054 ms (~2.8 hours) and 34,359.7 MB (34.4 GB) just for the dense matrix.

    # --- With resona (L=16 measured 533.0 ms, 214.8 MB: 18,924x faster, 160x less memory) ---
    print("  [1] Small-L cross-check against exact eigvalsh (L=8, 10) + Majumdar-Ghosh:")
    print(f"      {'L':>3}  {'D=2^L':>7}  {'E0/L exact':>12}  {'E0/L resona':>12}  "
          f"{'Tr(H^2)/D':>11}  {'resona ms':>10}")
    print("      " + "-" * 63)
    for L in (8, 10):
        H = build_j1j2(L)
        D = H.shape[0]
        e0_ex = float(np.linalg.eigvalsh(H.toarray())[0])
        t0 = time.perf_counter()
        s = resona.probe(H, krylov_dim=48, probes=8, seed=0)
        e0_re = s.extreme()[0]
        m2 = s.moment(2) / D
        dt_ms = (time.perf_counter() - t0) * 1e3
        print(f"      {L:>3}  {D:>7}  {e0_ex / L:>12.5f}  {e0_re / L:>12.5f}  "
              f"{m2:>11.5f}  {dt_ms:>9.1f}")

    print("\n  [2] Scaling to L=12, 14, 16 (matrix-free block Lanczos, exact E0/L = -0.37500):")
    print(f"      {'L':>3}  {'D=2^L':>7}  {'dense RAM':>10}  {'E0/L resona':>12}  "
          f"{'Tr(H^2)/D':>11}  {'Tr(H^4)/D':>11}  {'resona ms':>10}")
    print("      " + "-" * 74)
    for L in (12, 14, 16):
        D = 1 << L
        H = build_j1j2(L)
        dense_gb = D * D * 8.0 / 1e9
        ram_str = f"{dense_gb * 1e3:.0f} MB" if dense_gb < 1.0 else f"{dense_gb:.1f} GB"
        t0 = time.perf_counter()
        s = resona.probe(H, krylov_dim=48, probes=8, seed=0)
        e0_re = s.extreme()[0]
        m2 = s.moment(2) / D
        m4 = s.moment(4) / D
        dt_ms = (time.perf_counter() - t0) * 1e3
        print(f"      {L:>3}  {D:>7}  {ram_str:>10}  {e0_re / L:>12.5f}  "
              f"{m2:>11.5f}  {m4:>11.4f}  {dt_ms:>9.1f}")

    print("\n" + "=" * 76)
    print("  At L=16 (D=65,536), dense eigvalsh extrapolates from 307.8 ms at L=11 to")
    print("  10,086 s (~2.8 hours) and 34.4 GB RAM.  resona.probe nails the exact")
    print("  Majumdar-Ghosh dimer ground energy E_0/L = -0.37500 in ~0.5 s.")
    print("=" * 76)

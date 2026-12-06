"""
quantum/many_body_spectrum.py
==============================================================================
The spectrum of a many-body Hamiltonian from its support and two moments.

The problem.  n qubits live in a Hilbert space of dimension D = 2^n.  Full
diagonalization of the Hamiltonian costs O(D^3) = O(8^n) and is out of reach
beyond n of about 14.

What we do instead.  H is never diagonalized.  resona.probe(matvec, D) runs
stochastic Lanczos quadrature with a few random probe vectors, and we read
three quantities from the resulting HermitianSpectrum:

      E_0, E_max  = extreme()         the spectral support (Lanczos)
      mu_1 = Tr(H)/D   = moment(1)/D  the first spectral moment
      mu_2 = Tr(H^2)/D = moment(2)/D  the second spectral moment

All three are matrix-free and cost O(probes * k * D) operations.

Why this is enough here.  H is a sum of local terms, so its level density is
the distribution of a sum of many weakly dependent contributions.  It is smooth
and close to the maximum-entropy density with the given mean, variance and
bounded support, which is a Beta distribution:

      lambda_j  ~  E_0 + (E_max - E_0) * BetaPPF((j + 1/2)/D; a, b)

with (a, b) fixed by (mu_1, mu_2).  rmt.beta_levels evaluates this inverse CDF
and returns all D levels in O(D).  The result is an approximation (a few per
cent mean absolute error, printed below), not an exact spectrum.

Model.  The transverse-field Ising chain H(h) = -sum Z_i Z_{i+1} - h sum X_i at
the critical point h = 1.  It is real symmetric and sparse (n * 2^n nonzeros),
so one matvec costs O(n * D).

Run:  python3 examples/quantum/many_body_spectrum.py
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from scipy import sparse as sp
import resona
from resona import rmt


def build_tfim(n, h):
    """Sparse TFIM  H = -sum Z_i Z_{i+1} - h sum X_i  (periodic), real symmetric, D = 2^n."""
    D = 1 << n
    states = np.arange(D, dtype=np.int64)
    diag = np.zeros(D)                                     # -sum Z_i Z_{i+1}  (diagonal)
    for i in range(n):
        j = (i + 1) % n
        zi = 1 - 2 * ((states >> i) & 1)
        zj = 1 - 2 * ((states >> j) & 1)
        diag -= zi * zj
    rows = np.tile(states, n)                              # -h sum X_i  (single bit flips)
    cols = np.concatenate([states ^ (1 << i) for i in range(n)])
    Hx = sp.coo_matrix((-np.ones(D * n), (rows, cols)), shape=(D, D)).tocsr()
    return (sp.diags(diag) + h * Hx).tocsr()


if __name__ == "__main__":
    print("=" * 74)
    print("Many-body spectrum from support and two moments (matrix-free, no eigh)")
    print("=" * 74)
    print("  TFIM  H = -sum ZZ - h sum X  at the critical point h=1.  resona reads")
    print("  E_0, E_max = extreme() and mu_1, mu_2 = moment(1,2)/D; a Beta law gives the levels.\n")
    print(f"  {'n':>3} {'D=2^n':>7} {'eigh ms':>9} {'resona ms':>10} {'speedup':>8}"
          f" {'MAE %':>7} {'(a,b)':>14}")
    print("  " + "-" * 64)
    for n in range(4, 13):
        H = build_tfim(n, h=1.0)
        D = H.shape[0]
        matvec = lambda v: H @ v

        t0 = time.perf_counter()
        exact = np.sort(np.linalg.eigvalsh(H.toarray()))   # ground truth, O(D^3)
        t_eigh = time.perf_counter() - t0

        t1 = time.perf_counter()
        s = resona.probe(matvec, D, krylov_dim=min(80, D - 2), probes=8)
        E0, Emax = s.extreme()
        mu1, mu2 = s.moment(1) / D, s.moment(2) / D         # per-dimension moments
        approx, (a, b) = rmt.beta_levels(E0, Emax, mu1, mu2, D, return_params=True)
        t_res = time.perf_counter() - t1

        mae = 100 * np.mean(np.abs(exact - approx)) / (Emax - E0)
        print(f"  {n:>3} {D:>7} {t_eigh*1e3:>8.2f} {t_res*1e3:>9.2f}"
              f" {t_eigh/max(t_res,1e-9):>7.0f}x {mae:>6.2f}% {f'({a:.1f},{b:.1f})':>14}")

    print("\n" + "=" * 74)
    print("  H is a sum of local terms, so its level density is smooth; on a bounded")
    print("  support the maximum-entropy density with two given moments is a Beta law.")
    print("  The support and the two moments cost O(D) matvec work; the inverse CDF")
    print("  returns all 2^n levels.  Dense eigh costs O(D^3).  Timings depend on the")
    print("  machine; the speedup grows with D, and the closure error stays at a few per cent.")
    print("=" * 74)

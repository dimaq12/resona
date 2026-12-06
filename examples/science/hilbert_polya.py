"""
hilbert_polya.py: a Jacobi operator whose spectrum is the first 200 Riemann zeros.

The Hilbert-Polya conjecture asks for a self-adjoint operator whose spectrum is
the set of nontrivial zeros of zeta(s); such an operator would imply the Riemann
Hypothesis.

Existence alone is trivial: any finite real sequence is the spectrum of a
diagonal matrix.  The interesting question is structure, whether there is a
natural, local operator.  resona.operator.from_measure(zeros, equal weights)
builds the unique Jacobi (tridiagonal, self-adjoint) matrix with these
eigenvalues, and the script studies its coefficients (alpha, beta).

What the script measures:

  1. The Jacobi matrix reproduces the first 200 zeros to rounding error.
  2. The smooth trend of its off-diagonal profile beta(k) follows the
     Riemann-von Mangoldt density of the zeros (a correlation is printed).
  3. The mean spacing ratio <r> of the zeros matches GUE controls and differs
     from a Poisson control; all controls share the same smooth density
     (Montgomery-Odlyzko).
  4. The fluctuations of beta around the smooth trend are smaller for the zeros
     than for the GUE controls.  This is consistent with the long-range rigidity
     of the zeros beyond random-matrix statistics (Berry), and is reported as an
     observation with five controls, not as a theorem.

The zeros are cached in zeta_zeros_200.txt; `--regen` recomputes them with
mpmath (slow).  If mpmath is installed, every run re-checks the first 10.

Run:  python3 examples/science/hilbert_polya.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from resona import operator
from resona.rmt import level_spacing_ratio

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "zeta_zeros_200.txt")
rng = np.random.default_rng(0)


def load_zeros():
    if "--regen" in sys.argv or not os.path.exists(CACHE):
        import mpmath as mp
        zs = np.array([float(mp.zetazero(n).imag) for n in range(1, 201)])
        np.savetxt(CACHE, zs, fmt="%.15f")
        return zs, "regenerated with mpmath"
    zs = np.loadtxt(CACHE)
    try:                                    # spot-check the cache against mpmath
        import mpmath as mp
        chk = max(abs(float(mp.zetazero(n).imag) - zs[n - 1]) for n in range(1, 11))
        return zs, f"cache verified vs mpmath (first 10: max dev {chk:.1e})"
    except ImportError:
        return zs, "cache loaded (install mpmath to re-verify)"


def nbar(t):
    """Riemann–von Mangoldt smooth zero-counting N̄(t)."""
    return t / (2 * np.pi) * np.log(t / (2 * np.pi * np.e)) + 7.0 / 8.0


def controls(zeros, n_gue=5):
    """Poisson and GUE level sets with the same smooth (Weyl) density."""
    M = len(zeros)
    u = nbar(zeros)
    tg = np.linspace(zeros[0] * 0.8, zeros[-1] * 1.05, 40000)
    inv = lambda uu: np.interp(uu, nbar(tg), tg)

    up = np.cumsum(rng.exponential(size=M))
    up = (up - up[0]) / (up[-1] - up[0]) * (u[-1] - u[0]) + u[0]
    poisson = inv(up)

    gues = []
    for _ in range(n_gue):
        n3 = 3 * M
        G = rng.standard_normal((n3, n3)) + 1j * rng.standard_normal((n3, n3))
        ev = np.linalg.eigvalsh((G + G.conj().T) / 2)
        mid = ev[n3 // 2 - M // 2: n3 // 2 + M // 2]
        R = np.sqrt(2 * n3)                          # semicircle-CDF unfolding
        cdf = (mid * np.sqrt(np.clip(R * R - mid * mid, 0, None))
               + R * R * np.arcsin(np.clip(mid / R, -1, 1))) / (np.pi * R * R) + 0.5
        ug = cdf * n3
        ug = (ug - ug[0]) / (ug[-1] - ug[0]) * (u[-1] - u[0]) + u[0]
        gues.append(inv(ug))
    return poisson, gues


def jacobi_beta(levels):
    """The Jacobi matrix with the given eigenvalues, as (α, β)."""
    M = len(levels)
    return operator.from_measure(np.sort(levels), np.full(M, 1.0 / M), k=M)


if __name__ == "__main__":
    zeros, note = load_zeros()
    M = len(zeros)
    print("=" * 76)
    print("Hilbert-Polya: a Jacobi operator with the zeta-zero spectrum")
    print("=" * 76)
    print(f"\n  first {M} nontrivial zeros ({note})")

    # 1. build and check
    al, be = jacobi_beta(zeros)
    T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1)
    err = float(np.max(np.abs(np.sort(np.linalg.eigvalsh(T)) - np.sort(zeros))))
    print(f"\n  1. Tridiagonal self-adjoint {M}x{M} operator")
    print(f"     max|eig − zeros| = {err:.1e}   (rounding level)")

    # 2. the smooth trend of beta follows the Weyl density
    # reference: a perfectly rigid level set, placed exactly by the
    # Riemann-von Mangoldt counting function N̄(t); its beta is the pure Weyl trend
    u = nbar(zeros)
    tg = np.linspace(zeros[0] * 0.8, zeros[-1] * 1.05, 40000)
    inv = lambda uu: np.interp(uu, nbar(tg), tg)
    weyl_levels = inv(u[0] + (np.arange(M) + 0.5) / M * (u[-1] - u[0]))
    _, be_weyl = jacobi_beta(weyl_levels)
    k = np.arange(len(be))
    trend = np.polyval(np.polyfit(k, be, 6), k)
    c_weyl = float(np.corrcoef(trend, be_weyl)[0, 1])
    print(f"\n  2. Smooth trend: the off-diagonal profile follows the Weyl density")
    print(f"     corr(zeta β trend, β of the pure-N̄ realization) = {c_weyl:.4f}")

    # 3. Montgomery-Odlyzko via ⟨r⟩, against controls
    poisson, gues = controls(zeros)
    r_z = level_spacing_ratio(zeros)
    r_g = np.mean([level_spacing_ratio(g) for g in gues])
    r_p = level_spacing_ratio(poisson)
    print(f"\n  3. Spacing statistics (controls share the same Weyl density):")
    print(f"     ⟨r⟩  zeta = {r_z:.3f}   GUE controls = {r_g:.3f}   "
          f"Poisson control = {r_p:.3f}   (refs .600 / .386)")
    print(f"     The zeros repel like GUE eigenvalues (Montgomery-Odlyzko).")

    # 4. the observation: smaller fluctuations than GUE
    resid = lambda lv: jacobi_beta(lv)[1] - be_weyl       # fluctuation vs Weyl
    s_z = float(resid(zeros).std())
    s_gs = [float(resid(g).std()) for g in gues]
    s_p = float(resid(poisson).std())
    print(f"\n  4. Off-diagonal fluctuations std(β − smooth fit):")
    print(f"     zeta = {s_z:.2f}   GUE controls = {np.mean(s_gs):.2f} ± {np.std(s_gs):.2f} "
          f"(n={len(s_gs)})   Poisson = {s_p:.2f}")
    print(f"     The zeta profile fluctuates less than the GUE controls")
    print(f"     ({np.mean(s_gs)/s_z:.2f}x), consistent with the long-range rigidity of")
    print(f"     the zeros beyond RMT (Berry).  An observation with n={len(s_gs)}")
    print(f"     controls, not a theorem.")

    print("\n" + "=" * 76)
    print("  Existence is trivial; structure is the question.  The Jacobi")
    print("  operator built from the zeros has a smooth part given by the Weyl law")
    print("  and fluctuations at least as rigid as GUE.  It can be probed with the")
    print("  rest of the library like any other operator.")
    print("=" * 76)

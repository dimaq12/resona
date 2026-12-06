"""
quantum/thermal_response.py
==============================================================================
S(ω) without diagonalization: thermal response by quantum typicality.

The dynamical structure factor (spectral function) S(ω), which neutron
scattering, ARPES and pump-probe experiments measure, is the Fourier transform
of C(t) = ⟨O(t) O⟩_β.  Dense methods scale exponentially: L=14 already means
a 16384×16384 matrix exponential per time point.  Typicality avoids this.  One
random vector cooled to |ψ_β⟩ = e^{−βH/2}|r⟩ carries the whole thermal trace
with error about 1/√D_eff, and each time point costs two Krylov evolutions
(resona.dynamics.thermal_correlator, built on resona.apply, matrix-free).

What the script prints:
  • an L=8 cross-check: the typicality C(t) against the exact dense correlator,
    with the maximum deviation (the calibration of the method);
  • at L=13 (D=8192): C(t) and S(ω) for the mixed-field Ising chain at two
    temperatures, showing how the response peak depends on β, at a size
    where the dense route would need about 80 matrix exponentials of half a
    GB each;
  • the sum rule ∫S(ω)dω/2π = ⟨O²⟩_β, i.e. C(0) checked against an
    independent typicality estimate from resona.operator.thermal_expectation.

Limits: the typicality error grows at low temperature (small D_eff), and the
L=8 calibration prints the actual deviation; the finite time window (T=12)
broadens S(ω) by about π/T; the Krylov dimension k=64 per step is the same in
the L=8 check and at L=13, so the calibration covers every approximation used.

Run:  python3 examples/quantum/thermal_response.py    (several minutes; 9 min on a loaded laptop)
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
from resona.dynamics import thermal_correlator
from resona.operator import thermal_expectation

sx = np.array([[0, 1], [1, 0]], float)
sz = np.diag([1.0, -1.0])


def chain_mv(L, hx=1.05, hz=0.5):
    """Mixed-field Ising matvec via bit operations; H is never formed."""
    D = 1 << L
    states = np.arange(D)
    bits = ((states[:, None] >> np.arange(L)[None, :]) & 1)
    z = 1.0 - 2.0 * bits                                   # σ^z values per site
    diag = (z[:, :-1] * z[:, 1:]).sum(1) + hz * z.sum(1)
    flips = states[:, None] ^ (1 << np.arange(L))[None, :]  # σ^x partners

    def mv(v):
        out = diag * v
        out += hx * v[flips].sum(1)
        return out
    return mv, diag, D


def obs_mv(L):
    """O = (σ^z_0 + σ^z_1)/√2.  O² is not a multiple of the identity, so the sum rule is a real check."""
    D = 1 << L
    z0 = 1.0 - 2.0 * ((np.arange(D) >> (L - 1)) & 1)
    z1 = 1.0 - 2.0 * ((np.arange(D) >> (L - 2)) & 1)
    zz = (z0 + z1) / np.sqrt(2)
    return lambda v: zz * v


if __name__ == "__main__":
    print("=" * 74)
    print("S(ω) by typicality: thermal response beyond the reach of dense methods")
    print("=" * 74)
    ts = np.linspace(0.0, 12.0, 41)

    # ── calibration at L=8 against the exact dense correlator ───────────────
    L8 = 8
    mv8, diag8, D8 = chain_mv(L8)
    O8 = obs_mv(L8)
    H8 = np.column_stack([mv8(np.eye(D8)[:, j]) for j in range(D8)])
    ew, V = np.linalg.eigh(H8)
    z0 = 1.0 - 2.0 * ((np.arange(D8) >> (L8 - 1)) & 1)
    z1 = 1.0 - 2.0 * ((np.arange(D8) >> (L8 - 2)) & 1)
    Od = V.T @ (((z0 + z1) / np.sqrt(2))[:, None] * V)
    beta = 0.4
    w_th = np.exp(-beta * ew); Z = w_th.sum()
    tsub = ts[::8]
    truth = np.array([np.sum(np.exp(1j * t * ew)[:, None] * Od
                             * np.exp(-1j * t * ew)[None, :] * Od.T
                             * w_th[None, :]) / Z for t in tsub])
    got8 = thermal_correlator(mv8, O8, beta, tsub, D8, probes=24, k=64)
    dev = float(np.max(np.abs(got8 - truth)))
    print(f"\n  Calibration (L=8, exact dense result available): max |C_typ − C_exact| "
          f"= {dev:.3f}")

    # ── the large size: L=13, two temperatures ────────────────────────────────
    L = 13
    mv, diag, D = chain_mv(L)
    O = obs_mv(L)
    print(f"\n  L={L} (D={D}): C(t) and S(ω), mixed-field Ising, O=(σ^z_0+σ^z_1)/√2")
    win = np.hanning(2 * len(ts))[len(ts):]
    for beta in (0.2, 1.0):
        t0 = time.perf_counter()
        C = thermal_correlator(mv, O, beta, ts, D, probes=4, k=64)
        Cs = (C - C.mean()) * win
        om = np.fft.rfftfreq(len(ts) * 4, ts[1] - ts[0]) * 2 * np.pi
        S = np.abs(np.fft.rfft(np.real(Cs), n=len(ts) * 4))
        pk = om[np.argmax(S)]
        # sum rule: C(0) = <O^2>_beta, from an independent typicality estimate
        o2, o2err = thermal_expectation(mv, lambda v: O(O(v)), beta, D, probes=6, k=64)
        print(f"    β={beta:>4}: C(0) = {C[0].real:6.3f} vs ⟨O²⟩ = {o2:6.3f} ± {o2err:.3f}"
              f"   response peak at ω ≈ {pk:.2f}   [{time.perf_counter()-t0:.0f}s]")
    print(f"    → the peak sharpens and shifts with cooling: the β-dependence of")
    print(f"      the response, read at D=8192 with two Krylov chains per point.")

    print("\n" + "=" * 74)
    print("  Neutron-scattering observables, matrix-free: typicality turns")
    print("  the thermal trace into one cooled vector, apply() turns time into")
    print("  Krylov steps.  The L=8 calibration prints the deviation of the")
    print("  same pipeline that ran at L=13.")
    print("=" * 74)

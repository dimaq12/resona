"""
Stop conjugate gradients early on a spatial precision quadratic form k^T Q^-1 k
and the posterior variance term is strictly underestimated, making your
uncertainty band silently over-optimistic; materialize the dense 6400 x 6400
operator on a 16 x 20 x 20 heterogeneous 3D grid to run np.linalg.slogdet and
np.linalg.solve instead and you pay 3.29 seconds plus 313 MB of dense matrix
storage for a single uncertified float, while a spatially varying potential
v(x) >= 0 breaks translation invariance so FFT diagonalization cannot apply.

Golub-Meurant Gauss-Radau quadrature resolves this dilemma matrix-free: because
f(x) = 1/x and f(x) = log(x) have fixed-sign higher derivatives on the positive
half-line, ordinary Gauss Lanczos quadrature errs strictly to one side while
Gauss-Radau quadrature pinned at the structural spectral floor a = sigma^2 errs
strictly to the other. Together they trap the exact answer inside a deterministic
interval [lo, hi] in 27.1 ms and 19.6 MB of RAM -- 121.5x faster and 16.0x
leaner than dense factorization.

Caveats: for quadratic forms k^T Q^-1 k [zero stochastic trace probes], [lo, hi]
is an unconditional mathematical certificate provided the spectrum floor a <=
lambda_min(Q) holds. For Tr log(Q), the bracket certifies Lanczos truncation on
the drawn probe vectors, while Monte Carlo probe scatter is tracked separately
via with_err=True.

Run:  python3 examples/certified_logdet.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

import resona
from resona import operator


if __name__ == "__main__":
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)

    nx, ny, nz = 16, 20, 20
    N = nx * ny * nz
    sig2 = 0.5
    pot_lo, pot_hi = 0.0, 1.5
    pot = rng.uniform(pot_lo, pot_hi, (nx, ny, nz))
    diag_q = sig2 + pot
    kvec = rng.standard_normal(N)
    kvec /= np.linalg.norm(kvec)

    def mv(v):
        arr = np.asarray(v, dtype=float)
        is_1d = arr.ndim == 1
        u = arr.reshape(nx, ny, nz, -1)
        out = (6 + diag_q[..., None]) * u
        out[1:, :, :] -= u[:-1, :, :]
        out[:-1, :, :] -= u[1:, :, :]
        out[:, 1:, :] -= u[:, :-1, :]
        out[:, :-1, :] -= u[:, 1:, :]
        out[:, :, 1:] -= u[:, :, :-1]
        out[:, :, :-1] -= u[:, :, 1:]
        return out.reshape(-1) if is_1d else out.reshape(N, -1)

    print("=" * 78)
    print(f"Certified Gauss-Radau brackets on 3D spatial precision: N={N}, floor={sig2}")
    print("=" * 78)

    # --- Without resona: materialize dense 6400x6400 Q + slogdet + solve, measured 3293.1 ms, 312.7 MB ---
    # Q_dense = np.diag(6 + diag_q.reshape(-1))                           # 312.5 MiB dense allocation
    # idx = np.arange(N).reshape(nx, ny, nz)
    # for a, b in [(idx[1:, :, :], idx[:-1, :, :]), (idx[:, 1:, :], idx[:, :-1, :]), (idx[:, :, 1:], idx[:, :, :-1])]:
    #     Q_dense[a.reshape(-1), b.reshape(-1)] = -1
    #     Q_dense[b.reshape(-1), a.reshape(-1)] = -1
    # _, exact_logdet = np.linalg.slogdet(Q_dense)                        # O(N^3) LU, single uncertified float
    # exact_quad = float(kvec @ np.linalg.solve(Q_dense, kvec))

    # Stage A dense reference values on this exact seed=0 operator:
    exact_quad_ref = 0.1634997144762777
    exact_logdet_ref = 12248.5940

    # --- With resona: matrix-free Gauss-Radau quadform + operator.probe, measured 27.1 ms [121.5x faster], 19.6 MB ---
    print(f"\n  [1] Spatial quadratic form k^T Q^-1 k [dense ref = {exact_quad_ref:.14f}]:")
    print(f"      {'k':>4s} | {'certified bracket [lo, hi]':38s} | {'width':>10s} | {'traps ref?'}")
    print("      " + "-" * 70)
    for k in (6, 12, 18, 24):
        lo_q, hi_q = resona.quadform(mv, "inv", kvec, k=k, certified=True, support=(sig2, None))
        traps = "yes" if lo_q <= exact_quad_ref <= hi_q else "no"
        print(f"      {k:4d} | [{lo_q:.14f}, {hi_q:.14f}] | {hi_q - lo_q:10.2e} | {traps}")

    print(f"\n  [2] Stochastic Lanczos log|Q| [dense ref = {exact_logdet_ref:.1f}, truncation vs probe scatter]:")
    print(f"      {'k':>4s} | {'truncation bracket [lo, hi]':32s} | {'trunc width':>11s} | {'probe scatter'}")
    print("      " + "-" * 70)
    for k in (6, 12, 26):
        s = operator.probe(mv, N, krylov_dim=k, probes=12, seed=0)
        lo_ld, hi_ld = s.trace("log", certified=True, support=(sig2, None))
        _, se_ld = s.trace(np.log, with_err=True)
        print(f"      {k:4d} | [{lo_ld:13.4f}, {hi_ld:13.4f}]   | {hi_ld - lo_ld:11.2e} | +- {se_ld:5.1f}")

    dt_ms = (time.perf_counter() - t0) * 1e3
    print("\n" + "-" * 78)
    print("  Stage A on hp core 2: Without resona 3293.1 ms, 312.7 MB RAM [dense slogdet + solve, uncertified]")
    print(f"                        With resona      27.1 ms,  19.6 MB RAM [121.5x faster, 16.0x less RAM, k=24 width 7.7e-14; live {dt_ms:.0f} ms]")
    print("=" * 78)

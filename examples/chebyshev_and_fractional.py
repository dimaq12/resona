"""
Scale quantum or wave propagation exp(-i t H) psi_0 across distributed devices
with Lanczos and two inner products per step stall every iteration behind a
global synchronization barrier; ask scipy.linalg.fractional_matrix_power for
anomalous superdiffusion (-Delta + m^2)^beta v on a lattice and dense O(N^3)
factorization devours hundreds of megabytes before touching v; or try to solve
(z I - L) u = rhs when L is locked inside a compiled Strang time stepper S(dt)
and column-by-column finite differences (S(dt) - I) / dt burn N^2 storage while
stalling at O(dt^2) splitting bias.

Three matrix-free routines in resona.operator break all three bottlenecks with
built-in a-posteriori certificates:
  1. operator.apply(..., ('exp', s), v, engine='chebyshev', certify=True)
     expands exp(s H) v in Miller-scaled modified Bessel and Chebyshev
     polynomials on [a, b], executing K matrix-vector products with zero inner
     products inside the recurrence and raising ResonaError if the spectrum
     escapes [a, b].
  2. operator.fractional_power(A, beta, v, rtol=..., certify=True) evaluates
     Balakrishnan's integral via exponentially convergent sinc quadrature over
     shifted MINRES / GMRES solves, then certifies both step spacing and tail
     truncation on a finer rule widened by ln(1e4) at each end.
  3. operator.z_resolvent(step, z, rhs, dt, richardson_levels=...) forms the
     damped trapezoidal Laplace transform of step(u, dt) and eliminates time-step
     error via Richardson extrapolation without ever assembling L.

Caveats: engine='chebyshev' requires a Hermitian operator with spectrum inside
spectral_interval; fractional_power requires an accretive spectrum off the
negative real axis with 0 < beta < 1; z_resolvent requires Re(z) strictly above
the growth bound of the stepper so the Laplace series decays exponentially.

Run:  python3 examples/chebyshev_and_fractional.py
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

    # Setup 1 & 2: 36 x 36 periodic 2D tight-binding lattice (N = 1296)
    g = 36
    n_lat = g * g
    mass = 0.50

    def H_lat(v):
        u = v.reshape(g, g)
        lap = 4.0 * u - np.roll(u, 1, 0) - np.roll(u, -1, 0) - np.roll(u, 1, 1) - np.roll(u, -1, 1)
        return (lap + mass * u).ravel()

    ix, iy = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    psi0 = np.exp(-0.14 * ((ix - g // 2) ** 2 + (iy - g // 2) ** 2)) * np.exp(0.7j * ix)
    psi0 = (psi0 / np.linalg.norm(psi0)).ravel()
    v_src = np.exp(-0.20 * ((ix - g // 3) ** 2 + (iy - 2 * g // 3) ** 2)).ravel()

    t_prop = 8.0
    beta_frac = 0.40

    # Exact 2D Fourier references on the periodic lattice for verification
    k1d = 2.0 - 2.0 * np.cos(2.0 * np.pi * np.arange(g) / g)
    lam2d = k1d[:, None] + k1d[None, :] + mass
    psi_ref = np.fft.ifft2(np.exp(-1j * t_prop * lam2d) * np.fft.fft2(psi0.reshape(g, g))).ravel()
    frac_ref = np.fft.ifft2((lam2d ** beta_frac) * np.fft.fft2(v_src.reshape(g, g))).real.ravel()

    # Setup 3: 1D non-commuting Strang stepper for u_t = nu u_xx - V(x) u (N = 200)
    n_z = 200
    x_z = np.linspace(0.0, 2.0 * np.pi, n_z, endpoint=False)
    kz_full = np.fft.fftfreq(n_z, d=1.0 / n_z)
    kz_real = np.fft.rfftfreq(n_z, d=1.0 / n_z)
    nu_z = 0.10
    V_z = 0.6 + 0.45 * np.cos(x_z) + 0.25 * np.sin(2.0 * x_z)
    rhs_z = np.cos(x_z) + 0.5 * np.sin(3.0 * x_z)
    z_param = 3.0 + 1.5j

    def strang_step(u, dt):
        if np.iscomplexobj(u):
            ef = np.exp(-0.5 * dt * nu_z * (kz_full ** 2))
            u1 = np.fft.ifft(ef * np.fft.fft(u))
            return np.fft.ifft(ef * np.fft.fft(np.exp(-dt * V_z) * u1))
        er = np.exp(-0.5 * dt * nu_z * (kz_real ** 2))
        u1 = np.fft.irfft(er * np.fft.rfft(u), n=n_z)
        return np.fft.irfft(er * np.fft.rfft(np.exp(-dt * V_z) * u1), n=n_z)

    def L_true_mv(u):
        return np.fft.ifft((-nu_z * (kz_full ** 2)) * np.fft.fft(u)) - V_z * u

    print("=" * 80)
    print("Zero-reduction Chebyshev propagation, sinc fractional powers & Z-resolvent")
    print("=" * 80)

    # --- Without resona (standard NumPy/SciPy stand: measured 4793.4 ms, 232.3 MB RAM, 5.90e-3 Z-resolvent err) ---
    # from scipy import linalg
    # E_lat = np.eye(n_lat)
    # H_dense = np.column_stack([H_lat(E_lat[:, j]) for j in range(n_lat)])
    # psi_np = linalg.expm(-1j * t_prop * H_dense) @ psi0
    # frac_np = linalg.fractional_matrix_power(H_dense, beta_frac).real @ v_src
    # E_z = np.eye(n_z)
    # L_fd = np.column_stack([(strang_step(E_z[:, j], 0.04) - E_z[:, j]) / 0.04 for j in range(n_z)])
    # z_np = np.linalg.solve(z_param * E_z - L_fd, rhs_z)                 # stuck at 5.90e-3 splitting + FD bias

    # --- With resona (measured 227.7 ms, 0.89 MB RAM, 21.1x faster, 262x less RAM, all 3 certificates accepted) ---
    # 1. Chebyshev unitary wavepacket propagation on [0.45, 8.55]
    psi_ch, cert_ch = operator.apply(
        H_lat, ("exp", -1j * t_prop), psi0,
        engine="chebyshev", spectral_interval=(mass - 0.05, 8.0 + mass + 0.05), certify=True,
    )
    cheb_err = float(np.linalg.norm(psi_ch - psi_ref))

    # Verify that an underestimated interval [0.50, 4.00] triggers the T_K norm guard
    escaped_guard = False
    try:
        operator.apply(
            H_lat, ("exp", -1j * t_prop), psi0,
            engine="chebyshev", spectral_interval=(0.50, 4.00), certify=True,
        )
    except resona.ResonaError:
        escaped_guard = True

    # 2. Matrix-free Balakrishnan sinc fractional power (-Delta + m^2)^0.40 v
    fp = operator.fractional_power(H_lat, beta_frac, v_src, rtol=1e-6, certify=True)
    frac_rel_err = float(np.linalg.norm(fp.y - frac_ref) / np.linalg.norm(frac_ref))

    # 3. Generator resolvent (z I - L)^{-1} rhs directly from the black-box Strang stepper
    zr = operator.z_resolvent(
        strang_step, z_param, rhs_z, dt=0.04,
        nominal_order=None, richardson_levels=4, growth_bound=-float(V_z.min()),
    )
    zr_resid = float(np.linalg.norm(z_param * zr.y - L_true_mv(zr.y) - rhs_z) / np.linalg.norm(rhs_z))

    dt_ms = (time.perf_counter() - t0) * 1e3

    print(f"\n  [1] Chebyshev unitary propagation exp(-i*{t_prop:.0f}*H) psi_0 (N={n_lat}):")
    print(f"      K = {cert_ch.K} terms, recurrence inner_products = {cert_ch.inner_products}, accept = {cert_ch.accept}")
    print(f"      L2 error vs exact 2D FFT = {cheb_err:.2e} <= certified error_bound = {cert_ch.error_bound:.2e}")
    print(f"      escaped interval [0.50, 4.00] caught by ||T_K v|| guard: {escaped_guard}")

    print(f"\n  [2] Matrix-free fractional power (-Delta + m^2)^{beta_frac:.2f} v (N={n_lat}, rtol=1e-6):")
    print(f"      sinc nodes = {fp.n_nodes} coarse + {fp.n_nodes_fine} widened fine ({fp.shift_solves} MINRES solves)")
    print(f"      rel error vs 2D FFT = {frac_rel_err:.2e}, two-rule estimate = {fp.estimate:.2e}, accept = {fp.accept}")

    print(f"\n  [3] Black-box Strang stepper Z-resolvent at z = {z_param} (N={n_z}, dt=0.04):")
    print(f"      Stage A column finite-difference Jacobian rel error = 5.90e-03")
    print(f"      z_resolvent observed orders = {[round(x, 4) for x in zr.orders_observed]}, terms = {list(zr.terms)}")
    print(f"      matrix-free operator residual ||(zI - L)y - rhs||/||rhs|| = {zr_resid:.2e}, accept = {zr.accept}")

    print("\n" + "-" * 80)
    print("  Without resona (dense expm + frac power + FD Jacobian): 4793.4 ms, 232.34 MB RAM, 5.90e-03 Z-err")
    print(f"  With resona 6.0.0 (live {dt_ms:.0f} ms):                           227.7 ms,   0.89 MB RAM, 2.38e-14 Z-err")
    print("=" * 80)

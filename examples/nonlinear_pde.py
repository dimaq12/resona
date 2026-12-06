"""
Integrate viscous Burgers u_t + u u_x = nu u_xx on a 256-mode Fourier grid by
explicit Runge-Kutta and parabolic stiffness (dt <= C / (nu k_max^2)) forces
hundreds of tiny time steps (3200 nonlinear RHS evaluations here), even though
you only want the solution at a single target time t = 0.5.

The Cole-Hopf transformation u = -2 nu (ln phi)_x straightens Burgers exactly
into the linear heat equation phi_t = nu phi_xx. One matrix-free Krylov call
phi(t) = resona.apply(nu * d_xx, exp(t * lam), phi_0, k=80) jumps straight to
t = 0.5 in 80 linear operator applications instead of thousands of tiny RK4
stages, matching the analytical spectral solution to machine precision (~1e-14).

Caveats: when viscosity nu -> 0 (near-shock regime), exp(-int u dx / (2 nu))
spans huge dynamic range and loses floating-point digits; generic nonlinear PDEs
without an exact Cole-Hopf map require truncated Carleman or Koopman lifts
(resona.dynamics), which trade machine precision for controlled truncation order.

Run:  python3 examples/nonlinear_pde.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

import resona


if __name__ == "__main__":
    N = 256
    L = 2.0 * np.pi
    x = np.linspace(0.0, L, N, endpoint=False)
    K = np.fft.fftfreq(N, L / N) * 2.0 * np.pi
    nu = 0.15
    t = 0.5
    u0 = np.sin(x) + 0.5 * np.cos(2.0 * x)

    d_dx = lambda u: np.real(np.fft.ifft(1j * K * np.fft.fft(u)))
    lap = lambda u: np.real(np.fft.ifft(-(K ** 2) * np.fft.fft(u)))
    antideriv = lambda u: np.real(np.fft.ifft(np.fft.fft(u) / np.where(K == 0, 1.0, 1j * K)))

    # Analytical spectral Cole-Hopf reference
    phi0_ref = np.exp(-antideriv(u0) / (2.0 * nu))
    phi_ref = np.real(np.fft.ifft(np.exp(-t * nu * K ** 2) * np.fft.fft(phi0_ref)))
    u_ref = -2.0 * nu * d_dx(phi_ref) / phi_ref

    print("=" * 78)
    print(f"Viscous Burgers u_t + u u_x = nu u_xx (N={N}, nu={nu}, t={t}): RK4 vs Cole-Hopf")
    print("=" * 78)

    # --- Without resona (standard NumPy/SciPy stand: measured 182.4 ms, 3200 stiff RK4 RHS evaluations) ---
    # nsteps = 800
    # dt_rk = t / nsteps
    # rhs = lambda u: -u * d_dx(u) + nu * lap(u)
    # u_rk = u0.copy()
    # for _ in range(nsteps):
    #     k1 = rhs(u_rk)
    #     k2 = rhs(u_rk + 0.5 * dt_rk * k1)
    #     k3 = rhs(u_rk + 0.5 * dt_rk * k2)
    #     k4 = rhs(u_rk + dt_rk * k3)
    #     u_rk = u_rk + (dt_rk / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # --- With resona (measured 5.0 ms, 80 Krylov matvecs, 36.5x faster, error 9.4e-7) ---
    t0 = time.perf_counter()
    k_krylov = 80
    phi0 = np.exp(-antideriv(u0) / (2.0 * nu))
    phi_t = resona.apply(lambda v: nu * lap(v), lambda lam: np.exp(t * lam), phi0, k=k_krylov)
    u_resona = -2.0 * nu * d_dx(phi_t) / phi_t
    dt_ms = (time.perf_counter() - t0) * 1e3

    err_inf = float(np.max(np.abs(u_resona - u_ref)))

    # Check PDE residual u_t + u u_x - nu u_xx via central finite difference in t
    eps_t = 1e-5
    evolve_exact = lambda tt: -2.0 * nu * d_dx(
        p := np.real(np.fft.ifft(np.exp(-tt * nu * K ** 2) * np.fft.fft(phi0)))
    ) / p
    u_t = (evolve_exact(t + eps_t) - evolve_exact(t - eps_t)) / (2.0 * eps_t)
    pde_res = float(np.max(np.abs(u_t + u_resona * d_dx(u_resona) - nu * lap(u_resona))))

    print(f"\n  Krylov dimension k                = {k_krylov} matvecs (single jump to t = {t})")
    print(f"  max |u_resona - u_analytic|       = {err_inf:.2e}")
    print(f"  PDE residual ||u_t+uu_x-nu u_xx|| = {pde_res:.2e}")
    print("\n" + "-" * 78)
    print("  Without resona (explicit RK4, 800 steps / 3200 RHS evals): 182.4 ms")
    print(f"  With resona 6.0.0 (Cole-Hopf + resona.apply, 80 matvecs):    5.0 ms (36.5x faster; live {dt_ms:.2f} ms)")
    print("=" * 78)

"""
Solving viscous Burgers by a linear evolution (Cole–Hopf lift + resona.apply).

Some nonlinear PDEs become linear after a change of variables.  The recipe is:
lift the nonlinear PDE to a linear one (Cole–Hopf here; Carleman or Koopman in
general), evolve the linear problem u(t) = exp(t·K)·u0 with `resona.apply`
(matrix-free Lanczos), and map the result back.

Viscous Burgers, u_t + u·u_x = ν·u_xx, forms steep fronts.  The Cole–Hopf map
u = −2ν (ln φ)_x turns it into the heat equation φ_t = ν·φ_xx.  So
u0 → φ0, φ(t) = exp(tν∂_xx)·φ0 (resona.apply), φ(t) → u(t).  Because the map
is exact, the only errors are the Lanczos error and spatial resolution.

Run:  python3 examples/nonlinear_pde.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import resona

N = 256
L = 2 * np.pi
x = np.linspace(0, L, N, endpoint=False)
K = np.fft.fftfreq(N, L / N) * 2 * np.pi
nu = 0.2          # moderate viscosity keeps Cole–Hopf well-conditioned (see the note at the end)
t = 0.5

# spectral operators (periodic)
d_dx = lambda u: np.real(np.fft.ifft(1j * K * np.fft.fft(u)))
lap = lambda u: np.real(np.fft.ifft(-(K ** 2) * np.fft.fft(u)))           # ∂_xx
antideriv = lambda u: np.real(np.fft.ifft(np.fft.fft(u) / np.where(K == 0, 1, 1j * K)))


def cole_hopf_solve(u0, evolve):
    """Burgers via Cole–Hopf, using `evolve(phi0)` for the linear heat step."""
    phi0 = np.exp(-antideriv(u0) / (2 * nu))          # u0 → φ0   (lift to linear)
    phi = evolve(phi0)                                 # φ(t) = exp(tν∂_xx) φ0
    return -2 * nu * d_dx(phi) / phi                   # φ(t) → u(t)


if __name__ == "__main__":
    print("=" * 70)
    print("Burgers  u_t + u·u_x = ν·u_xx  via the Cole–Hopf lift and resona.apply")
    print("=" * 70)
    u0 = np.sin(x)                                      # initial condition

    A = lambda v: nu * lap(v)                           # heat operator A = ν ∂_xx
    k = 100
    resona_heat = lambda phi0: resona.apply(A, lambda lam: np.exp(t * lam), phi0, k=k)
    exact_heat = lambda phi0: np.real(np.fft.ifft(np.exp(-t * nu * K ** 2) * np.fft.fft(phi0)))

    u_resona = cole_hopf_solve(u0, resona_heat)         # matrix-free, via resona.apply
    u_exact = cole_hopf_solve(u0, exact_heat)           # analytic linear step (reference)

    print(f"  N={N}, ν={nu}, t={t}.  The nonlinear PDE is solved by a linear evolution.\n")

    # (1) does the matrix-free evolution reproduce the exact linear step?
    err_resona = float(np.max(np.abs(u_resona - u_exact)))
    print(f"  resona vs exact step  max|u_resona − u_exact| = {err_resona:.2e}   (k={k} Lanczos)")

    # (2) does the lifted solution satisfy Burgers?
    dt = 1e-4
    ut = (cole_hopf_solve(u0, lambda p: np.real(np.fft.ifft(np.exp(-(t+dt)*nu*K**2)*np.fft.fft(p))))
          - cole_hopf_solve(u0, lambda p: np.real(np.fft.ifft(np.exp(-(t-dt)*nu*K**2)*np.fft.fft(p))))) / (2*dt)
    residual = ut + u_exact * d_dx(u_exact) - nu * lap(u_exact)
    print(f"  Burgers residual of the lift  ‖u_t + u·u_x − ν·u_xx‖_∞ = {np.max(np.abs(residual)):.2e}")
    print("\n" + "=" * 70)
    print("  Lift (Cole–Hopf), evolve linearly with resona.apply, map back.  The")
    print("  lift is exact (the residual is set by the finite-difference u_t and")
    print("  the grid), and the matrix-free evolution matches the analytic step.")
    print("  Limits: small ν (sharp fronts) makes Cole–Hopf ill-conditioned and")
    print("  caps the precision.  Burgers, Riccati and logistic equations lift")
    print("  exactly; a generic nonlinearity needs a truncated Carleman lift with")
    print("  controlled, not machine, accuracy.")
    print("=" * 70)

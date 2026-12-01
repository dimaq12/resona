"""
resona — matrix-free operator spectroscopy, free resolvent calculus, and
defect geometry.  Probe an operator, hear its spectrum.

Dense linear algebra forms a matrix and diagonalizes it, O(N³).  resona only
asks for the action v ↦ A·v and reconstructs the spectral measure μ_A from
O(k) matvecs per probe (stochastic Lanczos / Gauss quadrature) — the matrix
is never formed, eig is never called.

Why a Fourier analogy holds — stated precisely.  The Fourier/characteristic
transform turns convolution of INDEPENDENT random variables into addition of
cumulants.  For FREE operators (Voiculescu) the same role is played by the
R- and S-transforms: R_{A⊞B}(w) = R_A(w) + R_B(w) and S_{A⊠B}(w) = S_A(w)·S_B(w),
solved in practice by Biane–Pastur subordination — so A+B and A·B are read
without forming them.  Freeness is the hypothesis; `free.freeness_defect`
measures how far a pair is from it.

    import resona
    s = resona.of(matvec, N)       # PROBE   — ring the operator, read its modes
    s + t ; s @ t                  # COMPOSE — A+B, A·B  (never formed, never eig'd)
    s.trace(f) ; s.density(x) ; s.extreme() ; s.moment(p)   # READ
    s.boxplus(t) ; s.cauchy(z) ; s.r(w) ; s.s(w)   # free convolution & lifted coords
    s.flow(t, xs) ; s.shock_time(caustic=True)     # free heat flow; exact band merger
    s.effective_rank() ; s.condition()             # the cost and conditioning dials (Φ₁, κ)

    resona.apply(matvec, f, V)     # APPLY   — f(A)·v or a block f(A)·V
    resona.cloud(matvec, N)        # non-Hermitian Ritz CLOUD; .certify() keeps
                                   # the Ritz values whose residual is free-proved small
    resona.solve.rayleigh_polish   # PRECISION — spend effort only on the defect

Defect geometry: the discretization defect D_n = P_n − P_2n of a black-box
solver and the bottom row of an Arnoldi Hessenberg matrix are instruments —
`defect.defect_phase` reads complex dispersion λ_R + iλ_I, `Cloud.certify`
drops numerical-range ghosts at zero extra matvecs.  4.0 also adds
`cost.weyl_exponent` (Möbius-invariant), `cost.mp_rank`, `free.order_matrix`,
`lift.shadow_rom`, `lift.koopman(affine=True)` and `wkernel.hessian`.
"""
from .spectral import (Spectral, apply, quadform, local_spectrum, local_density,
                       from_measure, from_eigenbasis, synthesize, grad_trace)
from . import (wkernel, lift, beta, defect, free, subordination, cost, flow,
               solve, thermal, brown, cloud_flow)
from .cloud import cloud, Cloud

#: convenience: ``resona.of(matvec, N)`` == ``Spectral.of(matvec, N)``
of = Spectral.of

__version__ = "5.0.0"
__all__ = ["Spectral", "of", "apply", "quadform", "local_spectrum", "local_density",
           "from_measure", "from_eigenbasis", "synthesize", "grad_trace", "cloud",
           "Cloud", "wkernel", "lift", "beta", "defect", "free", "subordination",
           "cost", "flow", "solve", "thermal", "brown", "cloud_flow"]

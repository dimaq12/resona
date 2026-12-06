"""
resona.dynamics — the LIFT: make a nonlinear / composed map LINEAR in a lifted basis.

"A shock / nonlinearity is a SUM OF LINEARITIES."  Three concrete lifts:

• R-TRANSFORM  R(w) = G⁻¹(w) − 1/w   (G = Cauchy transform of the spectrum).
  It linearizes FREE ADDITION: R_{A⊞B} = R_A + R_B — the Cole–Hopf of free
  probability.  A spectral SHOCK (band edge) is smooth and additive in R.
• S-TRANSFORM  S(w)  linearizes FREE MULTIPLICATION: S_{A⊠B} = S_A · S_B
  (products of operators — e.g. deep-net weight products).
• CARLEMAN lift — for a polynomial vector field ẋ = Σ c_k xᵏ, the monomials
  z_j = xʲ evolve LINEARLY ż = M z (truncated): solve a nonlinear ODE by one
  matrix exponential exp(tM)·z0 (resona.apply).  Over a finite field GF(p) the
  same lift makes ANY logic function an EXACT linear polynomial (x^p ≡ x).

And one BRIDGE: `koopman` — data → operator (the data-driven Carleman): a
trajectory matrix becomes the ACTION of its own propagator, so the whole
library's spectral reads land on dynamics data.
"""
from __future__ import annotations

from typing import Callable, Sequence, Union

import numpy as np

from .._core.errors import ShapeError

__all__ = ["carleman_scalar", "conserved_charge", "carleman_gf", "koopman", "shadow_rom"]
_OLD_ALL = ["cauchy", "r_transform", "s_transform", "r_inverse", "s_inverse", "free_convolution",
           "carleman_scalar", "conserved_charge", "carleman_gf", "koopman", "shadow_rom"]

Spectrum = Union["object", tuple]
ArrayLike = Union[float, Sequence[float], np.ndarray]


def carleman_scalar(coeffs: ArrayLike, order: int) -> np.ndarray:
    """Carleman matrix M of the scalar polynomial ODE  ẋ = Σ_k coeffs[k]·xᵏ.

    Basis z = (x⁰, x¹, …, x^order) — index j IS the exponent (an (order+1)²
    matrix).  The CONSTANT coordinate z_0 = 1 is carried so the constant term
    c_0·x⁰ of the field is not lost:  ż_0 = 0 (row 0 is zero) and for j ≥ 1
        ż_j = j·xʲ⁻¹·ẋ = j·Σ_k c_k x^{j-1+k} = Σ_k c_k·j·z_{j-1+k}
    (truncated at `order`).  Evolve x(t) by  exp(tM)·z0  (resona.apply,
    hermitian=False) with z0 = (x⁰, …, x^order), reading **x = z_1** (index 1).

    The earlier basis (x¹…x^order) dropped c_0 (col 0 fell under a `1≤col`
    guard), so ż_1 silently lost its constant term; the augmented basis fixes it.

    The truncation is exact only as the order →∞; in practice use it as a small-
    STEP integrator — re-lift z0 = (x^j) from the current x each step dt and take
    exp(dt·M)·z0.  Re-lifting keeps the high modes tiny, so a bounded solution
    (logistic, Riccati, Bernoulli) tracks the exact trajectory to machine
    precision (a Carleman/ETD scheme).
    """
    c = np.asarray(coeffs, float)
    M = np.zeros((order + 1, order + 1))
    for j in range(1, order + 1):                           # row z_j (index j = exponent)
        for k, ck in enumerate(c):
            col = j - 1 + k                                 # z_{j-1+k}, index = exponent
            if 0 <= col <= order and ck != 0.0:
                M[j, col] += ck * j
    return M


def conserved_charge(H: np.ndarray, basis: Sequence[np.ndarray],
                     tol: float = 1e-7) -> tuple:
    """BLIND search for (quasi-)conserved charges: over the span of candidate
    operators {O_a}, find the Q that most nearly commutes with H.

    The constructive side of the lift principle (a lift exists ⟺ enough
    conserved charges ⟺ integrability): the commutator-Gram eigenproblem
        G_ab = Tr([H,O_a]†[H,O_b]),   S_ab = Tr(O_a† O_b),
        G c = μ S c
    has its near-zero eigenvalues exactly at the conserved charges — found with
    NO prior knowledge of what they are.  For an integrable H the search FINDS
    the charges (energy, total spin, free-fermion bilinears…); for a chaotic H
    it reports none beyond H itself.

    H     : dense/sparse square matrix (the Hamiltonian).
    basis : list of candidate operators {O_a} (e.g. k-local Pauli strings).
    Returns (charges, comm_norms): charges[j] = Σ_a c_a O_a (matrices, unit
    Frobenius norm) sorted by comm_norms[j] = ‖[H,Q_j]‖/‖Q_j‖ ascending;
    comm_norms[j] < tol marks a genuine conserved charge.

    Note: needs the user-supplied basis and forms the commutators —
    O(|basis|·dim²) memory/time; resolve symmetry sectors for spectral use.
    """
    H = np.asarray(H)
    B = [np.asarray(O) for O in basis]
    C = np.stack([(H @ O - O @ H).ravel() for O in B])      # rows = [H, O_a]
    M = np.stack([O.ravel() for O in B])
    G = (C.conj() @ C.T)                                    # Tr([H,O_a]†[H,O_b])
    S = (M.conj() @ M.T)                                    # Tr(O_a†O_b)
    G = (G + G.conj().T) / 2; S = (S + S.conj().T) / 2
    L = np.linalg.cholesky(S + 1e-12 * np.eye(len(B)))   # G u = μ S u  →  L⁻¹ G L⁻ᴴ y = μ y
    Li = np.linalg.inv(L)
    mu, Y = np.linalg.eigh(Li @ G @ Li.conj().T)
    U = Li.conj().T @ Y
    comm_norms = np.sqrt(np.clip(mu.real, 0.0, None))       # ‖[H,Q]‖/‖Q‖ per optimal Q
    charges = []
    for j in range(len(B)):
        Q = sum(U[a, j] * B[a] for a in range(len(B)))
        n = np.linalg.norm(Q)
        charges.append(Q / n if n > 0 else Q)
    return charges, comm_norms


def _gf_solve(V, y, p):
    """Solve V x = y over GF(p) (p prime) by vectorized Gauss–Jordan (~20× the
    pure-Python loop; the O(M³) work stays in numpy, only the M-pivot loop is Python)."""
    M = len(y)
    A = np.concatenate([np.asarray(V, np.int64) % p,
                        (np.asarray(y, np.int64) % p).reshape(-1, 1)], axis=1)
    for c in range(M):
        nz = np.nonzero(A[c:, c] % p)[0]
        if nz.size == 0:
            continue
        pr = c + nz[0]
        if pr != c:
            A[[c, pr]] = A[[pr, c]]
        A[c] = (A[c] * pow(int(A[c, c] % p), -1, p)) % p
        m = (A[:, c] % p) != 0; m[c] = False
        if m.any():
            A[m] = (A[m] - np.outer(A[m, c], A[c])) % p
    return A[:, -1] % p


def carleman_gf(p: int, n: int, func: Callable) -> tuple:
    """Exact GF(p) Carleman lift of ANY logic map f:{0..p-1}ⁿ→{0..p-1}.

    Since x^p ≡ x (mod p), the monomial basis has exponents in {0..p-1}ⁿ; the
    function becomes an EXACT linear combination f(x) = c·φ(x) over GF(p).
    Returns (coeffs, evaluate) where evaluate(x) reproduces f on every input.
    (The Vandermonde build + solve are numpy-vectorized — pure-Python would be
    ~20× slower; for n beyond ~10 a numba/C++ kernel is a further ~1.7×, rarely
    worth the build — the O(pⁿ·³) work dominates regardless of language.)
    """
    from itertools import product
    exps = np.array(list(product(range(p), repeat=n)), dtype=np.int64)   # (M, n)
    V = np.ones((len(exps), len(exps)), np.int64)                        # V[i,j]=∏ pt_i^e_j
    for d in range(n):
        V = (V * (exps[:, d][:, None] ** exps[:, d][None, :])) % p
    y = np.array([func(tuple(int(v) for v in pt)) for pt in exps], np.int64)
    coeffs = _gf_solve(V, y, p)

    def evaluate(x):
        x = np.asarray(x)
        return int(np.sum(coeffs * np.prod(x[None, :] ** exps, axis=1)) % p)
    return coeffs, evaluate


def koopman(snapshots: np.ndarray, rank: int | None = None,
            rtol: float = 1e-10, affine: bool = False) -> tuple:
    """DATA → OPERATOR: the action of the Koopman/DMD propagator, never formed.

    `snapshots`: (n_features, n_times) trajectory matrix of a dynamical
    system.  One thin SVD of X₀ = snapshots[:, :-1] gives the least-squares
    propagator  K = X₁ X₀⁺  in its rank-r POD basis:  K̃ = UᵀX₁ V Σ⁻¹  (r×r).
    Returns (matvec, rmatvec, r) — the action of K̃ and K̃* on R^r (C^r for
    complex snapshots, e.g. I/Q or wavefunction data) — so the
    WHOLE library falls onto data: `cloud(matvec, r)` reads the dynamics'
    frequencies/damping, `cost.is_extractable` grades it, etc.

    THE LIFT VIEW: for nonlinear dynamics, feed lifted observables (delay
    stacks, monomials) as rows — Koopman is the data-driven Carleman.

    affine=True: the AFFINE model x_{t+1} = K x_t + c (a fixed point x* ≠ 0,
    e.g. gradient descent toward w*, a shifted oscillator).  The propagator
    is fitted on the INCREMENTS ΔX_t = X_{t+1} − X_t, where the unknown
    offset cancels exactly (ΔX_{t+1} = K ΔX_t), and a fourth value is
    returned: predict(steps) — the state `steps` after the LAST snapshot,
        x_{T+s} = x_T + U Σ_{j=1..s} K̃ʲ (Uᵀ ΔX_{T−1})
    (steps=np.inf → the fixed point x* = x_T + U K̃(I−K̃)⁻¹ Uᵀ ΔX_{T−1}).

    Notes: the rank cutoff (singular values below rtol·σ₁ dropped) is
    REPORTED via r — a hard low-rank truncation, not a free lunch; short or
    noisy data make K̃ a least-squares fit, not the true propagator; continuous
    frequencies follow as log(λ)/Δt with the usual aliasing caveats.
    """
    X = np.asarray(snapshots)
    if not np.issubdtype(X.dtype, np.inexact):
        X = X.astype(float)                    # complex data keeps its phase
    xlast = X[:, -1]
    if affine:
        if X.shape[1] < 3:
            raise ShapeError("koopman(affine=True) needs ≥ 3 snapshots")
        X = np.diff(X, axis=1)                 # increments: the offset cancels
    X0, X1 = X[:, :-1], X[:, 1:]
    U, sv, Vt = np.linalg.svd(X0, full_matrices=False)
    r = int(np.sum(sv > rtol * sv[0]))
    if rank is not None:
        r = min(r, int(rank))
    U, sv, Vt = U[:, :r], sv[:r], Vt[:r]
    M = U.conj().T @ X1 @ Vt.conj().T / sv[None, :]   # r×r reduced propagator
    mv = lambda v: M @ v                       # (formed: r is DATA-rank, tiny)
    rmv = lambda v: M.conj().T @ v
    if not affine:
        return mv, rmv, r
    d_last = U.conj().T @ X[:, -1]             # last increment, reduced

    def predict(steps):
        if np.isinf(steps):
            return xlast + U @ np.linalg.solve(np.eye(r) - M, M @ d_last)
        acc = np.zeros(r, M.dtype if np.iscomplexobj(M) else float)
        d = d_last
        for _ in range(int(steps)):
            d = M @ d
            acc = acc + d
        return xlast + U @ acc
    return mv, rmv, r, predict


def shadow_rom(snapshots: np.ndarray, rank: int = 2) -> tuple:
    """Modulus–phase ("shadow") reduced-order model of a space–time field —
    the lift in which TRANSLATION is linear.

    Plain POD of a travelling profile u(x − ct) needs many modes (the
    Kolmogorov n-width barrier: a shift rotates every Fourier phase).  In
    Fourier modulus–phase coordinates the same motion is trivial:
        A(k,t) = |û(k,t)|            — invariant under translation (rank 1),
        Φ(k,t) = unwrap_t arg û(k,t) = φ₀(k) − k·c·t   (rank 2, LINEAR in t).
    Each is truncated to `rank` by its own SVD and the field rebuilt as
    ifft(A_r · e^{iΦ_r}).

    snapshots : (n_space, n_times), real or complex, on a periodic grid.
    Returns (reconstruction, predict_at): the rank-r field on the sampled
    times, and predict_at(t) for fractional/future time indices (Φ's time
    modes extended by their least-squares LINEAR trend, A's held at the
    nearest sample — exact for pure translation).

    Notes: the lift is made for transport (fronts, solitons, waves of
    slowly varying shape).  The time-unwrap of the phase needs |k·c·Δt| < π
    per step for every mode carrying energy; modes with near-zero modulus
    carry meaningless phase — Φ is truncated in the modulus-weighted norm so
    they cannot steer the basis.  For
    genuinely diffusive / mixing fields plain POD (`koopman`) is the right
    basis.
    """
    U0 = np.asarray(snapshots)
    if U0.ndim != 2:
        raise ShapeError("shadow_rom expects a (n_space, n_times) array")
    real = not np.iscomplexobj(U0)
    n_x, n_t = U0.shape
    r = max(1, min(int(rank), n_t))
    F = np.fft.rfft(U0, axis=0) if real else np.fft.fft(U0, axis=0)
    amp = np.abs(F)
    phase = np.unwrap(np.angle(F), axis=1)

    def trunc(Mx, wk=None):
        Uu, sv, Vt = np.linalg.svd(Mx if wk is None else wk[:, None] * Mx,
                                   full_matrices=False)
        Uu = Uu[:, :r] * sv[:r]
        return (Uu if wk is None else Uu / wk[:, None]), Vt[:r]
    Ua, Va = trunc(amp)
    # the phase of a near-empty mode is noise (and unwraps to huge values):
    # truncate Φ in the modulus-WEIGHTED norm so it cannot steer the basis
    wk = amp.mean(axis=1)
    wk = wk / max(wk.max(), 1e-300) + 1e-12
    Up, Vp = trunc(phase, wk)
    inv = (lambda G: np.fft.irfft(G, n=n_x, axis=0)) if real else \
          (lambda G: np.fft.ifft(G, axis=0))
    rebuild = lambda va, vp: inv(np.maximum(Ua @ va, 0.0) * np.exp(1j * (Up @ vp)))
    rec = rebuild(Va, Vp)
    tg = np.arange(n_t, dtype=float)
    trend = np.polyfit(tg, Vp.T, 1) if n_t > 1 else np.vstack([np.zeros(r), Vp[:, 0]])

    def predict_at(t_query):
        tq = np.atleast_1d(np.asarray(t_query, float))
        va = np.vstack([np.interp(tq, tg, Va[j]) for j in range(r)])
        vp = trend[0][:, None] * tq[None, :] + trend[1][:, None]
        inside = (tq >= 0) & (tq <= n_t - 1)
        for j in range(r):
            vp[j, inside] = np.interp(tq[inside], tg, Vp[j])
        out = rebuild(va, vp)
        return out[:, 0] if np.ndim(t_query) == 0 else out
    return rec, predict_at

"""A-posteriori Krylov certificate of a Hermitian spectral read.

Two independent statements are made about a stochastic Lanczos read:

1. Frobenius–Paige: one Lanczos run with its basis kept (full two-pass
   Gram–Schmidt reorthogonalisation) is checked against the Lanczos relation
   A V_m = V_m T_m + β_m v_{m+1} e_mᵀ + F_m.  Paige's analysis bounds the
   rounding term by ‖F_m‖_F ≤ c·m·u·‖A‖; ‖F_m‖_F/‖T_m‖₂ and ‖VᴴV − I‖_F are
   measured, not assumed.  A matvec that is not a fixed linear map (state,
   drift, a mutated closure) breaks the relation and is caught here.

2. Hidden spike: every Ritz hull can miss an eigenvalue whose probe weight is
   tiny.  By the Kaniel–Paige–Saad bound, an eigenvalue at distance δ beyond
   the hull of spread S, seen by a probe with weight w after m Lanczos steps,
   would have pulled the extreme Ritz value out unless
   w ≤ (1 + γ)/(γ·T²_{m−1}(1 + 2γ)), γ = δ/S.  A Gaussian probe puts weight
   χ²/N on a fixed direction, so the chance that every probe misses such an
   eigenvalue is Π_i P(χ² ≤ N·w_i).  The alert is raised when that chance
   exceeds 10⁻³ for δ = 0.01·S — the read cannot exclude an outlier 1 % of
   the spread outside its hull.  Exact breakdown (an invariant subspace)
   closes a probe.

All thresholds are relative to the operator scale and the working
precision; no absolute cut-off enters.
"""
from __future__ import annotations

import math

import numpy as np

from .._core._backend import _dtype_of, _probe_operator, _safe_host_norm, _to
from .._core._cgs2 import cgs2
from .._core._lanczos import _BREAKDOWN
from .._core.records import KrylovCert

__all__ = ["krylov_certificate", "hidden_spike_probability"]

#: δ/S of the outlier the hidden-spike alert must be able to exclude, and the miss probability allowed
SPIKE_GAP = 0.01
SPIKE_ALPHA = 1e-3


def _log_cheb_sq(order, x):
    """log T_order(x)² for x ≥ 1 (overflow-free)."""
    if order <= 0:
        return 0.0
    L = order * math.acosh(x)
    # cosh L = e^L (1 + e^{−2L}) / 2
    return 2.0 * (L + math.log1p(math.exp(-2.0 * L)) - math.log(2.0))


def hidden_spike_probability(lengths, closed, N, gamma=SPIKE_GAP, complex_probes=False):
    """Probability that every probe misses an eigenvalue at γ·spread beyond the
    Ritz hull under i.i.d. Gaussian probes independent of the operator.
    ``lengths``: Krylov depth of each probe; ``closed``: per probe, True on exact
    breakdown.  Note: breakdown only closes the full ambient space deterministically
    when ``m >= N``; an early breakdown at ``m < N`` only spans an m-dimensional
    invariant subspace and misses an orthogonal direction iff the initial probe
    component fell below ``_BREAKDOWN``."""
    p_all = 1.0
    for m, done in zip(lengths, closed):
        m_i = int(m)
        if done or m_i >= int(N):
            return 0.0
        lt = _log_cheb_sq(m_i - 1, 1.0 + 2.0 * gamma)
        logw = math.log1p(gamma) - math.log(gamma) - lt
        w = 1.0 if logw >= 0.0 else math.exp(logw)
        x = N * w
        p = -math.expm1(-x) if complex_probes else math.erf(math.sqrt(0.5 * x))
        p_all *= min(1.0, p)
    return p_all


def _paige_run(matvec, N, m, seed, is_c, xp, ref):
    """One Lanczos run with its basis kept: (alpha, beta, R_F/‖T‖, orth loss, breakdown, matvecs).

    The run happens where the operator lives: the basis V (N, m+1), the two-pass
    Gram–Schmidt reorthogonalisation and the residual accumulation stay on the
    matvec's device, and only scalars (α, β, ‖r_j‖) and the final (k+1)×(k+1)
    Gram matrix cross to the host.  The Lanczos residual is summed column by
    column, ‖R‖_F² = Σ_j ‖r_j‖², so no second (N, m) array of the images is
    held — one basis is the whole footprint.
    """
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(N)
    if is_c:
        v = v + 1j * rng.standard_normal(N)
    run = _paige_host if xp is None else _paige_device
    return run(matvec, N, m, v, is_c, xp, ref)


def _paige_tail(al, be, rnorms, gram, breakdown, used):
    """The host-side close of a Paige run: T, ‖R‖_F/‖T‖₂ and ‖VᴴV − I‖_F."""
    k = len(al)
    T = np.diag(al) + np.diag(be[:k - 1], 1) + np.diag(be[:k - 1], -1)
    tnorm = float(np.max(np.abs(np.linalg.eigvalsh(T)))) if k else 0.0
    res = (_safe_host_norm(np.asarray(rnorms, dtype=float)) / tnorm) if (tnorm > 0 and rnorms) else 0.0
    orth = float(np.linalg.norm(gram - np.eye(gram.shape[0])))
    return np.array(al), np.array(be[:k - 1]), res, orth, breakdown, used


def _paige_host(matvec, N, m, v, is_c, xp, ref):
    """`_paige_run` on the numpy path (the host arithmetic is untouched)."""
    dt = complex if is_c else float
    V = np.zeros((N, m + 1), dt)
    al, be, rnorms = [], [], []
    smax, breakdown, used = 0.0, False, 0
    q = v / np.linalg.norm(v)
    V[:, 0] = q
    for j in range(m):
        w = np.asarray(matvec(q)).reshape(-1)
        if not is_c:
            w = w.real if np.iscomplexobj(w) and not np.any(w.imag) else w
        w = w.astype(dt, copy=False)
        used += 1
        a = float(np.real(np.vdot(q, w)))
        al.append(a)
        u = w - a * q - (be[-1] * V[:, j - 1] if j else 0.0)
        r, _ = cgs2(V[:, :j + 1], u)
        b = _safe_host_norm(r)
        smax = max(smax, abs(a) + b)
        be.append(b)
        if b <= _BREAKDOWN * smax:                   # the column of R is u itself
            breakdown = True
            rnorms.append(_safe_host_norm(u))
            break
        rnorms.append(_safe_host_norm(u - r))        # r_j = u_j − β_j v_{j+1}
        V[:, j + 1] = r / b
        q = V[:, j + 1]
    kk = len(al) if breakdown else len(al) + 1
    Vk = V[:, :kk]
    return _paige_tail(al, be, rnorms, Vk.conj().T @ Vk, breakdown, used)


def _paige_device(matvec, N, m, v, is_c, xp, ref):
    """`_paige_run` with the basis and the reorthogonalisation on ref's device:
    zero host crossings of any length-N vector."""
    V = xp.zeros((m + 1, N), like=ref)               # rows: the device basis
    al, be, rnorms = [], [], []
    smax, breakdown, used = 0.0, False, 0
    v = _to(v, ref)
    q = v / xp.norm(v)
    V[0, :] = q
    for j in range(m):
        w = matvec(q)
        used += 1
        a = xp.rdot(q, w)
        al.append(a)
        u = w - a * q
        if j:
            u = u - be[-1] * V[j - 1, :]
        Vj = V[:j + 1, :]
        r = u - Vj.T @ (xp.conj(Vj) @ u)             # two-pass classical
        r = r - Vj.T @ (xp.conj(Vj) @ r)             # Gram–Schmidt, on-device
        b = xp.norm(r)
        smax = max(smax, abs(a) + b)
        be.append(b)
        if b <= _BREAKDOWN * smax:
            breakdown = True
            rnorms.append(xp.norm(u))
            break
        rnorms.append(xp.norm(u - r))
        V[j + 1, :] = r / b
        q = V[j + 1, :]
    kk = len(al) if breakdown else len(al) + 1
    Vk = V[:kk, :]
    gram = xp.host(xp.conj(Vk) @ Vk.T)               # the only array to the host
    return _paige_tail(al, be, rnorms, np.asarray(gram), breakdown, used)


def krylov_certificate(spec, krylov_dim=None, seed=0, extra_matvecs=0):
    """The ``KrylovCert`` of a ``HermitianSpectrum`` that carries its matvec."""
    matvec, N = spec.matvec, int(spec.N)
    tri = spec._tridiags
    lengths = [len(t[0]) for t in tri] if tri else []
    k = int(krylov_dim) if krylov_dim is not None else (max(lengths) if lengths else 48)
    m = max(1, min(k, N))
    is_c, xp, ref = _probe_operator(matvec, N)
    al, be, res, orth, breakdown, used = _paige_run(matvec, N, m, seed + 7919, is_c, xp, ref)
    dt = _dtype_of(ref) if xp is not None else (np.complex128 if is_c else np.float64)
    eps = float(np.finfo(np.result_type(dt, np.float32)).eps)
    kk = len(al)
    tau_res = 4.0 * (kk + 2) * math.sqrt(N) * eps
    tau_orth = 4.0 * (kk + 2) * eps * math.sqrt(kk + 1)
    if lengths:
        closed = [L < min(k, N) or L >= N for L in lengths]
        harvest_mv = int(sum(lengths))
    else:
        lengths, closed, harvest_mv = [kk], [breakdown or kk >= N], 0
    p_miss = hidden_spike_probability(lengths, closed, N, complex_probes=is_c)
    nodes = np.asarray(spec.nodes)
    weights = np.asarray(spec.weights)
    mass_ok = bool(weights.size > 0 and abs(float(np.sum(weights)) - 1.0) <= 1e-9)
    spread = float(nodes.max() - nodes.min()) if nodes.size else 0.0
    alert = bool(spread > 0.0 and p_miss > SPIKE_ALPHA)
    exact_mom = getattr(spec, "_exact_moments", None)
    if exact_mom is not None and nodes.size > 0:
        # Bhatia–Davis / trace envelope check: if all eigenvalues of Hermitian A
        # truly lie in [a, b], then N*a <= Tr(A) <= N*b and ||A||_F^2 <= (a + b)*Tr(A) - N*a*b.
        # Deterministically catches any hidden spike orthogonal to every probe (e.g. I + c q q^T).
        tr1, fro = exact_mom
        a_lo, b_hi = float(nodes.min()), float(nodes.max())
        scale_m = max(abs(a_lo), abs(b_hi), fro / math.sqrt(max(N, 1)))
        if scale_m > 0.0 and math.isfinite(scale_m):
            # Divide by scale_m first so extreme scales (1e+-200) never underflow or overflow fro^2
            tr_s = tr1 / scale_m
            fro_s = fro / scale_m
            tol_s = 128.0 * eps * math.sqrt(N)
            a_s = (a_lo / scale_m) - tol_s
            b_s = (b_hi / scale_m) + tol_s
            if tr_s < N * a_s or tr_s > N * b_s:
                alert = True
            elif fro_s * fro_s > (a_s + b_s) * tr_s - N * a_s * b_s + 4.0 * tol_s * N:
                alert = True
    certified = bool(mass_ok and res <= tau_res and orth <= tau_orth and not alert)
    return KrylovCert(krylov_dim=int(k), n_matvecs=int(harvest_mv + used + 1 + int(extra_matvecs)),
                      residual_bound=float(res), orthogonality_loss=float(orth), breakdown=bool(breakdown),
                      hidden_spike_alert=alert, certified=certified)

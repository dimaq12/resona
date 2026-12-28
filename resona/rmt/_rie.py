"""
resona.rmt — free probability: free cumulants, freeness, cross-moments.

The canonical coordinates of the response algebra are the FREE cumulants κ_n
(Voiculescu / Speicher).  They linearize composition: κ_n(A⊞B) = κ_n(A) + κ_n(B),
the moment↔cumulant map running over NON-CROSSING partitions (the 2κ₂² vs the
classical 3κ₂² is exactly the free-vs-classical signature).

WHY FREE PROBABILITY IS EVERYWHERE — the free CLT: summing K free copies
(normalized) kills every cumulant beyond the second, κ_{n>2} → 0, so the
spectrum flows to the SEMICIRCLE — the free Gaussian, the universal
attractor.  Every random/disordered/generic system is asymptotically free at
scale; that is why ⊞ keeps appearing.  (Verified: theory/free_clt.py —
κ₄ ∝ 1/K measured.)

FREENESS — the exact condition under which the response composes — is the
vanishing of MIXED cumulants, equivalently of alternating CENTERED moments
τ(Å B̊ Å B̊ …) with Å = A − τ(A).  Their magnitude is the freeness DEFECT: ≈0
(O(1/√N)) for a free pair, O(1) otherwise.  And the CROSS-moments τ(AB…) are the
orientation information the spectrum alone discards (Horn's obstruction).
"""
from __future__ import annotations

from .._core.errors import DomainError, InvalidArgument, NonFiniteInput, ShapeError

import math
import warnings
from typing import Callable, Mapping, Sequence

import numpy as np

__all__ = ["rie_clean", "rie_clean_additive"]
_OLD_ALL = ["free_cumulants", "moments_from_cumulants", "freeness_defect", "cross_moment",
           "order_matrix", "rie_clean", "rie_clean_additive"]


from .._core._backend import _ACCEL
from .._core._stieltjes import _stieltjes_at

def _stieltjes_re_im(x: np.ndarray, eta_r: float):
    """Overflow/underflow-safe (re_ker, im_ker) of 1 / ((x_i − x_j) − i·eta_r)."""
    diff = x[:, None] - x[None, :]
    h = np.hypot(diff, eta_r)
    nz = diff != 0.0
    h_nz = np.where(nz, h, 1.0)
    with np.errstate(divide="ignore", over="ignore"):
        re_ker = np.where(nz, (diff / h_nz) / h_nz, 0.0)
        pos_h = h > 0.0
        h_pos = np.where(pos_h, h, 1.0)
        im_ker = np.where(pos_h, (eta_r / h_pos) / h_pos, np.inf)
    return re_ker, im_ker


def _rie_shrink(lam, q, eta, loo):
    """ξ_i = λ_i / |1 − q + q·λ_i·G(λ_i − iη)|² for a spectrum without
    structural zeros (the leave-one-out or the plain Stieltjes transform).
    Also returns the per-atom neighbour-density weight w ∈ [0, 1] (loo) or
    ones (plain)."""
    n = len(lam)
    med = float(np.median(np.abs(lam)))
    top = float(np.abs(lam).max()) if n else 0.0
    scale = med if (med > 0.0 and top <= 1e140 * med) else (top or 1.0)
    eta_r = (1.0 / math.sqrt(n)) if eta is None else (eta / scale)
    x = lam / scale
    if 1e-140 < eta_r < 1e140 and (top == 0.0 or 1e-140 < top < 1e140):
        D = x[:, None] - 1j * eta_r - x[None, :]
        if loo:
            np.fill_diagonal(D, np.inf)
            g_loo = (1.0 / D).sum(axis=1) / max(n - 1, 1)
            w = g_loo.imag ** 2 / (g_loo.imag ** 2 + 0.25)
            g = ((n - 1) * g_loo + w * (1j / eta_r)) / ((n - 1) + w)
        else:
            w = np.ones(n)
            g = (1.0 / D).mean(axis=1)
        denom_sq = np.abs(1.0 - q + q * x * g) ** 2
        if np.any(denom_sq == 0.0) or np.any(np.isnan(denom_sq)):
            raise DomainError("rie_clean: singular RIE denominator (zero eigenvalue at q = 1)")
        return lam / denom_sq, w
    re_ker, im_ker = _stieltjes_re_im(x, eta_r)
    if loo:
        np.fill_diagonal(re_ker, 0.0)
        np.fill_diagonal(im_ker, 0.0)
        denom_n = max(n - 1, 1)
        re_loo = re_ker.sum(axis=1) / denom_n
        im_loo = im_ker.sum(axis=1) / denom_n
        big_im = np.abs(im_loo) > 1e8
        im_safe = np.where(big_im, 1.0, im_loo)
        im2 = im_safe * im_safe
        w = np.where(big_im, 1.0, im2 / (im2 + 0.25))
        re_g = ((n - 1) * re_loo) / ((n - 1) + w)
        with np.errstate(divide="ignore", over="ignore"):
            self_im = np.where(w > 0.0, w / eta_r, 0.0)
            im_g = ((n - 1) * im_loo + self_im) / ((n - 1) + w)
    else:
        w = np.ones(n)
        re_g = re_ker.mean(axis=1)
        im_g = im_ker.mean(axis=1)
    nz_x = x != 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        re_D = (1.0 - q) + np.where(nz_x, q * x * re_g, 0.0)
        im_D = np.where(nz_x, q * x * im_g, 0.0)
    d = np.hypot(re_D, im_D)
    if np.any(d == 0.0) or np.any(np.isnan(d)):
        raise DomainError("rie_clean: singular RIE denominator (zero eigenvalue at q = 1)")
    with np.errstate(over="ignore"):
        xi = (lam / d) / d
    return xi, w


def _fit_trace(xi, target, cap, w, uniform=False):
    """Rescale ξ_i → ξ_i·(1 + t·w_i) with t solving Σ ξ = target in closed
    form.  Entries the step would push above ``cap`` or below 0 are pinned
    there (their weight set to 0) and t is re-solved on the rest, until no new
    entry is pinned — every round pins at least one more entry, so at most
    len(xi) + 1 rounds.  With w ≡ 1 this is a plain proportional rescaling;
    with the leave-one-out density weight w the correction lands on the bulk
    and leaves isolated spikes untouched.  If the weighted entries alone
    cannot absorb the correction, a proportional pass (w ≡ 1, always feasible
    for 0 < target ≤ n·cap) completes it."""
    xi = xi.copy()
    w = np.asarray(w, float).copy()
    for _ in range(len(xi) + 1):
        den = float(w @ xi)
        if den <= 0.0:
            break
        t = (target - float(xi.sum())) / den
        raw = xi * (1.0 + t * w)
        over, under = raw > cap, raw < 0.0
        if not (over.any() or under.any()):
            xi = raw
            break
        xi[over], xi[under] = cap, 0.0                  # pin, then re-solve t on the rest
        w[over | under] = 0.0
    if not np.isclose(xi.sum(), target, rtol=1e-13, atol=0.0) and not uniform:
        return _fit_trace(xi, target, cap, np.ones(len(xi)), uniform=True)
    return xi


def rie_clean(eigenvalues: Sequence[float], q: float, eta: float | None = None,
              loo: bool = True, preserve_trace: bool = True) -> np.ndarray:
    """FREE DECONVOLUTION of a sample covariance: the rotationally-invariant
    estimator (Ledoit–Péché / Bun–Bouchaud–Potters).

    A sample covariance E (N assets, T observations, q = N/T) is the TRUE
    covariance ⊠-multiplied by Marchenko–Pastur noise.  The RIE inverts that
    free multiplication at the eigenvalue level:

        ξ_i = λ_i / |1 − q + q·λ_i·G_E(λ_i − iη)|² ,

    keeping E's eigenvectors.

    loo=True (default since 4.0): G_E is evaluated in bulk units (λ / median|λ|,
    η = N^{-1/2} there — exactly scale-covariant, ξ(c·λ) = c·ξ(λ)) as the
    LEAVE-ONE-OUT Stieltjes transform, with the atom's own smoothing term
    i/η re-admitted only in proportion to the local neighbour density,
    w = (Im G_loo)² / ((Im G_loo)² + ¼): an isolated spike (Im G_loo → 0)
    no longer annihilates itself, while inside the bulk the η-smoothing is
    kept.  Measured on 84 spiked / unspiked Wisharts (N = 50…400, q = 0.2…0.9,
    heterogeneous bulk): mean Frobenius to the oracle 62.0 → 6.2, bulk error
    below the 3.x estimator in 77/84; the 3×3 array case of GitHub #2
    [83.6, 257.6, 55675.3], q = 1/12 keeps its spike (55675 → 55647) instead
    of returning 0.008.  (The ¼ was set on one benchmark — then held out.)
    loo=False: the 3.x estimator (η = N^{-1/2}, self-term included) — kept
    for reproducibility; it crushes spikes ≫ √N/q in bulk units.  Since 5.2.1
    the default η is taken in the same bulk units (λ / median|λ|) as for
    loo=True, so this estimator is scale-covariant too, ξ(c·λ) = c·ξ(λ);
    before, η = N^{-1/2} was subtracted from λ in its own physical units.

    preserve_trace=True (default since 5.2): for a full-rank PSD spectrum the
    cleaned values are rescaled so that Σ ξ_i = Σ λ_i.  This is an identity of
    the oracle, Σ_i u_iᵀ C u_i = Tr C, and E[Tr E] = Tr C, whereas the
    shrinkage formula alone inflates the trace (measured +5…+8 % at
    q = 0.5, +16…+20 % at q ≈ 0.86 with loo=True).  With loo=True the
    correction is weighted by the neighbour density w above, so it lands on
    the bulk (where the inflation arises) and leaves isolated spikes intact;
    measured on 56 heterogeneous Wisharts (N = 50…400, q = 0.2…0.97, with and
    without spikes) the mean Frobenius distance to the oracle drops
    6.94 → 4.65 and is lower in every configuration.  With loo=False the
    rescaling is proportional.  Values pinned at max λ stay there, so the
    clipping to [0, max λ] is kept.
    preserve_trace=False reproduces the 5.1 values bit for bit.

    q > 1 (N > T): E has N − T structural zeros, which stay exactly zero.  The
    zero atoms are taken in G_E exactly (no η-smoothing): with r positive
    eigenvalues and c = q·r/N (c = 1 when r = T), the formula reduces to the
    same estimator on the positive spectrum alone,
        ξ_i = λ_i / |1 − c + c·λ_i·g₊(λ_i − iη)|²,  g₊ = (1/r) Σ_{λ_j>0} 1/(z − λ_j),
    i.e. the RIE of the T×T companion matrix XXᵀ/T, whose non-zero spectrum
    coincides with E's.  The trace is not rescaled in this regime: the zero
    modes carry a share of Tr C that the positive spectrum cannot recover.
    A spectrum with more than N/q positive eigenvalues is inconsistent with
    q > 1 and is refused (usually a transposed data matrix).

    Cleaned values of a PSD spectrum are clipped to [0, max λ] (near q → 1 the
    smallest eigenvalues sit on the MP hard edge and the formula blows them
    up); N < 30 warns — the RIE is a large-N statement.

    eigenvalues    : eigenvalues of the sample covariance E (ascending or not)
    q              : N/T (dimension over observations), q > 0
    eta            : smoothing width (absolute units); default N^{-1/2} in the
                     units described above
    loo            : leave-one-out Stieltjes transform (see above)
    preserve_trace : rescale a full-rank PSD result to Σ ξ = Σ λ (see above)
    → cleaned eigenvalues ξ (same order); rebuild  Ξ = U·diag(ξ)·Uᵀ  with E's
    eigenvectors U.

    Note: optimal *given E's eigenvectors* — it cannot repair the
    eigenbasis itself; for q → 0 it converges to no-op (E is already good).
    """
    return _rie_clean_with_flag(eigenvalues, q, eta=eta, loo=loo, preserve_trace=preserve_trace)[0]


def _rie_clean_with_flag(eigenvalues: Sequence[float], q: float, eta: float | None = None,
                         loo: bool = True, preserve_trace: bool = True) -> tuple[np.ndarray, bool]:
    """Core multiplicative RIE cleaning returning ``(cleaned_eigenvalues, trace_applied)``."""
    lam = np.asarray(eigenvalues, float)
    if lam.ndim != 1:
        raise ShapeError(f"eigenvalues must be a 1-D sequence; got shape {lam.shape}")
    if not np.isfinite(lam).all():
        raise NonFiniteInput("eigenvalues must be finite")
    q = float(q)
    if not (np.isfinite(q) and q > 0.0):
        raise InvalidArgument(f"q = N/T (dimension/observations) must be positive; got {q}")
    if eta is not None and not (np.isfinite(eta) and eta > 0.0):
        raise InvalidArgument(f"eta must be positive; got {eta}")
    n = len(lam)
    if n == 0:
        return lam.copy(), False
    if n < 30:
        warnings.warn(f"rie_clean: N = {n} < 30 — the RIE is an asymptotic "
                      "(large-N) formula; treat the cleaned values as rough",
                      RuntimeWarning, stacklevel=3)
    top = float(np.abs(lam).max())
    psd = bool(lam.min() >= -1e-12 * max(top, 1.0)) and lam.sum() > 0.0
    pos = lam > 1e-10 * top
    r = int(pos.sum())
    if q > 1.0:
        max_pos = int(math.floor(n / q + 1e-9))
        if not psd or r > max_pos:
            raise DomainError(f"q = {q} > 1 implies at most N/q = {n / q:.4g} positive "
                             f"eigenvalues; got {r} of {n} — check which way your data "
                             "matrix is oriented")
        if r < n:                                       # N > T: structural zeros, trace not rescaled
            lp = lam[pos]
            c = min(q * r / n, 1.0)
            xi = np.zeros_like(lam)
            if r == 1:
                xi[pos] = lp                            # nothing to deconvolve against
            elif r > 1:
                shrunk = _rie_shrink(lp, c, eta, loo)[0]
                if not np.all(np.isfinite(shrunk)):
                    raise DomainError("rie_clean: non-finite cleaned spectrum")
                xi[pos] = np.clip(shrunk, 0.0, float(lp.max()))
            return xi, False
    if abs(q - 1.0) <= 1e-15 and (top == 0.0 or np.any(lam <= 0.0)):
        raise DomainError("rie_clean: zero or non-positive eigenvalue at q = 1 makes RIE singular")
    xi, w = _rie_shrink(lam, q, eta, loo)
    if not np.all(np.isfinite(xi)):
        raise DomainError("rie_clean: non-finite cleaned spectrum")
    trace_applied = False
    if np.all(lam >= 0.0) or psd:
        cap = float(lam.max())
        xi = np.clip(xi, 0.0, cap)
        if preserve_trace and psd:
            xi = _fit_trace(xi, float(lam.sum()), cap, w)
            if not np.all(np.isfinite(xi)):
                raise DomainError("rie_clean: trace rescaling produced non-finite eigenvalues")
            trace_applied = True
    return xi, trace_applied


def rie_clean_additive(eigenvalues: Sequence[float], sigma: float,
                       eta: float | None = None) -> np.ndarray:
    """FREE DECONVOLUTION of additive noise:  E = A + σ·(GOE-like W).

    The optimal rotation-invariant cleaning of the eigenvalues,

        ξ_i = λ_i − 2σ²·Re G_E(λ_i − iη) ,

    i.e. subtract the semicircle ⊞-component at the eigenvalue level (the
    additive counterpart of `rie_clean`; measured: reaches the oracle).
    Same limit: E's eigenvectors are kept.

    eta : smoothing width in the units of λ.  Default: N^{-1/2} in units of
          the spectrum's natural scale s = max(std λ, σ, 1e-12·max|λ|), i.e.
          η = s·N^{-1/2} — so the cleaning is scale-covariant,
          ξ(c·λ, c·σ) = c·ξ(λ, σ).  (Before 5.2.1 the default was the absolute
          η = N^{-1/2}, which mixed units.)
    """
    lam = np.asarray(eigenvalues, float)
    if lam.ndim != 1:
        raise ShapeError(f"eigenvalues must be a 1-D sequence; got shape {lam.shape}")
    if not np.isfinite(lam).all():
        raise NonFiniteInput("eigenvalues must be finite")
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float, np.integer, np.floating)):
        raise InvalidArgument(f"noise_sigma must be a real non-negative number; got {sigma!r}")
    sigma = float(sigma)
    if not math.isfinite(sigma):
        raise NonFiniteInput(f"noise_sigma must be finite; got {sigma}")
    if sigma < 0.0:
        raise InvalidArgument(f"noise_sigma must be non-negative; got {sigma}")
    if eta is not None:
        if isinstance(eta, bool) or not isinstance(eta, (int, float, np.integer, np.floating)):
            raise InvalidArgument(f"eta must be a positive real number; got {eta!r}")
        eta = float(eta)
        if not math.isfinite(eta):
            raise NonFiniteInput(f"eta must be finite; got {eta}")
        if eta <= 0.0:
            raise InvalidArgument(f"eta must be positive; got {eta}")
    n = len(lam)
    if n == 0 or sigma == 0.0:
        return lam.copy()
    top = max(float(np.abs(lam).max()), sigma, 0.0 if eta is None else eta)
    if top == 0.0:
        return lam.copy()
    _, e2 = math.frexp(top)
    lam_u = np.ldexp(lam, -e2)
    sig_u = math.ldexp(sigma, -e2)
    if eta is None:
        top_u = float(np.abs(lam_u).max())
        scale_u = max(float(np.std(lam_u)), sig_u, 1e-12 * top_u) or 1.0
        x = lam_u / scale_u
        re_ker, _ = _stieltjes_re_im(x, 1.0 / math.sqrt(n))
        re_g_u = re_ker.mean(axis=1) / scale_u
    else:
        eta_u = math.ldexp(eta, -e2)
        re_ker, _ = _stieltjes_re_im(lam_u, eta_u)
        re_g_u = re_ker.mean(axis=1)
    xi_u = lam_u - 2.0 * (sig_u * sig_u) * re_g_u
    xi = np.ldexp(xi_u, e2)
    if np.any(xi < 0.0) and np.all(lam >= 0.0):
        warnings.warn(
            "rie_clean_additive: cleaning drove eigenvalue(s) negative — the "
            "additive model (E = A + σ·W) has broken down, likely σ too large "
            "for this spectrum.  Treat the negative cleaned values as unreliable.",
            stacklevel=2,
        )
    return xi

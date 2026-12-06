"""The 5.2.1 ``Spectral`` class: ``operator.HermitianSpectrum`` plus the reads that
6.0 moved to the free and rmt subsystems.  Deprecated; kept so that 5.2.1 code
runs unchanged."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .._core._backend import _positive
from .._core._lanczos import _gauss_from_moments
from ..operator._spectrum import HermitianSpectrum

__all__ = ["Spectral"]


class Spectral(HermitianSpectrum):
    """5.2.1 spectral object (deprecated): ``resona.operator.HermitianSpectrum`` with the
    free-probability reads attached as methods.  In 6.0 these are functions:
    ``s.boxplus(t)`` → ``free.boxplus(s, t)``, ``s.cauchy(z)`` → ``free.cauchy(s, z, on='probe')``,
    ``s.r(w)`` / ``s.s(w)`` → ``free.r_transform`` / ``free.s_transform``,
    ``s.cumulants()`` → ``free.cumulants(s, on='probe')``, ``s.flow`` → ``free.burgers_flow``,
    ``s.shock_time`` → ``free.shock_time`` / ``free.caustic_time``, ``s.levels`` → ``rmt.levels``,
    ``s.condition(polish=True)`` → ``solve.rayleigh_polish`` on the edges."""

    def trace(self, f, with_err: bool = False):
        """Tr f(A) = N · Σ w·f(node); ``with_err=True`` → (value, stderr).

        The 5.x signature: the certified bracket is read with `trace_certified`
        (``trace(certified=True)`` is a 6.0 spelling and raises TypeError here)."""
        return HermitianSpectrum.trace(self, f, with_err=with_err)

    def boxplus(self, other: "Spectral", order: int = 6, as_spectral: bool = False):
        """A ⊞ B — free additive convolution at the MEASURE level: moments of the
        sum from the two spectra alone, no joint matvec (κ_n add).  Exact when
        A, B are free; with noisy SLQ moments keep order ≲ 4.  Returns moments
        m_1..m_order; with ``as_spectral=True``, the Gauss-quadrature `Spectral`
        those moments determine (Golub–Welsch: an ⌊order/2⌋-point measure that
        reproduces m_1..m_{order-1} exactly, the top moment entering only the
        construction — the content the data supports; its `extreme()` are
        inner quadrature nodes, which UNDERSHOOT the true support edges).
        For the matvec-level composition use
        ``s + t`` (re-probes the actual sum — exact regardless of freeness)."""
        from ..free._transforms import free_convolution
        m = free_convolution(self, other, order=order)
        if not as_spectral:
            return m
        nodes, weights = _gauss_from_moments(m)
        return Spectral(nodes, weights, matvec=None, N=self.N or other.N)

    def cauchy(self, z, with_err: bool = False):
        """Stieltjes/Cauchy transform G(z) = Σ w_i/(z − λ_i); z scalar or array.
        ``with_err=True`` → (value, stderr) from the per-probe scatter (the
        transform recomputed on each probe's measure, as in `cumulants`)."""
        from ..free._transforms import cauchy
        if with_err:
            return self._with_err(lambda t, x: cauchy(t, x), z)
        return cauchy(self, z)

    def r(self, w, with_err: bool = False):
        """R-transform R(w) = G⁻¹(w) − 1/w — linearizes ⊞: R_{A⊞B} = R_A + R_B
        (the Cole–Hopf of free probability).  Scalar or array w > 0.
        ``with_err=True`` → (value, stderr), per-probe scatter."""
        from ..free._transforms import r_transform
        if with_err:
            return self._with_err(lambda t, x: r_transform(t, x), w)
        return r_transform(self, w)

    def s(self, w, with_err: bool = False):
        """S-transform — linearizes ⊠: S_{A⊠B} = S_A · S_B (positive spectrum).
        Scalar or array w > 0.  (`s.s(w)` reads oddly on a variable named `s` —
        `s_transform` is the same method under its full name.)
        ``with_err=True`` → (value, stderr), per-probe scatter."""
        from ..free._transforms import s_transform
        if with_err:
            return self._with_err(lambda t, x: s_transform(t, x), w)
        return s_transform(self, w)

    r_transform = r          # full-name aliases (same methods; pick what reads
    s_transform = s          # better at the call site)

    def cumulants(self, order: int = 6, with_err: bool = False):
        """Free cumulants κ_1..κ_order — the canonical coordinates in which
        composition is ADDITION (κ_n(A⊞B) = κ_n(A) + κ_n(B)).

        ``with_err=True`` → (kappa, stderr): per-cumulant standard error from
        the independent-probe scatter (each probe's moments → its cumulants;
        the nonlinearity is propagated by recomputation, not linearization)."""
        from ..free._cumulants import free_cumulants
        m = [self.moment(p) / self.N for p in range(1, order + 1)]
        kappa = free_cumulants(m)
        if not with_err:
            return kappa
        sizes, _ = self._probe_blocks()
        sizes = np.asarray(sizes, int); p = len(sizes); S = int(sizes.sum())
        V = self.weights[:, None] * self.nodes[:, None] ** np.arange(1, order + 1)   # (n, order), once
        blk = np.add.reduceat(V[:S], np.concatenate([[0], np.cumsum(sizes)[:-1]]), axis=0) * p
        per_probe = [free_cumulants(list(row)) for row in blk + V[S:].sum(axis=0)]
        return kappa, np.std(np.stack(per_probe), axis=0, ddof=1) / np.sqrt(p)

    def flow(self, t, xs, eta: float = 1e-3, g0=None):
        """Density of μ_t = μ_0 ⊞ semicircle(variance t) — the free heat flow,
        equivalently the disorder average of A + √t·GOE.  Closed form via the
        Pastur fixed point; a shock = a spectral edge / band merger.
        t is a variance (t >= 0) and eta > 0."""
        if not float(t) >= 0.0:
            raise ValueError(f"t (semicircle variance) must be >= 0; got {t!r}")
        _positive("eta", eta)
        from ..free._flow import burgers_density
        return burgers_density(self, t, xs, eta=eta, g0=g0)

    def shock_time(self, **kw):
        """The band-merger / shock time t_c of the free heat flow (None if the
        gap never fills before t_max)."""
        from ..free._flow import shock_time
        return shock_time(self, **kw)

    def levels(self, N: Optional[int] = None):
        """All N eigenvalues from FOUR numbers — support + first two moments —
        via the maximum-entropy Beta closure (smooth/local operators).  O(N),
        two factors of N below dense diagonalization."""
        from ..rmt._beta import beta_from
        return beta_from(self, N)

    def condition(self, polish: bool = False) -> float:
        """Condition number κ = λ_max/λ_min for a POSITIVE-definite operator.

        Read from `extreme()` — so it is a LOWER BOUND on the true κ, and the
        gap can be large: when λ_min hides in a dense near-singular tail the
        Ritz value lands far above the true edge (a 1e9-conditioned Wishart
        reads as ~1e3), and NO local refinement can recover an edge Lanczos
        never saw.  Trustworthy for well-separated edges.  ``polish=True``
        (needs the carried matvec) refines both Ritz edges to true nearby
        eigenvalues via `solve.rayleigh_polish` — exact for an isolated small
        edge, still a lower bound for a tail.  Returns inf if the spectrum
        touches 0.
        """
        lo, hi = self.extreme()
        if polish:
            if self.matvec is None:
                raise ValueError("condition(polish=True) needs the carried matvec")
            from ..solve._solve_v5 import rayleigh_polish
            hi = max(hi, rayleigh_polish(self.matvec, hi, N=self.N))
            lo_p = rayleigh_polish(self.matvec, lo, N=self.N)
            if 0.0 < lo_p:
                lo = min(lo, lo_p)
        return float(hi / lo) if lo > 0 else float("inf")

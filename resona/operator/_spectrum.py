"""
resona.operator — the response transform: matrix-free operator spectroscopy.

`operator.probe(A)` takes an operator (black-box matvec) to its spectral measure
(stochastic Lanczos / Gauss quadrature) — matrix-free — and every spectral
functional is read from it.  The Fourier analogy, stated precisely: as the
characteristic function's logarithm makes convolution of INDEPENDENT variables
additive, Voiculescu's R- and S-transforms make free convolution of FREE
operators additive / multiplicative (R_{A⊞B} = R_A + R_B, S_{A⊠B} = S_A·S_B),
solved by Biane–Pastur subordination — so A+B and A·B are read unformed.

One object.  Three verbs:
    s = probe(matvec, N)            # PROBE   — harvest the field   (like fft)
    s + t   ;   s @ t              # COMPOSE — A+B, A·B  (never formed, never eig'd)
    s.trace(f) ; s.density(x) ; s.extreme() ; s.moment(p)   # READ   (like ifft)

Everything else is read off the same object:
    s.boxplus(t)                   # A ⊞ B at the measure level (no joint matvec)
    s.cauchy(z) ; s.r(w) ; s.s(w) ; s.cumulants()   # the lifted coordinates
    s.flow(t, xs) ; s.shock_time()                  # free heat flow / disorder average
    s.levels(N)                    # whole spectrum from 4 numbers (Beta closure)
    s.effective_rank() ; s.condition()              # the cost and conditioning dials
"""
from __future__ import annotations

from .._core.errors import (DomainError, InvalidArgument, NonFiniteInput, NotHermitian,
                            OperatorAccessError, PrecisionLoss, ShapeError, UnsupportedType)

import math
import warnings
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import numpy as np

Operator = Any
Func = Union[Callable[[np.ndarray], np.ndarray], str]
ArrayLike = Any

__all__ = ["HermitianSpectrum", "quadform", "grad_trace", "local_spectrum", "local_density",
           "from_measure", "from_eigenbasis", "synthesize"]

from .._core._lanczos import (_BREAKDOWN, _slq_harvest, _FAMS, _WORKSPACE, _bracket, _coalesce, _eigh_tridiag, _exp_with_norm_sq, _finite_tridiags, _gauss_rules, _gauss_value, _harvest_chunked, _harvest_xp, _kpm_tridiags, _lanczos, _lanczos_at, _lanczos_block, _lanczos_block_xp, _lanczos_herm, _probe_matvec_err, _resolve_f, _scaled_exp_sum, _topk_pairs, apply)
from .._core._backend import (_MUTATED, _as_operator, _check_operator_dtype, _dense_hermiticity_defect, _norm, _promote_vec, _require_self_adjoint, _cdots, _count, _dtype_of, _fingerprint, _fingerprint_moved, _positive, _probe_operator, _rvdot, _safe_host_norm, _snapshot, _supports_block, _supports_block_xp, _unit_and_norm, _xp)


def _scale_bracket_nv2(lo: float, hi: float, nv: float) -> Tuple[float, float]:
    """Scale unit-vector certified bracket ``[lo, hi]`` by ``nv**2`` with strict
    outward IEEE-754 rounding (including subnormal / underflow intervals)."""
    if nv == 0.0:
        return 0.0, 0.0
    eps = float(np.finfo(float).eps)
    m_nv, e_nv = math.frexp(nv)
    m_nv2 = m_nv * m_nv

    if lo == 0.0:
        lo_out = 0.0
    else:
        m_lo, e_lo = math.frexp(lo)
        p_lo = m_nv2 * m_lo
        p_lo = math.nextafter(p_lo - 4.0 * eps * abs(p_lo), -math.inf)
        exp_lo = 2 * e_nv + e_lo
        try:
            lo_out = math.ldexp(p_lo, exp_lo)
        except OverflowError as exc:
            raise PrecisionLoss("certified quadratic-form bracket overflowed working float64 range") from exc
        if exp_lo < -1020:
            if p_lo > 0.0:
                if lo_out > 0.0:
                    lo_out = max(0.0, math.nextafter(lo_out, -math.inf))
            else:
                lo_out = math.nextafter(lo_out, -math.inf)

    if hi == 0.0:
        hi_out = 0.0
    else:
        m_hi, e_hi = math.frexp(hi)
        p_hi = m_nv2 * m_hi
        p_hi = math.nextafter(p_hi + 4.0 * eps * abs(p_hi), math.inf)
        exp_hi = 2 * e_nv + e_hi
        try:
            hi_out = math.ldexp(p_hi, exp_hi)
        except OverflowError as exc:
            raise PrecisionLoss("certified quadratic-form bracket overflowed working float64 range") from exc
        if exp_hi < -1020:
            if p_hi > 0.0:
                hi_out = math.nextafter(hi_out, math.inf)
            elif hi_out < 0.0:
                hi_out = min(0.0, math.nextafter(hi_out, math.inf))

    if not (math.isfinite(lo_out) and math.isfinite(hi_out)):
        raise PrecisionLoss("certified quadratic-form bracket overflowed working float64 range")
    return lo_out, hi_out



def quadform(matvec: Operator, f: Func, v: ArrayLike, k: int = 48,
             certified: bool = False,
             support: Optional[Tuple[float, Optional[float]]] = None):
    """vᵀ f(A) v — the quadratic-form read (one Lanczos from v, matrix-free).

    `matvec` may be a callable, a scipy LinearOperator, a sparse matrix, or a
    dense array — anywhere resona takes an operator, all four work.

    The certified twin of `apply`: with ``certified=True`` and f given as a
    family name ('log', 'inv', 'sqrt', 'exp'), returns a Gauss-Radau bracket
    (lo, hi) accounting for Lanczos recurrence residual and tridiagonal
    eigensolver roundoff, given a valid support endpoint (0 < a <= lambda_min
    for log/inv/sqrt; b >= lambda_max for exp).  Raises ``PrecisionLoss`` if
    working floating-point precision cannot separate the support bound from a
    singularity.

    Money case: GP posterior variance kᵀ(K+σ²I)⁻¹k with support=(σ², None).
    """
    _count("k", k)
    if certified not in (True, False):
        raise InvalidArgument(f"certified must be True or False, got {certified!r}")
    func, fam = _resolve_f(f)
    if certified and fam is None:
        raise OperatorAccessError("certified=True needs f as a family name "
                                  f"({list(_FAMS)}), not a callable — derivative signs "
                                  "must be known for the bracket to be a theorem")
    vh = _promote_vec(v)
    v_shp = tuple(vh.shape)
    if len(v_shp) != 1 or v_shp[0] == 0:
        raise ShapeError(f"v must be a non-empty 1-D vector, got shape {v_shp}")
    N = int(v_shp[0])
    raw_op = matvec
    matvec, _ = _as_operator(matvec, N)
    if certified:
        d_herm = _dense_hermiticity_defect(raw_op)
        if d_herm is not None:
            if not math.isfinite(d_herm):
                raise NonFiniteInput("operator contains non-finite entries")
            eps_op = float(np.finfo(np.result_type(raw_op.dtype, np.float32)).eps)
            if d_herm > 8.0 * eps_op * math.sqrt(N):
                raise NotHermitian(
                    f"certified=True requires a Hermitian operator (‖A − Aᴴ‖_F/‖A‖_F = {d_herm:.3g})")
        elif _xp(raw_op) is not None and len(getattr(raw_op, "shape", ())) == 2 and not hasattr(raw_op, "matvec"):
            xa_op = _xp(raw_op)
            nA = _norm(xa_op.mod.reshape(raw_op, (-1,)))
            if not math.isfinite(nA):
                raise NonFiniteInput("operator contains non-finite entries")
            if nA > 0.0:
                d_dev = _norm(xa_op.mod.reshape(raw_op - xa_op.conj(raw_op).T, (-1,))) / nA
                eps_op = float(np.finfo(np.result_type(_dtype_of(raw_op), np.float32)).eps)
                if d_dev > 8.0 * eps_op * math.sqrt(N):
                    raise NotHermitian(
                        f"certified=True requires a Hermitian operator (‖A − Aᴴ‖_F/‖A‖_F = {d_dev:.3g})")
        elif hasattr(raw_op, "tocsr") and hasattr(raw_op, "conj"):
            nA = _safe_host_norm(np.asarray(raw_op.data)) if getattr(raw_op, "nnz", 0) else 0.0
            if not math.isfinite(nA):
                raise NonFiniteInput("operator contains non-finite entries")
            if nA > 0.0:
                diff_sp = (raw_op - raw_op.conj().T).tocsr()
                d_sp = (_safe_host_norm(np.asarray(diff_sp.data)) / nA) if diff_sp.nnz else 0.0
                eps_op = float(np.finfo(np.result_type(raw_op.dtype, np.float32)).eps)
                if d_sp > 8.0 * eps_op * math.sqrt(N):
                    raise NotHermitian(
                        f"certified=True requires a Hermitian operator (‖A − Aᴴ‖_F/‖A‖_F = {d_sp:.3g})")
    nv = _norm(vh)
    if nv == 0.0:
        if not certified:
            return 0.0
        a, b = (support if support is not None else (None, None))
        if isinstance(fam, tuple) and len(fam) == 2 and fam[0] == "exp":
            if isinstance(fam[1], complex) and fam[1].imag != 0.0:
                raise DomainError("certified exponential bracket requires a real exponent t in ('exp', t)")
            t_f = float(fam[1])
            if t_f > 0.0 and b is None:
                raise OperatorAccessError("f=('exp', t) with t > 0 needs support=(..., b) with b >= lambda_max")
            if t_f < 0.0 and a is None:
                raise OperatorAccessError("f=('exp', t) with t < 0 needs support=(a, ...) with a <= lambda_min")
            return 0.0, 0.0
        _, _, which = _FAMS[fam]
        if which == "a":
            if a is None:
                raise OperatorAccessError(f"f={fam!r} needs support=(a, ...) with 0 < a <= lambda_min")
            if float(a) <= 0.0:
                raise DomainError(f"support endpoint a={a} must be positive")
        elif b is None:
            raise OperatorAccessError(f"f={fam!r} needs support=(..., b) with b >= lambda_max")
        return 0.0, 0.0
    al, be, nv, broke_down, b_stop = _lanczos_at(matvec, vh, k, return_residual=True)
    is_exp_fam = (fam == "exp" or (isinstance(fam, tuple) and len(fam) == 2 and fam[0] == "exp"
                                   and not isinstance(fam[1], complex)))
    if not certified:
        if is_exp_fam or f is np.exp or f is math.exp:
            kk = len(al)
            th, S = _eigh_tridiag(al, be[:kk - 1])
            w0 = S[0, :] ** 2
            t_exp = float(fam[1]) if isinstance(fam, tuple) else 1.0
            m_nv, e_nv = math.frexp(float(nv))
            return _scaled_exp_sum(t_exp * th, w0, m_nv * m_nv, 2 * e_nv)
        val, _, _ = _gauss_value(al, be, func)
        return (nv * val) * nv
    matvec_err, eps_op = _probe_matvec_err(raw_op, matvec, N, vh=vh, nv=float(nv))
    if fam == "exp" or (isinstance(fam, tuple) and len(fam) == 2 and fam[0] == "exp"):
        m_nv, e_nv = math.frexp(float(nv))
        return _bracket(al, be, fam, support, broke_down=broke_down, b_stop=b_stop,
                        matvec_err=matvec_err, eps_op=eps_op, mult_ldexp=(m_nv * m_nv, 2 * e_nv))
    lo, hi = _bracket(al, be, fam, support, broke_down=broke_down, b_stop=b_stop,
                      matvec_err=matvec_err, eps_op=eps_op)
    return _scale_bracket_nv2(lo, hi, float(nv))


class HermitianSpectrum:
    """The response of an operator: Ritz nodes (the 'frequencies') and quadrature
    weights (the 'amplitudes'), harvested matrix-free by stochastic Lanczos
    quadrature.  Carries an optional matvec so compositions stay matrix-free.
    """

    def __init__(self, nodes: ArrayLike, weights: ArrayLike,
                 matvec: Operator = None, N: Optional[int] = None,
                 probe_sizes: Optional[Sequence[int]] = None) -> None:
        nd = np.asarray(nodes)
        if np.iscomplexobj(nd) and np.any(nd.imag != 0):
            raise DomainError("Spectral nodes must be real (a self-adjoint spectrum); "
                             "for complex Ritz values of a non-Hermitian operator "
                             "use resona.cloud / resona.Cloud")
        self.nodes = np.asarray(nd.real if np.iscomplexobj(nd) else nd, float)
        self.weights = np.asarray(weights, float)
        self.matvec = matvec
        self.N = N
        self.probe_sizes = probe_sizes      # per-probe node counts (error bars)
        self._tridiags = None               # per-probe (α, β) when built by of()
        self._b_stops = None                # per-probe (broke_down, b_stop) when built by of()
        self._slq_scale = 1.0               # complement mass (deflate)
        self._n_atoms = 0                   # exact deflated atoms at the tail
        self._fp = None                     # operator fingerprint (built by of())
        self._krylov_cert = None            # KrylovCert (attached by operator.probe, else lazy)
        self._probe_args = None             # (krylov_dim, seed, extra matvecs) of operator.probe

    # ── what this instance can do (it depends on how it was built) ──────────
    @property
    def has_matvec(self) -> bool:
        """True iff a live operator is attached (enables +, @, zoom, condition(polish=True))."""
        return self.matvec is not None

    @property
    def backend(self) -> str:
        """Array namespace the operator ran on ('numpy', 'torch', 'cupy', …)."""
        fp = getattr(self, "_fp", None)
        if fp is None or _xp(fp[1]) is None:
            return "numpy"
        return _xp(fp[1]).mod.__name__.partition(".")[0]

    @property
    def dtype(self):
        """numpy dtype of the operator's output (None for a hand-built measure)."""
        fp = getattr(self, "_fp", None)
        return None if fp is None else np.dtype(_dtype_of(fp[1]))

    @property
    def krylov_cert(self):
        """The ``KrylovCert`` of this read: Frobenius–Paige residual
        ‖AV − VT − βv eᵀ‖_F/‖T‖₂ and orthogonality loss ‖VᴴV − I‖_F of one
        Lanczos run with its basis kept, the ``hidden_spike_alert`` (an
        eigenvalue 1 % of the spread outside the Ritz hull cannot be excluded at
        miss probability 10⁻³ by the Kaniel–Paige–Saad bound) and ``certified``.
        Attached by ``operator.probe``; built on first access otherwise (one
        extra Lanczos run); None without a carried matvec."""
        c = getattr(self, "_krylov_cert", None)
        if c is None and self.matvec is not None and self.N is not None:
            from ._certificate import krylov_certificate
            args = getattr(self, "_probe_args", None) or (None, 0, 0)
            fp = getattr(self, "_fp", None)
            if fp is not None and _fingerprint_moved(self.matvec, fp):
                raise OperatorAccessError(_MUTATED)
            c = krylov_certificate(self, krylov_dim=args[0], seed=args[1], extra_matvecs=args[2])
            self._krylov_cert = c
        return c

    @property
    def has_error_bars(self) -> bool:
        """True iff built from ≥ 2 independent probes (enables ``with_err=True``)."""
        return bool(self.probe_sizes and len(self.probe_sizes) >= 2)

    @property
    def is_certifiable(self) -> bool:
        """True iff the Lanczos Jacobi matrices are kept (enables `trace_certified`)."""
        return bool(self._tridiags)

    @property
    def capabilities(self) -> Tuple[str, ...]:
        """The active subset of ('matvec', 'err', 'certified').  `of()` (Lanczos,
        ≥2 probes) has all three; engine='kpm' and `zoom` drop 'certified';
        a measure built by hand or by ``boxplus(as_spectral=True)`` has none."""
        return tuple(c for c, ok in (("matvec", self.has_matvec),
                                     ("err", self.has_error_bars),
                                     ("certified", self.is_certifiable)) if ok)

    def _per_probe(self):
        """The p single-probe measures (each probe's block ×p plus any exact
        deflated atoms) — what every ``with_err`` read propagates through."""
        sizes, _ = self._probe_blocks()
        p, used = len(sizes), int(np.sum(sizes))
        out, i = [], 0
        for sz in sizes:
            out.append(type(self)(np.r_[self.nodes[i:i + sz], self.nodes[used:]],
                                np.r_[self.weights[i:i + sz] * p, self.weights[used:]],
                                N=self.N))
            i += sz
        return out

    def _with_err(self, read, x):
        val = read(self, x)
        per = np.array([read(t, x) for t in self._per_probe()])
        se = np.std(per, axis=0, ddof=1) / np.sqrt(len(per))
        return val, (float(se) if np.ndim(se) == 0 else se)

    # ── PROBE (forward transform) ────────────────────────────────────────────
    @classmethod
    def of(cls, matvec: Operator, N: Optional[int] = None, k: int = 48,
           probes: int = 8, seed: int = 0, engine: str = "lanczos",
           deflate: int = 0, reorth: bool = True) -> "Spectral":
        """Harvest the response of the operator given by `matvec` (acts on R^N,
        or on C^N for a complex HERMITIAN operator — detected automatically;
        complex probes are used and the read side is unchanged).

        `matvec` may equally be a scipy LinearOperator, a sparse matrix, or a
        dense array — then N is read off `.shape` and may be omitted
        (``operator.probe(L)``).  A bare callable still needs N.  An explicit dense
        array (numpy, torch, cupy) is copied once on its own device, so the
        returned object is immune to later in-place changes of the caller's
        array (``A *= 2``); callables and operator objects are kept as given.

        Stochastic Lanczos quadrature: `probes` random vectors, `k` Lanczos steps
        each.  Cost O(probes * k) matvecs.  No matrix is formed, no eig is called.

        If `matvec` also maps (N, m) blocks column-wise (verified automatically,
        e.g. a dense/sparse ``A @ x``), all probes advance in ONE block matvec
        per step — BLAS-3, ~3× faster, the same probe vectors and the same math.

        ``deflate=K`` (Hutch++ at the measure level): the top-K Ritz pairs are
        captured EXACTLY (one padded Lanczos) and enter as atoms; the probes are
        projected onto the complement.  For spiked operators and top-weighted f
        the trace variance collapses (measured: 63× on Tr A², 724× on Tr e^A);
        for f that flattens the top (log) the gain is ~1 — `effective_rank` is
        the dial that predicts it.  Real symmetric operators only.

        ``engine="kpm"``: Chebyshev/Jackson harvest — no reorthogonalization
        (the O(N·k²) term vanishes), 4·k moments, the same `Spectral` out (the
        measure's own recurrence via `from_measure`).  Wins at HIGH resolution
        (k ≳ 200, measured 2.7× at k=256 with equal-or-better moments); edges
        are smoothed by ~span/(4k) (Jackson) — certificates and `extreme` near
        sharp edges want the default engine.  Real symmetric only.

        GPU / device arrays are invisible: if `matvec` consumes and returns
        torch / cupy / array-API arrays (detected from its output on one test
        vector), the same probe draws are moved to that device once and the
        whole recurrence runs there — zero new API, and the returned object is
        the usual host-side Spectral (so `trace(certified=)` works as usual).
        Device coverage: every engine and `deflate`, and the reads that carry
        the matvec (`zoom`), as well as `apply`, `quadform`, `local_spectrum`
        and `local_density`.  Precision note:
        float32-default backends (torch's default dtype) give SLQ only ~2–3
        significant digits; build the operator on float64 tensors for the
        usual accuracy (measured: a float64 torch matvec agrees with the numpy
        path to ~1e-12).  The numpy path itself is untouched, bit-identically.

        Memory: the default engine stores each probe's k Krylov vectors (full
        reorthogonalization).  Probes are harvested in chunks so these bases
        stay under 1 GiB (same draws, same per-probe math).  ``reorth=False``
        runs the bare three-term recurrence instead: O(probes·N) memory, no
        O(N·k²) reorthogonalization, and — for traces — the same per-probe Gauss
        quadrature to rounding (measured 1e-12 against exact quadratic forms on
        a stiff spectrum, tests/test_reorth.py).  The price is the loss of
        orthogonality: a converged eigenvalue reappears as near-identical copies
        that split its weight; they are merged (`_coalesce`), and the measure
        is not certifiable (Golub–Meurant brackets assume an exact recurrence).
        """
        h = _slq_harvest(matvec, N, k=k, probes=probes, seed=seed, engine=engine,
                         deflate=deflate, reorth=reorth)
        obj = cls(h.nodes, h.weights, h.matvec, h.N, probe_sizes=h.probe_sizes)
        obj._tridiags = h.tridiags                       # certificates, zoom
        obj._b_stops = h.b_stops
        obj._slq_scale = h.scale
        obj._n_atoms = h.n_atoms
        obj._fp = h.fingerprint
        return obj

    # ── COMPOSE (the free-convolution theorem: hard op → linear, matrix-free) ──
    def __add__(self, other: "Spectral") -> "Spectral":
        """A + B — never forms A+B, never diagonalizes; uses (A+B)x = Ax + Bx.

        What makes this legitimate is the CLOSURE THEOREM of the response
        algebra: every moment of A+B is a finite combination of joint moments
        of (A, B) — the algebra of responses is closed under +, verified to
        machine precision (1.6e-14) in the source program.  The spectrum
        alone does NOT compose (Horn's problem); the response does.
        """
        self._require_matvec(other)
        return self._derived(lambda x: self.matvec(x) + other.matvec(x), other)

    def __matmul__(self, other: "Spectral") -> "Spectral":
        """A · B — composition of the actions, for COMMUTING A and B.

        (AB)ᴴ = BᴴAᴴ = BA, so the product of two self-adjoint operators is
        itself self-adjoint exactly when [A, B] = 0; the three-term Lanczos
        recurrence this read is built on applies to nothing else.  The product
        is therefore put through the same adjoint test as ``probe`` (two
        independent probe pairs, four matvecs): a non-commuting pair raises
        ``DemandViolated`` instead of returning a spectrum that is not AB's.
        Even for A, B ≻ 0 — where AB is similar to the self-adjoint
        A^{1/2} B A^{1/2} and has real spectrum — AB is not self-adjoint in
        ⟨·,·⟩₂; read it with ``probe(..., hermitian=False)`` or symmetrize it
        with ``operator.fractional_power``, as the error says.
        """
        self._require_matvec(other)
        composed = lambda x: self.matvec(other.matvec(x))
        _require_self_adjoint(
            composed, self.N, seeds=(0x5EED, 0xC0FFEE),
            hint=" — sA @ sB is the response of A·B, which is self-adjoint only "
                 "when A B = B A; for a non-commuting product read "
                 "probe(lambda v: sA.matvec(sB.matvec(v)), sA.N, hermitian=False), "
                 "or symmetrize it as A^(1/2) B A^(1/2) with operator.fractional_power")
        return self._derived(composed, other)

    def reprobe(self, g_matvec) -> "Spectral":
        """f(A): supply a matvec for f(A) (shift, power, etc.) — the pushforward.

        (Distinct from ``resona.apply(matvec, f, v)``, which computes f(A)·v on a
        single vector; this re-harvests the whole response of the new operator.)

        The new operator goes through the same self-adjointness gate as
        ``probe`` (``NotHermitian`` for a dense non-Hermitian operand,
        ``DemandViolated`` for a non-self-adjoint matvec) — f(A) is read as a
        Hermitian response, so it must be one.

        Raises ``OperatorAccessError`` if the carried operator was changed in
        place since `of` (e.g. ``A *= 2`` under ``lambda v: A @ v``): this
        object no longer describes it.
        """
        fp = getattr(self, "_fp", None)
        if self.matvec is not None and fp is not None and _fingerprint_moved(self.matvec, fp):
            raise OperatorAccessError(_MUTATED)
        _require_self_adjoint(
            g_matvec, self.N,
            hint=" — reprobe harvests a Hermitian response, so the operator it is "
                 "given must be self-adjoint too; use probe(g, N, hermitian=False)")
        return self._derived(g_matvec)

    apply = reprobe          # back-compat alias; prefer `reprobe`


    # ── READ (inverse transform: any spectral functional) ─────────────────────
    def trace(self, f: Func, with_err: bool = False, *, certified: bool = False,
              support: Optional[Tuple[float, Optional[float]]] = None):
        """Tr f(A) = N · E[f(λ)] = N · Σ w·f(node).

        f may be a CALLABLE (``s.trace(np.log)``) or a family NAME
        (``s.trace("log")`` — identical here; family names matter for
        `trace_certified`, where derivative signs must be theorems).

        ``with_err=True`` → (value, stderr): the standard error of the
        stochastic estimate, read from the scatter of the independent probes
        (free — no extra matvecs).  The estimate with its ±.
        For the PROVABLE k-truncation bracket see `trace_certified` (2.0:
        the old ``trace(certified=True)`` spelling is removed — one name
        per return shape).

        6.0: ``trace(f, certified=True, support=...)`` returns the same bracket as
        `trace_certified` (one verb; ``with_err`` and ``certified`` exclude each
        other).
        """
        if certified is not False or support is not None:
            if certified is not True:
                if certified is not False:
                    raise InvalidArgument(f"certified must be True or False, got {certified!r}")
                raise InvalidArgument("trace: support applies to certified=True only")
            if with_err:
                raise InvalidArgument("trace: with_err and certified exclude each other")
            return self.trace_certified(f, support=support)
        f_raw = f
        f, fam = _resolve_f(f)
        if self.N is None:
            raise OperatorAccessError("Spectral.trace needs N (the operator dimension): pass "
                             "N to Spectral(...), or read the unit-mass expectation "
                             "np.sum(s.weights * f(s.nodes))")
        if fam in ("log", "sqrt") and self.nodes.size and float(self.nodes.min()) <= 0.0:
            warnings.warn(
                f"trace('{fam}'): the spectrum reaches <= 0 (min node "
                f"{float(self.nodes.min()):.3g}) — {fam} is not real there, the "
                "result will be NaN", RuntimeWarning, stacklevel=2)
        is_exp_real = (fam == "exp" or f_raw is np.exp or f_raw is math.exp
                       or (isinstance(fam, tuple) and len(fam) == 2 and fam[0] == "exp"
                           and not isinstance(fam[1], complex)))
        if not with_err and is_exp_real:
            t_exp = float(fam[1]) if isinstance(fam, tuple) else 1.0
            m_n, e_n = math.frexp(float(self.N))
            return _scaled_exp_sum(t_exp * self.nodes, self.weights, m_n, e_n)
        vals = self.weights * np.asarray(f(self.nodes))
        is_c = np.iscomplexobj(vals)
        cast = complex if is_c else float
        total = float(self.N) * cast(np.sum(vals))
        if not with_err:
            return total
        if not self.probe_sizes or len(self.probe_sizes) < 2:
            raise OperatorAccessError("error bars need the probe structure from "
                             "Spectral.of with probes >= 2")
        p = len(self.probe_sizes)
        ests, i = [], 0
        for sz in self.probe_sizes:
            ests.append(float(self.N) * p * cast(np.sum(vals[i:i + sz])))
            i += sz
        atom_part = float(self.N) * cast(np.sum(vals[i:]))    # deflate atoms:
        ests = [e + atom_part for e in ests]                  # exact, zero scatter
        stderr = float(np.std(ests, ddof=1) / np.sqrt(p))
        return total, stderr

    def trace_certified(self, f: Func,
                        support: Optional[Tuple[float, Optional[float]]] = None
                        ) -> Tuple[float, float]:
        """(lo, hi) — the Gauss–Radau bracket (Golub–Meurant) of Tr f(A)'s
        K-TRUNCATION error: the fully-converged SLQ value of these same
        probes provably lies inside.

        f must be a family NAME ('log', 'inv', 'sqrt', 'exp') — derivative
        signs must be known for the bracket to be a theorem — plus
        ``support=(a, b)`` with the needed endpoint (a ≤ λ_min for
        log/inv/sqrt, b ≥ λ_max for exp; often known structurally, e.g. a
        jitter).  It does NOT certify the Monte-Carlo probe scatter — that
        is a separate error source, reported by ``trace(f, with_err=True)``;
        the two are stated apart by design.  For an unconditional
        certificate of a probe-free quantity, see `quadform`."""
        f, fam = _resolve_f(f)
        if fam is None:
            raise OperatorAccessError("trace_certified needs f as a family name "
                             f"({list(_FAMS)}), not a callable — derivative "
                             "signs must be known for the bracket to be a "
                             "theorem")
        if not self._tridiags:
            raise OperatorAccessError("certificates need the probe recurrences: "
                             "build this object with Spectral.of "
                             "(lanczos engine — KPM's recurrences describe "
                             "the smoothed measure, no theorems there)")
        k_req = (self._probe_args[0] if getattr(self, "_probe_args", None) else None)
        if k_req is None and self._tridiags:
            k_req = max(len(al) for al, _ in self._tridiags)
            if k_req < 3:
                k_req = 48
        n_at = getattr(self, "_n_atoms", 0)
        scale = getattr(self, "_slq_scale", 1.0)
        is_exp_cert = (fam == "exp" or (isinstance(fam, tuple) and len(fam) == 2 and fam[0] == "exp"))
        matvec_err, eps_op = 0.0, 0.0
        if self.matvec is not None and self.N is not None:
            fp = getattr(self, "_fp", None)
            if fp is None or not _fingerprint_moved(self.matvec, fp):
                matvec_err, eps_op = _probe_matvec_err(None, self.matvec, int(self.N))
        if self.dtype is not None and np.issubdtype(self.dtype, np.inexact):
            eps_op = max(eps_op, float(np.finfo(self.dtype).eps))
        atom_lo = atom_hi = 0.0
        if n_at:
            at_nodes = self.nodes[-n_at:]
            at_weights = self.weights[-n_at:]
            at_sc = float(np.max(np.abs(at_nodes))) if len(at_nodes) else 0.0
            for a_val, a_w in zip(at_nodes, at_weights):
                at_mult = float(self.N) * float(a_w)
                if is_exp_cert:
                    alo, ahi = _bracket(np.array([float(a_val)]), np.zeros(0), fam, support,
                                        broke_down=True, b_stop=1e-10 * at_sc,
                                        matvec_err=matvec_err, eps_op=eps_op,
                                        mult_ldexp=math.frexp(at_mult))
                    atom_lo += alo
                    atom_hi += ahi
                else:
                    alo, ahi = _bracket(np.array([float(a_val)]), np.zeros(0), fam, support,
                                        broke_down=True, b_stop=1e-10 * at_sc,
                                        matvec_err=matvec_err, eps_op=eps_op)
                    atom_lo += at_mult * alo
                    atom_hi += at_mult * ahi
        if scale == 0.0:
            if is_exp_cert and n_at > 1:
                return (max(0.0, float(np.nextafter(atom_lo, -np.inf))) if atom_lo > 0.0 else 0.0,
                        float(np.nextafter(atom_hi, np.inf)) if atom_hi > 0.0 else 0.0)
            return (atom_lo, atom_hi)
        kc = getattr(self, "_krylov_cert", None)
        if kc is not None and self.N is not None:
            n_dim = int(self.N)
            kk_c = max(1, min(int(kc.krylov_dim), n_dim))
            dt_c = self.dtype if self.dtype is not None else np.dtype(float)
            eps_c = max(float(np.finfo(np.result_type(dt_c, np.float32)).eps), eps_op)
            tau_res = 4.0 * (kk_c + 2) * math.sqrt(n_dim) * eps_c
            tau_orth = 4.0 * (kk_c + 2) * eps_c * math.sqrt(kk_c + 1)
            mass_ok = bool(self.weights.size > 0 and abs(float(np.sum(self.weights)) - 1.0) <= 1e-9)
            k_cap = min(int(k_req or 48), n_dim)
            any_early = any(len(al) < k_cap for al, _ in self._tridiags)
            bhatia_refuted = bool(any_early and getattr(self, "_exact_moments", None) is not None
                                  and kc.hidden_spike_alert)
            if (not mass_ok) or kc.residual_bound > tau_res or kc.orthogonality_loss > tau_orth or bhatia_refuted:
                raise PrecisionLoss("Lanczos recurrence failed Krylov certification; refusing uncertified trace bracket")
        b_stops = getattr(self, "_b_stops", None)
        brackets = []
        n_probes = len(self._tridiags)
        slq_mult = float(self.N) * float(scale)
        exp_mult = math.frexp(slq_mult) if is_exp_cert else None
        for idx_p, (al, be) in enumerate(self._tridiags):
            if b_stops is not None and idx_p < len(b_stops):
                bd_m, bs_m = b_stops[idx_p]
                bd = bool(bd_m or (k_req is not None and len(al) < min(int(k_req), int(self.N or k_req))))
                b_val = float(bs_m) if bd else 0.0
            else:
                bd = bool(k_req is not None and len(al) < k_req)
                sc = max(float(np.max(np.abs(al))), float(np.max(be)) if len(be) else 0.0)
                b_val = _BREAKDOWN * sc if bd else 0.0
            brackets.append(_bracket(al, be, fam, support, broke_down=bd, b_stop=b_val,
                                     matvec_err=matvec_err, eps_op=eps_op, mult_ldexp=exp_mult))
        los, his = zip(*brackets)
        if is_exp_cert:
            lo_mean = float(np.mean(los)) + atom_lo
            hi_mean = float(np.mean(his)) + atom_hi
            if not (math.isfinite(lo_mean) and math.isfinite(hi_mean)):
                raise PrecisionLoss("exponential trace bracket overflows float64 working range")
            if n_probes + int(n_at > 0) > 1:
                lo_mean = max(0.0, float(np.nextafter(lo_mean, -np.inf))) if lo_mean > 0.0 else 0.0
                hi_mean = float(np.nextafter(hi_mean, np.inf))
                if not math.isfinite(hi_mean):
                    raise PrecisionLoss("exponential trace bracket overflows float64 working range")
            return (lo_mean, hi_mean)
        return (float(self.N) * scale * float(np.mean(los)) + atom_lo,
                float(self.N) * scale * float(np.mean(his)) + atom_hi)

    def moment(self, p: int, with_err: bool = False):
        """Tr(A^p).  ``with_err=True`` → (value, stderr), see `trace`."""
        return self.trace(lambda x: x ** p, with_err=with_err)

    def _probe_blocks(self):
        """(sizes, n_atoms) — the per-probe node-block structure, validated."""
        if not self.probe_sizes or len(self.probe_sizes) < 2:
            raise OperatorAccessError("error bars need the probe structure from "
                             "Spectral.of with probes >= 2")
        used = int(np.sum(self.probe_sizes))
        return list(self.probe_sizes), len(self.nodes) - used

    def density(self, xs: ArrayLike, eta: Optional[float] = 0.1, with_err: bool = False):
        """Density of states ρ(x), Lorentzian-broadened by `eta`.

        ``eta=None`` picks the width from the measure itself: 0.1 × its
        standard deviation (0.1 for a unit-variance spectrum such as the
        semicircle on [−2, 2]), so the read is scale covariant,
        ρ_{cA}(c·x) = ρ_A(x)/c for every c > 0.  The numeric default 0.1 is
        an absolute width (in the units of x), kept for compatibility.

        ``with_err=True`` → (rho, stderr): the per-x standard error from the
        independent-probe scatter (same epistemics as `trace`; deflate atoms
        are exact and contribute no scatter)."""
        if eta is None:
            eta = self._auto_eta()
        _positive("eta", eta)
        xs = np.atleast_1d(np.asarray(xs, float))
        ker = (self.weights[None, :] * (eta / np.pi)
               / ((xs[:, None] - self.nodes[None, :]) ** 2 + eta ** 2))
        rho = ker.sum(1)
        if not with_err:
            return rho
        sizes, _ = self._probe_blocks()
        p = len(sizes)
        ests, i = [], 0
        for sz in sizes:
            ests.append(p * ker[:, i:i + sz].sum(1))
            i += sz
        atom = ker[:, i:].sum(1)                              # exact, zero scatter
        ests = np.stack([e + atom for e in ests])
        return rho, np.std(ests, axis=0, ddof=1) / np.sqrt(p)

    def _auto_eta(self) -> float:
        """0.1 × the measure's standard deviation (then 0.1·max|node|, then 0.1)."""
        w = np.asarray(self.weights, float); x = np.asarray(self.nodes, float)
        tot = float(w.sum())
        if tot > 0.0 and len(x):
            mu = float(w @ x) / tot
            sd = float(np.sqrt(max(float(w @ (x - mu) ** 2) / tot, 0.0)))
            for cand in (sd, float(np.abs(x).max())):
                if np.isfinite(cand) and cand > 0.0:
                    return 0.1 * cand
        return 0.1

    def extreme(self, with_err: bool = False):
        """Extreme eigenvalues (Lanczos resolves these first / most reliably).

        Always an INNER estimate — Ritz values lie in the spectral hull, so
        deterministically lo ≥ λ_min and hi ≤ λ_max (Rayleigh–Ritz); the
        approach is from inside as k grows.

        ``with_err=True`` → ((lo, hi), (lo_err, hi_err)): the standard error
        of the per-probe extreme reads — a REPRODUCIBILITY bar (how much the
        read moves probe to probe), not a certified enclosure."""
        lo, hi = float(self.nodes.min()), float(self.nodes.max())
        if not with_err:
            return lo, hi
        sizes, _ = self._probe_blocks()
        p = len(sizes)
        atoms = self.nodes[int(np.sum(sizes)):]
        mins, maxs, i = [], [], 0
        for sz in sizes:
            blk = self.nodes[i:i + sz]
            cand = np.concatenate([blk, atoms]) if len(atoms) else blk
            mins.append(float(cand.min())); maxs.append(float(cand.max()))
            i += sz
        return (lo, hi), (float(np.std(mins, ddof=1) / np.sqrt(p)),
                          float(np.std(maxs, ddof=1) / np.sqrt(p)))

    # ── TRANSFORMS (the lifted coordinates, read off the measure) ─────────────





    # ── FLOW / DISORDER (the resolvent fixed point, vectorized) ───────────────


    def zoom(self, a: float, b: float, k: int = 48, probes: int = 8,
             degree: int = 200, seed: int = 0) -> "Spectral":
        """The spectral measure INSIDE the window [a, b] — interior eigenvalues
        at full resolution, matrix-free (needs the carried matvec).

        Chebyshev spectrum slicing: probes are filtered by a Jackson-damped
        polynomial approximation p(A) of the window indicator (`degree`
        matvecs per probe, applied by the bare three-term recurrence — no
        inner Lanczos), then the standard Lanczos harvest runs from the
        filtered probes, so its k-resolution is spent INSIDE the window
        instead of on the global extremes.

        Returns a `Spectral` whose weights carry the window measure, normalized
        by the filter's exactly-known in-window p² gain — so
        ``N * z.weights[(a<=z.nodes)&(z.nodes<=b)].sum()`` estimates the
        EIGENVALUE COUNT in the window.  Polish individual nodes with
        `solve.rayleigh_polish` for machine precision.

        Note: the filter has a transition band of width
        ~(λmax−λmin)·π/degree around each edge — eigenvalues there enter with
        partial weight; raise `degree` to sharpen.
        """
        if self.matvec is None:
            raise OperatorAccessError("zoom needs the carried matvec")
        _count("k", k)
        _count("probes", probes)
        _count("degree", degree)
        if not (a < b):
            raise DomainError(f"zoom window needs a < b (got a={a}, b={b})")
        lo, hi = self.extreme()
        pad = 0.05 * (hi - lo) + (1e-12 * max(abs(lo), abs(hi)) or 1e-12)
        lo, hi = lo - pad, hi + pad
        c, w_half = 0.5 * (hi + lo), 0.5 * (hi - lo)
        # Chebyshev coefficients of the indicator of [a, b], Jackson-damped
        # (exact: c_j = (2/πj)(sin jθ_hi − sin jθ_lo), c_0 = (θ_hi − θ_lo)/π — no quadrature error at the jumps)
        th = np.linspace(0.0, np.pi, 4096)
        x = np.cos(th)
        ind = ((c + w_half * x >= a) & (c + w_half * x <= b)).astype(float)
        j = np.arange(degree + 1)
        t_hi = np.arccos(np.clip((a - c) / w_half, -1.0, 1.0))
        t_lo = np.arccos(np.clip((b - c) / w_half, -1.0, 1.0))
        jj_ = np.maximum(j, 1)
        coef = np.where(j == 0, (t_hi - t_lo) / np.pi,
                        2.0 / (np.pi * jj_) * (np.sin(jj_ * t_hi) - np.sin(jj_ * t_lo)))
        g = ((degree - j + 1) * np.cos(np.pi * j / (degree + 1))
             + np.sin(np.pi * j / (degree + 1)) / np.tan(np.pi / (degree + 1)))
        coef *= g / (degree + 1)                                  # Jackson kernel
        p_grid = np.polynomial.chebyshev.chebval(x, coef)         # the filter, exactly
        in_win = ind > 0
        if not in_win.any():
            raise DomainError("zoom window contains no spectrum")
        gain = float(np.mean(p_grid[in_win] ** 2))                # in-window p² mass

        Amv = self.matvec
        fresh = []
        _, xp, ref = _probe_operator(Amv, self.N, fp=fresh)       # device operator → device filter
        fp = getattr(self, "_fp", None)
        if fp is not None and _fingerprint_moved(Amv, fp, fresh[-1] if fresh else None):
            raise OperatorAccessError(_MUTATED)                            # in-place change since of()
        put = (lambda a: a) if xp is None else (lambda a: xp.asarray(a, like=ref))
        tilde = lambda v: (Amv(v) - c * v) / w_half               # map to [-1, 1]
        rng = np.random.default_rng(seed)
        nodes, weights, sizes = [], [], []
        for _ in range(probes):
            v = rng.standard_normal(self.N)
            vv = float(v @ v); v = put(v)
            t0, t1 = v, tilde(v)
            wf = coef[0] * t0 + coef[1] * t1
            for jj in range(2, degree + 1):                       # T_{j+1} = 2ÃT_j − T_{j−1}
                t0, t1 = t1, 2.0 * tilde(t1) - t0
                wf = wf + coef[jj] * t1
            mass = float(wf @ wf) / vv                            # ≈ ∫p² dμ
            al, be = _lanczos(Amv, wf, k)
            kk = len(al)
            theta, S = _eigh_tridiag(al, be[:kk - 1])
            nodes.append(theta)
            weights.append(S[0, :] ** 2 * (mass / gain) / probes)
            sizes.append(len(theta))
        out = type(self)(np.concatenate(nodes), np.concatenate(weights),
                       self.matvec, self.N, probe_sizes=sizes)
        out._fp = getattr(self, "_fp", None)
        # the filtered/reweighted window measure is NOT a unit-mass trace
        # measure, so its (α, β) would make trace_certified emit a meaningless
        # degenerate bracket (scale=1, n_atoms=0) — withhold them.
        out._tridiags = None
        return out

    # ── CLOSURE (whole spectrum from a few numbers) ────────────────────────────

    # ── COST dial (the harvestable structure) ─────────────────────────────────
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
                raise OperatorAccessError("condition(polish=True) needs the carried matvec")
            fp = getattr(self, "_fp", None)
            if fp is not None and _fingerprint_moved(self.matvec, fp):
                raise OperatorAccessError(_MUTATED)
            from .._core._krylov import _rayleigh_run
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                hi_p, _ = _rayleigh_run(self.matvec, hi, self.N, 6, None, 0, 0.0, True, scale_free=True)
                lo_p, _ = _rayleigh_run(self.matvec, lo, self.N, 6, None, 0, 0.0, True, scale_free=True)
            hi = max(hi, float(hi_p))
            if 0.0 < lo_p:
                lo = min(lo, float(lo_p))
        return float(hi / lo) if lo > 0 else float("inf")

    def effective_rank(self, with_err: bool = False):
        """Φ₁ = Tr(A)² / Tr(A²) — participation ratio / effective number of modes,
        for POSITIVE-SEMIDEFINITE operators (covariance, kernel, Hessian).  Low Φ₁
        ⇒ structured/cheap; high ⇒ near the genuine frontier.  Scale-invariant
        across the entire IEEE-754 exponent range via exact power-of-two rescaling;
        returns 0.0 for the identically zero operator.

        ``with_err=True`` → (value, stderr): Φ₁ is a STOCHASTIC estimate like
        any trace read — the bar is the scatter of per-probe Φ₁ values."""
        if self.N is None:
            raise OperatorAccessError("Spectral.effective_rank needs N (the operator dimension)")
        if with_err and (not self.probe_sizes or len(self.probe_sizes) < 2):
            raise OperatorAccessError("error bars need the probe structure from "
                                      "Spectral.of with probes >= 2")
        smax = float(np.max(np.abs(self.nodes))) if self.nodes.size else 0.0
        if smax == 0.0:
            return (0.0, 0.0) if with_err else 0.0
        _, exp2 = math.frexp(smax)
        u = np.ldexp(self.nodes, -exp2)
        m1 = float(self.N) * float(np.sum(self.weights * u))
        m2 = float(self.N) * float(np.sum(self.weights * (u * u)))
        val = float(m1 * m1 / m2) if m2 > 0.0 else 0.0
        if not with_err:
            return val
        p = len(self.probe_sizes)
        used = int(np.sum(self.probe_sizes))
        u_at, wt_at = u[used:], self.weights[used:]
        m1_atom = float(self.N) * float(np.sum(wt_at * u_at))
        m2_atom = float(self.N) * float(np.sum(wt_at * (u_at * u_at)))
        ests, i = [], 0
        for sz in self.probe_sizes:
            nd, wt = u[i:i + sz], self.weights[i:i + sz] * p
            mm1 = float(self.N) * float(np.sum(wt * nd)) + m1_atom
            mm2 = float(self.N) * float(np.sum(wt * (nd * nd))) + m2_atom
            ests.append(mm1 * mm1 / mm2 if mm2 > 0.0 else 0.0)
            i += sz
        return val, float(np.std(ests, ddof=1) / np.sqrt(p))

    # ── internals ─────────────────────────────────────────────────────────────
    def _derived(self, matvec, *operands):
        """The response of an operator derived from this one (+, @, reprobe),
        harvested with THIS read's Krylov depth and seed; the ``KrylovCert`` is
        attached when every operand carried one (a certified read composes into
        a certified read, never into a silently uncertified one)."""
        k, seed, _ = getattr(self, "_probe_args", None) or (None, 0, 0)
        kw = {} if k is None else {"k": int(k)}
        out = type(self).of(matvec, self.N, seed=int(seed), **kw)
        if k is not None:
            out._probe_args = (int(k), int(seed), 0)
        if all(getattr(o, "_krylov_cert", None) is not None for o in (self,) + operands):
            from ._certificate import krylov_certificate
            out._krylov_cert = krylov_certificate(out, krylov_dim=k, seed=int(seed))
        return out

    def _require_matvec(self, other):
        """Both operands must carry a live operator on the same R^N, and neither
        may have been changed in place since it was probed (the fingerprint of
        EACH operand is checked, so a mutated operator cannot enter + or @)."""
        if self.matvec is None or other.matvec is None or self.N != other.N:
            raise OperatorAccessError("composition needs both operands' matvecs on the same R^N")
        for s in (self, other):
            fp = getattr(s, "_fp", None)
            if fp is not None and _fingerprint_moved(s.matvec, fp):
                raise OperatorAccessError(_MUTATED)

    def __repr__(self) -> str:
        if self.nodes.size == 0:
            return f"{type(self).__name__}(N={self.N}, empty)"
        lo, hi = self.extreme()
        caps = ",".join(self.capabilities) or "measure-only"
        if self.N is None:
            return (f"{type(self).__name__}(N=None, support=[{lo:.3g}, {hi:.3g}], "
                    f"nodes={self.nodes.size}, caps={caps})")
        return (f"{type(self).__name__}(N={self.N}, support=[{lo:.3g}, {hi:.3g}], "
                f"eff_rank={self.effective_rank():.1f}, caps={caps})")



def grad_trace(matvec: Operator, dmatvecs: Any,
               fprime: Callable[[np.ndarray], np.ndarray],
               N: Optional[int] = None, k: int = 48, probes: int = 16,
               seed: int = 0, with_err: bool = False):
    """∂/∂θ_j Tr f(A(θ)) — DIFFERENTIABLE spectral reads, matrix-free.

    For a smooth parametric symmetric family A(θ), the exact identity
        d/dθ_j Tr f(A) = Tr( f'(A) · ∂A/∂θ_j )
    is estimated by Hutchinson probes shared across ALL parameters: per probe
    z, ONE Krylov chain u = f'(A)z (`apply`), then every component is the
    cheap inner product u·(∂A/∂θ_j z).  Cost: probes × (one apply + one
    matvec per parameter).

    matvec    : A(θ) at the current θ (callable / LinearOperator / sparse /
                dense — the usual four).
    dmatvecs  : ∂A/∂θ_j as ONE operator or a LIST of them (same four forms).
    fprime    : the DERIVATIVE f' as a callable on eigenvalues — you state
                what you differentiate (e.g. f=log → fprime=lambda x: 1/x:
                the log-det gradient; f=x² → 2x: a sharpness regularizer).
    with_err=True → (grad, stderr) per component, the probe scatter.

    This is the socket that makes spectral REGULARIZERS trainable: penalize
    log-det / sharpness / effective rank during optimization by feeding this
    gradient to the optimizer (wrap in torch.autograd.Function for autograd;
    the estimator itself is framework-agnostic).

    Note: stochastic like any trace read — the SAME probes are reused
    across parameters, so component errors are correlated (a common scale,
    harmless for descent directions); raise `probes` to tighten.
    """
    _count("k", k)
    _count("probes", probes)
    matvec, N = _as_operator(matvec, N)
    single = callable(dmatvecs) or hasattr(dmatvecs, "shape")
    dms = [dmatvecs] if single else list(dmatvecs)
    dms = [_as_operator(d, N)[0] for d in dms]
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((probes, N)).T           # same draws as a per-probe loop
    _, xp, ref = _probe_operator(matvec, N)
    if xp is not None:                               # device operator: probes moved once
        Z = xp.asarray(Z, like=ref)
    U = apply(matvec, fprime, Z, k=k) if probes > 1 else \
        apply(matvec, fprime, Z[:, 0], k=k)[:, None]  # ONE block Krylov chain
    ests = np.empty((probes, len(dms)))
    for j, dm in enumerate(dms):
        if xp is not None:
            ests[:, j] = (_cdots(U, dm(Z)).real if probes > 1 and _supports_block_xp(dm, N, xp, ref)
                          else [_rvdot(U[:, r], dm(Z[:, r])) for r in range(probes)])
        elif probes > 1 and _supports_block(dm, N):
            ests[:, j] = np.real(np.einsum('np,np->p', U.conj(), np.asarray(dm(Z))))
        else:
            for r in range(probes):
                ests[r, j] = float(np.real(np.vdot(U[:, r], np.asarray(dm(Z[:, r])))))
    g = ests.mean(axis=0)
    if with_err:
        se = ests.std(axis=0, ddof=1) / np.sqrt(probes)
        return (float(g[0]), float(se[0])) if single else (g, se)
    return float(g[0]) if single else g


# ── LOCAL response (probe the operator from a CHOSEN vector, not random) ──────
def local_spectrum(matvec: Operator, v: ArrayLike, k: int = 48
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """The local spectral measure seen from vector v:  μ_v = Σ_i |⟨v|ψ_i⟩|² δ(λ_i).

    One Lanczos from v → Ritz nodes + first-component² weights.  This is the
    vector-resolved response; with v = e_i it is the LOCAL density of states
    (LDOS) at site i.  ``operator.probe`` averages this over random v (→ the trace);
    here you choose v.  Returns (nodes, weights), weights summing to ‖v‖²-norm 1.
    """
    if k < 1:
        raise InvalidArgument("k must be >= 1")
    if hasattr(matvec, "shape"):        # LinearOperator / sparse / ndarray
        matvec, _ = _as_operator(matvec)
    al, be, _ = _lanczos_at(matvec, v, k)
    kk = len(al)
    theta, S = _eigh_tridiag(al, be[:kk - 1])
    return theta, S[0, :] ** 2


def local_density(matvec: Operator, v: ArrayLike, xs: ArrayLike, k: int = 48,
                  eta: float = 0.1, typical: bool = False) -> np.ndarray:
    """LDOS / vector-resolved density  ρ_v(x) = Σ_i |⟨v|ψ_i⟩|² · L_η(x − λ_i),
    a Lorentzian-smoothed local_spectrum (matrix-free, one Lanczos from v).

    v may be a BLOCK (N, S) of probe vectors (e.g. sites: ``np.eye(N)[:, sites]``):
    the S local densities are harvested together (one block Lanczos when the
    operator is real symmetric and block-capable) and AVERAGED — the arithmetic
    mean by default; ``typical=True`` → the GEOMETRIC mean
        ρ_typ(x) = exp( mean_s ln ρ_s(x) ),
    the typical LDOS, Anderson localization's order parameter: it tracks the
    mean in an extended phase and collapses where states localize (the
    ratio ∫ρ_typ/∫ρ_mean is the dial).  Note: η sets a floor — ρ_typ cannot
    fall below the Lorentzian tails, so resolve the localized phase with η
    below the local level spacing (and k large enough to resolve it).
    """
    _positive("eta", eta)
    _count("k", k)
    xs = np.asarray(xs, float)
    lor = lambda th, w: (w[None, :] * (eta / np.pi)
                         / ((xs[:, None] - th[None, :]) ** 2 + eta ** 2)).sum(1)
    xv = _xp(v)
    V = v if xv is not None else np.asarray(v)
    if len(V.shape) == 1:
        if typical:
            raise OperatorAccessError("typical=True needs a block of probe vectors (N, S)")
        return lor(*local_spectrum(matvec, V, k))
    if len(V.shape) != 2 or V.shape[1] < 1:
        raise ShapeError("v must be a vector (N,) or a block (N, S)")
    if hasattr(matvec, "shape"):
        matvec, _ = _as_operator(matvec)
    N, S = V.shape
    if np.any((xv.colnorms(V) if xv is not None else np.linalg.norm(V, axis=0)) == 0.0):
        raise DomainError("probe/seed vector is (near) zero")
    is_c, xp, ref = _probe_operator(matvec, N)
    xp = xv or xp
    if xp is not None:                                       # device block → device recurrence
        Vd = V if xv is not None else xp.asarray(V, like=ref)
        if S > 1 and not is_c and not xp.iscomplex(Vd) and _supports_block_xp(matvec, N, xp, Vd):
            rules = _gauss_rules(_finite_tridiags(_lanczos_block_xp(matvec, Vd, k, xp)))
        else:
            rules = [local_spectrum(matvec, Vd[:, s], k) for s in range(S)]
    elif (S > 1 and not np.iscomplexobj(V) and not is_c
            and _supports_block(matvec, N)):
        rules = _gauss_rules(_finite_tridiags(_lanczos_block(matvec, np.asarray(V, float), k)))
    else:
        rules = [local_spectrum(matvec, V[:, s], k) for s in range(S)]
    rho = np.array([lor(th, w) for th, w in rules])          # (S, len(xs))
    if typical:
        return np.exp(np.mean(np.log(np.maximum(rho, 1e-300)), axis=0))
    return rho.mean(axis=0)


def from_measure(nodes: ArrayLike, weights: ArrayLike, k: Optional[int] = None,
                 ref_measure: Optional[Tuple[ArrayLike, ArrayLike]] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """The INVERSE response transform: a spectral measure (nodes, weights) → the
    Jacobi (tridiagonal) operator whose e₀-measure it is, as (α, β) — diagonal and
    POSITIVE off-diagonal.

    Run Lanczos on diag(nodes) from the start vector √weights — the exact
    inverse of the e₀-MEASURE read (the Stieltjes / Gauss-quadrature
    construction: `from_measure(*local_spectrum(J, e0))` recovers (α, β)).
    `operator.probe`'s random-probe average recovers the NODES of J but pushes
    weights toward 1/N — it is not the inverse for non-uniform weights;
    `local_spectrum` is.  Recovers a
    well-conditioned / smooth operator to ~machine precision; the long recurrence
    is genuinely ill-conditioned when the weights span many orders of magnitude
    (sharp operators) — the inverse spectral problem's intrinsic difficulty.

    ``ref_measure=(nodes0, weights0)`` — a TRUNCATED measure: (nodes, weights)
    are only the lowest M atoms of the operator, and ref is the full measure
    of a known reference operator H₀ (e.g. the free Laplacian of a
    Sturm–Liouville / Jacobi problem H = H₀ + diag(q)).  The tail is
    completed from the reference, shifted by the Weyl mean
    B̂ = mean(λ[n] − λ₀[n]) over the upper half of the observed window, with
    the reference tail weights rescaled to the missing mass 1 − Σw.  Without
    it the recursion breaks down after M steps (rank M); an unshifted tail
    leaves an O(B) step at mode M.
    Note: the completion assumes the high modes differ from H₀ by a
    constant shift (the leading Weyl correction) — exact for the mean of q,
    blind to its higher Fourier content beyond the observed window.
    """
    if k is not None:
        _count("k", k)
    if (isinstance(nodes, np.ndarray) and nodes.dtype == np.float64
            and isinstance(weights, np.ndarray) and weights.dtype == np.float64):
        lam, w = nodes, weights
    else:
        nd_raw, wt_raw = np.asarray(nodes), np.asarray(weights)
        for arr_r, label in ((nd_raw, "nodes"), (wt_raw, "weights")):
            if arr_r.dtype == object or arr_r.dtype == np.bool_ or not np.issubdtype(arr_r.dtype, np.number):
                raise UnsupportedType(f"from_measure {label} must be numeric, got dtype {arr_r.dtype}")
            if np.iscomplexobj(arr_r) and np.any(arr_r.imag != 0):
                raise DomainError(f"from_measure {label} must be real")
        lam = np.asarray(nd_raw.real if np.iscomplexobj(nd_raw) else nd_raw, dtype=float)
        w = np.asarray(wt_raw.real if np.iscomplexobj(wt_raw) else wt_raw, dtype=float)
    if lam.ndim != 1 or w.ndim != 1 or lam.size == 0 or lam.size != w.size:
        raise ShapeError("from_measure needs non-empty 1-D nodes and weights of equal length")
    if not (np.all(np.isfinite(lam)) and np.all(np.isfinite(w))):
        raise NonFiniteInput("from_measure nodes and weights must be finite")
    if np.any(w < 0.0):
        raise DomainError("from_measure weights must be non-negative")
    w_max = float(np.max(w))
    if w_max <= 0.0:
        raise DomainError("from_measure weights must have positive total mass")
    if ref_measure is not None:
        o = np.argsort(lam); lam, w = lam[o], w[o]
        l0_raw, w0_raw = np.asarray(ref_measure[0]), np.asarray(ref_measure[1])
        if ((np.iscomplexobj(l0_raw) and np.any(l0_raw.imag != 0))
                or (np.iscomplexobj(w0_raw) and np.any(w0_raw.imag != 0))):
            raise DomainError("ref_measure nodes and weights must be real")
        l0 = np.asarray(l0_raw.real if np.iscomplexobj(l0_raw) else l0_raw, dtype=float)
        w0 = np.asarray(w0_raw.real if np.iscomplexobj(w0_raw) else w0_raw, dtype=float)
        if l0.ndim != 1 or w0.ndim != 1 or l0.size != w0.size:
            raise ShapeError("ref_measure must be a pair of 1-D arrays of equal length")
        if not (np.all(np.isfinite(l0)) and np.all(np.isfinite(w0))):
            raise NonFiniteInput("ref_measure nodes and weights must be finite")
        if np.any(w0 < 0.0):
            raise DomainError("ref_measure weights must be non-negative")
        o0 = np.argsort(l0); l0, w0 = l0[o0], w0[o0]
        M = len(lam)
        if len(l0) <= M:
            raise ShapeError(f"ref_measure needs more atoms ({len(l0)}) than the "
                             f"observed prefix ({M}) to complete a tail")
        w_sum = float(w.sum())
        if not math.isfinite(w_sum) or w_sum > 1.0 + 1e-8:
            raise DomainError(f"observed prefix weights sum to {w_sum:.6g} > 1; cannot complete tail")
        missing = 1.0 - w_sum
        if missing > 1e-12:
            B = float(np.mean(lam[M // 2:] - l0[M // 2:M]))
            tail = float(w0[M:].sum())
            scale = (missing / tail) if tail > 0.0 else 0.0
            if scale > 0.0:
                lam = np.concatenate([lam, l0[M:] + B])
                w = np.concatenate([w, w0[M:] * scale])
                w_max = max(w_max, float(np.max(w)))
    v0 = np.sqrt(w / w_max)
    return _lanczos(lambda x: lam * x, v0, min(int(k), len(lam)) if k is not None else len(lam))


def synthesize(nodes: ArrayLike, weights: ArrayLike, k: Optional[int] = None
               ) -> Tuple[np.ndarray, np.ndarray]:
    """CONSTRUCT an operator with the prescribed spectral measure — the
    discoverable verb (1.4+) for `from_measure` (the same function; both
    names stay, `from_measure` remains the precise synonym)."""
    return from_measure(nodes, weights, k=k)


def from_eigenbasis(eigenvalues: ArrayLike, eigenvectors: ArrayLike
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct a Jacobi (tridiagonal) operator's band from its FULL
    eigendecomposition A = V·diag(λ)·Vᵀ — EXACT (machine precision) for ANY
    operator, sharp or smooth, because it reads the tridiagonal entries of VΛVᵀ
    directly:

        diag_j = Σ_i λ_i v_i[j]² ,    off_j = Σ_i λ_i v_i[j] v_i[j+1].

    Unlike `from_measure` (ONE boundary probe — compressed, but ill-conditioned
    for sharp operators because far-from-boundary modes are invisible), this uses
    the FULL eigenbasis (every eigenvector component), so it is well-conditioned
    everywhere — at the cost of needing the whole spectral data, not just the
    boundary measure.  Returns (diag, off-diagonal).
    """
    lam_raw, V_raw = np.asarray(eigenvalues), np.asarray(eigenvectors)
    for arr_r, label in ((lam_raw, "eigenvalues"), (V_raw, "eigenvectors")):
        if arr_r.dtype == object or arr_r.dtype == np.bool_ or not np.issubdtype(arr_r.dtype, np.number):
            raise UnsupportedType(f"from_eigenbasis {label} must be numeric, got dtype {arr_r.dtype}")
    if np.iscomplexobj(lam_raw) and np.any(lam_raw.imag != 0):
        raise DomainError("from_eigenbasis eigenvalues must be real (Hermitian operator)")
    lam = np.asarray(lam_raw.real if np.iscomplexobj(lam_raw) else lam_raw, dtype=float)
    V = np.asarray(V_raw, dtype=complex if np.iscomplexobj(V_raw) else float)
    if lam.ndim != 1 or V.ndim != 2 or V.shape[1] != lam.size or V.shape[0] == 0:
        raise ShapeError(f"expected 1-D eigenvalues (M,) and 2-D eigenvectors (N, M), got {lam.shape} and {V.shape}")
    if not (np.all(np.isfinite(lam)) and np.all(np.isfinite(V))):
        raise NonFiniteInput("from_eigenbasis inputs must be finite")
    if not np.iscomplexobj(V):
        return (V * V) @ lam, (V[:-1, :] * V[1:, :]) @ lam
    diag = (V.real * V.real + V.imag * V.imag) @ lam
    off_c = (V[:-1, :] * V[1:, :].conj()) @ lam
    scale = max(float(np.max(np.abs(lam))) if lam.size else 0.0, 1e-300)
    if off_c.size == 0 or np.all(np.abs(off_c.imag) <= 16.0 * float(np.finfo(float).eps) * scale):
        return diag, off_c.real
    return diag, off_c

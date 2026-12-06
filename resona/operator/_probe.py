"""The single probing verb of the operator subsystem."""
from __future__ import annotations

import functools
import types

import numpy as np

from .._core._backend import _as_operator, _host, _probe_operator, _snapshot, _to, _xp
from .._core.errors import DemandViolated, InvalidArgument, NotHermitian
from ._certificate import krylov_certificate
from ._cloud import cloud as _cloud
from ._spectrum import HermitianSpectrum

__all__ = ["probe"]


def _dense_hermiticity_defect(A):
    """‖A − Aᴴ‖_F / ‖A‖_F for a dense square numpy operand, else None."""
    if not isinstance(A, np.ndarray) or A.ndim != 2 or A.shape[0] != A.shape[1]:
        return None
    nrm = float(np.linalg.norm(A))
    if nrm == 0.0:
        return 0.0
    return float(np.linalg.norm(A - A.conj().T)) / nrm


def _is_array(v):
    return isinstance(v, np.ndarray) or _xp(v) is not None


def _copy_value(v):
    """(a private copy of an array or a sparse matrix, True); anything else (v, False)."""
    if _is_array(v):
        return _snapshot(v), True
    if hasattr(v, "toarray") and hasattr(v, "copy") and hasattr(v, "shape"):   # scipy sparse
        return v.copy(), True
    return v, False


def _snapshot_callable(f):
    """``f`` with the arrays it closes over copied, so that a later in-place change
    of the caller's array cannot alter the operator being probed.

    Covered: arrays and sparse matrices held in closure cells or default values of
    a Python function (``lambda v: A @ v``), and the array behind a bound method
    (``A.dot``, ``A.__matmul__``).  Arrays reached through module globals or
    through other objects are not copied; the fingerprint guard of the returned
    spectrum still detects their mutation on reuse."""
    owner = getattr(f, "__self__", None)
    if owner is not None and not isinstance(owner, types.ModuleType):
        copied, did = _copy_value(owner)
        if did:
            if isinstance(f, types.MethodType):
                return types.MethodType(f.__func__, copied)
            name = getattr(f, "__name__", None)
            if name is not None and hasattr(copied, name):
                return getattr(copied, name)
        return f
    if not isinstance(f, types.FunctionType):
        return f
    changed = False
    cells = []
    for c in f.__closure__ or ():
        try:
            v = c.cell_contents
        except ValueError:                       # empty cell
            cells.append(c)
            continue
        nv, did = _copy_value(v)
        changed |= did
        cells.append(types.CellType(nv) if did else c)
    defaults = f.__defaults__
    if defaults:
        new = []
        for v in defaults:
            nv, did = _copy_value(v)
            changed |= did
            new.append(nv)
        defaults = tuple(new)
    if not changed:
        return f
    g = types.FunctionType(f.__code__, f.__globals__, f.__name__, defaults, tuple(cells) or None)
    g.__kwdefaults__ = f.__kwdefaults__
    functools.update_wrapper(g, f, assigned=("__module__", "__name__", "__qualname__", "__doc__"), updated=())
    g.__dict__.update(f.__dict__)
    return g


def _adjoint_defect(matvec, N, seed=0x5EED):
    """(|⟨y, A x⟩ − ⟨A y, x⟩| / (‖A x‖‖y‖ + ‖A y‖‖x‖), unit roundoff of the output)
    on two Gaussian vectors — two matvecs.  For a dense matrix the ratio estimates
    ‖A − Aᴴ‖_F/‖A‖_F up to an O(1) factor."""
    is_c, xp, ref = _probe_operator(matvec, N)
    rng = np.random.default_rng(seed)
    x, y = rng.standard_normal(N), rng.standard_normal(N)
    if is_c and xp is None:
        x = x + 1j * rng.standard_normal(N)
        y = y + 1j * rng.standard_normal(N)
    put = (lambda a: a) if xp is None else (lambda a: _to(a, ref))
    Ax, Ay = matvec(put(x)), matvec(put(y))
    Ax, Ay = np.asarray(_host(Ax)).reshape(-1), np.asarray(_host(Ay)).reshape(-1)
    eps = float(np.finfo(np.result_type(Ax.dtype, np.float32)).eps)
    den = float(np.linalg.norm(Ax) * np.linalg.norm(y) + np.linalg.norm(Ay) * np.linalg.norm(x))
    if den == 0.0:
        return 0.0, eps
    return float(abs(np.vdot(y, Ax) - np.vdot(Ay, x))) / den, eps


def probe(A, n=None, *, hermitian=True, krylov_dim=48, probes=None, seed=0, **options):
    """Probe an operator and return its spectral read.

    probe(A, n=None, *, hermitian=True, krylov_dim=48, probes=None, seed=0, ...)

    ``A``: a dense array, a sparse matrix / LinearOperator, or a callable
    matvec (then ``n`` is the dimension).  ``hermitian=True`` runs stochastic
    Lanczos quadrature and returns a ``HermitianSpectrum``; ``hermitian=False``
    pools Arnoldi Ritz values and returns a ``NonHermitianSpectrum``.
    ``probes`` defaults to 8 (Hermitian) or 4 (non-Hermitian).  Further keyword
    options are those of the chosen engine (``engine``, ``reorth``, ``deflate``,
    … for the Hermitian read), plus

    ``snapshot=True``  copy the arrays a callable closes over (cells, defaults,
                       the array behind a bound method), so that a later
                       in-place change of the caller's array cannot alter the read
    ``certify=True``   attach the ``KrylovCert`` (``hermitian=True``; one extra
                       Lanczos run of ``krylov_dim`` steps): Frobenius–Paige
                       residual and orthogonality of the Lanczos relation and the
                       ``hidden_spike_alert`` (see ``HermitianSpectrum.krylov_cert``)

    The demand of ``hermitian=True`` is a self-adjoint operator.  A dense numpy
    operand with ‖A − Aᴴ‖_F > 8·ε·√n·‖A‖_F raises ``NotHermitian``; any other
    operand (callable, LinearOperator, sparse, device array) is tested with
    two matvecs, and |⟨y, Ax⟩ − ⟨Ay, x⟩| / (‖Ax‖‖y‖ + ‖Ay‖‖x‖) > 64·ε·√n
    raises ``DemandViolated``.  Asymmetry at the rounding level passes.
    """
    if hermitian not in (True, False):
        raise InvalidArgument(f"hermitian must be True or False, got {hermitian!r}")
    if probes is None:
        probes = 8 if hermitian else 4
    snapshot = options.pop("snapshot", True)
    certify = options.pop("certify", True)
    if snapshot not in (True, False) or certify not in (True, False):
        raise InvalidArgument("snapshot and certify must be True or False")
    if snapshot and callable(A) and not hasattr(A, "shape"):
        A = _snapshot_callable(A)
    if not hermitian:
        if options:
            raise InvalidArgument(f"unknown options for hermitian=False: {sorted(options)}")
        return _cloud(A, n, k=krylov_dim, probes=probes, seed=seed)
    d = _dense_hermiticity_defect(A)
    extra = 0
    if d is not None:
        eps = float(np.finfo(np.result_type(A.dtype, np.float32)).eps)
        if d > 8.0 * eps * np.sqrt(A.shape[0]):
            raise NotHermitian(
                f"dense operand is not Hermitian (‖A − Aᴴ‖_F/‖A‖_F = {d:.3g}); "
                "use probe(A, hermitian=False)")
    else:
        mv, N = _as_operator(A, n)
        dd, eps = _adjoint_defect(mv, N)
        extra = 3
        if dd > 64.0 * eps * np.sqrt(N):
            raise DemandViolated(
                f"probe(hermitian=True) demands a self-adjoint operator; the adjoint test "
                f"|⟨y, Ax⟩ − ⟨Ay, x⟩| reads a relative defect {dd:.3g} "
                f"(> 64·ε·√n = {64.0 * eps * np.sqrt(N):.3g}); use probe(A, hermitian=False)")
    s = HermitianSpectrum.of(A, n, k=krylov_dim, probes=probes, seed=seed, **options)
    s._probe_args = (int(krylov_dim), int(seed), extra)
    if certify and s.matvec is not None:
        s._krylov_cert = krylov_certificate(s, krylov_dim=krylov_dim, seed=seed, extra_matvecs=extra)
    return s

"""The single probing verb of the operator subsystem."""
from __future__ import annotations

import functools
import inspect
import math
import numbers
import types

import numpy as np

from .._core._backend import _require_self_adjoint, _safe_host_norm, _snapshot, _xp
from .._core.errors import InvalidArgument
from ._certificate import krylov_certificate
from ._cloud import cloud as _cloud
from ._spectrum import HermitianSpectrum

__all__ = ["probe"]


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


def _exact_matrix_moments(A):
    """Return ``(Re Tr(A), ‖A‖_F)`` for an explicit matrix without moving device
    matrices to the host (only two Python floats return); ``None`` for callables."""
    if isinstance(A, np.ndarray) and A.ndim == 2 and A.shape[0] == A.shape[1]:
        return float(np.trace(A).real), _safe_host_norm(A)
    xa = _xp(A)
    if xa is not None and len(getattr(A, "shape", ())) == 2 and A.shape[0] == A.shape[1]:
        try:
            diag = xa.mod.diagonal(A)
            tr1 = float(xa.mod.real(xa.mod.sum(diag))) if xa.iscomplex(diag) else float(xa.mod.sum(diag))
            fro = float(xa.norm(A))
            if math.isfinite(tr1) and math.isfinite(fro):
                return tr1, fro
        except Exception:
            return None
    if hasattr(A, "diagonal") and hasattr(A, "data") and len(getattr(A, "shape", ())) == 2 and A.shape[0] == A.shape[1]:
        try:
            tr1 = float(np.sum(np.asarray(A.diagonal()).real))
            fro = _safe_host_norm(np.asarray(A.data))
            if math.isfinite(tr1) and math.isfinite(fro):
                return tr1, fro
        except Exception:
            return None
    return None


_UNSET = object()
_HERM_OPTS = frozenset({"engine", "deflate", "reorth"})


def probe(A, n=None, *, hermitian=True, krylov_dim=_UNSET, probes=None, seed=0, **options):
    """Probe an operator and return its spectral read.

    probe(A, n=None, *, hermitian=True, krylov_dim=48, probes=None, seed=0, ...)

    ``A``: a dense array, a sparse matrix / LinearOperator, or a callable
    matvec (then ``n`` is the dimension).  ``hermitian=True`` runs stochastic
    Lanczos quadrature and returns a ``HermitianSpectrum``; ``hermitian=False``
    pools Arnoldi Ritz values and returns a ``NonHermitianSpectrum``.
    ``probes`` defaults to 8 (Hermitian) or 4 (non-Hermitian).  ``k`` is
    accepted as an alias of ``krylov_dim``, and ``certified`` as an alias of
    ``certify``.  Further keyword options are those of the chosen engine
    (``engine``, ``reorth``, ``deflate`` for the Hermitian read), plus

    ``snapshot=True``  copy the arrays a callable closes over (cells, defaults,
                       the array behind a bound method), so that a later
                       in-place change of the caller's array cannot alter the read
    ``certify=True``   attach the ``KrylovCert`` (``hermitian=True``; one extra
                       Lanczos run of ``krylov_dim`` steps): Frobenius–Paige
                       residual and orthogonality of the Lanczos relation and the
                       ``hidden_spike_alert`` (see ``HermitianSpectrum.krylov_cert``).
                       It holds ONE basis, (n, krylov_dim + 1), on the operator's
                       own device — no length-n vector crosses to the host, only
                       scalars and the (k+1)×(k+1) Gram matrix.  Pass
                       ``certify=False`` together with ``reorth=False`` or
                       ``engine="kpm"`` for strictly O(n) memory

    The demand of ``hermitian=True`` is a self-adjoint operator.  A dense numpy
    operand with ‖A − Aᴴ‖_F > 8·ε·√n·‖A‖_F raises ``NotHermitian``; any other
    operand (callable, LinearOperator, sparse, device array) is tested with
    two matvecs, and |⟨y, Ax⟩ − ⟨Ay, x⟩| / (‖Ax‖‖y‖ + ‖Ay‖‖x‖) > 64·ε·√n
    raises ``DemandViolated``.  Asymmetry at the rounding level passes.  The
    same gate stands in front of every DERIVED read — ``sA + sB``,
    ``sA @ sB`` (self-adjoint only for commuting operands) and
    ``s.reprobe(g)`` — so none of them can return a Hermitian response for an
    operator that has none.
    """
    if hermitian not in (True, False):
        raise InvalidArgument(f"hermitian must be True or False, got {hermitian!r}")
    if "k" in options:
        if krylov_dim is not _UNSET:
            raise InvalidArgument("probe: pass either krylov_dim or k, not both")
        krylov_dim = options.pop("k")
    elif krylov_dim is _UNSET:
        krylov_dim = 48
    if isinstance(krylov_dim, bool) or not isinstance(krylov_dim, numbers.Integral) or int(krylov_dim) < 1:
        raise InvalidArgument(f"krylov_dim must be an integer >= 1, got {krylov_dim!r}")
    krylov_dim = int(krylov_dim)
    if probes is None:
        probes = 8 if hermitian else 4
    snapshot = options.pop("snapshot", True)
    has_certify = "certify" in options
    has_certified = "certified" in options
    if has_certify and has_certified:
        raise InvalidArgument("probe: pass either certify or certified, not both")
    certify = options.pop("certified") if has_certified else options.pop("certify", True)
    if snapshot not in (True, False) or certify not in (True, False):
        raise InvalidArgument("snapshot and certify must be True or False")
    if snapshot and callable(A) and not hasattr(A, "shape"):
        A = _snapshot_callable(A)
    if not hermitian:
        if options:
            raise InvalidArgument(f"unknown options for hermitian=False: {sorted(options)}")
        return _cloud(A, n, k=krylov_dim, probes=probes, seed=seed)
    unknown = set(options) - _HERM_OPTS
    if unknown:
        raise InvalidArgument(f"unknown options for probe: {sorted(unknown)}")
    import math
    extra = _require_self_adjoint(A, n)
    exact_mom = _exact_matrix_moments(A) if certify else None
    s = HermitianSpectrum.of(A, n, k=krylov_dim, probes=probes, seed=seed, **options)
    s._probe_args = (int(krylov_dim), int(seed), extra)
    if exact_mom is not None:
        s._exact_moments = exact_mom
    if certify and s.matvec is not None:
        s._krylov_cert = krylov_certificate(s, krylov_dim=krylov_dim, seed=seed, extra_matvecs=extra)
    return s


probe.__signature__ = inspect.Signature([
    inspect.Parameter("A", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    inspect.Parameter("n", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None),
    inspect.Parameter("hermitian", inspect.Parameter.KEYWORD_ONLY, default=True),
    inspect.Parameter("krylov_dim", inspect.Parameter.KEYWORD_ONLY, default=48),
    inspect.Parameter("probes", inspect.Parameter.KEYWORD_ONLY, default=None),
    inspect.Parameter("seed", inspect.Parameter.KEYWORD_ONLY, default=0),
    inspect.Parameter("options", inspect.Parameter.VAR_KEYWORD),
])

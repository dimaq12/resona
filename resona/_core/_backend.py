"""Array-backend layer shared by every subsystem.

Inputs are dispatched on their array namespace *before* any arithmetic: numpy
arrays take the host code paths unchanged; torch / CuPy / array-API arrays stay
on their device (zero copy).  torch is never imported by resona itself: it is
only looked up when the caller's arrays already are torch tensors.

``namespace(*arrays)`` is the public entry point; the private helpers below are
the device-transparent primitives the Krylov kernels are written in.
"""
from __future__ import annotations

import math
import sys
import warnings
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import numpy as np

from .errors import (DemandViolated, InvalidArgument, NonFiniteInput, NotHermitian,
                     OperatorAccessError, ShapeError, UnsupportedType)

Operator = Any
Func = Union[Callable[[np.ndarray], np.ndarray], str]
ArrayLike = Any

try:                                   # optional C99 kernels (setup.py builds them when a compiler exists)
    from . import _accel as _ACCEL
except ImportError:                    # pure-numpy fallback: same results
    _ACCEL = None

def _check_finite(*arrays):
    """Refuse NaN / Inf in harvested recurrence coefficients (host arrays)."""
    for a in arrays:
        if a is not None and not np.all(np.isfinite(np.asarray(a))):
            raise NonFiniteInput("operator produced non-finite values")


def _promote_vec(v, *, complex_out: bool = False):
    """Centralised working-dtype normalisation for vectors / right-hand-side blocks.

    Rejects non-numeric / object inputs (``UnsupportedType``) and non-finite entries
    (``NonFiniteInput``) before any inner product, norm or reduction can overflow a
    narrow integer or half-precision type.  Host arrays promote to float64 or
    complex128 (zero-copy when already float64 / complex128); device tensors keep
    float32 / float64 / complex64 / complex128 and promote integer / boolean / fp16
    tensors to float64 on their own device.
    """
    xp = _xp(v)
    if xp is None:
        arr = np.asarray(v)
        if arr.dtype == object or not (np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_):
            raise UnsupportedType(f"vector must be numeric, got dtype {arr.dtype}")
        if complex_out or np.iscomplexobj(arr):
            out = arr if arr.dtype == np.complex128 else arr.astype(np.complex128)
        else:
            out = arr if arr.dtype == np.float64 else arr.astype(np.float64)
        if not np.all(np.isfinite(out)):
            raise NonFiniteInput("input vector contains NaN or inf")
        return out
    dt = _dtype_of(v)
    if dt == object or not (np.issubdtype(dt, np.number) or dt == np.bool_):
        raise UnsupportedType(f"vector must be numeric, got dtype {dt}")
    if complex_out:
        out = xp.as_complex(v if dt.kind in "fc" and dt != np.float16 else _astype(v, np.float64))
    elif dt.kind in "biu" or dt == np.float16:
        out = _astype(v, np.float64)
    else:
        out = v
    if not np.isfinite(xp.norm(out)):
        raise NonFiniteInput("input vector contains NaN or inf")
    return out


def _supports_block(matvec, N):
    """True iff `matvec` correctly maps an (N, m) block column-wise.

    Verified, not assumed: one block call on a 2-column test block must return
    shape (N, 2) with column 0 equal to the single-vector result.  Costs 2 extra
    matvecs — negligible next to the k·probes harvest, and it buys BLAS-3.
    """
    x = np.cos(np.arange(N) * 0.7) + 0.1            # deterministic, generic test vectors
    X = np.column_stack([x, np.sin(np.arange(N) * 0.3) - 0.2])
    try:
        Y = np.asarray(matvec(X.copy()))
        if Y.shape != X.shape or not np.issubdtype(Y.dtype, np.number):
            return False
        y0 = np.asarray(matvec(x.copy()))
        return y0.shape == (N,) and np.allclose(Y[:, 0], y0, rtol=1e-10, atol=1e-300)
    except Exception:
        return False


def _is_complex_operator(matvec, N):
    """One deterministic matvec: does the operator live on C^N?"""
    return _probe_operator(matvec, N)[0]


# ── array-namespace dispatch: invisible GPU/device support ───────────────────
# A matvec that consumes and returns torch / cupy / array-API arrays runs the
# SAME recurrences on its own device — zero new API.  Dispatch happens strictly
# BEFORE any arithmetic: numpy inputs take the exact code paths elsewhere in
# this file, bit-identically.  torch/cupy are referenced only here, and only
# when the user's arrays already are torch/cupy (so the import is a dict
# lookup, never a new dependency).

def _xp(x):
    """The array-namespace adapter for x, or None when x is numpy's business."""
    if isinstance(x, (np.ndarray, type)) or not hasattr(x, "shape"):
        return None
    ns = getattr(x, "__array_namespace__", None)
    if ns is not None:
        mod = ns()
        return None if mod is np else _XP(mod)   # numpy scalars carry it too
    mod = type(x).__module__.partition(".")[0]
    if mod in ("torch", "cupy"):                 # tensors predate the standard
        return _XP(__import__(mod))
    return None


class _XP:
    """The handful of operations the device-side recurrences need, expressed
    once over any array-API-style namespace (torch, cupy, array_api_strict…).
    Vectors live on the device; each method returning a Python scalar is a
    deliberate, tiny device→host sync — exactly the (α, β) coefficients."""

    def __init__(self, mod):
        self.mod = mod

    def _make(self, fn, x, dtype, like):
        try:
            return fn(x, dtype=dtype, device=like.device)
        except TypeError:                        # namespaces without device= or rejecting foreign ndarray
            if isinstance(x, np.ndarray):
                xl = x.tolist()
                try:
                    return fn(xl, dtype=dtype, device=like.device)
                except TypeError:
                    return fn(xl, dtype=dtype)
            return fn(x, dtype=dtype)

    def iscomplex(self, x):
        m = self.mod
        return x.dtype == getattr(m, "complex64", None) or x.dtype == m.complex128

    def cdtype(self, like):
        m = self.mod
        if self.iscomplex(like):
            return like.dtype
        return m.complex64 if like.dtype == m.float32 else m.complex128

    def asarray(self, x, like):
        """Host (numpy) → like's device; dtype follows `like` (fp32 stays fp32)."""
        dt = self.cdtype(like) if np.iscomplexobj(x) else like.dtype
        return self._make(self.mod.asarray, x, dtype=dt, like=like)

    def zeros(self, shape, like):
        return self._make(self.mod.zeros, shape, dtype=like.dtype, like=like)

    def as_complex(self, x):
        if self.iscomplex(x):
            return x
        dt, astype = self.cdtype(x), getattr(self.mod, "astype", None)
        if astype is not None:                   # array API
            return astype(x, dt)
        return x.to(dt) if hasattr(x, "to") else x.astype(dt)   # torch / cupy

    def conj(self, x):
        return self.mod.conj(x) if self.iscomplex(x) else x

    def norm(self, x):
        """‖x‖₂ → Python float."""
        try:
            return float(self.mod.linalg.vector_norm(x))
        except (AttributeError, TypeError):
            return float(self.mod.sum(self.mod.abs(x) ** 2)) ** 0.5

    def rdot(self, q, w):
        """Re⟨q, w⟩ → Python float."""
        s = self.mod.sum(self.conj(q) * w)
        return float(self.mod.real(s)) if self.iscomplex(s) else float(s)

    def vdot(self, q, w):
        """⟨q, w⟩ (conjugate-linear in q) → Python complex."""
        return complex(self.mod.sum(self.conj(q) * w))

    def host(self, x):
        """Small array → host numpy (the k×k eigh and (α, β) live on the host)."""
        if hasattr(x, "get"):                    # cupy
            return np.asarray(x.get())
        if hasattr(x, "detach"):                 # torch (also under autograd)
            x = x.detach()
        if hasattr(x, "cpu"):
            x = x.cpu()
        if hasattr(x, "resolve_conj") and x.is_conj():   # lazy conjugate bit blocks numpy/dlpack export
            x = x.resolve_conj()
        try:
            return np.asarray(x)
        except Exception:
            return np.from_dlpack(x)

    def colsum(self, X):
        """Σ over axis 0 → host numpy (one (p,)-sized sync per Lanczos step)."""
        return self.host(self.mod.sum(X, axis=0))

    def colnorms(self, X):
        return np.sqrt(self.colsum(self.mod.real(self.conj(X) * X)))

    def npdt(self, dt):
        """The numpy dtype of a namespace dtype (torch.float64 → float64)."""
        return dt if isinstance(dt, np.dtype) else np.dtype(str(dt).rpartition(".")[2])

    def dtype(self, npdt):
        """The namespace dtype of a numpy dtype (float64 → torch.float64)."""
        return getattr(self.mod, np.dtype(npdt).name)


def _host(x):
    """Device array → host numpy; host values pass through unchanged."""
    xp = _xp(x)
    return x if xp is None else xp.host(x)


def _asarray(x):
    """np.asarray that leaves device arrays where they are."""
    return x if _xp(x) is not None else np.asarray(x)


def _put(a, ref):
    """Host array → ref's device with its own dtype (identity when ref is None
    or a host array).  NumPy-protocol arrays (CuPy) go through ``like=``."""
    if ref is None or _xp(ref) is None:
        return a
    if hasattr(ref, "__array_function__"):
        return np.asarray(a, like=ref)
    return _xp(ref).asarray(a, like=ref)


# ── array helpers over numpy AND device arrays.  A numpy argument takes exactly
# the numpy call (bit-identical host path); a device array stays on its device.
# Scalars and per-column reads come back to the host (tiny syncs by design).

def _dtype_of(x):
    """numpy dtype of any array (torch.complex64 → complex64)."""
    xp = _xp(x)
    return np.asarray(x).dtype if xp is None else xp.npdt(x.dtype)


def _astype(x, dt, copy=True):
    """x cast to the NUMPY dtype dt, on x's device."""
    xp = _xp(x)
    if xp is None:
        return np.asarray(x).astype(dt, copy=copy)
    if hasattr(x, "to") and not hasattr(x, "get"):         # torch
        return x.to(xp.dtype(dt), copy=copy)
    if hasattr(x, "astype"):                               # cupy
        return x.astype(xp.dtype(dt), copy=copy)
    return xp.mod.astype(x, xp.dtype(dt))                  # array API


def _zeros(shape, dt, like):
    """np.zeros(shape, dt) on like's device."""
    xp = _xp(like)
    if xp is None:
        return np.zeros(shape, dt)
    return xp._make(xp.mod.zeros, shape, dtype=xp.dtype(dt), like=like)


def _safe_host_norm(x) -> float:
    """Euclidean / Frobenius 2-norm on host arrays, free of underflow and overflow."""
    x = np.asarray(x)
    if x.size == 0:
        return 0.0
    if x.dtype == np.float64:
        hi, lo = float(x.max()), float(x.min())
        amax = hi if hi >= -lo else -lo
        if not math.isfinite(amax) or amax == 0.0:
            return amax
        if 1e-145 < amax < 1e145:
            return float(np.linalg.norm(x))
        _, e2 = math.frexp(amax)
        return math.ldexp(float(np.linalg.norm(np.ldexp(x, -e2))), e2)
    with np.errstate(over="ignore", under="ignore"):
        n = float(np.linalg.norm(x))
    if 1e-145 < n < 1e145:
        return n
    ax = np.abs(x)
    amax = float(ax.max())
    if amax == 0.0 or not math.isfinite(amax):
        return amax
    _, e2 = math.frexp(amax)
    return math.ldexp(float(np.linalg.norm(np.ldexp(ax, -e2))), e2)


def _unit_and_norm(v):
    """Return ``(q, nv)`` with ``‖q‖₂ = 1`` and ``nv = ‖v‖₂`` across the full float64 range."""
    nv = _safe_host_norm(v)
    if nv == 0.0:
        return v, 0.0
    if 1e-145 < nv < 1e145:
        return v / nv, nv
    _, e2 = math.frexp(nv)
    if np.iscomplexobj(v):
        vs = np.ldexp(v.real, -e2) + 1j * np.ldexp(v.imag, -e2)
    else:
        vs = np.ldexp(v, -e2)
    nvs = math.ldexp(nv, -e2)
    return vs / nvs, nv


def _norm(x):
    """‖x‖₂ → Python float."""
    xp = _xp(x)
    return _safe_host_norm(x) if xp is None else xp.norm(x)


def _colnorms(X):
    """Column 2-norms → host numpy."""
    xp = _xp(X)
    return np.linalg.norm(X, axis=0) if xp is None else xp.colnorms(X)


def _cdots(X, Y):
    """Column-wise ⟨x_p, y_p⟩ (conjugate-linear in X) → host numpy."""
    xp = _xp(X)
    if xp is None:
        return np.einsum('np,np->p', X.conj(), Y)
    return xp.host(xp.mod.sum(xp.conj(X) * Y, axis=0))


def _copy(x):
    xp = _xp(x)
    if xp is None:
        return x.copy()
    if hasattr(x, "clone"):
        return x.clone()
    if hasattr(x, "copy"):
        return x.copy()
    return x * 1


def _iscomplex(x):
    return np.issubdtype(_dtype_of(x), np.complexfloating)


def _rvdot(a, b):
    """Re⟨a, b⟩ → Python float."""
    xp = _xp(a)
    return float(np.real(np.vdot(a, b))) if xp is None else xp.rdot(a, b)


def _eye(n, like):
    """np.eye(n) on like's device, like's dtype."""
    xp = _xp(like)
    return np.eye(n) if xp is None else _to(np.eye(n), like) if xp.mod.__name__ == "cupy" else \
        xp._make(xp.mod.eye, n, dtype=like.dtype, like=like)


def _svdvals(M):
    """Singular values (descending; batched over leading axes) → host numpy."""
    xp = _xp(M)
    if xp is None:
        return np.linalg.svd(M, compute_uv=False)
    sv = getattr(xp.mod.linalg, "svdvals", None)
    return xp.host(sv(M) if sv is not None else xp.mod.linalg.svd(M, compute_uv=False))


def _mean0(Y):
    """Column means as a (1, n) row, on Y's device."""
    if _xp(Y) is not None and hasattr(Y, "clone"):           # torch spells it dim/keepdim
        return Y.mean(0, keepdim=True)
    return Y.mean(axis=0, keepdims=True)


def _colstack(cols):
    """np.column_stack for host OR device columns."""
    xp = _xp(cols[0])
    return np.column_stack(cols) if xp is None else xp.mod.stack(cols, 1)


def _concat0(parts):
    """np.concatenate(parts, axis=0) for host OR device arrays."""
    xp = _xp(parts[0])
    if xp is None:
        return np.concatenate(parts, axis=0)
    return (xp.mod.cat if hasattr(xp.mod, "cat") else xp.mod.concatenate)(parts, 0)


def _to(a, like):
    """Host array → like's device AND like's exact dtype (identity on the host)."""
    if _xp(like) is None:
        return a
    return _astype(_put(np.asarray(a), like), _dtype_of(like), copy=False)


def _device_ref(matvec, N, *arrays):
    """A device array fixing where a solver's vectors live — the first device
    array among `arrays`, else the operator's output on a test vector — or None
    on the host path."""
    for a in arrays:
        if a is not None and _xp(a) is not None:
            return a
    _, xp, ref = _probe_operator(matvec, N)
    return ref if xp is not None else None


def _device_hint(f, depth=2):
    """A device array the callable is built from — set by `_as_operator`, the
    tensor behind a bound method (``M.__matmul__``), or one captured by a closure,
    a default argument or a module global it names (``lambda x: M @ x``),
    searched `depth` wrappers deep — else None.  Only a hint: the probe below
    still verifies it with a matvec."""
    for t in (getattr(f, "_resona_ref", None), getattr(f, "__self__", None)):
        if t is not None and _xp(t) is not None:
            return t
    cells = []
    for c in getattr(f, "__closure__", None) or ():
        try:
            cells.append(c.cell_contents)
        except ValueError:                       # empty cell
            pass
    cells += list(getattr(f, "__defaults__", None) or ())
    code, glb = getattr(f, "__code__", None), getattr(f, "__globals__", None)
    if code is not None and glb is not None:
        cells += [glb[n] for n in code.co_names if n in glb]
    cells += [v for c in cells if isinstance(c, dict) for v in c.values()]
    for c in cells:
        if _xp(c) is not None:
            return c
    if depth > 0:
        for c in cells:
            if callable(c) and not isinstance(c, type):
                t = _device_hint(c, depth - 1)
                if t is not None:
                    return t
    return None


def _probe_vec(xp, N, like, cplx=False, second=False):
    """The deterministic probe vector cos(0.7·i) + 0.1 (``second``: sin(0.3·i) − 0.2)
    made on like's device (no host allocation), real in like's precision
    (complex on request)."""
    m = xp.mod
    single = like.dtype in (getattr(m, "float32", None), getattr(m, "complex64", None))
    dt = m.float32 if single else m.float64
    if not all(hasattr(m, f) for f in ("arange", "cos", "sin")):   # minimal namespace: via the host
        i = np.arange(N)
        x = xp._make(m.asarray, np.sin(i * 0.3) - 0.2 if second else np.cos(i * 0.7) + 0.1,
                     dtype=dt, like=like)
        return xp.as_complex(x) if cplx else x
    try:
        i = m.arange(N, dtype=dt, device=like.device)
    except TypeError:                            # namespaces without device=
        i = m.arange(N, dtype=dt)
    x = m.sin(i * 0.3) - 0.2 if second else m.cos(i * 0.7) + 0.1
    return xp.as_complex(x) if cplx else x


def _probe_operator(matvec, N, fp=None):
    """One deterministic matvec: is the operator complex, and on which array
    namespace does it live?  Returns (is_complex, xp, ref); xp is None on the
    numpy path (then everything downstream is today's exact code) and ref is a
    sample output carrying the operator's device and dtype.

    A device array the operator is built from (`_device_hint`) fixes the
    device up front: the probe vector is made there, one matvec, zero host
    allocation.  Otherwise a numpy vector is tried first, then the devices of
    any already-loaded torch / cupy (`_device_probe`).

    ``fp`` (a list): the (probe vector, its image) pair of the matvec that
    decided is appended — the operator's fingerprint at zero extra cost."""
    rec = (lambda x, y: fp.append((x, y))) if fp is not None else (lambda x, y: None)
    hint = _device_hint(matvec)
    if hint is not None:
        hx = _xp(hint)
        for cplx in (False, True):               # a complex operator may reject a real vector
            try:
                x = _probe_vec(hx, N, hint, cplx)
                y = matvec(x)
            except Exception:
                continue
            xp = _xp(y)
            if xp is not None:
                rec(x, y)
                return xp.iscomplex(y), xp, y
            break                                # host output: the numpy path decides
    x = np.cos(np.arange(N) * 0.7) + 0.1
    try:
        y = matvec(x)
    except Exception:
        y = _device_probe(matvec, x, rec)
        xp = None if y is None else _xp(y)
        if xp is None:
            return True, None, None  # real test vector rejected → assume complex domain
        return xp.iscomplex(y), xp, y
    xp = _xp(y)
    if xp is None:
        rec(x, y)
        return bool(np.iscomplexobj(y)), None, None
    # confirm on-device: a numpy probe can be silently PROMOTED (a float32
    # torch matrix @ float64 numpy vector yields float64 — but the same matrix
    # rejects a float64 tensor), so re-run the test vector as a device array
    # and let the output fix the operator's true dtype/device.
    try:
        xd = xp.asarray(x, like=y)
        y = matvec(xd)
        rec(xd, y)
    except Exception:
        y = _device_probe(matvec, x, rec)
        if y is None or _xp(y) is None:
            return True, None, None
        xp = _xp(y)
    return xp.iscomplex(y), xp, y


def _device_probe(matvec, x, rec=None):
    """The numpy test vector was rejected: if torch/cupy is ALREADY loaded the
    matvec may simply insist on its own array type — retry on each of that
    library's devices (torch: an available CUDA / MPS device first, then CPU).
    Single precision is tried first: the operator's OUTPUT fixes the precision
    (a float64 operator promotes or rejects a float32 probe; a float32 one
    would be silently promoted by a float64 probe)."""
    import sys
    for name in ("torch", "cupy"):
        mod = sys.modules.get(name)
        if mod is None:
            continue
        devices = [None]
        if name == "torch":
            devices = (["cuda"] if mod.cuda.is_available() else []) + \
                (["mps"] if getattr(getattr(mod.backends, "mps", None), "is_available", lambda: False)()
                 else []) + ["cpu"]
        for dev in devices:
            for dt in (getattr(mod, "float32", None), getattr(mod, "float64", None),
                       getattr(mod, "complex64", None), getattr(mod, "complex128", None)):
                try:
                    xd = mod.asarray(x, dtype=dt) if dev is None else mod.asarray(x, dtype=dt, device=dev)
                    y = matvec(xd)
                    if rec is not None:
                        rec(xd, y)
                    return y
                except Exception:
                    pass
    return None


def _supports_block_xp(matvec, N, xp, ref):
    """`_supports_block` with the test block made on ref's device (no host copy)."""
    try:
        x = _astype(_probe_vec(xp, N, ref), _dtype_of(ref), copy=False)
        X = _zeros((N, 2), _dtype_of(ref), ref)
        X[:, 0] = x
        X[:, 1] = _astype(_probe_vec(xp, N, ref, second=True), _dtype_of(ref), copy=False)
        Y = matvec(X)
        if tuple(getattr(Y, "shape", ())) != (N, 2):
            return False
        y0 = matvec(x)
        return tuple(y0.shape) == (N,) and \
            xp.norm(Y[:, 0] - y0) <= max(1e-10, 10.0 * float(np.finfo(
                np.result_type(xp.npdt(y0.dtype), np.float32)).eps)) * xp.norm(y0)
    except Exception:
        return False

def _complexified(matvec, xp):
    """The matvec on complex device vectors.  Some backends (torch) refuse a
    real operator on a complex vector; linearity fixes it at the cost of two
    matvecs per step: A(x + iy) = A·x + i·A·y.  Probed once, on first use."""
    accepts_complex = []
    def mvc(u):
        if not accepts_complex:
            try:
                w = matvec(u)
                accepts_complex.append(True)
                return w
            except Exception:
                accepts_complex.append(False)
        elif accepts_complex[0]:
            return matvec(u)
        return matvec(xp.mod.real(u)) + 1j * matvec(xp.mod.imag(u))
    return mvc


def _check_operator_dtype(A):
    """Refuse non-numeric / boolean matrix dtypes with UnsupportedType."""
    dt = getattr(A, "dtype", None)
    if dt is None:
        return
    xp = _xp(A)
    try:
        np_dt = dt if isinstance(dt, np.dtype) else (xp.npdt(dt) if xp is not None else np.dtype(dt))
    except (TypeError, ValueError) as exc:
        raise UnsupportedType(f"operator matrix must have a numeric dtype, got {dt!r}") from exc
    if np_dt == np.bool_ or np_dt == object or not np.issubdtype(np_dt, np.number):
        raise UnsupportedType(f"operator matrix must have a numeric dtype, got {dt}")


def _as_operator(A, N=None):
    """(matvec, N) from whatever the caller has: a bare matvec callable, a
    scipy.sparse.linalg.LinearOperator, a scipy sparse matrix, or an ndarray.

    The ONE interop shim (1.4.x): anything with a `.shape` is treated as an
    operator object and applied via `.matvec`/`@`; a bare callable stays the
    bare callable it always was (bit-identical path) and needs N.  An object
    whose shape is not 2-D square (a 1-D vector, a (B, n, n) stack, an m×n
    matrix) is refused with a ValueError naming the shape."""
    if callable(A) and not hasattr(A, "shape"):
        if N is None:
            raise OperatorAccessError("a bare matvec callable needs N (the dimension); "
                             "operator objects (LinearOperator / sparse / "
                             "ndarray) carry it in .shape")
        return A, int(N)
    if not hasattr(A, "shape"):
        raise InvalidArgument(f"expected an operator matrix, LinearOperator or callable, got {type(A).__name__}")
    _check_operator_dtype(A)
    shp = tuple(int(d) for d in A.shape)
    if len(shp) != 2 or shp[0] != shp[1]:
        raise ShapeError(f"expected a 2-D square matrix, got shape {shp}")
    n = shp[0]
    if N is not None and int(N) != n:
        raise ShapeError(f"N={N} contradicts the operator's shape {A.shape}")
    if hasattr(A, "matvec"):
        return A.matvec, n
    mv = lambda v, A=A: A @ v
    if _xp(A) is not None:
        mv._resona_ref = A               # device matrix: the probe starts on its device
    return mv, n


def _positive(name, value):
    """Refuse a non-positive (or NaN) real parameter with a clear message."""
    if not (np.ndim(value) == 0 and float(value) > 0.0):
        raise InvalidArgument(f"{name} must be positive; got {value!r}")


def _count(name, value, lo=1):
    """Refuse an integer parameter below ``lo``."""
    if int(value) < lo:
        raise InvalidArgument(f"{name} must be >= {lo}; got {value!r}")


def _snapshot(A):
    """A private copy of an explicit dense array (numpy, or a torch / cupy /
    array-API array on its own device), so that a later in-place change of the
    caller's array cannot alter an object already built from it.  Operator
    objects, sparse matrices and callables are returned unchanged."""
    if isinstance(A, np.ndarray):
        return A.copy()
    if _xp(A) is not None:
        if hasattr(A, "clone"):                       # torch
            return A.clone()
        if hasattr(A, "copy"):                        # cupy / array-API
            return A.copy()
    return A


def _fingerprint(pair):
    """The stored fingerprint (probe, copy of its image, ‖image‖) of a
    (probe, image) pair from `_probe_operator`; a non-finite image is refused."""
    x, y = pair
    y = _asarray(y)
    ny = _norm(y)
    if not np.isfinite(ny):
        raise NonFiniteInput("operator produced non-finite values")
    try:
        yc = _copy(y)
    except Exception:                       # minimal array types: arithmetic makes the copy
        yc = y * 1
    return x, yc, ny


def _fingerprint_moved(matvec, fp, fresh=None):
    """True iff `matvec` no longer maps the stored probe to the stored image.

    ``fresh`` is a (probe, image) pair just produced by `_probe_operator`; when
    its probe is the stored one it is reused (no matvec).  The tolerance is
    relative to the image norm and to the working precision, so rounding
    differences of a re-run (threaded or GPU reductions, float32) never trip
    it, while a rescaled or rewritten operator does."""
    x, y, ny = fp
    try:
        y2 = None
        if fresh is not None:
            x2, y_new = fresh
            if tuple(x2.shape) == tuple(x.shape) and _dtype_of(x2) == _dtype_of(x) \
                    and _norm(x2 - x) == 0.0:
                y2 = y_new
        if y2 is None:
            y2 = matvec(x)
        y2 = _asarray(y2)
        if tuple(y2.shape) != tuple(np.shape(y) if _xp(y) is None else y.shape):
            return True
        d, n2 = _norm(y2 - y), _norm(y2)
    except Exception:
        return True
    eps = float(np.finfo(np.result_type(_dtype_of(y), np.float32)).eps)
    rtol = max(1e-8, 1e4 * eps)
    return not d <= rtol * max(ny, n2)


def _dense_hermiticity_defect(A):
    """‖A − Aᴴ‖_F / ‖A‖_F for a dense square numpy operand, else None."""
    if not isinstance(A, np.ndarray) or A.ndim != 2 or A.shape[0] != A.shape[1]:
        return None
    _check_operator_dtype(A)
    n = A.shape[0]
    if n == 0:
        return 0.0
    is_c = np.iscomplexobj(A)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if is_c:
            sA = float(np.vdot(A, A).real)
        else:
            ar = A.ravel() if A.flags.c_contiguous or A.flags.f_contiguous else None
            sA = float(ar.dot(ar)) if ar is not None else float(np.einsum("ij,ij->", A, A))
        if 1e-280 < sA < 1e280:
            d2 = 0.0
            AT = A.T
            step = 8 if n > 8 else n
            buf = np.empty((step, n), dtype=A.dtype)
            for i in range(0, n, step):
                j = min(n, i + step)
                b = buf[:j - i]
                if is_c:
                    np.conjugate(AT[i:j, :], out=b)
                    np.subtract(A[i:j, :], b, out=b)
                    d2 += float(np.vdot(b, b).real)
                else:
                    np.subtract(A[i:j, :], AT[i:j, :], out=b)
                    br = b.ravel()
                    d2 += float(br.dot(br))
            del buf
            if math.isfinite(d2):
                return math.sqrt(d2 / sA)
    nrm = _safe_host_norm(A)
    if nrm == 0.0:
        return 0.0
    if not (1e-145 < nrm < 1e145):
        _, e2 = math.frexp(nrm)
        As = (np.ldexp(A.real, -e2) + 1j * np.ldexp(A.imag, -e2)) if is_c else np.ldexp(A, -e2)
        return _safe_host_norm(As - As.conj().T) / math.ldexp(nrm, -e2)
    return _safe_host_norm(A - A.conj().T) / nrm


def _adjoint_defect(matvec, N, seed=0x5EED):
    """(|⟨y, A x⟩ − ⟨A y, x⟩| / (‖A x‖‖y‖ + ‖A y‖‖x‖), unit roundoff of the output)
    on two Gaussian vectors — two matvecs.  For a dense matrix the ratio estimates
    ‖A − Aᴴ‖_F/‖A‖_F up to an O(1) factor.  A device operator is tested on its own
    device: the two inner products and four norms come back as scalars, the
    length-N vectors never cross to the host."""
    is_c, xp, ref = _probe_operator(matvec, N)
    rng = np.random.default_rng(seed)
    x, y = rng.standard_normal(N), rng.standard_normal(N)
    if is_c and xp is None:
        x = x + 1j * rng.standard_normal(N)
        y = y + 1j * rng.standard_normal(N)
    if xp is None:
        Ax, Ay = np.asarray(matvec(x)).reshape(-1), np.asarray(matvec(y)).reshape(-1)
        eps = float(np.finfo(np.result_type(Ax.dtype, np.float32)).eps)
        den = float(np.linalg.norm(Ax) * np.linalg.norm(y) + np.linalg.norm(Ay) * np.linalg.norm(x))
        if den == 0.0:
            return 0.0, eps
        return float(abs(np.vdot(y, Ax) - np.vdot(Ay, x))) / den, eps
    xd, yd = _to(x, ref), _to(y, ref)
    Ax, Ay = matvec(xd), matvec(yd)
    eps = float(np.finfo(np.result_type(_dtype_of(Ax), np.float32)).eps)
    den = xp.norm(Ax) * xp.norm(yd) + xp.norm(Ay) * xp.norm(xd)
    if den == 0.0:
        return 0.0, eps
    return abs(xp.vdot(yd, Ax) - xp.vdot(Ay, xd)) / den, eps


def _require_self_adjoint(A, N=None, hint="", seeds=(0x5EED,)):
    """Enforce the self-adjointness demand of a Hermitian read on any operand, and
    return the number of matvecs it cost.

    A dense numpy operand is measured exactly (‖A − Aᴴ‖_F/‖A‖_F > 8·ε·√n →
    ``NotHermitian``); anything else (callable, LinearOperator, sparse, device
    array) is tested with two matvecs per seed, and a relative adjoint defect
    |⟨y, Ax⟩ − ⟨Ay, x⟩| / (‖Ax‖‖y‖ + ‖Ay‖‖x‖) > 64·ε·√n raises
    ``DemandViolated``.  ``hint`` is appended to the message by the caller that
    knows what was composed.  One gate, used by ``operator.probe`` and by every
    derived read (``+``, ``@``, ``reprobe``), so none of them can bypass it."""
    d = _dense_hermiticity_defect(A)
    if d is not None:
        eps = float(np.finfo(np.result_type(A.dtype, np.float32)).eps)
        if d > 8.0 * eps * np.sqrt(A.shape[0]):
            raise NotHermitian(
                f"dense operand is not Hermitian (‖A − Aᴴ‖_F/‖A‖_F = {d:.3g}); "
                "use probe(A, hermitian=False)" + hint)
        return 0
    mv, n = _as_operator(A, N)
    for sd in seeds:
        dd, eps = _adjoint_defect(mv, n, sd)
        tol = 64.0 * eps * np.sqrt(n)
        if dd > tol:
            raise DemandViolated(
                f"probe(hermitian=True) demands a self-adjoint operator; the adjoint test "
                f"|⟨y, Ax⟩ − ⟨Ay, x⟩| reads a relative defect {dd:.3g} "
                f"(> 64·ε·√n = {tol:.3g}); use probe(A, hermitian=False)" + hint)
    return 1 + 2 * len(seeds)


_MUTATED = "operator mutated since Spectral.of; rebuild with Spectral.of"



# ── shared operator helpers (used by more than one subsystem) ─────────────────
def _cdt(A):
    """complex128 on the host (as always); a device matrix keeps its precision."""
    return complex if _xp(A) is None else np.result_type(_dtype_of(A), np.complex64)




# ─────────────────────────────────────────────────────────────────────────────
# Realification of (A − zI) and its Gram operator (A−zI)^*(A−zI) on R^{2N}.
#
# Carry w = u + i v ∈ C^N as [u; v] ∈ R^{2N}.  For a complex linear map A and a
# REAL vector u, A u is a complex vector whose real / imaginary parts give the
# real and imaginary ACTION of A on that vector — that is all we need, and it is
# obtained with the black-box matvec alone (no access to A's entries).  With
# z = zr + i zi,
#
#     (A − z)(u + i v) = [ Re(Au) − Im(Av) − zr u + zi v ]
#                      + i[ Im(Au) + Re(Av) − zi u − zr v ].
#
# The adjoint (A − z)^* uses rmatvec = A^*·x and flips the z-imaginary signs:
#
#     (A − z)^*(u + i v) = [ Re(A^*u) − Im(A^*v) − zr u − zi v ]
#                        + i[ Im(A^*u) + Re(A^*v) + zi u − zr v ].
# ─────────────────────────────────────────────────────────────────────────────
def _realified_AHA(matvec, rmatvec, N, z):
    """The realified Hermitian PSD operator (A − zI)^*(A − zI) on R^{2N}.

    Returns a callable x ↦ (A−z)^*((A−z)·x) acting on REAL x ∈ R^{2N} (or a
    (2N, p) block).  The operator is real-symmetric PSD; its 2N eigenvalues
    are the N singular values of (A − zI) SQUARED, each appearing twice
    (verified vs dense SVD in tests).  By C-linearity, A(u + iv) is ONE
    complex call (not Au and Av separately): one matvec + one rmatvec per
    application.
    """
    from ._backend import _complexified, _concat0, _xp
    zc = complex(z)
    dev = {}                                     # device x: matvecs that accept C^N, made once

    def AHA(x):
        xp = _xp(x)
        mv, rmv = matvec, rmatvec
        if xp is not None:
            pair = dev.get(xp.mod)
            if pair is None:
                mv, rmv = _complexified(matvec, xp), _complexified(rmatvec, xp)
            else:
                mv, rmv = pair
        w = x[:N] + 1j * x[N:]
        bw = mv(w) - zc * w                      # (A − z) w
        btw = rmv(bw) - zc.conjugate() * bw      # (A − z)^* (A − z) w
        if xp is not None:
            if xp.mod not in dev:
                dev[xp.mod] = (mv, rmv)
            return _concat0([xp.mod.real(btw), xp.mod.imag(btw)])
        return np.concatenate([np.real(btw), np.imag(btw)], axis=0)

    return AHA



# ── public: the array namespace of a set of operands ──────────────────────────
def namespace(*arrays):
    """The array module shared by ``arrays`` — ``numpy`` for host data.

    Dispatch is by type only: a ``torch.Tensor`` maps to the already-imported
    ``torch`` module, a CuPy array to ``cupy``, any object exposing
    ``__array_namespace__`` to that namespace; numpy arrays, numpy scalars,
    Python scalars and sequences map to ``numpy``.  No conversion is made and
    no library is imported.  Operands living in two different namespaces raise
    ``BackendMismatch``.
    """
    from .errors import BackendMismatch
    found = None
    for a in arrays:
        if a is None:
            continue
        xp = _xp(a)
        mod = np if xp is None else xp.mod
        if found is None:
            found = mod
        elif mod is not found:
            raise BackendMismatch(
                f"operands live in different array namespaces: {getattr(found, '__name__', found)!r} "
                f"and {getattr(mod, '__name__', mod)!r}")
    return np if found is None else found


def asarray(x):
    """``x`` as an array of its own namespace, without copying: an existing
    ndarray or device array is returned as is."""
    return _asarray(x)


def is_numpy(x) -> bool:
    """True iff ``x`` is host data handled by numpy."""
    return _xp(x) is None

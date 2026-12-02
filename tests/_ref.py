"""numpy-only reference tools for the test suite (resona and its tests need no scipy).

- `expm`, `logm`: dense matrix functions (Padé [6/6] with scaling and squaring;
  eigen-decomposition for the Hermitian logarithm).
- `TinyCSR` (+ `diags`, `eye`, `kron`, `csr`, `random`): a real sparse matrix in
  coordinate form — O(nnz) storage and products — exposing the duck-typed surface
  resona accepts in place of a scipy.sparse matrix (`@`, `.shape`, `.dtype`, `.T`, `.conj()`,
  `.tocsr()`, `.tocsc()`, `.tocoo()`, `.toarray()`, `.diagonal()`, `+`, scalar `*`).
- `TinyLinearOperator` / `aslinearoperator`: the LinearOperator surface
  (`.shape`, `.dtype`, `.matvec` on single vectors, `@`).
- `assignment_is_optimal`: a certificate for a square assignment — no improving
  exchange cycle (Floyd–Warshall on the swap graph).
"""
import itertools

import numpy as np


# ── dense matrix functions ───────────────────────────────────────────────────
_PADE6 = [1.0, 1 / 2, 5 / 44, 1 / 66, 1 / 792, 1 / 15840, 1 / 665280]


def expm(A):
    """e^A for a small dense matrix: Padé [6/6] after scaling ‖A/2^s‖₁ ≤ 1/2, then s squarings."""
    A = np.asarray(A)
    nrm = np.abs(A).sum(axis=0).max() if A.size else 0.0
    s = max(0, int(np.ceil(np.log2(nrm / 0.5)))) if nrm > 0.5 else 0
    X = A / 2.0 ** s
    I = np.eye(A.shape[0], dtype=X.dtype)
    P = np.zeros_like(I); Q = np.zeros_like(I); Xk = I
    for k, c in enumerate(_PADE6):
        P = P + c * Xk; Q = Q + ((-1) ** k) * c * Xk
        Xk = Xk @ X
    E = np.linalg.solve(Q, P)
    for _ in range(s):
        E = E @ E
    return E


def logm(A):
    """log A for a Hermitian positive-definite matrix (eigen-decomposition)."""
    lam, V = np.linalg.eigh(A)
    return (V * np.log(lam)) @ V.conj().T


def argrelmax(y):
    """Indices of strict interior local maxima (scipy.signal.argrelextrema(y, np.greater))."""
    y = np.asarray(y)
    return np.nonzero((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:]))[0] + 1


# ── sparse matrices ──────────────────────────────────────────────────────────
class TinyCSR:
    """Sparse matrix in coordinate form; duplicates are summed by every product."""

    def __init__(self, data, row, col, shape):
        self.data = np.asarray(data); self.row = np.asarray(row, np.int64)
        self.col = np.asarray(col, np.int64); self.shape = tuple(int(s) for s in shape)

    dtype = property(lambda self: self.data.dtype)
    ndim = 2
    nnz = property(lambda self: self.data.size)
    T = property(lambda self: TinyCSR(self.data, self.col, self.row, self.shape[::-1]))

    def conj(self):
        return TinyCSR(self.data.conj(), self.row, self.col, self.shape)

    def astype(self, dt):
        return TinyCSR(self.data.astype(dt), self.row, self.col, self.shape)

    def tocsr(self):
        return self

    tocsc = tocoo = tolil = tocsr

    def toarray(self):
        out = np.zeros(self.shape, self.dtype)
        np.add.at(out, (self.row, self.col), self.data)
        return out

    def diagonal(self):
        d = np.zeros(min(self.shape), self.dtype)
        on = self.row == self.col
        np.add.at(d, self.row[on], self.data[on])
        return d

    def __matmul__(self, X):
        X = np.asarray(X)
        dt = np.result_type(self.dtype, X.dtype)
        out = np.zeros((self.shape[0],) + X.shape[1:], dt)
        np.add.at(out, self.row, (self.data.reshape((-1,) + (1,) * (X.ndim - 1)) * X[self.col]).astype(dt))
        return out

    def dot(self, X):
        return self @ X

    def __add__(self, o):
        if np.ndim(o) == 0 and o == 0:               # sum() starts from 0
            return self
        if isinstance(o, TinyCSR):
            return TinyCSR(np.concatenate([self.data, o.data]), np.concatenate([self.row, o.row]),
                           np.concatenate([self.col, o.col]), self.shape)
        return NotImplemented

    __radd__ = __add__

    def __sub__(self, o):
        return self + (-1.0) * o

    def __mul__(self, c):
        if np.ndim(c) == 0:
            return TinyCSR(c * self.data, self.row, self.col, self.shape)
        return NotImplemented

    __rmul__ = __mul__

    def __neg__(self):
        return (-1.0) * self

    def __truediv__(self, c):
        return (1.0 / c) * self


def csr(A, shape=None):
    """TinyCSR from a dense array, or from (data, (row, col)) with a shape."""
    if isinstance(A, tuple):
        data, (r, c) = A
        return TinyCSR(data, r, c, shape)
    A = np.asarray(A)
    r, c = np.nonzero(A)
    return TinyCSR(A[r, c], r, c, A.shape)


csr_matrix = None                                    # set below (alias of csr)


def diags(diagonals, offsets=0, shape=None, format=None):
    """scipy.sparse.diags: a list of diagonals (arrays or scalars) at the given offsets."""
    if np.ndim(offsets) == 0:
        diagonals, offsets = [diagonals], [offsets]
    if shape is None:
        n = next(len(d) + abs(o) for d, o in zip(diagonals, offsets) if np.ndim(d) > 0)
        shape = (n, n)
    data, rows, cols = [], [], []
    for d, o in zip(diagonals, offsets):
        L = min(shape[0] - max(0, -o), shape[1] - max(0, o))
        i = np.arange(L) + max(0, -o)
        data.append(np.broadcast_to(np.asarray(d, float) if np.isrealobj(d) else np.asarray(d), (L,)).copy())
        rows.append(i); cols.append(i + o)
    return TinyCSR(np.concatenate(data), np.concatenate(rows), np.concatenate(cols), shape)


def eye(n, dtype=float):
    i = np.arange(n)
    return TinyCSR(np.ones(n, dtype), i, i, (n, n))


def kron(A, B):
    """Kronecker product of two TinyCSR matrices, O(nnz(A)·nnz(B))."""
    m, n = B.shape
    return TinyCSR(np.outer(A.data, B.data).ravel(),
                   (A.row[:, None] * m + B.row[None, :]).ravel(),
                   (A.col[:, None] * n + B.col[None, :]).ravel(),
                   (A.shape[0] * m, A.shape[1] * n))


def random(m, n, density, random_state=0, format=None):
    """A random sparse m×n matrix with uniform(0, 1) entries at a given density."""
    rng = np.random.default_rng(random_state)
    nnz = int(round(density * m * n))
    flat = rng.choice(m * n, nnz, replace=False)
    return TinyCSR(rng.random(nnz), flat // n, flat % n, (m, n))


csr_matrix = csr

# dense linear algebra under the names the tests use
linalg = __import__("types").SimpleNamespace(
    eigvalsh=np.linalg.eigvalsh, eigh=np.linalg.eigh, qr=np.linalg.qr, expm=None, logm=None)


# ── LinearOperator surface ───────────────────────────────────────────────────
class TinyLinearOperator:
    """`.shape`, `.dtype`, `.matvec` (single vectors, like scipy's) and `@`."""

    def __init__(self, shape, matvec, dtype=float):
        self.shape, self._mv, self.dtype = tuple(shape), matvec, np.dtype(dtype)

    def matvec(self, x):
        x = np.asarray(x)
        if x.ndim == 2 and x.shape[1] != 1:
            raise ValueError("matvec takes a single vector")
        return np.asarray(self._mv(x.reshape(-1))).reshape(x.shape)

    def __matmul__(self, x):
        return self.matvec(x)


def aslinearoperator(M):
    return TinyLinearOperator(M.shape, lambda x: M @ x, getattr(M, "dtype", float))


# ── assignment optimality ────────────────────────────────────────────────────
def assignment_cost_bruteforce(C):
    """Minimum assignment cost of an n×m cost matrix (n ≤ m) by enumeration."""
    n, m = C.shape
    return min(C[np.arange(n), list(p)].sum() for p in itertools.permutations(range(m), n))


def assignment_is_optimal(C, cols, tol=1e-12):
    """Square C, row i assigned to cols[i]: optimal iff the exchange graph (edge
    i→j of weight C[i, cols[j]] − C[j, cols[j]]: row i takes row j's column) has no
    negative cycle.  Floyd–Warshall, O(n³)."""
    C = np.asarray(C, float); n = C.shape[0]
    D = C[:, cols] - C[np.arange(n), cols][None, :]
    for k in range(n):
        D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1, :])
    return bool(np.diag(D).min() >= -tol)


linalg.expm, linalg.logm = expm, logm

"""Two-pass classical Gram–Schmidt (CGS2).

A single classical Gram–Schmidt pass loses orthogonality like κ·ε once the
new vector is nearly dependent on the basis; the second pass ("twice is
enough", Giraud–Langou–Rozložník) restores it to O(ε) independently of κ.
Used by the subspace iterations of ``algebra`` and the metric updates of
``solve``.
"""
from __future__ import annotations

__all__ = ["cgs2"]


def cgs2(Q, v):
    """Orthogonalise ``v`` against the orthonormal columns of ``Q`` twice.

    ``Q``: (n, k) with orthonormal columns (k may be 0); ``v``: (n,) or an
    (n, p) block.  Returns ``(r, c)`` with ``v = Q c + r`` and ``Qᴴ r = O(ε)``:
    ``c = Qᴴv + Qᴴ(v − Q Qᴴv)`` accumulates both passes.  Works on any array
    namespace that provides ``@``, ``conj`` and ``.T`` (numpy, torch, CuPy);
    no copy of ``Q`` is made.
    """
    if Q.shape[-1] == 0:
        r = v.copy() if hasattr(v, "copy") else v.clone()
        c = (v[:0] if v.ndim == 1 else v[:0, :]) * 0
        return r, c
    QH = Q.conj().T
    c = QH @ v
    r = v - Q @ c
    c2 = QH @ r
    r = r - Q @ c2
    return r, c + c2

"""defect.richardson_extrapolate / richardson_limit delegate to the shared Richardson kernel.

The 5.x/6.0 implementations are frozen here verbatim; the delegated public
functions must reproduce them bit for bit (real, complex, arrays, odd orders)."""
from __future__ import annotations

import numpy as np
import pytest

from resona import defect
from resona._core import _richardson
from resona._core.errors import InvalidArgument


def _old_richardson(P_n, P_2n, p=1):
    if p <= 0:
        raise InvalidArgument("richardson needs p>0")
    f = 2.0 ** p
    return (f * np.asarray(P_2n) - np.asarray(P_n)) / (f - 1.0)


def _old_limit(values, ns, p0=1.0):
    v = [np.asarray(x) for x in values]
    ns = list(ns); L = len(v)
    T = [v[:]]
    for col in range(1, L):
        prev = T[col - 1]; newcol = [None] * L
        for k in range(col, L):
            r = (ns[k] / ns[k - col]) ** p0
            newcol[k] = (r * prev[k] - prev[k - 1]) / (r - 1.0)
        T.append(newcol)
    return T[L - 1][L - 1]


CASES = []
_rng = np.random.default_rng(7)
for shape in [(), (5,), (3, 4)]:
    for cplx in (False, True):
        for p in (0.5, 1, 2, 3.7):
            CASES.append((shape, cplx, p))


def _vals(shape, cplx, L, rng):
    out = []
    for _ in range(L):
        a = rng.standard_normal(shape)
        if cplx:
            a = a + 1j * rng.standard_normal(shape)
        out.append(a)
    return out


@pytest.mark.parametrize("shape, cplx, p", CASES)
def test_richardson_step_bitwise(shape, cplx, p):
    rng = np.random.default_rng(hash((shape, cplx, p)) % 2**32)
    a, b = _vals(shape, cplx, 2, rng)
    np.testing.assert_array_equal(defect.richardson_extrapolate(a, b, p), _old_richardson(a, b, p))


@pytest.mark.parametrize("shape, cplx, p", CASES)
@pytest.mark.parametrize("L", [1, 2, 4, 6])
def test_richardson_limit_bitwise(shape, cplx, p, L):
    rng = np.random.default_rng(hash((shape, cplx, p, L)) % 2**32)
    v = _vals(shape, cplx, L, rng)
    ns = [8 * 2 ** k for k in range(L)]
    np.testing.assert_array_equal(defect.richardson_limit(v, ns, p), _old_limit(v, ns, p))
    np.testing.assert_array_equal(_richardson.neville_limit(v, ns, p), _old_limit(v, ns, p))


def test_richardson_limit_nongeometric_and_lists():
    v = [1.0, 0.6, 0.55, 0.52]
    ns = [3, 5, 11, 17]
    assert defect.richardson_limit(v, ns, 1.3) == _old_limit(v, ns, 1.3)


def test_refusal_unchanged():
    for p in (0, -1):
        with pytest.raises(InvalidArgument, match="richardson needs p>0"):
            defect.richardson_extrapolate(1.0, 2.0, p)


def test_delegation_is_real():
    import inspect
    from resona.defect import _defect
    src = inspect.getsource(_defect.richardson_limit) + inspect.getsource(_defect.richardson)
    assert "_neville_limit" in src and "_richardson_step" in src

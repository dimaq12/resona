"""of(deflate=K): the exact top-K atoms against dense eigh, incl. clustered and
near-bulk tops where one unrestarted Lanczos leaves residuals ~1e-1 (5.0.x).
Run with -s for the numbers quoted in the CHANGELOG."""
import numpy as np
import pytest

from resona.spectral import Spectral, _topk_pairs


def _op(N, top, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.standard_normal((N, N)))[0]
    lam = np.r_[rng.uniform(0, 1, N - len(top)), top]
    return (Q * lam) @ Q.T, np.sort(lam)


@pytest.mark.parametrize("name,top", [
    ("clustered K=8 (5 + 1e-4 i)", 5 + 1e-4 * np.arange(8)),
    ("near-bulk K=4 (1.02..1.08)", np.array([1.02, 1.04, 1.06, 1.08])),
    ("clustered K=4 (10 + 1e-3 i)", 10 + 1e-3 * np.arange(4)),
    ("gapped K=4 (3, 4, 5, 6)", np.array([3.0, 4, 5, 6])),
])
def test_topk_atoms_are_exact_eigenpairs(name, top):
    N, K = 600, len(top)
    A, lam = _op(N, top)
    th, W = _topk_pairs(lambda x: A @ x, N, K)
    res = np.linalg.norm(A @ W - W * th, axis=0).max()
    err = np.abs(np.sort(th) - lam[-K:]).max()
    s = Spectral.of(A, k=40, probes=8, deflate=K)
    tr = np.exp(lam).sum()
    print(f"\n  {name}: max Ritz residual {res:.1e}  max atom err {err:.1e}  "
          f"deflated Tr e^A rel err {abs(s.trace(np.exp) - tr) / tr:.1e}")
    assert res < 1e-8 and err < 1e-10

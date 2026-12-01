"""Cost dials: the Möbius-invariant Weyl exponent and the sketched rank (mp_rank).
Each check is against dense / analytic ground truth."""
import numpy as np
import pytest

import resona
from resona import brown, cost, defect, flow, free, lift, wkernel
from resona.cloud import _arnoldi_ritz
from resona.spectral import grad_trace


def test_weyl_exponent_mobius_invariant():
    n = np.arange(1, 4097.0)
    for alpha in (1.5, 2.0):
        lam = n ** alpha
        a, cr = cost.weyl_exponent(lam)
        assert abs(a - alpha) < 1e-6
        assert abs(cost.weyl_exponent(lam - 37.2)[0] - a) < 1e-9
        assert abs(cost.weyl_exponent(3.0 * lam)[0] - a) < 1e-9
        assert abs(cost.weyl_exponent(1.0 / (-5.0 - lam))[0] - a) < 1e-9
    assert abs(cost.weyl_exponent(n ** 2, projective=False)[0] - 2.0) < 1e-9
    with pytest.raises(ValueError):
        cost.weyl_exponent(np.arange(5.0))


# ── cost.mp_rank: data matrices, Gram matrices, operators ────────────────────
def _pr(B):
    """Exact participation ratio (Σλ)²/Σλ² of a PSD matrix B."""
    ev = np.clip(np.linalg.eigvalsh(B), 0, None)
    return ev.sum() ** 2 / (ev ** 2).sum()


def test_mp_rank_rectangular_tall_and_wide():
    rng = np.random.default_rng(1)
    for m, n in ((300, 64), (40, 250)):
        X = rng.standard_normal((m, n)) * np.linspace(1.0, 0.3, n)
        truth = _pr(X.T @ X) if n <= m else _pr(X @ X.T)       # (Σσ²)²/Σσ⁴
        sk, eff = cost.mp_rank(X, probes=128)
        assert sk == min(m, n)
        assert abs(eff - truth) / truth < 0.1
    import scipy.sparse as sp
    S = sp.random(800, 200, density=0.05, random_state=1, format="csr")
    assert abs(cost.mp_rank(S, probes=128)[1] - _pr((S.T @ S).toarray())) / _pr((S.T @ S).toarray()) < 0.1


def test_mp_rank_complex_rectangular():
    rng = np.random.default_rng(2)
    for m, n in ((400, 120), (120, 400)):
        X = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
        truth = _pr(X.conj().T @ X) if n <= m else _pr(X @ X.conj().T)
        sk, eff = cost.mp_rank(X, probes=128)
        assert sk == min(m, n) and abs(eff - truth) / truth < 0.1


def test_mp_rank_gram_matches_data_matrix():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((225, 64)) * np.linspace(1.0, 0.2, 64)
    C = X.T @ X
    a = cost.mp_rank(X, probes=64, seed=9)
    b = cost.mp_rank(C, gram=True, probes=64, seed=9)
    assert a[0] == b[0] and abs(a[1] - b[1]) / b[1] < 1e-10          # the same quadratic forms
    _, e = cost.mp_rank(C, gram=True, probes=128)
    _, e_op = cost.mp_rank(C, probes=128)                            # operator reading = PR(C²)
    assert abs(e - _pr(C)) / _pr(C) < 0.1
    assert abs(e_op - _pr(C @ C)) / _pr(C @ C) < 0.15 and e > 1.5 * e_op
    Z = rng.standard_normal((300, 50)) + 1j * rng.standard_normal((300, 50))
    _, ez = cost.mp_rank(Z.conj().T @ Z, gram=True, probes=128)       # complex Hermitian Gram
    assert abs(ez - _pr(Z.conj().T @ Z)) / _pr(Z.conj().T @ Z) < 0.1
    with pytest.raises(ValueError):
        cost.mp_rank(X, gram=True)                                   # gram needs a square PSD C


def test_mp_rank_decaying_singular_spectrum():
    rng = np.random.default_rng(4)
    N, r = 1000, 200
    U, _ = np.linalg.qr(rng.standard_normal((N, r)))
    V, _ = np.linalg.qr(rng.standard_normal((N, r)))
    for s in (np.exp(-np.arange(r) / 60), (1.0 + np.arange(r)) ** -0.5):
        A = (U * s) @ V.T
        pr = (s ** 2).sum() ** 2 / (s ** 4).sum()                    # analytic Φ₁
        assert abs(cost.mp_rank(A, probes=128)[1] - pr) / pr < 0.1
    Q, _ = np.linalg.qr(rng.standard_normal((300, 30)))              # flat spectrum: Φ₁ = rank
    assert abs(cost.mp_rank(Q, probes=128)[1] - 30) < 1.5


def test_mp_rank_low_rank_exact_sketch():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((1000, 40)) @ rng.standard_normal((40, 300))
    sk, eff = cost.mp_rank(X, probes=64)
    assert sk == 40
    assert abs(eff - _pr(X.T @ X)) / _pr(X.T @ X) < 0.05


def test_mp_rank_callable_and_square_backcompat():
    from scipy.sparse.linalg import aslinearoperator
    rng = np.random.default_rng(6)
    A = rng.standard_normal((200, 200))
    G = np.random.default_rng(0).standard_normal((200, 32))           # the 4.0.0 recipe, by hand
    Y = A @ G; Gm = Y.T @ Y; d = np.diag(Gm); off = ~np.eye(32, dtype=bool)
    legacy = ((d.sum() ** 2 - (d ** 2).sum()) / (32 * 31)) / np.mean(Gm[off] ** 2)
    assert abs(cost.mp_rank(A)[1] - min(legacy, 200)) < 1e-9
    assert cost.mp_rank(lambda v: A @ v, N=200) == pytest.approx(cost.mp_rank(A), rel=1e-12)
    B = rng.standard_normal((200, 60)); C = B.T @ B
    ref = cost.mp_rank(C, gram=True, probes=64, seed=3)
    assert cost.mp_rank(lambda v: C @ v, N=60, gram=True, probes=64, seed=3) == pytest.approx(ref, rel=1e-12)
    assert cost.mp_rank(aslinearoperator(C), gram=True, probes=64, seed=3) == pytest.approx(ref, rel=1e-12)
    assert cost.mp_rank(B, seed=5) == cost.mp_rank(B, seed=5)          # deterministic


def test_mp_rank_rank_one_and_zero_edge_cases():
    rng = np.random.default_rng(7)
    assert cost.mp_rank(rng.standard_normal((300, 1)) @ rng.standard_normal((1, 80)), probes=16) == pytest.approx((1.0, 1.0), abs=1e-12)
    assert cost.mp_rank(np.zeros((50, 20))) == (0.0, 0.0)
    assert cost.mp_rank(np.zeros((40, 40))) == (0.0, 0.0)
    with pytest.raises(ValueError):
        cost.mp_rank(rng.standard_normal((50, 30)), probes=1)
    sk, eff = cost.mp_rank(rng.standard_normal((100, 40)), probes=2)  # minimum probes: valid range only
    assert sk == 2 and 1.0 <= eff <= 40


def test_mp_rank_center_removes_the_mean_spike():
    """A rank-8 signal with a large column mean: the uncentred read collapses toward 1,
    center=True matches the read of an explicitly centred copy (and the exact PR)."""
    import numpy as np, scipy.sparse as sp
    from resona import cost
    rng = np.random.default_rng(0); m, n = 5000, 64
    L = rng.standard_normal((n, 8))
    X = rng.standard_normal((m, 8)) @ L.T + 0.1 * rng.standard_normal((m, n)) + 3.0
    Xc = X - X.mean(0); ev = np.linalg.eigvalsh(Xc.T @ Xc); exact = ev.sum() ** 2 / (ev ** 2).sum()
    assert cost.mp_rank(X, probes=64)[1] < 0.6 * exact
    assert cost.mp_rank(X, probes=64, center=True)[1] == pytest.approx(cost.mp_rank(Xc, probes=64)[1], rel=1e-12)
    assert abs(cost.mp_rank(X, probes=64, center=True)[1] - exact) < 0.1 * exact
    S = sp.csr_matrix(np.where(rng.random((3000, 40)) < 0.1, rng.standard_normal((3000, 40)) + 2, 0))
    Sd = S.toarray(); Sc = Sd - Sd.mean(0); e = np.linalg.eigvalsh(Sc.T @ Sc)
    assert abs(cost.mp_rank(S, probes=64, center=True)[1] - e.sum() ** 2 / (e ** 2).sum()) < 0.05 * e.sum() ** 2 / (e ** 2).sum()
    with pytest.raises(ValueError):
        cost.mp_rank(np.eye(4), gram=True, center=True)

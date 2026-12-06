"""The spectral Jacobian W, its line integral track(), and the second-order Hessian.
Each check is against dense / analytic ground truth."""
import numpy as np
import pytest

import resona
from resona import brown, cost, defect, flow, free, lift, wkernel
from resona.cloud import _arnoldi_ritz
from resona.spectral import grad_trace

# these tests exercise the 5.x names on purpose; the deprecation itself is checked elsewhere
pytestmark = pytest.mark.filterwarnings("ignore:.*is deprecated since resona 6.0.0:DeprecationWarning")


def test_wkernel_vectorized_matches_callable_and_complex():
    rng = np.random.default_rng(0)
    N = 50
    A = rng.standard_normal((N, N)); A = A + A.T
    _, V = np.linalg.eigh(A)
    Bs = [np.diag(rng.standard_normal(N)), rng.standard_normal((N, N))]
    W = wkernel.wkernel(V[:, :7], Bs)
    Wc = wkernel.wkernel(V[:, :7], [lambda v, B=B: B @ v for B in Bs])
    assert np.allclose(W, Wc, atol=1e-13)
    H = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)); H = H + H.conj().T
    _, Vh = np.linalg.eigh(H)
    B = np.diag(rng.standard_normal(N))
    ref = np.real(np.einsum("ni,n,ni->i", Vh.conj(), np.diag(B), Vh))
    assert np.allclose(wkernel.wkernel(Vh, [B])[:, 0], ref, atol=1e-13)


def test_track_crossing_bijective():
    A0 = np.diag([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    B = np.diag([1.0, -1.0, 0, 0, 0, 0])
    # start off the k=−1 degeneracy (levels 1,2 coincide there: any basis of
    # that pair is legitimate, so no tracker can know the labels); the 0↔1
    # crossing at k=0.5 is inside the path
    path = np.linspace(-0.8, 1.0, 19)[:, None]
    exact = np.array([np.diag(A0) + k * np.diag(B) for k in path[:, 0]])
    lams, _ = wkernel.track(A0, [B], path)
    assert np.abs(lams - exact).max() < 1e-12
    lams3, _ = wkernel.track(A0, [B], path, modes=3)
    assert np.abs(lams3 - exact[:, :3]).max() < 1e-10


def test_wkernel_hessian_vs_finite_differences():
    rng = np.random.default_rng(0)
    N = 30
    A0 = rng.standard_normal((N, N)); A0 = A0 + A0.T
    B1 = rng.standard_normal((N, N)); B1 = B1 + B1.T
    B2 = np.diag(rng.standard_normal(N))
    lam, V = np.linalg.eigh(A0)
    H = wkernel.hessian(lam, V, [B1, B2])
    ev = lambda k: np.linalg.eigvalsh(A0 + k[0] * B1 + k[1] * B2)
    h = 1e-4
    e1, e2 = np.array([h, 0.0]), np.array([0.0, h])
    mix = (ev(e1 + e2) - ev(e1 - e2) - ev(-e1 + e2) + ev(-e1 - e2)) / (4 * h * h)
    assert np.abs(H[:, 0, 1] - mix).max() < 1e-4 * np.abs(H).max()
    assert np.allclose(H, H.transpose(0, 2, 1))
    # avoided-crossing vertex: W = 0, curvature ±1/Δ exactly
    A = np.array([[0.0, 0.05], [0.05, 0.0]]); B = np.diag([1.0, -1.0])
    l2, V2 = np.linalg.eigh(A)
    assert np.allclose(wkernel.wkernel(V2, [B]).ravel(), 0.0, atol=1e-15)
    assert np.allclose(wkernel.hessian(l2, V2, [B]).ravel(), [-20.0, 20.0], rtol=1e-12)
    assert wkernel.hessian(lam, V, [B1], modes=[3, 7]).shape == (2, 1, 1)


def test_hessian_sternheimer_partial_basis_matches_dense():
    """N×m eigenvectors + A0: one MINRES (Sternheimer) solve per (mode, perturbation)
    reproduces the full-basis Rayleigh–Schrödinger Hessian without any O(N³) step."""
    import numpy as np
    import _ref as sp
    from resona._krylov import eigsh
    from resona import wkernel
    rng = np.random.default_rng(0); N = 600
    A0 = sp.diags([np.linspace(0, 4, N) + 0.3 * rng.standard_normal(N), -np.ones(N - 1), -np.ones(N - 1)],
                  [0, 1, -1], format="csr")
    Bs = [sp.diags([rng.standard_normal(N)], [0], format="csr") for _ in range(3)]
    lam, V = np.linalg.eigh(A0.toarray())
    Hd = wkernel.hessian(lam, V, Bs, modes=2)
    lm, Vm = eigsh(lambda x: A0 @ x, N, k=2, which="SA"); o = np.argsort(lm)
    Hs = wkernel.hessian(lm[o], Vm[:, o], Bs, A0=A0)
    assert np.abs(Hd - Hs).max() <= 1e-9 * np.abs(Hd).max()


def test_hessian_complex_hermitian_flux_on_real_basis():
    """Real symmetric A0 (real V) + imaginary Hermitian B = i(C − Cᵀ): first order vanishes,
    the second order is all there is.  Dense and Sternheimer paths vs finite differences
    (4.1-dev returned 0 on the dense path and crashed in the MINRES of the partial path)."""
    import numpy as np
    from resona import wkernel
    rng = np.random.default_rng(0); N = 60
    A0 = rng.standard_normal((N, N)); A0 = (A0 + A0.T) / 2
    C = rng.standard_normal((N, N)); B = 1j * (C - C.T) / 4
    lam, V = np.linalg.eigh(A0); eps = 1e-4
    fd = (np.linalg.eigvalsh(A0 + eps * B) - 2 * lam + np.linalg.eigvalsh(A0 - eps * B)) / eps ** 2
    Hd = wkernel.hessian(lam, V, [B], modes=3)[:, 0, 0]
    Hs = wkernel.hessian(lam[:3], V[:, :3], [B], A0=A0)[:, 0, 0]
    assert np.allclose(Hd, fd[:3], rtol=1e-5, atol=1e-6)
    assert np.allclose(Hs, Hd, rtol=1e-8, atol=1e-10)

"""Fast tests for resona.brown — the Brown measure (non-Hermitian eigenvalue law
in the complex plane) via Hermitization.  Grids are kept SMALL so the whole suite
runs in seconds: the Brown measure costs one spectral solve PER grid point, so a
fine grid is for a demo, not a unit test."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import resona.brown as brown

rng = np.random.default_rng(0)


def _disk_stats(res):
    mu = np.maximum(res["mu"], 0.0)
    X, Y = res["X"], res["Y"]
    R = np.hypot(X, Y)
    da = (X[0, 1] - X[0, 0]) * (Y[1, 0] - Y[0, 0])
    return (mu[R < 1.0].sum() * da,            # mass inside unit disk
            mu[R > 1.10].sum() * da,           # mass well outside
            mu[R < 0.85].mean())               # interior density


def test_circular_law():
    """Ginibre ⇒ Brown measure = uniform on the unit disk (density 1/π)."""
    N = 300
    A = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2 * N)
    res = brown.brown_measure(A, grid=(-1.5, 1.5, -1.5, 1.5, 21), exact=True)
    mass_in, mass_out, dens_in = _disk_stats(res)
    assert mass_in > 0.9 and mass_out < 0.1            # mass on the disk
    assert abs(dens_in - 1 / np.pi) < 0.07             # circular-law density 1/π


def test_log_potential_matrixfree_vs_dense():
    """matrix-free SLQ Tr log((A−z)*(A−z))/2N matches the dense log-potential."""
    N = 80
    A = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2 * N)
    zs = np.array([0.0 + 0j, 0.5 + 0.3j, 1.2 - 0.2j])
    S_dense = brown.log_potential(A, zs, exact=True)
    S_mf = brown.log_potential(A, zs, k=60, probes=24, seed=1, eta=1e-3)
    assert np.max(np.abs(S_mf - S_dense)) < 0.05       # SLQ stochastic, but close


def test_normal_operator_brown_is_eigenvalues():
    """For a NORMAL operator the Brown measure sits on the eigenvalues."""
    N = 120
    d = rng.standard_normal(N) + 1j * rng.standard_normal(N)   # diagonal = normal
    A = np.diag(d)
    res = brown.brown_measure(A, grid=(-3, 3, -3, 3, 21), exact=True)
    mu = np.maximum(res["mu"], 0.0)
    X, Y = res["X"], res["Y"]
    da = (X[0, 1] - X[0, 0]) * (Y[1, 0] - Y[0, 0])
    total = mu.sum() * da
    assert abs(total - 1.0) < 0.2                      # a probability measure
    # the mass concentrates where the eigenvalues are (in-support density > out)
    Z = X + 1j * Y
    near = np.min(np.abs(Z.ravel()[:, None] - d[None, :]), axis=1).reshape(X.shape) < 0.4
    assert mu[near].mean() > mu[~near].mean()


def test_free_sum_brown_matches_eigenvalues():
    """COMPOSE: the Brown measure of a *-free sum A⊞B matches the eig(A+B) cloud."""
    N = 200
    A = np.diag(rng.standard_normal(N)) + np.diag(np.ones(N - 1), 1)        # non-normal
    A2 = np.diag(rng.standard_normal(N)) + np.diag(np.ones(N - 1), 1)
    Qm, _ = np.linalg.qr(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    B = Qm @ A2 @ Qm.conj().T                                              # *-free of A
    res = brown.brown_boxplus(A, B, grid=(-3.5, 3.5, -3.5, 3.5, 15), exact=True, nbins=70)
    mu = np.maximum(res["mu"], 0.0)
    X, Y = res["X"], res["Y"]
    da = (X[0, 1] - X[0, 0]) * (Y[1, 0] - Y[0, 0])
    assert abs(mu.sum() * da - 1.0) < 0.2                                  # probability measure
    ev = np.linalg.eigvals(A + B)
    Z = (X + 1j * Y).ravel()
    supp = Z[mu.ravel() > mu.max() * 0.05]
    inside = np.mean([np.min(np.abs(e - supp)) < 0.5 for e in ev])
    assert inside > 0.85                                                   # eig cloud in support


def test_brown_exact_batched_matches_loop():
    rng = np.random.default_rng(0)
    A = (rng.standard_normal((40, 40)) + 1j * rng.standard_normal((40, 40))) / np.sqrt(80)
    zs = np.array([0.1 + 0.2j, -0.7, 1.4j, 0.3 - 0.9j])
    S = brown.log_potential(A, zs, exact=True, eta=0.05)
    ref = [np.mean(0.5 * np.log(np.linalg.svd(A - z * np.eye(40), compute_uv=False) ** 2
                                + 0.0025)) for z in zs]
    assert np.allclose(S, ref, rtol=1e-13, atol=1e-14)


def test_brown_realified_one_call_each_and_exact():
    rng = np.random.default_rng(7)
    N = 25
    A = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2 * N)
    calls = [0]
    def mv(x):
        calls[0] += 1; return A @ x
    def rmv(x):
        calls[0] += 1; return A.conj().T @ x
    m, r, n = brown._coerce(mv, N, rmv)
    op = brown._realified_AHA(m, r, n, 0.3 - 0.2j)
    M = np.column_stack([op(e) for e in np.eye(2 * N)])
    assert calls[0] == 2 * 2 * N                     # one matvec + one rmatvec each
    sv = np.linalg.svd(A - (0.3 - 0.2j) * np.eye(N), compute_uv=False)
    assert np.allclose(np.sort(np.linalg.eigvalsh(M)), np.sort(np.repeat(sv ** 2, 2)), atol=1e-12)
    X = rng.standard_normal((2 * N, 3))
    assert np.allclose(op(X), M @ X, atol=1e-12)     # block input


def test_free_add_dos_converges_without_warnings():
    import warnings
    rng = np.random.default_rng(0)
    N = 120
    A = np.diag(rng.standard_normal(N)) + np.diag(np.ones(N - 1), 1)
    A2 = np.diag(rng.standard_normal(N)) + np.diag(np.ones(N - 1), 1)
    Q, _ = np.linalg.qr(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = brown.brown_boxplus(A, Q @ A2 @ Q.conj().T,
                                grid=(-3.5, 3.5, -3.5, 3.5, 11), exact=True, nbins=60)
    assert np.isfinite(r["S"]).all()


def test_free_add_dos_even_and_frozen_points():
    rng = np.random.default_rng(3)
    t = np.sort(np.abs(rng.standard_normal(40))); tA = np.r_[t, -t]; wA = np.full(80, 1 / 80)
    u = np.sort(np.abs(rng.standard_normal(40))) * 0.7; tB = np.r_[u, -u]; wB = wA.copy()
    xs = np.linspace(-4, 4, 81)
    full = brown._free_add_dos(tA, wA, tB, wB, xs, 1e-2)
    half = brown._free_add_dos(tA, wA, tB, wB, xs[40:], 1e-2)
    assert np.allclose(full, full[::-1], atol=1e-13)
    assert np.allclose(full[40:], half, atol=1e-13)


def test_brown_log_potential_hessenberg_matches_svd():
    """η = 0 exact log-potential via one Hessenberg form + O(N²) log|det| per z."""
    import numpy as np
    from resona import brown
    rng = np.random.default_rng(0); N = 80
    M = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2 * N)
    Z = np.array([0.0, 0.3 + 0.4j, -1.2 + 0.1j, 2.0])
    S = brown.log_potential(M, Z, exact=True)
    ref = [np.mean(np.log(np.linalg.svd(M - z * np.eye(N), compute_uv=False))) for z in Z]
    assert np.allclose(S, ref, atol=1e-12, rtol=0)

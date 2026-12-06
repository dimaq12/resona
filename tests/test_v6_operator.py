"""resona 6.0 operator subsystem: the probe verb, its demand guards, closure
snapshots and the Frobenius–Paige / hidden-spike Krylov certificate."""
import numpy as np
import pytest

import resona
from resona import operator as op
from resona._core import KrylovCert, errors as E
from resona.operator._certificate import hidden_spike_probability, krylov_certificate


def _sym(N, rng, spectrum=None):
    Q, _ = np.linalg.qr(rng.standard_normal((N, N)))
    lam = np.linspace(-1, 1, N) if spectrum is None else spectrum
    A = Q @ np.diag(lam) @ Q.T
    return 0.5 * (A + A.T)


def test_probe_returns_the_tagged_coproduct():
    rng = np.random.default_rng(0)
    A = _sym(80, rng)
    s = op.probe(A)
    assert isinstance(s, op.HermitianSpectrum) and len(s.probe_sizes) == 8
    c = op.probe(rng.standard_normal((80, 80)), hermitian=False)
    assert isinstance(c, op.NonHermitianSpectrum) and len(c.probe_sizes) == 4
    assert resona.probe is op.probe
    with pytest.raises(E.InvalidArgument):
        op.probe(A, hermitian="yes")
    with pytest.raises(E.InvalidArgument):
        op.probe(A, snapshot="no")


def test_probe_dense_non_hermitian_raises_not_hermitian():
    rng = np.random.default_rng(1)
    with pytest.raises(E.NotHermitian):
        op.probe(rng.standard_normal((50, 50)))


@pytest.mark.parametrize("kind", ["callable", "linop", "sparse"])
def test_probe_non_dense_non_hermitian_violates_the_demand(kind):
    pytest.importorskip("scipy")
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import aslinearoperator
    rng = np.random.default_rng(2)
    K = rng.standard_normal((60, 60))
    A = {"callable": lambda v: K @ v, "linop": aslinearoperator(K), "sparse": csr_matrix(K)}[kind]
    with pytest.raises(E.DemandViolated):
        op.probe(A, 60 if kind == "callable" else None)
    assert isinstance(op.probe(A, 60 if kind == "callable" else None, hermitian=False), op.NonHermitianSpectrum)


def test_probe_rounding_level_asymmetry_and_complex_hermitian_pass():
    rng = np.random.default_rng(3)
    N = 120
    A = _sym(N, rng)
    noisy = A + 1e-17 * rng.standard_normal((N, N))
    s = op.probe(lambda v: noisy @ v, N)
    assert s.krylov_cert.certified
    Z = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    H = Z + Z.conj().T
    s2 = op.probe(lambda v: H @ v, N)
    ev = np.linalg.eigvalsh(H)
    assert s2.nodes.max() == pytest.approx(ev[-1], rel=1e-6) and s2.nodes.min() == pytest.approx(ev[0], rel=1e-6)


def test_probe_snapshots_closure_arrays():
    rng = np.random.default_rng(4)
    N = 60
    A = _sym(N, rng)

    def make():
        M = A.copy()
        return M, (lambda v: M @ v)

    M, f = make()
    s = op.probe(f, N)
    M *= 5.0                                             # caller mutates the captured array
    v = rng.standard_normal(N)
    assert np.allclose(s.matvec(v), A @ v)
    assert s.reprobe(lambda x: 2 * x) is not None       # the operator still matches its fingerprint
    M2, f2 = make()
    s2 = op.probe(f2, N, snapshot=False)
    M2 *= 5.0
    with pytest.raises(E.OperatorAccessError):
        s2.reprobe(lambda x: x)


def test_probe_snapshots_a_bound_method():
    rng = np.random.default_rng(5)
    A = _sym(40, rng)
    B = A.copy()
    s = op.probe(B.dot, 40)
    B[:] = 0.0
    v = rng.standard_normal(40)
    assert np.allclose(s.matvec(v), A @ v)


def test_krylov_cert_attached_and_certified_on_a_clean_operator():
    rng = np.random.default_rng(6)
    A = _sym(400, rng)
    s = op.probe(A)
    c = s.krylov_cert
    assert isinstance(c, KrylovCert) and c.certified and not c.hidden_spike_alert and not c.breakdown
    assert c.krylov_dim == 48 and c.n_matvecs >= 8 * 48 + 48
    assert c.residual_bound < 1e-13 and c.orthogonality_loss < 1e-13


def test_krylov_cert_raises_hidden_spike_alert_on_a_planted_spike():
    rng = np.random.default_rng(7)
    lam = np.linspace(-1, 1, 400)
    lam[-1] = 1.03                                       # an outlier 1.5 % of the spread outside the bulk
    B = _sym(400, rng, lam)
    s = op.probe(B, krylov_dim=8)
    assert s.nodes.max() < 1.02                          # the read really missed it
    assert s.krylov_cert.hidden_spike_alert and not s.krylov_cert.certified
    deep = op.probe(B, krylov_dim=80)
    assert deep.nodes.max() == pytest.approx(1.03, rel=1e-8)
    assert not deep.krylov_cert.hidden_spike_alert


def test_krylov_cert_catches_a_matvec_that_is_not_a_fixed_linear_map():
    rng = np.random.default_rng(8)
    A = _sym(200, rng)
    s = op.probe(A)
    calls = [0]

    def drift(v):
        calls[0] += 1
        return (A @ v) * (1.0 + 1e-6 * calls[0])

    s.matvec = drift
    c = krylov_certificate(s, 48)
    assert not c.certified and c.residual_bound > 1e-8


def test_krylov_cert_breakdown_closes_the_read():
    rng = np.random.default_rng(9)
    A = _sym(20, rng)
    s = op.probe(A, krylov_dim=48)
    c = s.krylov_cert
    assert c.breakdown and not c.hidden_spike_alert and c.certified
    assert np.allclose(np.sort(np.unique(np.round(s.nodes, 10))), np.round(np.linalg.eigvalsh(A), 10))


def test_krylov_cert_is_lazy_for_a_directly_built_spectrum_and_scale_covariant():
    rng = np.random.default_rng(10)
    A = _sym(150, rng)
    s = op.HermitianSpectrum.of(A)
    c = s.krylov_cert
    assert isinstance(c, KrylovCert) and c.certified
    c2 = op.probe(1e-100 * A).krylov_cert
    c3 = op.probe(1e100 * A).krylov_cert
    assert c2.certified and c3.certified                 # every threshold is relative
    assert c2.hidden_spike_alert == c3.hidden_spike_alert == c.hidden_spike_alert


def test_hidden_spike_probability_shrinks_with_depth_and_probes():
    p = [hidden_spike_probability([k] * 8, [False] * 8, 1000) for k in (8, 24, 48)]
    assert p[0] > p[1] > p[2] and p[0] == pytest.approx(1.0)
    assert hidden_spike_probability([48], [False], 1000) > p[2]
    assert hidden_spike_probability([10, 10], [True, False], 1000) == 0.0


def test_probe_equivariance_laws():
    rng = np.random.default_rng(11)
    A = _sym(100, rng, np.sort(rng.standard_normal(100)))
    s = op.probe(A, seed=3)
    assert np.allclose(op.probe(2.5 * A, seed=3).nodes, 2.5 * s.nodes, rtol=1e-10, atol=1e-12)
    assert np.allclose(np.sort(op.probe(-A, seed=3).nodes), np.sort(-s.nodes), atol=1e-10)
    shifted = op.probe(A + 0.7 * np.eye(100), seed=3)
    assert np.allclose(shifted.nodes, s.nodes + 0.7, atol=1e-10)
    Q, _ = np.linalg.qr(rng.standard_normal((100, 100)))
    rot = op.probe(Q @ A @ Q.T, krylov_dim=100, probes=2)
    assert rot.nodes.max() == pytest.approx(s.nodes.max(), rel=1e-8)


def test_trace_certified_glue_and_the_5x_contract():
    rng = np.random.default_rng(12)
    A = _sym(120, rng, np.linspace(0.5, 3.0, 120))
    s = op.probe(A, krylov_dim=16, probes=4)
    assert s.trace("log", certified=True, support=(0.4, None)) == s.trace_certified("log", support=(0.4, None))
    with pytest.raises(E.InvalidArgument):
        s.trace("log", with_err=True, certified=True, support=(0.4, None))
    with pytest.raises(E.InvalidArgument):
        s.trace("log", support=(0.4, None))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        legacy = resona.Spectral.of(lambda v: A @ v, 120, k=16, probes=4)
    with pytest.raises(TypeError):
        legacy.trace("log", certified=True, support=(0.4, None))


def test_hermitian_spectrum_backend_and_dtype():
    rng = np.random.default_rng(13)
    s = op.probe(_sym(30, rng))
    assert s.backend == "numpy" and s.dtype == np.float64
    hand = op.HermitianSpectrum([0.0, 1.0], [0.5, 0.5])
    assert hand.backend == "numpy" and hand.dtype is None and hand.krylov_cert is None


def test_non_hermitian_spectrum_extensions():
    rng = np.random.default_rng(14)
    N = 60
    Q, _ = np.linalg.qr(rng.standard_normal((N, N)))
    A = Q @ np.diag(np.linspace(1, 2, N)) @ np.linalg.inv(Q + 0.1 * rng.standard_normal((N, N)) * 0) @ Q.T
    A = rng.standard_normal((N, N)) / np.sqrt(N)
    c = op.probe(A, hermitian=False, krylov_dim=30)
    assert c.backend == "numpy" and c.n_matvecs == sum(c.probe_sizes)
    assert c.krawczyk_radius.shape == c.nodes.shape and np.all(c.krawczyk_radius >= 0)
    assert c.escalation_bits.shape == c.nodes.shape and np.all(c.escalation_bits >= 0)
    assert c.certificate is None
    cc = c.certify()
    assert cc.certificate["kept"] == len(cc.nodes) and cc.certificate["kept"] + cc.certificate["rejected"] == len(c.nodes)
    assert "probe_invariance" in cc.certificate["checks"] and cc.n_matvecs == c.n_matvecs


def test_apply_quadform_and_thermal_reads():
    rng = np.random.default_rng(15)
    A = _sym(50, rng)
    v = rng.standard_normal(50)
    ev, W = np.linalg.eigh(A)
    expA = W @ np.diag(np.exp(ev)) @ W.T
    assert resona.apply is op.apply and resona.quadform is op.quadform
    assert np.allclose(op.apply(lambda x: A @ x, np.exp, v), expA @ v, atol=1e-10)
    assert op.quadform(lambda x: A @ x, np.exp, v) == pytest.approx(v @ expA @ v, rel=1e-10)
    psi, w = op.thermal_state(lambda x: A @ x, 1.0, 50, seed=0)
    assert np.linalg.norm(psi) == pytest.approx(1.0) and w > 0
    val, err = op.thermal_expectation(lambda x: A @ x, lambda x: A @ x, 0.0, 50, probes=16)
    assert abs(val - np.trace(A) / 50) < 5 * err + 1e-12
    with pytest.raises(E.InvalidArgument):
        op.thermal_expectation(lambda x: A @ x, lambda x: x, 1.0, 50, probes=0)


def test_operator_error_codes_are_mece():
    rng = np.random.default_rng(16)
    s = op.probe(_sym(30, rng), krylov_dim=10, probes=1)
    with pytest.raises(E.OperatorAccessError):
        s.trace(np.exp, with_err=True)                   # one probe: no error bars
    with pytest.raises(E.DomainError):
        s.zoom(2.0, 1.0)
    with pytest.raises(E.OperatorAccessError):
        op.HermitianSpectrum([0.0], [1.0]).trace(np.exp)
    c = op.probe(rng.standard_normal((20, 20)), hermitian=False)
    with pytest.raises(E.InvalidArgument):
        c.certify(tol=-1.0)

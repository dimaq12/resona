"""6.0.1 — the three defects an external audit of 6.0.0 (1b84830b) reproduced.

Each one is a class of error, not a single wrong number, so each is locked by
the structural law it broke:

L1  GATE NON-BYPASS.  Every derived read of a ``HermitianSpectrum`` (``+``,
    ``@``, ``reprobe``) passes the SAME self-adjointness and fingerprint gates
    as ``operator.probe``.  In 6.0.0 ``sA @ sB`` called ``of()`` directly:
    on the anticommuting Pauli pair it returned a HermitianSpectrum with
    moment(2) = +2 where Tr((AB)²) = −2, and on a non-commuting SPD pair it
    returned the wrong edges (0.711, 5.289) for the true spectrum
    (1.268, 4.732).

L2  NO FALSE ZERO.  ``free.freeness_defect`` tests a NECESSARY condition; the
    multilinear word 'ABAB' alone is identically zero for a pair with
    orthogonal supports (A B = B A = 0), which is not free.  The default word
    set must expose that countermodel instead of reading 0.0.

L3  ZERO HOST VECTOR TRANSFERS.  ``operator.probe(..., certify=True)`` keeps
    every length-N vector on the operator's device: no array with a dimension
    ≥ N may cross to the host, only scalars and the (k+1)×(k+1) Gram matrix.
    In 6.0.0 ``_paige_run`` ran on the host and copied a length-N vector back
    at every one of its k steps.
"""
import numpy as np
import pytest

import resona
from resona import free, operator
from resona._core import errors as E
from resona._core._cgs2 import cgs2
from resona._core._lanczos import _BREAKDOWN
from resona.operator._certificate import _paige_run

PAULI_Z = np.diag([1.0, -1.0])
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]])
SPD_A = np.diag([1.0, 2.0])
SPD_B = np.array([[2.0, 1.0], [1.0, 2.0]])


def _sym(N, seed):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((N, N))
    return (G + G.T) / (2.0 * np.sqrt(N))


# ── L1 — the gates of probe hold for +, @ and reprobe ────────────────────────

@pytest.mark.parametrize("A, B", [(PAULI_Z, PAULI_X), (SPD_A, SPD_B)])
def test_l1_matmul_refuses_non_commuting_hermitian_pair(A, B):
    """sA @ sB on [A, B] ≠ 0: DemandViolated, exactly as probe(A·B) itself."""
    sA, sB = operator.probe(A), operator.probe(B)
    with pytest.raises(E.DemandViolated):
        operator.probe(lambda v: A @ (B @ v), A.shape[0])
    with pytest.raises(E.DemandViolated) as got:
        sA @ sB
    msg = str(got.value)
    assert "A B = B A" in msg and "hermitian=False" in msg and "fractional_power" in msg


def test_l1_matmul_never_returns_the_wrong_spectrum():
    """The 6.0.0 numbers the audit printed are now unreachable, not improved."""
    sA, sB = operator.probe(PAULI_Z), operator.probe(PAULI_X)
    with pytest.raises(E.DemandViolated):
        sA @ sB                                  # was moment(2) = +2, truth −2
    true = np.linalg.eigvals(PAULI_Z @ PAULI_X)
    assert np.max(np.abs(true.real)) < 1e-12     # AB = i·σ_y: purely imaginary
    c = resona.probe(lambda v: PAULI_Z @ (PAULI_X @ v), 2, hermitian=False)
    got = np.asarray(c.nodes)                                 # the read the error names
    d = np.abs(got[:, None] - true[None, :])
    assert d.min(axis=1).max() < 1e-8 and d.min(axis=0).max() < 1e-8


def test_l1_matmul_passes_on_a_commuting_pair_and_keeps_the_certificate():
    N = 48
    rng = np.random.default_rng(5)
    Q = np.linalg.qr(rng.standard_normal((N, N)))[0]
    d1, d2 = rng.uniform(1.0, 3.0, N), rng.uniform(-2.0, 2.0, N)
    A, B = Q @ np.diag(d1) @ Q.T, Q @ np.diag(d2) @ Q.T
    s = operator.probe(A) @ operator.probe(B)
    lo, hi = s.extreme()
    prod = d1 * d2
    assert abs(lo - prod.min()) < 1e-8 and abs(hi - prod.max()) < 1e-8
    val, se = s.trace(lambda x: x, with_err=True)             # a stochastic trace
    assert abs(val - float(prod.sum())) <= 4.0 * se + 1e-8
    assert s.krylov_cert is not None and s.krylov_cert.certified


def test_l1_reprobe_gate():
    A = _sym(32, 7)
    s = operator.probe(A)
    assert s.reprobe(lambda x: 2 * x) is not None             # self-adjoint: passes
    assert s.reprobe(lambda v: A @ (A @ v)) is not None
    with pytest.raises(E.DemandViolated):
        s.reprobe(lambda v: np.roll(v, 1))                    # a shift is not self-adjoint
    with pytest.raises(E.NotHermitian):
        s.reprobe(np.triu(np.ones((32, 32))))                 # dense, not Hermitian


def test_l1_mutation_is_caught_by_every_derived_read():
    N = 24
    A = _sym(N, 11)
    s1 = operator.probe(lambda v: A @ v, N, snapshot=False)
    s2 = operator.probe(lambda v: A @ v, N, snapshot=False)
    A *= 2.0                                                  # the operator moved
    with pytest.raises(E.OperatorAccessError):
        s1 + s2
    with pytest.raises(E.OperatorAccessError):
        s1 @ s2
    with pytest.raises(E.OperatorAccessError):
        s1.reprobe(lambda v: A @ v)


def test_l1_add_keeps_the_certificate_of_certified_operands():
    N = 32
    A, B = _sym(N, 3), _sym(N, 4)
    s = operator.probe(A) + operator.probe(B)
    assert s.krylov_cert is not None and s.krylov_cert.certified
    lo, hi = s.extreme()
    ev = np.linalg.eigvalsh(A + B)
    assert lo >= ev[0] - 1e-8 and hi <= ev[-1] + 1e-8


# ── L2 — the false zero of a purely multilinear freeness word ────────────────

def _orthogonal_commuting_pair(m):
    """A = diag(1,−1,0,0) ⊗ I_m, B = diag(0,0,1,−1) ⊗ I_m: A B = B A = 0,
    τ(A) = τ(B) = 0, every multilinear alternating word vanishes — and the pair
    is NOT free (τ(Å₂ B̊₂) = −1/4)."""
    a = np.kron(np.diag([1.0, -1.0, 0.0, 0.0]), np.eye(m))
    b = np.kron(np.diag([0.0, 0.0, 1.0, -1.0]), np.eye(m))
    return a, b, 4 * m


def test_l2_padoa_countermodel_is_no_longer_a_zero():
    A, B, N = _orthogonal_commuting_pair(8)
    Amv, Bmv = (lambda v: A @ v), (lambda v: B @ v)
    assert free.freeness_defect(Amv, Bmv, N, word="ABAB") == pytest.approx(0.0, abs=1e-12)
    assert free.freeness_defect(Amv, Bmv, N) >= 0.20          # 6.0.0 read 0.0
    assert free.freeness_defect(Amv, Bmv, N) == pytest.approx(0.25, abs=0.02)
    # the non-freeness the word exposes is a fact about the pair: τ(Å₂B̊₂) = −1/4
    A2, B2 = A @ A - 0.5 * np.eye(N), B @ B - 0.5 * np.eye(N)
    assert np.trace(A2 @ B2) / N == pytest.approx(-0.25, abs=1e-12)


def test_l2_three_chambers():
    """A free pair stays small, an aligned pair stays O(1), the countermodel
    is exposed — one default read separates all three."""
    N = 300
    A = _sym(N, 0)
    rng = np.random.default_rng(1)
    Q = np.linalg.qr(rng.standard_normal((N, N)))[0]
    d_free = free.freeness_defect(lambda v: A @ v, lambda v: Q @ (A @ (Q.T @ v)), N)
    d_same = free.freeness_defect(lambda v: A @ v, lambda v: A @ v, N)
    binary = np.diag(rng.choice([-1.0, 1.0], N))               # A² = I: Å₂ = 0
    d_bin = free.freeness_defect(lambda v: binary @ v, lambda v: binary @ v, N)
    Ao, Bo, No = _orthogonal_commuting_pair(8)
    d_orth = free.freeness_defect(lambda v: Ao @ v, lambda v: Bo @ v, No)
    assert d_free < 0.05
    assert d_same > 0.2 and d_bin > 0.2 and d_orth > 0.2


def test_l2_explicit_word_is_unchanged_and_with_err_is_consistent():
    N = 200
    A = _sym(N, 2)
    rng = np.random.default_rng(9)
    Q = np.linalg.qr(rng.standard_normal((N, N)))[0]
    Amv, Bmv = (lambda v: A @ v), (lambda v: Q @ (A @ (Q.T @ v)))
    v0 = free.freeness_defect(Amv, Bmv, N)
    v1, se = free.freeness_defect(Amv, Bmv, N, with_err=True)
    assert v0 == v1 and se >= 0.0                              # the rigidity invariant
    w0 = free.freeness_defect(Amv, Bmv, N, word="ABAB")
    assert w0 == free.freeness_defect(Amv, Bmv, N, word=["ABAB"])
    assert free.freeness_defect(Amv, Bmv, N, word=["ABAB", "A2B2"]) >= w0
    with pytest.raises(E.InvalidArgument):
        free.freeness_defect(Amv, Bmv, N, word="ABC")


# ── L3 — no length-N vector leaves the device inside probe(certify=True) ─────

@pytest.fixture
def host_transfers(monkeypatch):
    """Counts every crossing of a shim array to the host, split into arrays with
    a dimension ≥ N (vectors of the operator's space — forbidden inside a
    certified probe) and small ones (scalars, the Gram matrix)."""
    from test_gpu_dispatch import ShimArray

    seen = {"N": 0, "vectors": 0, "small": 0, "shapes": []}
    plain = ShimArray.__array__

    def counting(self, dtype=None, copy=None):
        a = self._a
        if a.ndim and a.size:
            if max(a.shape) >= seen["N"]:
                seen["vectors"] += 1
                seen["shapes"].append(a.shape)
            else:
                seen["small"] += 1
        return plain(self, dtype, copy)

    monkeypatch.setattr(ShimArray, "__array__", counting)
    return seen


@pytest.mark.parametrize("dense", [False, True])
def test_l3_zero_host_vector_transfers_in_certified_probe(dense, host_transfers):
    from test_gpu_dispatch import ShimArray, _u
    N, K = 256, 32
    seen = host_transfers
    seen["N"] = N
    A = _sym(N, 13)
    op = ShimArray(A) if dense else (lambda v: ShimArray(A @ _u(v)))
    s = operator.probe(op, None if dense else N, krylov_dim=K, probes=4, certify=True)
    assert s.krylov_cert is not None
    assert seen["vectors"] == 0, f"length-≥N host transfers: {seen['shapes'][:8]}"
    assert seen["small"] > 0                                   # scalars and the Gram matrix do cross
    assert all(max(sh) <= (K + 1) ** 2 for sh in seen["shapes"])
    ev = np.linalg.eigvalsh(A)
    nodes = np.asarray(s.nodes, float)
    assert nodes.min() >= ev[0] - 1e-8 and nodes.max() <= ev[-1] + 1e-8


def test_l3_the_6_0_0_paige_run_would_have_failed_this_lock(host_transfers):
    """The old host-side run is reconstructed here: it crosses once per step."""
    from test_gpu_dispatch import ShimArray, _u
    N, K = 256, 32
    seen = host_transfers
    seen["N"] = N
    A = _sym(N, 13)
    mv = lambda v: ShimArray(A @ _u(v))
    q = np.asarray(ShimArray(np.ones(N) / np.sqrt(N)))
    for _ in range(K):                                         # what 6.0.0 did per step
        q = np.asarray(mv(q)).reshape(-1)
    assert seen["vectors"] >= K


def _paige_reference(matvec, N, m, seed):
    """The 6.0.0 formula, kept as the ground truth of the streaming rewrite:
    the explicit residual matrix R = A V_k − V_k T_k − β_{k−1} v_k e_kᵀ."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(N)
    V, AV = np.zeros((N, m + 1)), np.zeros((N, m))
    al, be = [], []
    q = v / np.linalg.norm(v)
    V[:, 0] = q
    smax, breakdown = 0.0, False
    for j in range(m):
        w = np.asarray(matvec(q)).reshape(-1)
        AV[:, j] = w
        a = float(np.real(np.vdot(q, w)))
        al.append(a)
        w = w - a * q - (be[-1] * V[:, j - 1] if j else 0.0)
        w, _ = cgs2(V[:, :j + 1], w)
        b = float(np.linalg.norm(w))
        smax = max(smax, abs(a) + b)
        be.append(b)
        if b <= _BREAKDOWN * smax:
            breakdown = True
            break
        V[:, j + 1] = w / b
        q = V[:, j + 1]
    k = len(al)
    T = np.diag(al) + np.diag(be[:k - 1], 1) + np.diag(be[:k - 1], -1)
    R = AV[:, :k] - V[:, :k] @ T
    if not breakdown:
        R[:, k - 1] -= be[k - 1] * V[:, k]
    tnorm = float(np.max(np.abs(np.linalg.eigvalsh(T)))) if k else 0.0
    kk = k if breakdown else k + 1
    G = V[:, :kk].conj().T @ V[:, :kk] - np.eye(kk)
    return float(np.linalg.norm(R)) / tnorm, float(np.linalg.norm(G))


@pytest.mark.parametrize("N, m", [(128, 24), (64, 64)])
def test_l3_streaming_residual_equals_the_stored_AV_formula(N, m):
    """Dropping the (N, m) image buffer changes the arithmetic, not the number."""
    A = _sym(N, 17)
    mv = lambda v: A @ v
    _, _, res, orth, breakdown, _ = _paige_run(mv, N, m, 4242, False, None, None)
    res_ref, orth_ref = _paige_reference(mv, N, m, 4242)
    assert res == pytest.approx(res_ref, rel=1e-9, abs=1e-15)
    assert orth == pytest.approx(orth_ref, rel=1e-9, abs=1e-15)


def test_l3_device_and_host_certificates_agree():
    from test_gpu_dispatch import ShimArray, _u
    N, K = 200, 32
    A = _sym(N, 19)
    c_np = operator.probe(lambda v: A @ v, N, krylov_dim=K, probes=4).krylov_cert
    c_sh = operator.probe(lambda v: ShimArray(A @ _u(v)), N, krylov_dim=K, probes=4).krylov_cert
    assert c_sh.certified == c_np.certified
    assert c_sh.residual_bound == pytest.approx(c_np.residual_bound, rel=1e-8, abs=1e-14)
    assert c_sh.orthogonality_loss == pytest.approx(c_np.orthogonality_loss, rel=1e-8, abs=1e-14)
    assert c_sh.n_matvecs == c_np.n_matvecs


# ── 6.0.1b — a shift that sits ON an eigenvalue: the backward-error floor ────

def _hidden_edge(N=1500, seed=5):
    """A ⪰ 0 with one isolated eigenvalue 1e-6 under a bulk on [0.5, 2.0] —
    the operator whose lowest Ritz node lands 2.6e-18 from the true 1e-6."""
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.standard_normal((N, N)))[0]
    lam = np.concatenate([[1e-6], np.linspace(0.5, 2.0, N - 1)])
    return (U * lam) @ U.T, U[:, 0]


@pytest.mark.parametrize("offset", [0.0, 2.6078e-18, -1e-16, 1e-12])
def test_minres_stops_at_the_backward_error_floor_of_a_singular_shift(offset):
    """‖b − Mx‖ cannot fall below 10·ε·(‖M‖‖x‖ + ‖b‖) (Rigal–Gaches): on a shift
    that sits on an eigenvalue MINRES reaches that floor with x already pointing
    along the eigenvector, and every further step would only let the loss of
    Lanczos orthogonality rebuild the bulk as ghosts of amplitude ‖x‖."""
    from resona._core._krylov import minres
    N = 1500
    A, u0 = _hidden_edge(N)
    sigma = 1e-6 + offset
    rng = np.random.default_rng(0)
    b = rng.standard_normal(N)
    b /= np.linalg.norm(b)
    y, info = minres(lambda z: A @ z - sigma * z, b, rtol=1e-12, maxiter=4 * N)
    y = y / np.linalg.norm(y)
    assert info == 2                                   # the floor, not maxiter
    assert abs(abs(float(y @ u0)) - 1.0) < 1e-12       # the eigenvector, not a ghost
    theta = float(y @ (A @ y))
    assert abs(theta - 1e-6) < 1e-15
    # one solve already resolves the edge to the amplification it can reach
    # (1/dist against the bulk gap); rayleigh_polish takes it to 1e-15 below
    assert np.linalg.norm(A @ y - theta * y) < 1e-10


@pytest.mark.parametrize("offset", [0.0, 2.6078e-18, -1e-16, 1e-12])
def test_rayleigh_polish_on_a_shift_that_is_the_eigenvalue(offset):
    """rayleigh_polish must not walk away from a shift it cannot invert: the
    span of its iterates already certifies dist(sigma, spectrum), and 6.0.0
    switched the Rayleigh shift past that certificate into the bulk
    (lam = 1.2139519359145532 for an eigenvalue at 1e-6)."""
    N = 1500
    A, _ = _hidden_edge(N)
    r = resona.solve.rayleigh_polish(lambda x: A @ x, 1e-6 + offset, N=N, max_iter=6)
    val = getattr(r, "value", r)
    assert abs(val - 1e-6) < 1e-15
    assert getattr(r, "residual", 0.0) < 1e-13

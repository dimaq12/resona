"""resona 6.0 core: backend dispatch, CGS2, Freivalds eigen-witness, error taxonomy,
immutable records, the star topology of the subsystems, public wiring and the
5.2.1 → 6.0 migration shims."""
import ast
import dataclasses
import inspect
import pathlib
import subprocess
import sys
import types
import warnings

import numpy as np
import pytest

import resona
from resona import _core
from resona._core import errors as E

PKG = pathlib.Path(resona.__file__).resolve().parent
LEAVES = ("operator", "free", "rmt", "algebra", "dynamics", "defect", "solve")
CODES = ("NonFiniteInput", "InvalidArgument", "ShapeError", "OperatorAccessError", "BackendMismatch",
         "PrecisionLoss", "UnsupportedType", "DomainError", "ModeNotSupported", "NotHermitian",
         "DemandViolated")


# ----------------------------------------------------------------------------- backend
def test_namespace_numpy_is_zero_copy():
    A = np.arange(12.0).reshape(3, 4)
    assert _core.namespace(A) is np
    assert _core.namespace(A, A.T, 3.0, [1, 2], None) is np
    B = _core.asarray(A)
    assert B is A and np.shares_memory(B, A)
    assert _core.is_numpy(A) and _core.is_numpy([1.0])


class _FakeNS(types.ModuleType):
    pass


class _FakeArray:
    """Array-API stand-in (device arrays are dispatched by their namespace)."""
    _ns = _FakeNS("fake_array_api")

    def __init__(self, a):
        self.a = np.asarray(a)
        self.shape = self.a.shape

    def __array_namespace__(self, api_version=None):
        return self._ns


def test_namespace_dispatches_foreign_arrays_without_copy_and_refuses_mixtures():
    x = _FakeArray([1.0, 2.0])
    assert _core.namespace(x) is _FakeArray._ns
    assert _core.asarray(x) is x
    with pytest.raises(E.BackendMismatch):
        _core.namespace(x, np.zeros(2))
    with pytest.raises(ValueError):                      # ResonaError is a ValueError
        _core.namespace(np.zeros(2), x)


def test_torch_is_never_imported_eagerly():
    code = ("import sys, resona, resona.operator, resona.free, resona.rmt, resona.algebra, "
            "resona.dynamics, resona.defect, resona.solve; "
            "assert 'torch' not in sys.modules and 'scipy' not in sys.modules")
    env_path = str(PKG.parent)
    r = subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": env_path, "OMP_NUM_THREADS": "1"},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ----------------------------------------------------------------------------- cgs2
def test_cgs2_orthogonal_and_exact_on_nearly_dependent_vector():
    rng = np.random.default_rng(1)
    n, k = 300, 40
    Q, _ = np.linalg.qr(rng.standard_normal((n, k)))
    c0 = rng.standard_normal(k)
    v = Q @ c0 + 1e-9 * rng.standard_normal(n)           # nearly in range(Q)
    r, c = _core.cgs2(Q, v)
    assert np.linalg.norm(Q.T @ r) <= 1e-13 * np.linalg.norm(r) * 10
    assert np.allclose(Q @ c + r, v, rtol=0, atol=1e-14)
    # one classical pass is visibly worse on the same vector
    r1 = v - Q @ (Q.T @ v)
    assert np.linalg.norm(Q.T @ r1) / np.linalg.norm(r1) > 100 * np.linalg.norm(Q.T @ r) / np.linalg.norm(r)


def test_cgs2_block_and_empty_basis():
    rng = np.random.default_rng(2)
    Q, _ = np.linalg.qr(rng.standard_normal((50, 5)))
    V = rng.standard_normal((50, 3))
    R, C = _core.cgs2(Q, V)
    assert R.shape == (50, 3) and C.shape == (5, 3)
    assert np.abs(Q.T @ R).max() < 1e-13
    R0, C0 = _core.cgs2(np.zeros((50, 0)), V)
    assert np.array_equal(R0, V) and C0.shape == (0, 3)
    R0[0, 0] += 1.0
    assert R0[0, 0] != V[0, 0]                            # a copy, not the input


# ----------------------------------------------------------------------------- freivalds
def _polar_problem(m=80, n=50, seed=3):
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    W, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sv = np.logspace(0, -6, n)
    X = U @ np.diag(sv) @ W.T
    Uu, s, Vt = np.linalg.svd(X, full_matrices=False)
    return X, Uu, s, Vt


def _witness(X, Q):
    P = Q.T @ X
    s, V = np.linalg.eigh(0.5 * (P + P.T))
    return V, s


def test_freivalds_accepts_a_true_polar_witness():
    X, Uu, s, Vt = _polar_problem()
    Q = Uu @ Vt
    V, ev = _witness(X, Q)
    cert = _core.freivalds(X, Q, V, ev)
    assert cert.accept and bool(cert)
    assert cert.k == 30 and set(cert.ratios) == {"psd", "orthogonality", "identity"}
    assert all(r <= 1.0 for r in cert.ratios.values())


def test_freivalds_rejects_a_planted_sign_flip():
    X, Uu, s, Vt = _polar_problem()
    Q = Uu @ Vt
    Qf = Q - 2.0 * np.outer(Uu[:, -1], Vt[-1])            # orthogonal, X = Qf P' exactly, P' indefinite
    V, ev = _witness(X, Qf)
    assert ev.min() < 0
    honest = _core.freivalds(X, Qf, V, ev)
    assert not honest.accept and honest.ratios["psd"] > 1.0
    forged = _core.freivalds(X, Qf, V, np.abs(ev))         # lie about the eigenvalue sign
    assert not forged.accept and forged.ratios["identity"] > 1.0


def test_freivalds_rejects_non_orthonormal_witness():
    X, Uu, s, Vt = _polar_problem(seed=4)
    Q = Uu @ Vt
    V, ev = _witness(X, Q)
    V2 = V.copy(); V2[:, 0] *= 1.0 + 1e-6
    assert not _core.freivalds(X, Q, V2, ev).accept


# ----------------------------------------------------------------------------- errors
def test_error_codes_are_exactly_the_eleven():
    assert E.ERROR_CODES == CODES
    leaves = {c.__name__ for c in E.ResonaError.__subclasses__()}
    assert leaves == set(CODES)


def test_error_taxonomy_is_mece():
    classes = [getattr(E, c) for c in CODES]
    for cls in classes:
        assert issubclass(cls, E.ResonaError) and issubclass(cls, ValueError)
        assert cls.code == cls.__name__
        assert cls.__subclasses__() == []                # leaves: no code refines another
        exc = cls("x")
        hits = [c for c in classes if isinstance(exc, c)]
        assert hits == [cls]                             # exactly one code per error
        assert exc.code == cls.__name__
    assert issubclass(E.UnsupportedType, TypeError) and issubclass(E.PrecisionLoss, ArithmeticError)
    assert resona.ResonaError is E.ResonaError


# ----------------------------------------------------------------------------- records
def test_spectrum_record_is_immutable_and_owns_its_data():
    nodes = np.array([1.0, 2.0, 3.0]); w = np.array([0.2, 0.3, 0.5])
    s = _core.Spectrum(nodes, w, 3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.n = 4
    with pytest.raises(ValueError):
        s.nodes[0] = 9.0
    nodes[0] = 9.0
    assert s.nodes[0] == 1.0
    assert s.mass == pytest.approx(1.0) and s.moment(1) == pytest.approx(2.3)
    assert _core.Spectrum.of((nodes, w)).nodes[0] == 9.0
    with pytest.raises(E.ShapeError):
        _core.Spectrum([1.0, 2.0], [1.0])
    with pytest.raises(E.InvalidArgument):
        _core.Spectrum([1.0], [-1.0])
    with pytest.raises(E.NonFiniteInput):
        _core.Spectrum([np.nan], [1.0])


def test_mp_decomposition_scales_and_immutability():
    sv = np.array([10.0, 3.0, 2.0, 1.0])
    d = _core.MPDecomposition.from_fit(sv, (100, 4), 1, 1, edge=0.09, sigma2=0.04)
    assert d.noise_sigma == pytest.approx(0.2) and d.noise_variance == pytest.approx(0.04)
    assert d.bulk_edge_singular == pytest.approx(np.sqrt(0.09 * 100))
    assert d.aspect_ratio == pytest.approx(0.04) and d.n_samples == 100
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.bulk_edge = 1.0
    with pytest.raises(ValueError):
        d.singular_values[0] = 0.0


def test_krylov_cert_and_result_records_are_frozen():
    c = _core.KrylovCert(krylov_dim=10, n_matvecs=10, residual_bound=1e-12, orthogonality_loss=1e-15)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.certified = True
    for rec in (resona.algebra.PolarResult, resona.algebra.JointDiagResult, resona.dynamics.KoopmanResult,
                resona.free.CausticResult, resona.rmt.CleanCovarianceResult, resona.rmt.SpikeModel,
                resona.solve.RavineResult, resona.solve.RootsResult):
        assert dataclasses.is_dataclass(rec) and rec.__dataclass_params__.frozen


# ----------------------------------------------------------------------------- star topology
def _imports(path, pkg_parts):
    """Absolute dotted targets of every import statement in a module of package pkg_parts."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:
                base = ".".join(pkg_parts[:len(pkg_parts) - node.level + 1] + ([node.module] if node.module else []))
            if node.module is None:
                out += [f"{base}.{a.name}" for a in node.names]
            else:
                out.append(base)
    return out


def test_subsystems_form_a_star_around_core():
    """Each subsystem imports only itself and resona._core; _core imports no subsystem (K_{1,7})."""
    edges = set()
    for leaf in LEAVES + ("_core",):
        for f in sorted((PKG / leaf).rglob("*.py")):
            for tgt in _imports(f, ["resona", leaf]):
                if not tgt.startswith("resona"):
                    continue
                parts = tgt.split(".")
                other = parts[1] if len(parts) > 1 else ""
                if other != leaf:
                    edges.add((leaf, other, f.name))
    bad = {(a, b, f) for a, b, f in edges if not (a in LEAVES and b == "_core")}
    assert not bad, f"imports outside the star: {sorted(bad)}"
    assert {a for a, b, _ in edges} <= set(LEAVES)


def test_every_subsystem_is_a_package_and_core_kernels_exist():
    for leaf in LEAVES:
        assert (PKG / leaf / "__init__.py").is_file()
    for name in ("shrink_weights", "cgs2", "stieltjes", "freivalds", "namespace", "Spectrum",
                 "MPDecomposition", "KrylovCert", "brentq", "hessenberg", "linear_sum_assignment"):
        assert hasattr(_core, name), name
    from resona._core import _backend, _krylov
    assert callable(_backend.namespace) and callable(_krylov.eigsh)


# ----------------------------------------------------------------------------- public wiring
def test_public_names_resolve():
    for sym in resona.__all__:
        assert hasattr(resona, sym)
    assert resona.__version__ == "6.0.0"
    for leaf in LEAVES:
        mod = getattr(resona, leaf)
        assert mod.__all__
        for sym in mod.__all__:
            assert hasattr(mod, sym), f"resona.{leaf}.{sym}"
    assert resona.probe is resona.operator.probe and resona.apply is resona.operator.apply


LOCKED = {
    "algebra.polar": "(X, *, denoise=False, solver='auto', rank=None, power_iterations=1, rtol=None)",
    "rmt.clean_covariance": "(C, aspect_ratio=None, *, mode='multiplicative', inverse=False, "
                            "preserve_trace=None, noise_sigma=None, loo=True, eta=None, "
                            "precision='reciprocal')",
    "dynamics.koopman": "(snapshots, *, dt=1.0, affine=True, denoise=False, rank=None, rtol=1e-10)",
    "free.caustic_time": "(spectrum, *, t_max=None)",
    "free.shock_time": "(spectral, *, t_max=4.0, eta=0.002)",
    "solve.nonsmooth_ravine": "(func, x0, *, memory_rank=32, alpha=2.0, step_rule='ralgb5', "
                              "stagnation_tol=1e-10, max_iter=1500, max_calls=None, verify_quasidiff=False, "
                              "kink_tol=1e-10)",
    "rmt.dyson_ensemble": "(beta, n, *, seed=0)",
    "solve.polynomial_roots_exact": "(coeffs, target_digits=15, cluster_tol='auto')",
    "algebra.hermitian_dilation": "(X)",
    "defect.spectral_mismatch": "(spectrum, reference_spectrum, *, norm='max')",
    "algebra.joint_diag": "(ops, *, unitary=False, tol=1e-09, max_iter=100)",
    "rmt.shrink_singular": "(X, *, method='optshrink', center=False, noise_sigma=None)",
}


@pytest.mark.parametrize("qual", sorted(LOCKED))
def test_locked_signatures(qual):
    leaf, name = qual.split(".")
    sig = str(inspect.signature(getattr(getattr(resona, leaf), name)))
    sig = sig.split(" -> ")[0]
    assert sig == LOCKED[qual]


def test_probe_dispatch_and_hermiticity_guard():
    rng = np.random.default_rng(5)
    A = rng.standard_normal((60, 60)); H = A + A.T
    s = resona.probe(H, k=None) if False else resona.probe(H)
    assert isinstance(s, resona.operator.HermitianSpectrum)
    with pytest.raises(E.NotHermitian):
        resona.probe(A)
    c = resona.probe(A, hermitian=False)
    assert isinstance(c, resona.operator.NonHermitianSpectrum)


# ----------------------------------------------------------------------------- migration shims
def test_deprecated_names_warn_once_and_keep_5_2_1_objects():
    from resona import _legacy
    _legacy.reset_warnings()
    with pytest.warns(DeprecationWarning, match="resona.solve.polar.*resona.algebra.polar"):
        old_polar = resona.solve.polar
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resona.solve.polar is old_polar             # second access: silent
    with pytest.warns(DeprecationWarning, match="resona.Spectral"):
        S = resona.Spectral
    assert issubclass(S, resona.operator.HermitianSpectrum)
    with pytest.warns(DeprecationWarning, match="dynamics.koopman"):
        import resona.lift as lift
        lift.koopman


def test_old_module_monkeypatch_reaches_the_new_home(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import resona.spectral as S
    from resona._core import _lanczos
    before = _lanczos._WORKSPACE
    with monkeypatch.context() as mp:
        mp.setattr(S, "_WORKSPACE", 12345)
        assert _lanczos._WORKSPACE == 12345
    assert _lanczos._WORKSPACE == before        # undo restores the real global (pytest >= 8 deletes)
    monkeypatch.setattr(S, "_WORKSPACE", 12345)
    assert _lanczos._WORKSPACE == 12345
    import resona._krylov as kr
    assert kr is __import__("resona._core._krylov", fromlist=["x"])


def test_polar_shim_matches_5_2_1_defaults():
    """solve.polar(X, denoise=True) is the 5.2.1 Gavish–Donoho polar with rtol = 1e-12."""
    from resona._legacy._functor import translate
    X = np.random.default_rng(6).standard_normal((30, 20))
    assert translate("solve.polar", X, True)[0] == "algebra.polar"
    assert translate("solve.polar", X, True)[2] == {"denoise": "gavish_donoho", "rtol": 1e-12}
    assert translate("lift.koopman", X)[2] == {"affine": False}
    assert translate("free.rie_clean", np.ones(3), 0.5)[2] == {"aspect_ratio": 0.5, "mode": "multiplicative",
                                                              "preserve_trace": True}
    assert translate("free.rie_clean_additive", np.ones(3), 0.3)[2] == {"noise_sigma": 0.3, "mode": "additive"}
    assert translate("cost.mp_shrink", X, "hard", False, 0.5)[2] == {"method": "hard", "center": False,
                                                                     "noise_sigma": 0.5}
    name, _, kw = translate("flow.shock_time", None, 2.0, 1e-3, True)
    assert name == "free.caustic_time" and kw == {"t_max": 2.0}
    assert translate("flow.shock_time", None)[0] == "free.shock_time"


@pytest.mark.filterwarnings("ignore:.*is deprecated since resona 6.0.0:DeprecationWarning")
def test_shims_agree_with_the_translated_6_0_calls():
    """Lens law: old_call(args) == new_call(Δ_F(args)) for the migrations implemented in core 6.0."""
    from resona._legacy._functor import call_translated
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from resona import cost, flow, free as F
    rng = np.random.default_rng(7)
    X = rng.standard_normal((60, 20)) + np.outer(rng.standard_normal(60), rng.standard_normal(20))
    for args in ((X,), (X, "gavish_donoho"), (X, "hard", False, 1.0)):
        assert np.array_equal(cost.mp_shrink(*args), call_translated("cost.mp_shrink", *args))
    lam = np.sort(rng.chisquare(5, 40) / 5)
    old = F.rie_clean(lam, 0.4)
    new = call_translated("free.rie_clean", lam, 0.4)
    assert np.array_equal(old, new.eigenvalues) and new.preserve_trace_applied
    assert np.array_equal(F.rie_clean_additive(lam, 0.3), call_translated("free.rie_clean_additive", lam, 0.3).eigenvalues)
    meas = (np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    assert flow.shock_time(meas) == call_translated("flow.shock_time", meas)
    assert flow.shock_time(meas, caustic=True) == pytest.approx(
        call_translated("flow.shock_time", meas, caustic=True).t_c, rel=0, abs=0)
    assert resona.free.caustic_time(meas).t_c == pytest.approx(1.0, rel=1e-12)


@pytest.mark.filterwarnings("ignore:rie_clean. N = .*asymptotic:RuntimeWarning")
def test_clean_covariance_guards():
    lam = np.linspace(0.5, 2.0, 10)
    with pytest.raises(E.ModeNotSupported):
        resona.rmt.clean_covariance(lam, mode="additive", inverse=True, noise_sigma=0.1)
    with pytest.raises(E.DomainError):
        resona.rmt.clean_covariance(lam, 1.5, inverse=True)
    with pytest.raises(E.InvalidArgument):
        resona.rmt.clean_covariance(lam, 0.5, inverse=True, preserve_trace=True, precision="zeta")
    C = np.diag(lam)
    r = resona.rmt.clean_covariance(C, 0.3)
    assert r.matrix.shape == (10, 10) and np.allclose(np.linalg.eigvalsh(r.matrix), np.sort(r.eigenvalues))

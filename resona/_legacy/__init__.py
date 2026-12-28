"""Deprecation shims: the 5.2.1 import paths and names on top of the 6.0.0 layout.

Every 5.2.1 public name keeps working.  Its first use emits one
``DeprecationWarning`` naming the 6.0.0 replacement (see ``_functor.F``); the
object returned keeps the 5.2.1 semantics exactly, including the 5.2.1
defaults that 6.0 changed (``polar(rtol=1e-12)``, ``koopman(affine=False)``,
``rie_clean(preserve_trace=True)``, ``polar(denoise=True)`` ≡ Gavish–Donoho).

Three mechanisms:

* old modules (``resona.lift``, ``resona.spectral``, …) are ``_ShimModule``
  instances that resolve names lazily and forward assignments to private
  names to the module that now defines them (monkeypatching keeps working);
* old names inside the new ``free``, ``defect`` and ``solve`` subpackages are
  served by a module ``__getattr__`` installed here, so the subpackages
  themselves never import across the star;
* ``resona.<old name>`` at top level is served by ``resona.__getattr__``.
"""
from __future__ import annotations

import importlib
import sys
import types
import warnings

__all__ = ["make_shim_module", "install", "resolve_top_level", "resolve_subpackage",
           "reset_warnings", "OLD_MODULES", "Cloud"]

_WARNED: set = set()
_SUBPKG_GETATTR_CACHE: dict = {}


def __getattr__(name):
    if name == "Cloud":
        from ..operator._cloud import NonHermitianSpectrum
        globals()["Cloud"] = NonHermitianSpectrum
        return NonHermitianSpectrum
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def reset_warnings():
    """Forget which deprecated names have already warned (each warns once)."""
    _WARNED.clear()


def _warn(old: str, new: str, note: str = "", stacklevel: int = 3):
    if old in _WARNED:
        return
    _WARNED.add(old)
    msg = f"{old} is deprecated since resona 6.0.0; use {new}"
    if note:
        msg += f" ({note})"
    warnings.warn(msg, DeprecationWarning, stacklevel=stacklevel)


def _obj(path: str):
    mod, _, name = path.partition(":")
    return getattr(importlib.import_module(mod), name)


# --------------------------------------------------------------------------- name tables
# old public name → (implementation "module:attr", 6.0.0 replacement, note)
_NOTES = {
    "lift.koopman": "pass affine=False for the 5.2.1 behaviour; the result is a KoopmanResult",
    "solve.polar": "pass rtol=1e-12 for the 5.2.1 cut; denoise=True is denoise='gavish_donoho'; "
                   "the factor is PolarResult.factor",
    "free.rie_clean": "aspect_ratio=q, preserve_trace=True; the result is a CleanCovarianceResult",
    "free.rie_clean_additive": "mode='additive', noise_sigma=sigma",
    "cost.mp_shrink": "mode→method, sigma→noise_sigma (keyword-only)",
    "flow.shock_time": "caustic=True is free.caustic_time",
    "spectral.Spectral": "resona.operator.probe returns a HermitianSpectrum; the free-probability "
                         "methods are functions of resona.free",
    "cloud.cloud": "resona.operator.probe(A, n, hermitian=False)",
    "solve.catastrophe_solve": "the result is a RootsResult",
}

_OP, _CL, _TH = "resona.operator._spectrum", "resona.operator._cloud", "resona.operator._thermal"
_TR, _CU, _SB, _FL, _BR = ("resona.free._transforms", "resona.free._cumulants", "resona.free._subordination",
                           "resona.free._flow", "resona.free._brown")
_RC, _RR, _RB = "resona.rmt._cost", "resona.rmt._rie", "resona.rmt._beta"
_AS, _AO = "resona.algebra._solve_v5", "resona.algebra._order"
_DL, _DW, _DC, _DT = "resona.dynamics._lift", "resona.dynamics._wkernel", "resona.dynamics._cloud_flow", \
    "resona.dynamics._thermal"
_DD = "resona.defect._defect"
_SS, _SC = "resona.solve._solve_v5", "resona.solve._cost"
_CB, _CLZ, _CK, _CS = "resona._core._backend", "resona._core._lanczos", "resona._core._krylov", "resona._core._shrink"
_LS = "resona._legacy._spectral"

OLD_MODULES = {
    # module: (old __all__, {name: impl}, private-name search path)
    "spectral": (["Spectral", "apply", "quadform", "grad_trace", "local_spectrum", "local_density",
                  "from_measure", "from_eigenbasis", "synthesize"],
                 {"Spectral": f"{_LS}:Spectral", "apply": f"{_CLZ}:apply"},
                 [_OP, _CLZ, _CB, _LS], _OP),
    "cloud": (["Cloud", "cloud"], {"Cloud": "resona._legacy:Cloud"}, [_CL, _CB, _CLZ], _CL),
    "lift": (["cauchy", "r_transform", "s_transform", "r_inverse", "s_inverse", "free_convolution",
              "carleman_scalar", "conserved_charge", "carleman_gf", "koopman", "shadow_rom"],
             {n: f"{_DL}:{n}" for n in ("carleman_scalar", "conserved_charge", "carleman_gf", "koopman",
                                        "shadow_rom")},
             [_TR, _DL], _TR),
    "beta": (["beta_spectrum", "beta_from"], {}, [_RB, _CB], _RB),
    "brown": (["log_potential", "brown_measure", "brown_boxplus"], {}, [_BR, _CB, _CK], _BR),
    "cloud_flow": (["biorthogonal_eigs", "cloud_wkernel", "cloud_track", "phase_rigidity", "exceptional_point"],
                   {}, [_DC, _CK], _DC),
    "cost": (["lift_rank", "is_extractable", "level_spacing_ratio", "rmt_class", "weyl_exponent", "mp_rank",
              "mp_spikes", "MPSpikes", "mp_shrink", "extraction_cost", "fit_law"],
             {"lift_rank": f"{_SC}:lift_rank", "is_extractable": f"{_SC}:is_extractable",
              "extraction_cost": f"{_SC}:extraction_cost", "fit_law": f"{_SC}:fit_law",
              "MPSpikes": f"{_CS}:MPSpikes"},
             [_RC, _CS, _SC], _RC),
    "flow": (["burgers_density", "shock_time"], {}, [_FL, _CK], _FL),
    "subordination": (["pastur", "pastur_grid", "averaged_dos", "contraction"], {}, [_SB, _TR], _SB),
    "thermal": (["state", "expect", "correlator"], {"correlator": f"{_DT}:correlator"}, [_TH, _DT, _CLZ], _TH),
    "wkernel": (["wkernel", "hessian", "design", "track", "kappa_w"], {}, [_DW, _CK, _CB], _DW),
}

# old names that live on the NEW subpackages free / defect / solve
SUBPACKAGE_LEGACY = {
    "free": ({"free_cumulants": f"{_CU}:free_cumulants", "order_matrix": f"{_AO}:order_matrix",
              "rie_clean": f"{_RR}:rie_clean", "rie_clean_additive": f"{_RR}:rie_clean_additive"},
             [_CU, _TR, _RR, _AO, _CB]),
    "defect": ({n: f"{_DD}:{n}" for n in ("defect", "richardson", "sigma_min", "normality",
                                          "pseudospectrum_radius", "defect_jump", "generator_read",
                                          "defect_phase", "generator_read_converged", "defect_barycentres")},
               [_DD, _CB]),
    "solve": ({"exact_poly": f"{_SS}:exact_poly", "catastrophe_solve": f"{_SS}:catastrophe_solve",
               "joint_diag": f"{_AS}:joint_diag", "polar": f"{_AS}:polar"},
              [_SS, _AS, _CK]),
}

# top-level 5.2.1 names of the resona package
TOP_LEVEL = {
    "Spectral": ("spectral.Spectral", f"{_LS}:Spectral"),
    "of": ("spectral.Spectral.of", None),
    "local_spectrum": ("spectral.local_spectrum", f"{_OP}:local_spectrum"),
    "local_density": ("spectral.local_density", f"{_OP}:local_density"),
    "from_measure": ("spectral.from_measure", f"{_OP}:from_measure"),
    "from_eigenbasis": ("spectral.from_eigenbasis", f"{_OP}:from_eigenbasis"),
    "synthesize": ("spectral.synthesize", f"{_OP}:synthesize"),
    "grad_trace": ("spectral.grad_trace", f"{_OP}:grad_trace"),
    "cloud": ("cloud.cloud", f"{_CL}:cloud"),
    "Cloud": ("cloud.Cloud", "resona._legacy:Cloud"),
}


def _replacement(old_qual: str) -> str:
    from ._functor import F, new_name_of
    try:
        new = new_name_of(old_qual)
    except KeyError:
        return "the resona 6.0.0 subsystems"
    return " / ".join("resona." + n.strip() for n in new.split("|"))


# --------------------------------------------------------------------------- old modules
class _ShimModule(types.ModuleType):
    """A 5.2.1 module path served lazily from the 6.0.0 layout."""

    def __getattr__(self, name):
        d = object.__getattribute__(self, "__dict__")
        table, private, default = d["_shim_table"], d["_shim_private"], d["_shim_default"]
        old = d["__name__"].partition(".")[2]
        if not name.startswith("_"):
            if name in d["_shim_all"]:
                impl = table.get(name, f"{default}:{name}")
                _warn(f"resona.{old}.{name}", _replacement(f"{old}.{name}"), _NOTES.get(f"{old}.{name}", ""))
                return _obj(impl)
            raise AttributeError(f"module 'resona.{old}' has no attribute {name!r}")
        if name.startswith("__"):
            raise AttributeError(name)
        for m in private:
            mod = importlib.import_module(m)
            if name in vars(mod):
                return vars(mod)[name]
        raise AttributeError(f"module 'resona.{old}' has no attribute {name!r}")

    def __setattr__(self, name, value):
        d = object.__getattribute__(self, "__dict__")
        if name.startswith("_") and not name.startswith("__") and "_shim_private" in d:
            hit = False
            saved = d.setdefault("_shim_saved", {})
            for m in d["_shim_private"]:             # every copy: the 5.2.1 module had one global
                mod = importlib.import_module(m)
                if name in vars(mod):
                    saved.setdefault((m, name), vars(mod)[name])   # first value, for __delattr__
                    setattr(mod, name, value)
                    hit = True
            if hit:
                return
        super().__setattr__(name, value)

    def __delattr__(self, name):
        d = object.__getattribute__(self, "__dict__")
        if name in d:
            super().__delattr__(name)
            return
        # A forwarded private global never lived in the shim's own __dict__, so a patch tool that
        # recorded "absent" (pytest >= 8 reads ``target.__dict__``) undoes by deleting it here.
        # Deleting means "drop the override": restore the value the new home had before the first
        # assignment through the shim, never remove the real global.
        saved = d.get("_shim_saved", {})
        keys = [k for k in saved if k[1] == name]
        if keys:
            for m, _ in keys:
                setattr(importlib.import_module(m), name, saved.pop((m, name)))
            return
        raise AttributeError(f"module {d.get('__name__', '?')!r} has no attribute {name!r}")

    def __call__(self, *args, **kwargs):
        # 5.2.1 bound ``resona.cloud`` to the function cloud() although ``resona.cloud`` is also the
        # module path; the module object answers the call the function used to.
        d = object.__getattribute__(self, "__dict__")
        name = d["__name__"].rpartition(".")[2]
        if name not in d["_shim_all"]:
            raise TypeError(f"module {d['__name__']!r} is not callable")
        return self.__getattr__(name)(*args, **kwargs)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(object.__getattribute__(self, "__dict__")["_shim_all"]))


def make_shim_module(modname: str):
    """Turn the (already executing) module ``resona.<old>`` into a shim."""
    old = modname.partition(".")[2]
    names, table, private, default = OLD_MODULES[old]
    mod = sys.modules[modname]
    mod.__class__ = _ShimModule
    d = mod.__dict__
    d["_shim_all"] = list(names)
    d["_shim_table"] = dict(table)
    d["_shim_private"] = list(private)
    d["_shim_default"] = default
    d["__all__"] = list(names)
    warnings.warn(f"resona.{old} is deprecated since resona 6.0.0; its names moved to the subsystems "
                  f"operator, free, rmt, algebra, dynamics, defect and solve", DeprecationWarning, stacklevel=3)


# --------------------------------------------------------------------------- new subpackages
def _subpackage_getattr(pkg: str):
    table, private = SUBPACKAGE_LEGACY[pkg]

    def __getattr__(name):
        if name in table:
            _warn(f"resona.{pkg}.{name}", _replacement(f"{pkg}.{name}"),
                  _NOTES.get(f"{pkg}.{name}", ""), stacklevel=5)
            return _obj(table[name])
        if name.startswith("_") and not name.startswith("__"):
            for m in private:
                mod = importlib.import_module(m)
                if name in vars(mod):
                    return vars(mod)[name]
        raise AttributeError(f"module 'resona.{pkg}' has no attribute {name!r}")

    __getattr__.__qualname__ = f"{pkg}.__getattr__"
    return __getattr__


def resolve_subpackage(pkg: str, name: str):
    """Resolve a 5.2.1 deprecated or private attribute on ``resona.<pkg>`` lazily."""
    fn = _SUBPKG_GETATTR_CACHE.get(pkg)
    if fn is None:
        fn = _subpackage_getattr(pkg)
        _SUBPKG_GETATTR_CACHE[pkg] = fn
    return fn(name)


def install():
    """Back-compat hook; subpackages now delegate lazily via ``_resolve_subpkg_legacy``."""
    return None


# --------------------------------------------------------------------------- resona.<old name>
def resolve_top_level(name: str):
    if name in OLD_MODULES:
        return importlib.import_module(f"resona.{name}")
    if name in TOP_LEVEL:
        old, impl = TOP_LEVEL[name]
        if name == "of":
            _warn("resona.of", "resona.operator.probe", "probe(A, n) returns a HermitianSpectrum")
            return _obj(f"{_LS}:Spectral").of
        _warn(f"resona.{name}", _replacement(old), _NOTES.get(old, ""))
        return _obj(impl)
    raise AttributeError(f"module 'resona' has no attribute {name!r}")

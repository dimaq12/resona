"""The 5.2.1 → 6.0.0 migration functor F and its pull-back Δ_F.

``F`` maps every public 5.2.1 name to its 6.0.0 home with the row type
(I: renamed / moved, same semantics; II: merged into one verb by a tag;
III: semantics extended or changed; IV: made internal).  ``GLUE`` lists the
tag that separates merged verbs.  ``MIGRATIONS`` holds, for the calls whose
parameters change, the parameter lens:

``rho``             parameter renames
``value_map``       value translation (e.g. ``denoise=True`` → ``'gavish_donoho'``)
``inject``          a value forced by the old verb (``mode`` of ``rie_clean``)
``default_inject``  an old default written out explicitly because the new default differs
``dead_under``      parameters without effect under a tag value (dropped)
``verb_by_tag``     the new verb chosen by a tag value

``translate(old_name, *args, **kwargs)`` rewrites a 5.2.1 call into the
equivalent 6.0.0 call ``(new_name, args, kwargs)``; ``call_translated`` performs
it.  This is the codemod of user code and the reference the deprecation shims
are tested against.
"""
from __future__ import annotations

import importlib

__all__ = ["F", "GLUE", "MIGRATIONS", "translate", "call_translated", "resolve", "new_name_of"]

F = {'_krylov.block_cg': ('solve.block_cg', 'I', None),
 '_krylov.brentq': ('_core.brentq', 'IV', None),
 '_krylov.eigs_shift_invert': ('solve.shift_invert_eigs', 'I', None),
 '_krylov.eigsh': ('solve.eigsh', 'I', None),
 '_krylov.gmres': ('solve.gmres', 'I', None),
 '_krylov.hessenberg': ('_core.hessenberg', 'IV', None),
 '_krylov.linear_sum_assignment': ('_core.linear_sum_assignment', 'IV', None),
 '_krylov.minres': ('solve.minres', 'I', None),
 'beta.beta_from': ('rmt.fit_beta_levels', 'I', None),
 'beta.beta_spectrum': ('rmt.beta_levels', 'I', None),
 'brown.brown_boxplus': ('free.brown_boxplus', 'I', None),
 'brown.brown_measure': ('free.brown_measure', 'I', None),
 'brown.log_potential': ('free.log_potential', 'I', None),
 'cloud.Cloud': ('operator.NonHermitianSpectrum', 'III', None),
 'cloud.Cloud.abscissa': ('operator.NonHermitianSpectrum.abscissa', 'I', None),
 'cloud.Cloud.certify': ('operator.NonHermitianSpectrum.certify', 'III', None),
 'cloud.Cloud.radius': ('operator.NonHermitianSpectrum.radius', 'I', None),
 'cloud.cloud': ('operator.probe', 'II', 'probe'),
 'cloud_flow.biorthogonal_eigs': ('dynamics.biorthogonal_eigs', 'I', None),
 'cloud_flow.cloud_track': ('dynamics.track_branches', 'II', 'track_branches'),
 'cloud_flow.cloud_wkernel': ('dynamics.response_kernel', 'I', None),
 'cloud_flow.exceptional_point': ('dynamics.exceptional_point', 'I', None),
 'cloud_flow.phase_rigidity': ('dynamics.phase_rigidity', 'I', None),
 'cost.MPSpikes': ('rmt.SpikeModel', 'III', None),
 'cost.MPSpikes.edge': ('rmt.SpikeModel.edge', 'I', None),
 'cost.MPSpikes.gd_rank': ('rmt.SpikeModel.gd_rank', 'I', None),
 'cost.MPSpikes.sigma2': ('rmt.SpikeModel.sigma2', 'I', None),
 'cost.MPSpikes.spikes': ('rmt.SpikeModel.spikes', 'I', None),
 'cost.extraction_cost': ('solve.extraction_cost', 'I', None),
 'cost.fit_law': ('solve.fit_cost_law', 'I', None),
 'cost.is_extractable': ('solve.is_extractable', 'I', None),
 'cost.level_spacing_ratio': ('rmt.level_spacing_ratio', 'I', None),
 'cost.lift_rank': ('solve.lift_rank', 'I', None),
 'cost.mp_rank': ('rmt.mp_rank', 'I', None),
 'cost.mp_shrink': ('rmt.shrink_singular', 'I', None),
 'cost.mp_spikes': ('rmt.spikes', 'III', None),
 'cost.rmt_class': ('rmt.classify_ensemble', 'I', None),
 'cost.weyl_exponent': ('rmt.weyl_exponent', 'I', None),
 'defect.defect': ('defect.discretization_defect', 'I', None),
 'defect.defect_barycentres': ('defect.band_barycentres', 'I', None),
 'defect.defect_jump': ('defect.convergence_order_jumps', 'I', None),
 'defect.defect_phase': ('defect.dispersion_phase', 'I', None),
 'defect.generator_read': ('defect.generator_symbol', 'II', 'generator_symbol'),
 'defect.generator_read_converged': ('defect.generator_symbol', 'II', 'generator_symbol'),
 'defect.hard_points': ('defect.hard_points', 'I', None),
 'defect.normality': ('defect.normality_defect', 'I', None),
 'defect.pseudospectrum': ('defect.pseudospectrum', 'I', None),
 'defect.pseudospectrum_radius': ('defect.pseudospectral_radius', 'I', None),
 'defect.richardson': ('defect.richardson_extrapolate', 'I', None),
 'defect.richardson_limit': ('defect.richardson_limit', 'I', None),
 'defect.sigma_min': ('defect.smallest_singular_value', 'I', None),
 'flow.burgers_density': ('free.burgers_flow', 'I', None),
 'flow.shock_time': ('free.shock_time', 'II', 'shock_time'),
 'free.cross_moment': ('free.cross_moment', 'I', None),
 'free.free_cumulants': ('free.cumulants', 'II', 'cumulants'),
 'free.freeness_defect': ('free.freeness_defect', 'I', None),
 'free.moments_from_cumulants': ('free.moments_from_cumulants', 'I', None),
 'free.order_matrix': ('algebra.cross_similarity', 'I', None),
 'free.rie_clean': ('rmt.clean_covariance', 'II', 'clean_covariance'),
 'free.rie_clean_additive': ('rmt.clean_covariance', 'II', 'clean_covariance'),
 'lift.carleman_gf': ('dynamics.carleman_generating_function', 'I', None),
 'lift.carleman_scalar': ('dynamics.carleman', 'I', None),
 'lift.cauchy': ('free.cauchy', 'II', 'cauchy'),
 'lift.conserved_charge': ('dynamics.conserved_quantities', 'I', None),
 'lift.free_convolution': ('free.boxplus', 'II', 'boxplus'),
 'lift.koopman': ('dynamics.koopman', 'III', None),
 'lift.r_inverse': ('free.r_inverse', 'I', None),
 'lift.r_transform': ('free.r_transform', 'II', 'r_transform'),
 'lift.s_inverse': ('free.s_inverse', 'I', None),
 'lift.s_transform': ('free.s_transform', 'II', 's_transform'),
 'lift.shadow_rom': ('dynamics.reduced_order_model', 'I', None),
 'solve.catastrophe_solve': ('solve.polynomial_roots_exact', 'III', None),
 'solve.exact_poly': ('solve.exact_polynomial', 'I', None),
 'solve.joint_diag': ('algebra.joint_diag', 'I', None),
 'solve.polar': ('algebra.polar', 'III', None),
 'solve.rayleigh_polish': ('solve.rayleigh_polish', 'III', None),
 'spectral.Spectral': ('operator.HermitianSpectrum', 'III', None),
 'spectral.Spectral.__add__': ('operator.HermitianSpectrum.__add__', 'I', None),
 'spectral.Spectral.__matmul__': ('operator.HermitianSpectrum.__matmul__', 'I', None),
 'spectral.Spectral.apply': ('operator.HermitianSpectrum.reprobe', 'I', None),
 'spectral.Spectral.boxplus': ('free.boxplus', 'II', 'boxplus'),
 'spectral.Spectral.capabilities': ('operator.HermitianSpectrum.capabilities', 'IV', None),
 'spectral.Spectral.cauchy': ('free.cauchy', 'II', 'cauchy'),
 'spectral.Spectral.condition': ('operator.HermitianSpectrum.condition', 'I', None),
 'spectral.Spectral.cumulants': ('free.cumulants', 'II', 'cumulants'),
 'spectral.Spectral.density': ('operator.HermitianSpectrum.density', 'I', None),
 'spectral.Spectral.effective_rank': ('operator.HermitianSpectrum.effective_rank', 'I', None),
 'spectral.Spectral.extreme': ('operator.HermitianSpectrum.extreme', 'I', None),
 'spectral.Spectral.flow': ('free.burgers_flow', 'I', None),
 'spectral.Spectral.has_error_bars': ('operator.HermitianSpectrum.has_error_bars', 'I', None),
 'spectral.Spectral.has_matvec': ('operator.HermitianSpectrum.has_matvec', 'IV', None),
 'spectral.Spectral.is_certifiable': ('operator.HermitianSpectrum.is_certifiable', 'I', None),
 'spectral.Spectral.levels': ('rmt.levels', 'I', None),
 'spectral.Spectral.moment': ('operator.HermitianSpectrum.moment', 'I', None),
 'spectral.Spectral.of': ('operator.probe', 'II', 'probe'),
 'spectral.Spectral.r': ('free.r_transform', 'II', 'r_transform'),
 'spectral.Spectral.r_transform': ('free.r_transform', 'II', 'r_transform'),
 'spectral.Spectral.reprobe': ('operator.HermitianSpectrum.reprobe', 'I', None),
 'spectral.Spectral.s': ('free.s_transform', 'II', 's_transform'),
 'spectral.Spectral.s_transform': ('free.s_transform', 'II', 's_transform'),
 'spectral.Spectral.shock_time': ('free.shock_time', 'II', 'shock_time'),
 'spectral.Spectral.trace': ('operator.HermitianSpectrum.trace', 'II', 'trace'),
 'spectral.Spectral.trace_certified': ('operator.HermitianSpectrum.trace', 'II', 'trace'),
 'spectral.Spectral.zoom': ('operator.HermitianSpectrum.zoom', 'I', None),
 'spectral.apply': ('operator.apply', 'I', None),
 'spectral.from_eigenbasis': ('operator.from_eigenbasis', 'IV', None),
 'spectral.from_measure': ('operator.from_measure', 'I', None),
 'spectral.grad_trace': ('operator.grad_trace', 'I', None),
 'spectral.local_density': ('operator.local_density', 'I', None),
 'spectral.local_spectrum': ('operator.local_spectrum', 'I', None),
 'spectral.quadform': ('operator.quadform', 'I', None),
 'spectral.synthesize': ('operator.from_measure', 'I', None),
 'subordination.averaged_dos': ('free.averaged_density', 'I', None),
 'subordination.contraction': ('free.subordination_contraction', 'I', None),
 'subordination.pastur': ('free.pastur_subordination', 'I', None),
 'subordination.pastur_grid': ('free.pastur_subordination_grid', 'I', None),
 'thermal.correlator': ('dynamics.thermal_correlator', 'I', None),
 'thermal.expect': ('operator.thermal_expectation', 'I', None),
 'thermal.state': ('operator.thermal_state', 'I', None),
 'wkernel.design': ('dynamics.design_perturbation', 'I', None),
 'wkernel.hessian': ('dynamics.spectral_hessian', 'I', None),
 'wkernel.kappa_w': ('dynamics.kernel_condition', 'I', None),
 'wkernel.track': ('dynamics.track_branches', 'II', 'track_branches'),
 'wkernel.wkernel': ('dynamics.response_kernel_from_eigenbasis', 'I', None)}

GLUE = {'boxplus': ('level', {'lift.free_convolution': "'moments'", 'spectral.Spectral.boxplus': "'spectrum'"}),
 'cauchy': ('on', {'lift.cauchy': "'measure'", 'spectral.Spectral.cauchy': "'probe'"}),
 'clean_covariance': ('noise',
                      {'free.rie_clean': "'multiplicative'", 'free.rie_clean_additive': "'additive'"}),
 'cumulants': ('on', {'free.free_cumulants': "'moments'", 'spectral.Spectral.cumulants': "'probe'"}),
 'generator_symbol': ('converged',
                      {'defect.generator_read': 'False', 'defect.generator_read_converged': 'True'}),
 'probe': ('hermitian', {'cloud.cloud': 'False', 'spectral.Spectral.of': 'True'}),
 'r_transform': ('on',
                 {'lift.r_transform': "'measure'",
                  'spectral.Spectral.r': "'probe'",
                  'spectral.Spectral.r_transform': "'probe'"}),
 's_transform': ('on',
                 {'lift.s_transform': "'measure'",
                  'spectral.Spectral.s': "'probe'",
                  'spectral.Spectral.s_transform': "'probe'"}),
 'shock_time': ('caustic', {'flow.shock_time': 'both', 'spectral.Spectral.shock_time': 'both'}),
 'trace': ('certified', {'spectral.Spectral.trace': 'False', 'spectral.Spectral.trace_certified': 'True'}),
 'track_branches': ('hermitian', {'cloud_flow.cloud_track': 'False', 'wkernel.track': 'True'})}

MIGRATIONS = {'cost.mp_shrink->rmt.shrink_singular': {'dead_under': {},
                                         'default_inject': {},
                                         'inject': {},
                                         'old': ['mode', 'center', 'sigma'],
                                         'old_defaults': {'center': False,
                                                          'mode': 'optshrink',
                                                          'sigma': None},
                                         'rho': {'mode': 'method', 'sigma': 'noise_sigma'},
                                         'value_map': {},
                                         'verb_by_tag': {}},
 'flow.shock_time->free.shock_time|free.caustic_time': {'dead_under': {'eta': {'caustic': [True]}},
                                                        'default_inject': {'t_max': 4.0},
                                                        'inject': {},
                                                        'old': ['t_max', 'eta', 'caustic'],
                                                        'old_defaults': {'caustic': False,
                                                                         'eta': 0.002,
                                                                         't_max': 4.0},
                                                        'rho': {},
                                                        'value_map': {},
                                                        'verb_by_tag': {'caustic': {'false': 'free.shock_time',
                                                                                    'true': 'free.caustic_time'}}},
 'free.rie_clean->rmt.clean_covariance': {'dead_under': {},
                                          'default_inject': {'preserve_trace': True},
                                          'inject': {'mode': 'multiplicative'},
                                          'old': ['input_kind', 'q', 'eta', 'loo', 'preserve_trace'],
                                          'old_defaults': {'eta': None,
                                                           'input_kind': 'eigenvalues_1d',
                                                           'loo': True,
                                                           'preserve_trace': True,
                                                           'q': '<required>'},
                                          'rho': {'q': 'aspect_ratio'},
                                          'value_map': {},
                                          'verb_by_tag': {}},
 'free.rie_clean_additive->rmt.clean_covariance': {'dead_under': {},
                                                   'default_inject': {},
                                                   'inject': {'mode': 'additive'},
                                                   'old': ['input_kind', 'sigma', 'eta'],
                                                   'old_defaults': {'eta': None,
                                                                    'input_kind': 'eigenvalues_1d',
                                                                    'sigma': '<required>'},
                                                   'rho': {'sigma': 'noise_sigma'},
                                                   'value_map': {},
                                                   'verb_by_tag': {}},
 'lift.koopman->dynamics.koopman': {'dead_under': {},
                                    'default_inject': {'affine': False},
                                    'inject': {},
                                    'old': ['rank', 'rtol', 'affine'],
                                    'old_defaults': {'affine': False, 'rank': None, 'rtol': 1e-10},
                                    'rho': {},
                                    'value_map': {},
                                    'verb_by_tag': {}},
 'solve.joint_diag->algebra.joint_diag': {'dead_under': {},
                                          'default_inject': {},
                                          'inject': {},
                                          'old': ['unitary', 'tol', 'max_iter'],
                                          'old_defaults': {'max_iter': 100, 'tol': 1e-09, 'unitary': False},
                                          'rho': {},
                                          'value_map': {},
                                          'verb_by_tag': {}},
 'solve.polar->algebra.polar': {'dead_under': {},
                                'default_inject': {'rtol': 1e-12},
                                'inject': {},
                                'old': ['denoise', 'rtol'],
                                'old_defaults': {'denoise': False, 'rtol': 1e-12},
                                'rho': {},
                                'value_map': {'denoise': {'true': 'gavish_donoho'}},
                                'verb_by_tag': {}}}

#: positional data arguments that precede the lensed parameters of each migrated call
_DATA_ARGS = {"cost.mp_shrink": 1, "flow.shock_time": 1, "free.rie_clean": 1, "free.rie_clean_additive": 1,
              "lift.koopman": 1, "solve.joint_diag": 1, "solve.polar": 1}

_MIG_BY_OLD = {k.split("->")[0]: k for k in MIGRATIONS}


def new_name_of(old_name: str) -> str:
    """The 6.0.0 qualified name of a 5.2.1 name (``'lift.koopman'`` → ``'dynamics.koopman'``)."""
    if old_name in _MIG_BY_OLD:
        return _MIG_BY_OLD[old_name].split("->")[1]
    return F[old_name][0]


def _key(v):
    return "true" if v is True else "false" if v is False else str(v)


def translate(old_name: str, *args, **kwargs):
    """Rewrite a 5.2.1 call ``old_name(*args, **kwargs)`` as ``(new_name, args, kwargs)``.

    Leading data arguments stay positional; lensed parameters become keywords
    after renaming, value translation, injection of forced values and of old
    defaults that 6.0 changed, and removal of parameters dead under a tag."""
    key = _MIG_BY_OLD.get(old_name)
    if key is None:
        return F[old_name][0], args, dict(kwargs)
    mig = MIGRATIONS[key]
    nd = _DATA_ARGS[old_name]
    data, rest = args[:nd], args[nd:]
    params = [p for p in mig["old"] if p != "input_kind"]
    if len(rest) > len(params):
        raise TypeError(f"{old_name}: too many positional arguments")
    bound = dict(zip(params, rest))
    for k, v in kwargs.items():
        if k in bound:
            raise TypeError(f"{old_name}: duplicate argument {k!r}")
        bound[k] = v
    new_name = key.split("->")[1]
    for tag, verbs in mig["verb_by_tag"].items():
        val = bound.pop(tag, mig["old_defaults"].get(tag))
        new_name = verbs[_key(val)]
        for p, dead in mig["dead_under"].items():
            if val in dead.get(tag, ()):
                bound.pop(p, None)
    out = {}
    for k, v in bound.items():
        if k in mig["value_map"] and _key(v) in mig["value_map"][k]:
            v = mig["value_map"][k][_key(v)]
        out[mig["rho"].get(k, k)] = v
    for k, v in mig["inject"].items():
        out[k] = v
    for k, v in mig["default_inject"].items():
        out.setdefault(k, v)
    return new_name, data, out


def resolve(qualname: str):
    """The 6.0.0 object named ``'subsystem.name'``."""
    mod, _, name = qualname.partition(".")
    return getattr(importlib.import_module(f"resona.{mod}"), name)


def call_translated(old_name: str, *args, **kwargs):
    """Evaluate the 6.0.0 equivalent of a 5.2.1 call."""
    new_name, a, kw = translate(old_name, *args, **kwargs)
    return resolve(new_name)(*a, **kw)

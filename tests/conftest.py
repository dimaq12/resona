"""Test-session setup.

The 5.2.1 test files exercise the deprecated import paths on purpose.  Each
deprecated name warns once per process; resolving them all here, with the
warning silenced, keeps that one-time warning out of tests that turn every
warning into an error (``warnings.simplefilter("error")``).  The warnings
themselves are tested in ``test_v6_core.py``.
"""
import warnings


def _prewarm():
    import resona
    from resona import _legacy
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        for name in list(_legacy.OLD_MODULES) + list(_legacy.TOP_LEVEL):
            mod = getattr(resona, name)
            for sym in getattr(mod, "__all__", []) if name in _legacy.OLD_MODULES else ():
                getattr(mod, sym)
        for pkg, (table, _) in _legacy.SUBPACKAGE_LEGACY.items():
            for sym in table:
                getattr(getattr(resona, pkg), sym)
        import numpy as np
        resona.solve.rayleigh_polish(np.diag([1.0, 2.0]), 1.01, iters=6)     # 5.2.1 spelling of max_iter


_prewarm()

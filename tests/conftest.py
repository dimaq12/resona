"""When scipy is unavailable (resona's runtime no longer needs it), tests that import it
only as a REFERENCE are skipped instead of failing."""
import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    outcome = yield
    exc = outcome.excinfo
    if exc is not None and issubclass(exc[0], ImportError) and "scipy" in str(exc[1]):
        outcome.force_exception(pytest.skip.Exception("scipy reference unavailable"))

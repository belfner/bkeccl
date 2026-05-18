"""
Shared fixtures and the mandatory GPU gate for the bkeccl test suite.

bkeccl labels on the CUDA device through CuPy, so every test needs a usable
GPU. A run with no usable CUDA device is a hard session failure raised at
configure time, so a mis-provisioned runner aborts with a non-zero exit
instead of silently passing with zero GPU tests.
"""

from __future__ import annotations

import pytest


try:
    import cupy
except ImportError:
    cupy = None


def _cuda_available() -> bool:
    """
    Return whether a usable CUDA device is visible to CuPy.

    Returns
    -------
    bool
        True if CuPy imported and at least one CUDA device is present.
    """
    if cupy is None:
        return False
    try:
        return cupy.cuda.runtime.getDeviceCount() > 0
    except cupy.cuda.runtime.CUDARuntimeError:
        return False


def pytest_configure(config: pytest.Config) -> None:
    """
    Hard-fail the session when no usable CUDA device is available.

    Parameters
    ----------
    config : pytest.Config
        The active pytest configuration object.

    Raises
    ------
    pytest.UsageError
        When no usable CUDA device is visible to CuPy. Raised at configure
        time so the whole run aborts with a non-zero exit.
    """
    if not _cuda_available():
        state = "cupy import failed" if cupy is None else "no CUDA device visible to cupy"
        raise pytest.UsageError(f"{state}. bkeccl's test suite requires a GPU.")


def pytest_addoption(parser: pytest.Parser) -> None:
    """
    Register the ``--run-slow`` opt-in for the scale/stress suite.

    Parameters
    ----------
    parser : pytest.Parser
        The pytest command-line parser.
    """
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="run tests marked slow (large/odd images, atomic-union stress)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """
    Deselect slow tests unless ``--run-slow`` is passed.

    Parameters
    ----------
    config : pytest.Config
        The active pytest configuration object.
    items : list[pytest.Item]
        Collected test items, modified in place.
    """
    if config.getoption("--run-slow"):
        return
    skip_slow = pytest.mark.skip(reason="slow test; pass --run-slow to enable")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture
def cuda_device() -> int:
    """
    Provide the default CUDA device id.

    Returns
    -------
    int
        The default CUDA device index (0).
    """
    return 0

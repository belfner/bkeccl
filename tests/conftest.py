"""
Shared fixtures and the GPU gate guard for the bkeccl test suite.

bkeccl labels on the CUDA device through CuPy, so every functional test
needs a usable GPU. When ``BKECCL_REQUIRE_GPU=1`` is set (CI / a release
gate), "no usable CUDA device" becomes a hard session failure so a
mis-provisioned runner cannot silently pass with zero GPU tests. A local
run without that variable skips GPU tests instead.
"""

from __future__ import annotations

import os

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


def _require_gpu() -> bool:
    """
    Return whether the run demands a GPU (a release gate sets this).

    Returns
    -------
    bool
        True if ``BKECCL_REQUIRE_GPU`` is exactly ``"1"``.
    """
    return os.environ.get("BKECCL_REQUIRE_GPU", "") == "1"


def pytest_configure(config: pytest.Config) -> None:
    """
    Hard-fail the session when a GPU is required but unavailable.

    Parameters
    ----------
    config : pytest.Config
        The active pytest configuration object.

    Raises
    ------
    pytest.UsageError
        When ``BKECCL_REQUIRE_GPU=1`` and no usable CUDA device is
        visible. Raised at configure time so the whole run aborts with a
        non-zero exit rather than skipping silently.
    """
    if _require_gpu() and not _cuda_available():
        state = "cupy import failed" if cupy is None else "no CUDA device visible to cupy"
        raise pytest.UsageError(f"BKECCL_REQUIRE_GPU=1 but {state}. Refusing to run without a GPU.")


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
    Enable slow tests when opted in or required, then skip GPU tests locally.

    Slow tests run when ``--run-slow`` is passed or when the GPU gate is
    active (``BKECCL_REQUIRE_GPU=1``); otherwise they are deselected. The
    GPU skip is only reached when a GPU is not required (a required but
    absent GPU already aborted in ``pytest_configure``).

    Parameters
    ----------
    config : pytest.Config
        The active pytest configuration object.
    items : list[pytest.Item]
        Collected test items, modified in place.
    """
    if not config.getoption("--run-slow") and not _require_gpu():
        skip_slow = pytest.mark.skip(reason="slow test; pass --run-slow to enable")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)

    if _cuda_available():
        return
    skip_gpu = pytest.mark.skip(reason="no CUDA device; set BKECCL_REQUIRE_GPU=1 to make this a hard failure")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)


@pytest.fixture
def cuda_device() -> int:
    """
    Provide the default CUDA device id, skipping when none is available.

    Returns
    -------
    int
        The default CUDA device index (0).
    """
    if not _cuda_available():
        pytest.skip("no CUDA device available")
    return 0

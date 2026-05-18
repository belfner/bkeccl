"""
Minimal end-to-end smoke check: label a tiny image on the GPU through
``bkeccl.ccl``. Scope is loadability and dispatch only: it proves the
compiled BKE kernels build and the public entry point returns a result
honoring the output contract. The exhaustive correctness suite lives in
test_correctness_fixed.py and test_correctness_oracle.py.
"""

from __future__ import annotations

import os

import pytest


if os.environ.get("BKECCL_REQUIRE_GPU", "") == "1":
    import bkeccl
else:
    bkeccl = pytest.importorskip("bkeccl")

cupy = pytest.importorskip("cupy")


@pytest.mark.gpu
def test_ccl_raw_smoke(cuda_device) -> None:
    """
    Label two adjacent foreground pixels and assert the raw contract.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture; skips when no GPU is available.
    """
    x = cupy.zeros((4, 4), dtype=cupy.uint8)
    x[1, 1] = 1
    x[1, 2] = 1

    labels = bkeccl.ccl(x, output_mode="raw")

    assert labels.shape == (4, 4), f"unexpected shape {labels.shape}"
    assert labels.dtype == cupy.int32, f"unexpected dtype {labels.dtype}"
    assert int(labels[0, 0]) == 0, "background pixel must be label 0"
    assert int(labels[1, 1]) != 0, "foreground pixel must be non-zero"
    assert int(labels[1, 1]) == int(labels[1, 2]), "adjacent foreground pixels must share a component label"


@pytest.mark.gpu
def test_ccl_dense_smoke(cuda_device) -> None:
    """
    The default dense mode returns ``(labels, count)`` with count == 1.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture; skips when no GPU is available.
    """
    x = cupy.zeros((4, 4), dtype=cupy.uint8)
    x[1, 1] = 1
    x[1, 2] = 1

    labels, count = bkeccl.ccl(x)

    assert labels.shape == (4, 4)
    assert labels.dtype == cupy.int32
    assert count.dtype == cupy.int32
    assert count.ndim == 0
    assert int(count) == 1, "two adjacent pixels are exactly one component"
    assert int(labels[1, 1]) == 1, "dense single component must be label 1"

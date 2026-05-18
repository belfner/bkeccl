"""
In-place ``label_output`` buffer contract.

The label buffer is used as scratch by the BKE pipeline, so these tests
prove a correctly sized buffer is returned aliased and fully overwritten
(no stale bleed-through), and that ``bkeccl.ccl``'s ``_validate_label_output``
rejects mis-specified buffers rather than silently copying.
"""

from __future__ import annotations

import os

import _ccl_lib
import numpy as np
import pytest


if os.environ.get("BKECCL_REQUIRE_GPU", "") == "1":
    import bkeccl
else:
    bkeccl = pytest.importorskip("bkeccl")

cupy = pytest.importorskip("cupy")

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
def test_buffer_returned_by_identity_and_correct(cuda_device, algorithm) -> None:
    """
    A correctly sized buffer is returned as the same storage and the
    result equals the no-buffer result bitwise.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    image = _ccl_lib.random_image((40, 41), 0.4, "bernoulli", seed=1)
    device_image = _ccl_lib.to_device(image, "uint8")

    no_buffer = cupy.asnumpy(bkeccl.ccl(device_image, algorithm=algorithm, output_mode="raw"))

    buffer = cupy.empty((40, 41), dtype=cupy.int32)
    returned = bkeccl.ccl(device_image, buffer, algorithm=algorithm, output_mode="raw")
    assert returned.data.ptr == buffer.data.ptr
    np.testing.assert_array_equal(cupy.asnumpy(returned), no_buffer)


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
def test_garbage_prefilled_buffer_fully_overwritten(cuda_device, algorithm) -> None:
    """
    A buffer pre-filled with a prior image's labels yields a fully
    correct result, proving no stale scratch bleed-through.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    prev = _ccl_lib.random_image((50, 51), 0.6, "dilated", seed=2)
    curr = _ccl_lib.random_image((50, 51), 0.3, "rectangles", seed=3)

    buffer = cupy.empty((50, 51), dtype=cupy.int32)
    bkeccl.ccl(_ccl_lib.to_device(prev, "uint8"), buffer, algorithm=algorithm, output_mode="raw")

    produced = cupy.asnumpy(
        bkeccl.ccl(_ccl_lib.to_device(curr, "uint8"), buffer, algorithm=algorithm, output_mode="raw")
    )
    _ccl_lib.assert_same_partition(
        produced,
        _ccl_lib.reference_label(curr),
        context=f"garbage-prefilled buffer {algorithm}",
    )


@pytest.mark.parametrize("bad_shape", [(33, 32), (32, 33), (32,)])
def test_wrong_shape_buffer_rejected(cuda_device, bad_shape) -> None:
    """
    A buffer whose shape differs from the input is rejected as a
    ``ValueError``.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    bad_shape : tuple[int, ...]
        A buffer shape that does not match the (32, 32) input.
    """
    device_image = cupy.zeros((32, 32), dtype=cupy.uint8)
    buffer = cupy.empty(bad_shape, dtype=cupy.int32)
    with pytest.raises(ValueError):
        bkeccl.ccl(device_image, buffer)


def test_non_contiguous_buffer_rejected(cuda_device) -> None:
    """
    A non-contiguous buffer is rejected rather than silently replaced.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    """
    device_image = cupy.zeros((16, 16), dtype=cupy.uint8)
    buffer = cupy.empty((16, 32), dtype=cupy.int32)[:, ::2]
    assert not buffer.flags.c_contiguous
    with pytest.raises(ValueError, match="C-contiguous"):
        bkeccl.ccl(device_image, buffer)


@pytest.mark.parametrize("bad_dtype", [cupy.int64, cupy.float32], ids=["int64", "float32"])
def test_wrong_dtype_buffer_rejected(cuda_device, bad_dtype) -> None:
    """
    A non-int32 buffer raises ``ValueError`` naming the required dtype.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    bad_dtype : type
        A buffer dtype other than int32.
    """
    device_image = cupy.zeros((8, 8), dtype=cupy.uint8)
    buffer = cupy.empty((8, 8), dtype=bad_dtype)
    with pytest.raises(ValueError, match="int32"):
        bkeccl.ccl(device_image, buffer)

"""
API-contract tests: input handling and dispatch.

Covers dtype handling (uint8 / bool / arbitrary nonzero foreground),
non-contiguous input normalization, the type/shape rejections the public
``bkeccl.ccl`` entry point actually performs, algorithm dispatch, and
input immutability. Every correctness assertion routes through the
partition-invariant comparator.
"""

from __future__ import annotations

import _ccl_lib
import cupy
import numpy as np
import pytest

import bkeccl


pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
def test_uint8_and_bool_same_partition(cuda_device, algorithm) -> None:
    """
    ``uint8`` and ``bool`` inputs induce the same partition.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    image = _ccl_lib.random_image((48, 49), 0.35, "bernoulli", seed=314)
    as_u8 = _ccl_lib.run_cc(image, algorithm=algorithm, dtype="uint8")
    as_bool = _ccl_lib.run_cc(image, algorithm=algorithm, dtype="bool")
    _ccl_lib.assert_same_partition(as_u8, as_bool, context=f"uint8 vs bool {algorithm}")


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
@pytest.mark.parametrize("fg_value", [1, 2, 17, 255])
def test_arbitrary_nonzero_is_foreground(cuda_device, fg_value, algorithm) -> None:
    """
    Any nonzero uint8 value is foreground (the kernel uses ``> 0``).

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    fg_value : int
        The uint8 value written into foreground pixels.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    mask = _ccl_lib.random_image((40, 41), 0.4, "rectangles", seed=99)
    raw = (mask != 0).astype(np.uint8) * np.uint8(fg_value)
    produced = cupy.asnumpy(bkeccl.ccl(cupy.asarray(raw), algorithm=algorithm, output_mode="raw"))
    _ccl_lib.assert_same_partition(
        produced,
        _ccl_lib.reference_label(mask),
        context=f"fg_value={fg_value} {algorithm}",
    )


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
@pytest.mark.parametrize("np_dtype", [np.int32, np.float32], ids=["int32", "float32"])
def test_arbitrary_input_dtype_reduced_to_mask(cuda_device, np_dtype, algorithm) -> None:
    """
    Non-uint8/bool inputs are reduced to their nonzero foreground mask.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    np_dtype : type
        A non-uint8/bool input dtype.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    mask = _ccl_lib.random_image((37, 41), 0.4, "dilated", seed=21)
    typed = (mask != 0).astype(np_dtype) * np_dtype(3)
    produced = cupy.asnumpy(bkeccl.ccl(cupy.asarray(typed), algorithm=algorithm, output_mode="raw"))
    _ccl_lib.assert_same_partition(
        produced,
        _ccl_lib.reference_label(mask),
        context=f"dtype={np_dtype.__name__} {algorithm}",
    )


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
def test_non_contiguous_input_matches_logical_image(cuda_device, algorithm) -> None:
    """
    A transposed (non-contiguous) view labels its logical image correctly.

    ``bkeccl.ccl`` normalizes with ``ascontiguousarray`` internally, so
    the result must match the oracle on the logical (transposed) array.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    base = _ccl_lib.random_image((33, 28), 0.4, "dilated", seed=77)
    logical = base.T
    view = cupy.asarray((base != 0).astype(np.uint8)).T
    assert not view.flags.c_contiguous
    produced = cupy.asnumpy(bkeccl.ccl(view, algorithm=algorithm, output_mode="raw"))
    _ccl_lib.assert_same_partition(
        produced,
        _ccl_lib.reference_label(logical),
        context=f"transposed view {algorithm}",
    )


def test_non_cupy_input_rejected(cuda_device) -> None:
    """
    A non-CuPy input raises ``TypeError``.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    """
    with pytest.raises(TypeError, match="cupy.ndarray"):
        bkeccl.ccl(np.zeros((8, 8), dtype=np.uint8))


@pytest.mark.parametrize("bad_shape", [(8,), (2, 3, 4)])
def test_non_2d_input_rejected(cuda_device, bad_shape) -> None:
    """
    1D and 3D inputs raise ``ValueError`` from entry-point validation.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    bad_shape : tuple[int, ...]
        A non-2D shape.
    """
    with pytest.raises(ValueError, match="2D"):
        bkeccl.ccl(cupy.zeros(bad_shape, dtype=cupy.uint8))


def test_invalid_algorithm_rejected(cuda_device) -> None:
    """
    An unknown ``algorithm`` is rejected with ``ValueError``.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    """
    with pytest.raises(ValueError, match="algorithm"):
        bkeccl.ccl(cupy.ones((8, 8), dtype=cupy.uint8), algorithm="nope")


def test_invalid_output_mode_rejected(cuda_device) -> None:
    """
    An unknown ``output_mode`` is rejected with ``ValueError``.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    """
    with pytest.raises(ValueError, match="output_mode"):
        bkeccl.ccl(cupy.ones((8, 8), dtype=cupy.uint8), output_mode="nope")


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
def test_input_not_mutated(cuda_device, algorithm) -> None:
    """
    Labeling does not mutate the input array (it is not the buffer).

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    image = _ccl_lib.random_image((24, 25), 0.5, "bernoulli", seed=5)
    device_image = _ccl_lib.to_device(image, "uint8")
    before = device_image.copy()
    bkeccl.ccl(device_image, algorithm=algorithm, output_mode="raw")
    assert bool(cupy.array_equal(device_image, before))

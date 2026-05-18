"""
DLPack input interop for the public surfaces.

:func:`bkeccl.ccl`, :func:`bkeccl.masks.ccl_masks`, and
:func:`bkeccl.masks.masks_from_labels` accept any GPU-resident object
exposing the DLPack protocol (the Triton / framework interop path),
importing it zero-copy and producing results identical to passing the
equivalent :class:`cupy.ndarray`. Host-resident and non-DLPack inputs are
rejected with ``TypeError`` rather than silently staged onto the device.
"""

from __future__ import annotations

import os

import numpy as np
import pytest


if os.environ.get("BKECCL_REQUIRE_GPU", "") == "1":
    import bkeccl
else:
    bkeccl = pytest.importorskip("bkeccl")

cupy = pytest.importorskip("cupy")

from bkeccl import (  # noqa: E402
    ccl,
    masks,
)


pytestmark = pytest.mark.gpu


class _DLPackProxy:
    """A non-cupy object that exposes only the DLPack protocol."""

    def __init__(self, array: cupy.ndarray) -> None:
        self._array = array

    def __dlpack__(self, *args: object, **kwargs: object) -> object:
        return self._array.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._array.__dlpack_device__()


def _image(shape: tuple[int, int], density: float, seed: int) -> cupy.ndarray:
    rng = cupy.random.RandomState(seed)
    return cupy.ascontiguousarray((rng.rand(*shape) > (1.0 - density)).astype(cupy.uint8))


def test_ccl_accepts_dlpack_input(cuda_device: int) -> None:
    """A DLPack GPU tensor yields the same labels and count as the array."""
    img = _image((200, 352), density=0.5, seed=1)
    ref_labels, ref_count = ccl(img.copy(), output_mode="dense")

    labels, count = ccl(_DLPackProxy(img), output_mode="dense")
    assert int(count) == int(ref_count)
    assert bool((labels == ref_labels).all())


def test_ccl_masks_accepts_dlpack_input(cuda_device: int) -> None:
    """``ccl_masks`` consumes a DLPack GPU tensor end to end."""
    img = _image((200, 352), density=0.5, seed=2)
    ref = masks.ccl_masks(img.copy())

    out = masks.ccl_masks(_DLPackProxy(img))
    assert out.shape == ref.shape
    assert bool((out == ref).all())


def test_masks_from_labels_accepts_dlpack_input(cuda_device: int) -> None:
    """``masks_from_labels`` imports a DLPack dense label map."""
    img = _image((128, 96), density=0.5, seed=3)
    dense, count = ccl(img, output_mode="dense")

    out = masks.masks_from_labels(_DLPackProxy(dense), int(count))
    ref = masks.masks_from_labels(dense, int(count))
    assert bool((out == ref).all())


def test_host_numpy_input_rejected(cuda_device: int) -> None:
    """A host numpy array is rejected, not silently copied to device."""
    with pytest.raises(TypeError, match="cupy.ndarray"):
        ccl(np.zeros((8, 8), dtype=np.uint8))


def test_non_dlpack_object_rejected(cuda_device: int) -> None:
    """An object exposing neither cupy nor DLPack is rejected."""
    with pytest.raises(TypeError, match="cupy.ndarray"):
        ccl(object())

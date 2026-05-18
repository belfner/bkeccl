"""
Numerical / scale tests.

Large and deliberately odd images, very many components, the
atomic-union contention path, and repeated-run determinism at scale.
Module is ``slow``-marked and opt-in via ``--run-slow`` so the default
fast run skips it; the GPU gate enables it.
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

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
@pytest.mark.parametrize("shape", [(4096, 4096), (4097, 4097)], ids=["4096x4096", "4097x4097"])
def test_large_image_matches_cc3d(cuda_device, shape, algorithm) -> None:
    """
    Large even and odd-by-odd images agree with the cc3d oracle.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    shape : tuple[int, int]
        Large image shape.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    image = _ccl_lib.random_image(shape, 0.45, "bernoulli", seed=2025)
    produced = _ccl_lib.run_cc(image, algorithm=algorithm)
    expected = _ccl_lib.cc3d_label(image)
    _ccl_lib.assert_same_partition(produced, expected, context=f"large {shape} {algorithm}")


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
def test_many_single_pixel_components(cuda_device, algorithm) -> None:
    """
    A regular grid of isolated pixels yields exactly that many distinct
    components and labels stay within the int32 contract range.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    height, width = 1024, 1025
    image = np.zeros((height, width), dtype=np.uint8)
    image[::2, ::2] = 1
    expected_count = image.sum()

    produced = _ccl_lib.run_cc(image, algorithm=algorithm)
    unique = np.unique(produced[produced != 0])
    assert unique.size == expected_count
    assert produced.max() <= height * width
    assert produced.dtype == np.int32
    _ccl_lib.assert_same_partition(
        produced,
        _ccl_lib.reference_label(image),
        context=f"many components {algorithm}",
    )


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
def test_atomic_union_dense_single_component(cuda_device, algorithm) -> None:
    """
    A fully dense large image (heavy atomic-union contention on one
    root) is exactly one component, deterministically.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    device_image = cupy.ones((2048, 2048), dtype=cupy.uint8)

    first = bkeccl.ccl(device_image, algorithm=algorithm, output_mode="raw")
    fg = first != 0
    assert int(fg.sum()) == device_image.size
    assert int(cupy.unique(first[fg]).size) == 1

    for _ in range(3):
        again = bkeccl.ccl(device_image, algorithm=algorithm, output_mode="raw")
        assert bool(cupy.array_equal(again, first))


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
def test_determinism_at_scale(cuda_device, algorithm) -> None:
    """
    Repeated runs on a large odd image are bitwise-identical for both
    fresh and reused buffers.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    image = _ccl_lib.random_image((2049, 2048), 0.5, "dilated", seed=7)
    device_image = _ccl_lib.to_device(image, "uint8")

    first = bkeccl.ccl(device_image, algorithm=algorithm, output_mode="raw").copy()
    for _ in range(3):
        again = bkeccl.ccl(device_image, algorithm=algorithm, output_mode="raw")
        assert bool(cupy.array_equal(again, first))

    buffer = cupy.empty((2049, 2048), dtype=cupy.int32)
    for _ in range(3):
        reused = bkeccl.ccl(device_image, buffer, algorithm=algorithm, output_mode="raw")
        assert bool(cupy.array_equal(reused, first))

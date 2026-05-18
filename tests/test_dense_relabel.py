"""
Correctness of the on-device dense ``1..N`` relabeling.

``output_mode="dense"`` runs the full BKE pipeline then densifies
entirely on the CUDA stream (mark-present -> CUB inclusive scan ->
gather). These tests assert three things on a sweep of shapes,
densities, and structures: the dense result is the same partition as the
sparse raw result, it is the same partition as the scipy oracle, and its
value set is exactly ``{0} | {1..N}`` (contiguous, gap-free, starting at
1). Both low-level entry points, the preallocated-buffer path, and
degenerate inputs are covered.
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

from bkeccl.backend.twoD import algorithms as _alg  # noqa: E402


pytestmark = pytest.mark.gpu

_SHAPES = [(16, 16), (17, 16), (16, 17), (17, 17), (1, 9), (9, 1), (256, 257)]
_DENSITIES = [0.01, 0.25, 0.5, 0.9]
_KINDS = ["bernoulli", "rectangles", "dilated"]

_RAW_LOW = {"bke": _alg.ccl_bke_2D_raw_no_pre_alloc, "bke_ic": _alg.ccl_bke_ic_2D_raw_no_pre_alloc}
_DENSE_LOW = {"bke": _alg.ccl_bke_2D_dense_no_pre_alloc, "bke_ic": _alg.ccl_bke_ic_2D_dense_no_pre_alloc}


def _assert_dense_value_set(dense: np.ndarray, count, context: str) -> None:
    """
    Assert a label array uses exactly background 0 and components ``1..N``.

    Parameters
    ----------
    dense : np.ndarray
        int32 label array produced by a dense relabel.
    count : cupy.ndarray
        0-dim int32 CUDA array returned alongside ``dense`` holding ``N``.
    context : str
        Identifier included in assertion messages.
    """
    assert count.dtype == cupy.int32, f"{context}: count must be int32, got {count.dtype}"
    assert isinstance(count, cupy.ndarray), f"{context}: count must be a CuPy device array"
    assert count.ndim == 0, f"{context}: count must be a 0-dim scalar, got shape {count.shape}"
    n_reported = int(count)

    values = np.unique(dense)
    nonzero = values[values != 0]
    n = nonzero.size
    assert n_reported == n, f"{context}: reported count {n_reported} != {n} distinct labels"
    if n == 0:
        assert values.tolist() in ([], [0]), f"{context}: empty image must be all-zero, got {values.tolist()}"
        return
    expected = np.arange(1, n + 1, dtype=values.dtype)
    assert np.array_equal(nonzero, expected), (
        f"{context}: dense labels must be contiguous 1..{n}, got {nonzero.tolist()}"
    )


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("shape", _SHAPES, ids=[f"{h}x{w}" for h, w in _SHAPES])
def test_dense_matches_oracle_and_raw(cuda_device, shape, kind, density, algorithm) -> None:
    """
    Dense output is the oracle partition and a gap-free ``1..N`` set.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture; skips when no GPU is available.
    shape : tuple[int, int]
        Image shape spanning parity classes and a medium size.
    kind : str
        Image structure generator.
    density : float
        Foreground fraction.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    image = _ccl_lib.random_image(shape, density, kind, seed=2024)
    device_image = _ccl_lib.to_device(image, "uint8")

    raw = cupy.asnumpy(bkeccl.ccl(device_image, algorithm=algorithm, output_mode="raw"))
    dense_d, count = bkeccl.ccl(device_image, algorithm=algorithm, output_mode="dense")
    dense = cupy.asnumpy(dense_d)

    ctx = f"{kind} {shape} d={density} {algorithm}"
    expected = _ccl_lib.scipy_label(image)
    _ccl_lib.assert_same_partition(dense, expected, context=f"dense-vs-scipy {ctx}")
    _ccl_lib.assert_same_partition(dense, raw, context=f"dense-vs-raw {ctx}")
    _assert_dense_value_set(dense, count, ctx)


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
def test_low_level_dense_matches_entry_point(cuda_device, algorithm) -> None:
    """
    The low-level fast paths agree with the ``bkeccl.ccl`` entry point.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture; skips when no GPU is available.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    image = _ccl_lib.random_image((128, 129), 0.45, "bernoulli", seed=99)
    device_image = _ccl_lib.to_device(image, "uint8")

    api_raw = cupy.asnumpy(bkeccl.ccl(device_image, algorithm=algorithm, output_mode="raw"))
    api_dense_d, api_count = bkeccl.ccl(device_image, algorithm=algorithm, output_mode="dense")
    api_dense = cupy.asnumpy(api_dense_d)

    low_raw = cupy.asnumpy(_RAW_LOW[algorithm](device_image))
    low_dense_d, low_count = _DENSE_LOW[algorithm](device_image)
    low_dense = cupy.asnumpy(low_dense_d)

    assert np.array_equal(low_raw, api_raw), f"raw low-level vs entry-point mismatch ({algorithm})"
    assert np.array_equal(low_dense, api_dense), f"dense low-level vs entry-point mismatch ({algorithm})"
    assert int(low_count) == int(api_count), f"count mismatch low-level vs entry-point ({algorithm})"
    _assert_dense_value_set(low_dense, low_count, f"low-level dense {algorithm}")


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
def test_dense_into_preallocated_buffer(cuda_device, algorithm) -> None:
    """
    The dense path writes a caller-supplied buffer in place.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture; skips when no GPU is available.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    image = _ccl_lib.random_image((200, 200), 0.3, "rectangles", seed=7)
    device_image = _ccl_lib.to_device(image, "uint8")
    buffer = cupy.empty((200, 200), dtype=cupy.int32)

    out, count = bkeccl.ccl(device_image, buffer, algorithm=algorithm, output_mode="dense")
    assert out.data.ptr == buffer.data.ptr, "dense path must write the supplied buffer in place"

    expected = _ccl_lib.scipy_label(image)
    _ccl_lib.assert_same_partition(cupy.asnumpy(out), expected, context=f"dense buffer {algorithm}")
    _assert_dense_value_set(cupy.asnumpy(out), count, f"dense buffer {algorithm}")


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
@pytest.mark.parametrize(
    "image",
    [
        np.zeros((32, 32), dtype=np.uint8),
        np.ones((32, 32), dtype=np.uint8),
        np.zeros((1, 1), dtype=np.uint8),
        np.ones((1, 1), dtype=np.uint8),
        np.zeros((0, 0), dtype=np.uint8),
    ],
    ids=["all-bg", "all-fg", "1x1-bg", "1x1-fg", "empty"],
)
def test_dense_degenerate_inputs(cuda_device, image, algorithm) -> None:
    """
    Degenerate inputs densify to a well-formed all-zero / ``1..N`` map.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture; skips when no GPU is available.
    image : np.ndarray
        Degenerate input image.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    device_image = cupy.asarray(image)
    dense_d, count = bkeccl.ccl(device_image, algorithm=algorithm, output_mode="dense")
    dense = cupy.asnumpy(dense_d)

    assert dense.shape == image.shape
    assert dense.dtype == np.int32
    _assert_dense_value_set(dense, count, f"degenerate {image.shape} {algorithm}")
    if image.size > 0 and image.max() == 0:
        assert dense.max() == 0, "all-background image must produce all zeros"

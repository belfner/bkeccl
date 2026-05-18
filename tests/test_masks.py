"""
Per-component boolean mask expansion equivalence and contract.

The device one-hot kernel must reproduce, exactly, the host broadcast
``dense == arange(1, N + 1)[:, None, None]`` it replaces, for the dense
label maps :func:`bkeccl.ccl` actually produces, across both BKE variants
and a sweep of shapes and densities. The empty-foreground case must yield
the ``(0, H, W)`` stack, and the validated surface must reject
ill-formed label maps.
"""

from __future__ import annotations

import os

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

_SHAPES = [(16, 16), (17, 16), (16, 17), (200, 352), (256, 257), (512, 384)]
_DENSITIES = [0.05, 0.5, 0.9]
_ALGORITHMS = ["bke", "bke_ic"]


def _image(shape: tuple[int, int], density: float, seed: int) -> cupy.ndarray:
    """Build a C-contiguous ``uint8`` Bernoulli foreground image."""
    rng = cupy.random.RandomState(seed)
    return cupy.ascontiguousarray((rng.rand(*shape) > (1.0 - density)).astype(cupy.uint8))


def _reference(dense: cupy.ndarray, n: int) -> cupy.ndarray:
    """The host broadcast the device kernel replaces."""
    labels = cupy.arange(1, n + 1, dtype=cupy.int32)
    return dense[None, :, :] == labels[:, None, None]


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_masks_from_labels_matches_broadcast(
    shape: tuple[int, int], density: float, algorithm: str, cuda_device: int
) -> None:
    """``masks_from_labels`` reproduces the broadcast equality exactly."""
    img = _image(shape, density, seed=1)
    dense, count = ccl(img, algorithm=algorithm, output_mode="dense")

    out = masks.masks_from_labels(dense, count)
    ref = _reference(dense, int(count))

    assert out.shape == (int(count), *shape)
    assert out.dtype == cupy.bool_
    assert bool((out == ref).all())


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_ccl_masks_matches_broadcast(shape: tuple[int, int], density: float, algorithm: str, cuda_device: int) -> None:
    """``ccl_masks`` equals labeling then the broadcast expansion."""
    img = _image(shape, density, seed=2)
    dense, count = ccl(img.copy(), algorithm=algorithm, output_mode="dense")

    out = masks.ccl_masks(img, algorithm=algorithm)
    ref = _reference(dense, int(count))

    assert out.shape == (int(count), *shape)
    assert bool((out == ref).all())


def test_ccl_masks_accepts_preallocated_label_buffer(cuda_device: int) -> None:
    """A caller-supplied label scratch buffer yields the same masks."""
    shape = (200, 352)
    img = _image(shape, density=0.5, seed=3)
    label_buf = cupy.empty(shape, dtype=cupy.int32)

    out = masks.ccl_masks(img, label_buf)
    dense, count = ccl(img.copy(), output_mode="dense")
    assert bool((out == _reference(dense, int(count))).all())


def test_empty_foreground_yields_zero_component_stack(cuda_device: int) -> None:
    """An all-background image produces the ``(0, H, W)`` stack."""
    shape = (32, 48)
    img = cupy.zeros(shape, dtype=cupy.uint8)

    out = masks.ccl_masks(img)
    assert out.shape == (0, *shape)
    assert out.dtype == cupy.bool_


def test_masks_from_labels_accepts_host_int_count(cuda_device: int) -> None:
    """A host ``int`` count is accepted without a device scalar."""
    img = _image((64, 64), density=0.5, seed=4)
    dense, count = ccl(img, output_mode="dense")
    n = int(count)

    out = masks.masks_from_labels(dense, n)
    assert out.shape == (n, 64, 64)
    assert bool((out == _reference(dense, n)).all())


@pytest.mark.parametrize(
    "labels,count,exc",
    [
        (cupy.zeros((4,), dtype=cupy.int32), 0, ValueError),
        (cupy.zeros((4, 4, 4, 4), dtype=cupy.int32), 0, ValueError),
        (cupy.zeros((4, 4), dtype=cupy.float32), 0, ValueError),
        (cupy.zeros((4, 4), dtype=cupy.int32), -1, ValueError),
        ("not an array", 0, TypeError),
    ],
)
def test_masks_from_labels_rejects_bad_input(labels: object, count: int, exc: type[Exception]) -> None:
    """The validated surface rejects ill-formed label maps and counts."""
    with pytest.raises(exc):
        masks.masks_from_labels(labels, count)

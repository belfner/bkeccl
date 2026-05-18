"""
3D per-component boolean mask expansion equivalence and contract.

The device 3D one-hot kernel must reproduce, exactly, the host broadcast
``dense == arange(1, N + 1)[:, None, None, None]`` it replaces, for the
dense label volumes :func:`bkeccl.ccl` produces at 26-connectivity, across
both BKE variants and a sweep of shapes and densities. The empty-foreground
case must yield the ``(0, D, H, W)`` stack, and the validated surface must
accept 3D label volumes while still rejecting ill-formed ones.
"""

from __future__ import annotations

import cupy
import pytest

from bkeccl import (  # noqa: E402
    ccl,
    ccl_masks,
    masks_from_labels,
)


pytestmark = pytest.mark.gpu

_SHAPES = [(2, 2, 2), (3, 5, 4), (16, 17, 15), (9, 64, 48)]
_DENSITIES = [0.05, 0.5, 0.9]
_ALGORITHMS = ["bke", "bke_ic"]


def _volume(shape: tuple[int, int, int], density: float, seed: int) -> cupy.ndarray:
    """Build a C-contiguous ``uint8`` Bernoulli foreground volume."""
    rng = cupy.random.RandomState(seed)
    return cupy.ascontiguousarray((rng.rand(*shape) > (1.0 - density)).astype(cupy.uint8))


def _reference(dense: cupy.ndarray, n: int) -> cupy.ndarray:
    """The host broadcast the device kernel replaces."""
    labels = cupy.arange(1, n + 1, dtype=cupy.int32)
    return dense[None, :, :, :] == labels[:, None, None, None]


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_masks_from_labels_matches_broadcast(
    shape: tuple[int, int, int], density: float, algorithm: str, cuda_device: int
) -> None:
    """``masks_from_labels`` reproduces the broadcast equality exactly."""
    vol = _volume(shape, density, seed=1)
    dense, count = ccl(vol, algorithm=algorithm, dimensionality="3D", output_mode="dense")

    out = masks_from_labels(dense, count)
    ref = _reference(dense, int(count))

    assert out.shape == (int(count), *shape)
    assert out.dtype == cupy.bool_
    assert bool((out == ref).all())


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_ccl_masks_matches_broadcast(
    shape: tuple[int, int, int], density: float, algorithm: str, cuda_device: int
) -> None:
    """``ccl_masks`` equals labeling then the broadcast expansion."""
    vol = _volume(shape, density, seed=2)
    dense, count = ccl(vol.copy(), algorithm=algorithm, dimensionality="3D", output_mode="dense")

    out = ccl_masks(vol, algorithm=algorithm, dimensionality="3D")
    ref = _reference(dense, int(count))

    assert out.shape == (int(count), *shape)
    assert bool((out == ref).all())


def test_ccl_masks_accepts_preallocated_label_buffer(cuda_device: int) -> None:
    """A caller-supplied 3D label scratch buffer yields the same masks."""
    shape = (16, 17, 15)
    vol = _volume(shape, density=0.5, seed=3)
    label_buf = cupy.empty(shape, dtype=cupy.int32)

    out = ccl_masks(vol, dimensionality="3D", label_output=label_buf)
    dense, count = ccl(vol.copy(), dimensionality="3D", output_mode="dense")
    assert bool((out == _reference(dense, int(count))).all())


def test_empty_foreground_yields_zero_component_stack(cuda_device: int) -> None:
    """An all-background volume produces the ``(0, D, H, W)`` stack."""
    shape = (8, 6, 4)
    vol = cupy.zeros(shape, dtype=cupy.uint8)

    out = ccl_masks(vol, dimensionality="3D")
    assert out.shape == (0, *shape)
    assert out.dtype == cupy.bool_


def test_masks_from_labels_accepts_3d_host_int_count(cuda_device: int) -> None:
    """A host ``int`` count is accepted for a 3D label volume."""
    vol = _volume((9, 12, 7), density=0.5, seed=4)
    dense, count = ccl(vol, dimensionality="3D", output_mode="dense")
    n = int(count)

    out = masks_from_labels(dense, n)
    assert out.shape == (n, 9, 12, 7)
    assert bool((out == _reference(dense, n)).all())


@pytest.mark.parametrize(
    "labels,count,exc",
    [
        (cupy.zeros((4, 4, 4, 4), dtype=cupy.int32), 0, ValueError),
        (cupy.zeros((4, 4, 4), dtype=cupy.float32), 0, ValueError),
        (cupy.zeros((4, 4, 4), dtype=cupy.int32), -1, ValueError),
        (cupy.full((2, 2, 2), -1, dtype=cupy.int32), 2, ValueError),
        (cupy.full((2, 2, 2), 5, dtype=cupy.int32), 2, ValueError),
        ("not an array", 0, TypeError),
    ],
)
def test_masks_from_labels_3d_rejects_bad_input(labels: object, count: int, exc: type[Exception]) -> None:
    """The validated surface rejects ill-formed 3D label volumes and counts."""
    with pytest.raises(exc):
        masks_from_labels(labels, count)

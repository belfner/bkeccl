"""
3D BKE labeling correctness against the cc3d 26-connectivity oracle.

:func:`bkeccl.ccl` with ``dimensionality="3D"`` runs the block-based
Komura-equivalence labeler on 2x2x2 voxel blocks at full 26-connectivity
(Allegretti/Bolelli/Cancilla/Grana, Section 5.3). Its partition must match,
exactly, ``cc3d.connected_components(volume, connectivity=26)`` across a
sweep of shapes (including every depth/height/width parity), densities,
both BKE variants, and both output modes, plus the structural fixtures
(single voxel, full, empty, block-boundary adjacencies) and the
empty-input contract.

Raw BKE labels are root-raster ids, never a dense ``1..N`` sequence, so the
comparison is permutation-invariant: identical background sets and a
bijection between the induced foreground partitions.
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
cc3d = pytest.importorskip("cc3d")

from bkeccl import ccl  # noqa: E402


pytestmark = pytest.mark.gpu

_SHAPES = [
    (2, 2, 2),
    (3, 3, 3),
    (4, 4, 4),
    (5, 4, 3),
    (3, 5, 4),
    (4, 3, 5),
    (7, 7, 7),
    (16, 17, 15),
    (32, 24, 20),
    (9, 64, 48),
]
_DENSITIES = [0.05, 0.3, 0.5, 0.9]
_ALGORITHMS = ["bke", "bke_ic"]


def _volume(shape: tuple[int, int, int], density: float, seed: int) -> np.ndarray:
    """Build a reproducible C-contiguous ``uint8`` Bernoulli volume."""
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray((rng.random(shape) < density).astype(np.uint8))


def _cc3d_26(volume: np.ndarray) -> np.ndarray:
    """Label with cc3d at full 26-connectivity."""
    labeled = cc3d.connected_components((volume != 0).astype(np.uint8), connectivity=26)
    return np.asarray(labeled, dtype=np.int64)


def _assert_same_partition(produced: np.ndarray, expected: np.ndarray) -> None:
    """
    Assert two label volumes induce the same partition, ignoring label
    identity: identical background sets and a bijection between the
    foreground partitions.
    """
    assert produced.shape == expected.shape, f"shape {produced.shape} vs {expected.shape}"

    p_bg = produced == 0
    e_bg = expected == 0
    assert np.array_equal(p_bg, e_bg), f"background set differs at {int(np.count_nonzero(p_bg != e_bg))} voxel(s)"

    fg = ~e_bg
    if not np.any(fg):
        return

    p_flat = produced[fg].astype(np.int64)
    e_flat = expected[fg].astype(np.int64)

    for src, dst, name in ((p_flat, e_flat, "produced->expected"), (e_flat, p_flat, "expected->produced")):
        order = np.argsort(src, kind="stable")
        src_sorted = src[order]
        dst_sorted = dst[order]
        boundaries = np.flatnonzero(np.diff(src_sorted)) + 1
        for dst_group in np.split(dst_sorted, boundaries):
            distinct = np.unique(dst_group)
            assert distinct.size == 1, (
                f"{name} not a bijection: one component split across labels {distinct[:8].tolist()}"
            )


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_raw_matches_cc3d_26(shape: tuple[int, int, int], density: float, algorithm: str, cuda_device: int) -> None:
    """Raw 3D BKE labels induce the cc3d 26-connectivity partition."""
    vol = _volume(shape, density, seed=hash((shape, density, algorithm)) & 0xFFFF)
    device_vol = cupy.asarray(vol)

    out = ccl(device_vol, algorithm=algorithm, dimensionality="3D", output_mode="raw")
    produced = cupy.asnumpy(out)

    _assert_same_partition(produced, _cc3d_26(vol))


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_dense_matches_cc3d_26(shape: tuple[int, int, int], density: float, algorithm: str, cuda_device: int) -> None:
    """Dense 3D BKE labels and count match cc3d 26-connectivity."""
    vol = _volume(shape, density, seed=1 + (hash((shape, density, algorithm)) & 0xFFFF))
    device_vol = cupy.asarray(vol)

    labels, count = ccl(device_vol, algorithm=algorithm, dimensionality="3D", output_mode="dense")
    produced = cupy.asnumpy(labels)

    ref, ref_n = cc3d.connected_components((vol != 0).astype(np.uint8), connectivity=26, return_N=True)
    ref = np.asarray(ref, dtype=np.int64)

    assert int(count) == int(ref_n)
    _assert_same_partition(produced, ref)
    fg = produced != 0
    if np.any(fg):
        assert int(produced.max()) == int(ref_n)
        assert set(np.unique(produced[fg]).tolist()) == set(range(1, int(ref_n) + 1))


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_structural_fixtures(algorithm: str, cuda_device: int) -> None:
    """Single voxel, full, checkerboard, and a diagonal-only pair."""
    cases: list[np.ndarray] = []

    single = np.zeros((5, 5, 5), dtype=np.uint8)
    single[4, 4, 4] = 1  # all-odd far corner: single-voxel block
    cases.append(single)

    cases.append(np.ones((4, 4, 4), dtype=np.uint8))

    coords = np.indices((6, 7, 5)).sum(axis=0) % 2
    cases.append(coords.astype(np.uint8))  # 26-conn: one component

    diag = np.zeros((4, 4, 4), dtype=np.uint8)
    diag[1, 1, 1] = 1
    diag[2, 2, 2] = 1  # touch only at a cube corner across the block boundary
    cases.append(diag)

    for vol in cases:
        out = ccl(cupy.asarray(vol), algorithm=algorithm, dimensionality="3D", output_mode="raw")
        _assert_same_partition(cupy.asnumpy(out), _cc3d_26(vol))


def test_dense_preallocated_buffer(cuda_device: int) -> None:
    """A caller-supplied 3D int32 scratch buffer yields the same partition."""
    shape = (16, 17, 15)
    vol = _volume(shape, density=0.4, seed=7)
    buf = cupy.empty(shape, dtype=cupy.int32)

    labels, count = ccl(cupy.asarray(vol), buf, dimensionality="3D", output_mode="dense")
    assert labels.data.ptr == buf.data.ptr

    ref, ref_n = cc3d.connected_components((vol != 0).astype(np.uint8), connectivity=26, return_N=True)
    assert int(count) == int(ref_n)
    _assert_same_partition(cupy.asnumpy(labels), np.asarray(ref, dtype=np.int64))


def test_empty_foreground_zero_components(cuda_device: int) -> None:
    """An all-background volume yields all-zero labels and count 0."""
    shape = (8, 6, 4)
    vol = cupy.zeros(shape, dtype=cupy.uint8)

    labels, count = ccl(vol, dimensionality="3D", output_mode="dense")
    assert labels.shape == shape
    assert int(count) == 0
    assert bool((labels == 0).all())


def test_empty_input_contract(cuda_device: int) -> None:
    """A zero-size 3D volume preserves shape with no components."""
    vol = cupy.empty((0, 4, 4), dtype=cupy.uint8)

    labels, count = ccl(vol, dimensionality="3D", output_mode="dense")
    assert labels.shape == (0, 4, 4)
    assert int(count) == 0


def test_dimensionality_ndim_mismatch_rejected(cuda_device: int) -> None:
    """A 2D array with dimensionality='3D' is a hard ValueError."""
    with pytest.raises(ValueError, match="3D"):
        ccl(cupy.zeros((8, 8), dtype=cupy.uint8), dimensionality="3D")

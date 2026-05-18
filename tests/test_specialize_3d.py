"""
Equivalence of the shape-specialized 3D runner with :func:`bkeccl.ccl`.

:func:`bkeccl.make_ccl_3D` bakes all shape-derived state once (launch grid,
kernel scalars, resolved handles, reused scratch). These tests assert that,
across both BKE variants and both output modes, the specialized 3D runner
returns exactly the same labels and component count as the validated
:func:`bkeccl.ccl` reference (26-connectivity) on a sweep of volume shapes
and densities, that a single runner stays correct when invoked repeatedly
with different inputs (the reused-buffer contract), and that the factory
memoizes per argument set.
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
    make_ccl_3D,
)


pytestmark = pytest.mark.gpu

_SHAPES = [(8, 8, 8), (9, 8, 7), (16, 17, 15), (32, 24, 20)]
_DENSITIES = [0.05, 0.5, 0.9]
_ALGORITHMS = ["bke", "bke_ic"]


def _volume(shape: tuple[int, int, int], density: float, seed: int) -> cupy.ndarray:
    """
    Build a C-contiguous ``uint8`` Bernoulli foreground volume.

    Parameters
    ----------
    shape : tuple[int, int, int]
        Volume ``(D, H, W)``.
    density : float
        Foreground probability per voxel.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    cupy.ndarray
        3D C-contiguous ``uint8`` volume.
    """
    rng = cupy.random.RandomState(seed)
    return cupy.ascontiguousarray((rng.rand(*shape) > (1.0 - density)).astype(cupy.uint8))


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_specialized_dense_matches_ccl(
    shape: tuple[int, int, int], density: float, algorithm: str, cuda_device: int
) -> None:
    """The dense 3D runner reproduces ``ccl`` labels and count exactly."""
    vol = _volume(shape, density, seed=1)
    ref_labels, ref_count = ccl(vol.copy(), algorithm=algorithm, dimensionality="3D", output_mode="dense")

    runner = make_ccl_3D(shape, algorithm, "dense", cuda_device)
    labels, count = runner(vol)

    assert bool((labels == ref_labels).all())
    assert int(count) == int(ref_count)


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_specialized_raw_matches_ccl(
    shape: tuple[int, int, int], density: float, algorithm: str, cuda_device: int
) -> None:
    """The raw 3D runner reproduces the sparse ``ccl`` label map exactly."""
    vol = _volume(shape, density, seed=2)
    ref = ccl(vol.copy(), algorithm=algorithm, dimensionality="3D", output_mode="raw")

    runner = make_ccl_3D(shape, algorithm, "raw", cuda_device)
    out = runner(vol)

    assert bool((out == ref).all())


def test_runner_reusable_across_distinct_inputs(cuda_device: int) -> None:
    """One runner stays correct over repeated calls with different volumes."""
    shape = (24, 20, 18)
    runner = make_ccl_3D(shape, "bke", "dense", cuda_device)
    for seed in range(5):
        vol = _volume(shape, density=0.5, seed=seed)
        ref_labels, ref_count = ccl(vol.copy(), dimensionality="3D", output_mode="dense")
        labels, count = runner(vol)
        assert int(count) == int(ref_count)
        assert bool((labels == ref_labels).all())


def test_factory_memoizes_per_argument_set(cuda_device: int) -> None:
    """Identical factory arguments return the same cached runner instance."""
    a = make_ccl_3D((16, 16, 16), "bke", "dense", cuda_device)
    b = make_ccl_3D((16, 16, 16), "bke", "dense", cuda_device)
    c = make_ccl_3D((16, 16, 16), "bke", "raw", cuda_device)
    assert a is b
    assert a is not c


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": (0, 8, 8)},
        {"shape": (8, 8, -1)},
        {"shape": (8, 8)},
        {"shape": (8, 8, 8), "algorithm": "nope"},
        {"shape": (8, 8, 8), "output_mode": "sparse"},
    ],
)
def test_factory_rejects_bad_arguments(kwargs: dict) -> None:
    """The factory validates its own configuration even though runners do not."""
    with pytest.raises(ValueError):
        make_ccl_3D(**kwargs)

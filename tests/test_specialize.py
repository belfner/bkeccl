"""
Equivalence of the shape-specialized 2D runner with :func:`bkeccl.ccl`.

:func:`bkeccl.make_ccl_2D` bakes all shape-derived state once (launch grid,
kernel scalars, resolved handles, reused scratch). These tests assert that,
across both BKE variants and both output modes, the specialized runner
returns exactly the same labels and component count as the validated
:func:`bkeccl.ccl` reference on a sweep of shapes and densities, that a
single runner stays correct when invoked repeatedly with different inputs
(the reused-buffer contract), and that the factory memoizes per argument
set.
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
    make_ccl_2D,
)


pytestmark = pytest.mark.gpu

_SHAPES = [(16, 16), (17, 16), (16, 17), (17, 17), (256, 257), (512, 384)]
_DENSITIES = [0.05, 0.5, 0.9]
_ALGORITHMS = ["bke", "bke_ic"]


def _image(shape: tuple[int, int], density: float, seed: int) -> cupy.ndarray:
    """
    Build a C-contiguous ``uint8`` Bernoulli foreground image.

    Parameters
    ----------
    shape : tuple[int, int]
        Image ``(H, W)``.
    density : float
        Foreground probability per pixel.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    cupy.ndarray
        2D C-contiguous ``uint8`` image.
    """
    rng = cupy.random.RandomState(seed)
    return cupy.ascontiguousarray((rng.rand(*shape) > (1.0 - density)).astype(cupy.uint8))


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_specialized_dense_matches_ccl(
    shape: tuple[int, int], density: float, algorithm: str, cuda_device: int
) -> None:
    """The dense runner reproduces ``ccl`` labels and count exactly."""
    img = _image(shape, density, seed=1)
    ref_labels, ref_count = ccl(img.copy(), algorithm=algorithm, output_mode="dense")

    runner = make_ccl_2D(shape, algorithm, "dense", cuda_device)
    labels, count = runner(img)

    assert bool((labels == ref_labels).all())
    assert int(count) == int(ref_count)


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_specialized_raw_matches_ccl(shape: tuple[int, int], density: float, algorithm: str, cuda_device: int) -> None:
    """The raw runner reproduces the sparse ``ccl`` label map exactly."""
    img = _image(shape, density, seed=2)
    ref = ccl(img.copy(), algorithm=algorithm, output_mode="raw")

    runner = make_ccl_2D(shape, algorithm, "raw", cuda_device)
    out = runner(img)

    assert bool((out == ref).all())


def test_runner_reusable_across_distinct_inputs(cuda_device: int) -> None:
    """One runner stays correct over repeated calls with different images."""
    shape = (300, 200)
    runner = make_ccl_2D(shape, "bke", "dense", cuda_device)
    for seed in range(5):
        img = _image(shape, density=0.5, seed=seed)
        ref_labels, ref_count = ccl(img.copy(), output_mode="dense")
        labels, count = runner(img)
        assert int(count) == int(ref_count)
        assert bool((labels == ref_labels).all())


def test_factory_memoizes_per_argument_set(cuda_device: int) -> None:
    """Identical factory arguments return the same cached runner instance."""
    a = make_ccl_2D((128, 128), "bke", "dense", cuda_device)
    b = make_ccl_2D((128, 128), "bke", "dense", cuda_device)
    c = make_ccl_2D((128, 128), "bke", "raw", cuda_device)
    assert a is b
    assert a is not c


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": (0, 8)},
        {"shape": (8, -1)},
        {"shape": (8, 8), "algorithm": "nope"},
        {"shape": (8, 8), "output_mode": "sparse"},
    ],
)
def test_factory_rejects_bad_arguments(kwargs: dict) -> None:
    """The factory validates its own configuration even though runners do not."""
    with pytest.raises(ValueError):
        make_ccl_2D(**kwargs)

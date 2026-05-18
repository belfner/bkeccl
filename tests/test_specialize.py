"""
Equivalence of the shape-specialized runners with :func:`bkeccl.ccl`.

:func:`bkeccl.make_ccl_2D` bakes all shape-derived state once and (for
``use_graph=True``) replays a captured CUDA graph. These tests assert that,
across both tiers, both BKE variants, and both output modes, the
specialized runner returns exactly the same labels and component count as
the validated :func:`bkeccl.ccl` reference on a sweep of shapes and
densities, that a single runner stays correct when invoked repeatedly with
different inputs (the reused-buffer / graph-replay contract), and that the
factory memoizes per argument set.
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
@pytest.mark.parametrize("use_graph", [False, True])
def test_specialized_dense_matches_ccl(
    shape: tuple[int, int], density: float, algorithm: str, use_graph: bool, cuda_device: int
) -> None:
    """The dense runner reproduces ``ccl`` labels and count exactly."""
    img = _image(shape, density, seed=1)
    ref_labels, ref_count = ccl(img.copy(), algorithm=algorithm, output_mode="dense")

    runner = make_ccl_2D(shape, algorithm, "dense", cuda_device, use_graph)
    labels, count = runner(img)

    assert bool((labels == ref_labels).all())
    assert int(count) == int(ref_count)


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("density", _DENSITIES)
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
@pytest.mark.parametrize("use_graph", [False, True])
def test_specialized_raw_matches_ccl(
    shape: tuple[int, int], density: float, algorithm: str, use_graph: bool, cuda_device: int
) -> None:
    """The raw runner reproduces the sparse ``ccl`` label map exactly."""
    img = _image(shape, density, seed=2)
    ref = ccl(img.copy(), algorithm=algorithm, output_mode="raw")

    runner = make_ccl_2D(shape, algorithm, "raw", cuda_device, use_graph)
    out = runner(img)

    assert bool((out == ref).all())


@pytest.mark.parametrize("use_graph", [False, True])
def test_runner_reusable_across_distinct_inputs(use_graph: bool, cuda_device: int) -> None:
    """One runner stays correct over repeated calls with different images."""
    shape = (300, 200)
    runner = make_ccl_2D(shape, "bke", "dense", cuda_device, use_graph)
    for seed in range(5):
        img = _image(shape, density=0.5, seed=seed)
        ref_labels, ref_count = ccl(img.copy(), output_mode="dense")
        labels, count = runner(img)
        assert int(count) == int(ref_count)
        assert bool((labels == ref_labels).all())


@pytest.mark.parametrize("output_mode", ["dense", "raw"])
def test_graph_runner_survives_allocator_churn(output_mode: str, cuda_device: int) -> None:
    """
    A graph runner stays correct under GC and memory-pool churn.

    Regression for the capture-stream lifetime bug: the runner must keep its
    capture stream alive for its own lifetime, so replays remain valid even
    after the build-time locals are gone and the pool has been recycled and
    hammered with unrelated allocations between calls.
    """
    import gc

    shape = (96, 112)
    runner = make_ccl_2D(shape, "bke", output_mode, cuda_device, True)
    pool = cupy.get_default_memory_pool()
    gc.collect()
    pool.free_all_blocks()

    for seed in range(20):
        churn = cupy.random.RandomState(seed + 100).rand(200_000).astype(cupy.float32)
        del churn
        gc.collect()
        pool.free_all_blocks()

        img = _image(shape, density=0.5, seed=seed)
        if output_mode == "dense":
            ref_labels, ref_count = ccl(img.copy(), output_mode="dense")
            labels, count = runner(img)
            assert int(count) == int(ref_count)
            assert bool((labels == ref_labels).all())
        else:
            ref = ccl(img.copy(), output_mode="raw")
            assert bool((runner(img) == ref).all())


def test_factory_memoizes_per_argument_set(cuda_device: int) -> None:
    """Identical factory arguments return the same cached runner instance."""
    a = make_ccl_2D((128, 128), "bke", "dense", cuda_device, True)
    b = make_ccl_2D((128, 128), "bke", "dense", cuda_device, True)
    c = make_ccl_2D((128, 128), "bke", "dense", cuda_device, False)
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

"""
Regression lock for the odd-height x odd-width bottom-right corner.

When the input has both odd height and odd width, the bottom-right BKE
block is a 1x1 block whose deferred Q/S union flags are never stored.
That storage asymmetry is harmless: any neighbor blocks the corner could
bridge are already unioned through a block whose info byte is stored. An
exhaustive sweep found zero partition mismatches against scipy at full
8-connectivity. These tests lock that invariant: a future kernel change
that genuinely breaks the corner splits a component the corner must
bridge and fails here.
"""

from __future__ import annotations

import os

import _ccl_lib
import numpy as np
import pytest


if os.environ.get("BKECCL_REQUIRE_GPU", "") == "1":
    import bkeccl  # noqa: F401
else:
    bkeccl = pytest.importorskip("bkeccl")

pytestmark = pytest.mark.gpu

# Odd x odd sizes whose bottom-right block is the 1x1 corner. 3x3 is the
# smallest size exercising the exact code path; the rest add interior
# P/Q/S regions around the same corner, including non-square parities.
_ODD_ODD_SHAPES = [(3, 3), (5, 5), (7, 7), (5, 7), (7, 5), (9, 9), (11, 13)]


def _corner_bridge_image(height: int, width: int) -> np.ndarray:
    """
    Build the exact alleged-failure construction at a given odd/odd size.

    The bottom-right corner pixel is foreground; an S-arm runs along the
    last row and a Q-arm runs up the last column; the up-left diagonal of
    the corner and the cells that would give the two arms any incidental
    adjacency away from the corner are punched out. scipy at full
    8-connectivity sees a single component joined only through the
    corner, so a labeler that drops the corner union splits it.

    Parameters
    ----------
    height : int
        Image height (odd).
    width : int
        Image width (odd).

    Returns
    -------
    np.ndarray
        2D uint8 image holding one 8-connected component bridged at the
        bottom-right corner.
    """
    img = np.zeros((height, width), dtype=np.uint8)
    img[height - 1, : width - 1] = 1
    img[: height - 1, width - 1] = 1
    img[height - 1, width - 1] = 1
    img[height - 2, width - 2] = 0
    img[height - 2, width - 3] = 0
    img[height - 3, width - 2] = 0
    return img


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
def test_exhaustive_3x3_matches_scipy(cuda_device, algorithm) -> None:
    """
    Every one of the 512 3x3 images induces the scipy partition.

    3x3 is the smallest size whose bottom-right block is the odd/odd 1x1
    corner, and 512 images is exhaustive, so this leaves no sampling gap
    in the exact code path the storage asymmetry affects.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture; skips when no GPU is available.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    failures: list[str] = []
    for bits in range(512):
        image = np.array([(bits >> k) & 1 for k in range(9)], dtype=np.uint8).reshape(3, 3)
        produced = _ccl_lib.run_cc(image, algorithm=algorithm)
        diff = _ccl_lib.partition_diff(produced, _ccl_lib.scipy_label(image))
        if diff is not None:
            failures.append(f"bits={bits} image={image.tolist()}: {diff}")
    assert len(failures) == 0, f"{len(failures)}/512 mismatches ({algorithm}); first: {failures[:5]}"


@pytest.mark.parametrize("algorithm", ["bke_ic", "bke"])
@pytest.mark.parametrize("shape", _ODD_ODD_SHAPES, ids=[f"{h}x{w}" for h, w in _ODD_ODD_SHAPES])
def test_odd_corner_bridge_construction(cuda_device, shape, algorithm) -> None:
    """
    The corner-bridged construction stays a single component.

    The S-arm and Q-arm are disjoint except through the bottom-right
    odd/odd corner, so the correct labeling is exactly one component.

    Parameters
    ----------
    cuda_device : int
        CUDA device fixture; skips when no GPU is available.
    shape : tuple[int, int]
        Odd/odd image shape.
    algorithm : str
        ``"bke_ic"`` or ``"bke"``.
    """
    height, width = shape
    image = _corner_bridge_image(height, width)
    produced = _ccl_lib.run_cc(image, algorithm=algorithm)

    _ccl_lib.assert_same_partition(
        produced,
        _ccl_lib.scipy_label(image),
        context=f"corner-bridge {height}x{width} {algorithm}",
    )

    foreground = image != 0
    distinct = np.unique(produced[foreground])
    assert distinct.size == 1, (
        f"corner-bridge {height}x{width} {algorithm}: expected one component "
        f"bridged at the corner, got {distinct.size} ({distinct[:8].tolist()})"
    )

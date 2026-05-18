from __future__ import annotations

from importlib.metadata import (
    PackageNotFoundError,
    version,
)

import bkeccl._masks as masks
from bkeccl._base import ccl
from bkeccl.specialize import (
    make_ccl_2D,
    make_ccl_3D,
)


try:
    __version__ = version("bkeccl")
except PackageNotFoundError:  # Source tree without installed distribution metadata.
    __version__ = "0.0.0+unknown"

__all__ = ["ccl", "make_ccl_2D", "make_ccl_3D", "masks", "__version__"]

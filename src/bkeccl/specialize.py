"""
Shape-specialized 2D BKE runners for locked-down, hot-loop callers.

:func:`make_ccl_2D` returns a reusable callable that has every value
derivable from a *fixed* image shape baked in once: the launch grid, the
``int64`` kernel scalars, the resolved kernel handles, and all device
scratch (the ``int32`` label buffer and the dense-relabel ``present`` /
``scan`` buffers). Nothing in the per-call path allocates or recomputes
geometry, in contrast to :func:`bkeccl.ccl`, which re-derives the grid and
re-allocates scratch on every call.

Two tiers are provided through one factory:

- ``use_graph=False`` (Tier 1): baked derived values, resolved handles, and
  reused scratch. Still issues one host launch per kernel.
- ``use_graph=True`` (Tier 2): the five BKE kernels are captured into a
  CUDA graph once at build time and replayed with a single host dispatch.
  The input is copied into an owned buffer first (a captured graph bakes in
  device pointers), via a raw asynchronous device-to-device ``memcpy`` on
  the current stream. For ``output_mode="dense"`` the on-device renumbering
  runs eagerly after replay against preallocated scratch (it uses a
  CUB-backed scan whose internal allocation must stay outside capture).

The factory resolves the ``(algorithm, output_mode, use_graph)`` combination
once and returns a closure specialized to exactly that path: the per-call
function contains no configuration branches and reads its baked state from
captured locals rather than instance attributes.

This module trades safety for speed and is the deliberate counterpart to the
validated :func:`bkeccl.ccl` surface. The returned runner performs **no
input validation whatsoever** and assumes the caller upholds, on every call:

- ``input_data`` is a ``cupy.ndarray`` of dtype ``uint8`` (non-zero is
  foreground), C-contiguous, ``ndim == 2``, with exactly the ``shape`` the
  runner was built for, resident on the build device, and the current CUDA
  device is that build device.

The returned label buffer (and, for ``output_mode="dense"``, the 0-dim
``count``) is process-owned and reused: it is overwritten by the next call,
so consume or copy it before invoking the runner again. This is sound for a
synchronous serving ``execute`` path and unsuitable as a general API, which
is why it lives behind an explicit factory rather than in :func:`bkeccl.ccl`.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Literal

import cupy

from bkeccl.backend.twoD import algorithms as _alg
from bkeccl.backend.twoD import kernels


__all__ = ["make_ccl_2D"]

# A runner labels one image and returns either the sparse label map
# (``output_mode="raw"``) or ``(labels, count)`` (``output_mode="dense"``).
CclRunner = Callable[[cupy.ndarray], cupy.ndarray | tuple[cupy.ndarray, cupy.ndarray]]


@functools.cache
def make_ccl_2D(
    shape: tuple[int, int],
    algorithm: Literal["bke", "bke_ic"] = "bke",
    output_mode: Literal["dense", "raw"] = "dense",
    device: int | None = None,
    use_graph: bool = True,
) -> CclRunner:
    """
    Build a shape-specialized, reusable 2D BKE runner.

    The result is memoized for the process by argument identity, so repeated
    calls with the same arguments return the same runner (and, for
    ``use_graph=True``, reuse the one captured graph). The
    ``(algorithm, output_mode, use_graph)`` combination is resolved here, so
    the returned closure's per-call path has no configuration branches and no
    instance-attribute dispatch. Use this only when the caller can guarantee
    the runner contract described in the module docstring on every
    invocation; otherwise use :func:`bkeccl.ccl`.

    Parameters
    ----------
    shape : tuple[int, int]
        Fixed ``(H, W)`` image shape every call will supply.
    algorithm : {"bke", "bke_ic"}, optional
        BKE variant; ``"bke_ic"`` uses inline path compression. Default
        ``"bke"``.
    output_mode : {"dense", "raw"}, optional
        ``"raw"`` returns sparse root-raster ids; ``"dense"`` renumbers to
        ``1..N`` and also returns the 0-dim ``int32`` device count. Default
        ``"dense"``.
    device : int, optional
        CUDA device id to allocate on and run on. Default ``None`` resolves
        to the current device at build time.
    use_graph : bool, optional
        Tier selector. ``True`` (default) captures and replays the pipeline
        as a CUDA graph (one host dispatch per call). ``False`` issues one
        host launch per kernel against the baked state.

    Returns
    -------
    CclRunner
        A callable; invoke as ``runner(input_data)``.

    Raises
    ------
    ValueError
        If ``shape`` is not a 2-tuple of positive ints, or ``algorithm`` /
        ``output_mode`` is not a recognized literal.
    """
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"shape must be a 2-tuple of positive ints, got {shape!r}")
    if algorithm not in ("bke", "bke_ic"):
        raise ValueError(f"algorithm must be 'bke' or 'bke_ic', got {algorithm!r}")
    if output_mode not in ("dense", "raw"):
        raise ValueError(f"output_mode must be 'dense' or 'raw', got {output_mode!r}")

    resolved_device = cupy.cuda.Device().id if device is None else device
    dense = output_mode == "dense"

    with cupy.cuda.Device(resolved_device):
        out = cupy.empty(shape, dtype=cupy.int32)
        # Identical launch geometry to the fast path, derived once.
        grid, h, w = _alg._bke_grid(out)
        step = w
        threads = _alg._THREADS

        init_k = kernels.init_kernel()
        compress_k = kernels.compress_kernel() if algorithm == "bke" else kernels.compress_ic_kernel()
        reduction_k = kernels.reduction_kernel()
        final_k = kernels.final_kernel()

        n = out.size
        flat = out.reshape(-1)
        if dense:
            present = cupy.empty(n + 1, dtype=cupy.uint8)
            scan = cupy.empty(n + 1, dtype=cupy.int32)
            count = scan[n].reshape(())
            gather = _alg._gather_kernel()

        def _label(src: cupy.ndarray) -> None:
            init_k(grid, threads, (src, out, h, w, step, step))
            compress_k(grid, threads, (out, h, w, step))
            reduction_k(grid, threads, (out, h, w, step))
            compress_k(grid, threads, (out, h, w, step))
            final_k(grid, threads, (out, h, w, step))

        def _relabel() -> None:
            present.fill(0)
            present[flat] = 1
            present[0] = 0  # Background never consumes a dense id.
            cupy.cumsum(present, dtype=cupy.int32, out=scan)
            gather(out, scan, out)

        if use_graph:
            inp = cupy.empty(shape, dtype=cupy.uint8)
            dst_ptr = int(inp.data.ptr)
            nbytes = inp.nbytes
            memcpy_async = cupy.cuda.runtime.memcpyAsync
            d2d = cupy.cuda.runtime.memcpyDeviceToDevice
            get_stream = cupy.cuda.get_current_stream

            # Warm up (NVRTC JIT) off the capture path.
            inp.fill(0)
            _label(inp)
            if dense:
                _relabel()
            cupy.cuda.get_current_stream().synchronize()

            # Only the five BKE kernels are captured: they touch owned
            # buffers exclusively and perform no internal allocation, so the
            # exec graph stays valid across replays. The dense relabel is
            # deliberately left out of capture because cupy.cumsum allocates
            # CUB scratch internally; a captured node referencing freed
            # scratch corrupts memory on replay once the pool reuses it.
            capture_stream = cupy.cuda.Stream(non_blocking=True)
            with capture_stream:
                capture_stream.begin_capture()
                _label(inp)
                graph = capture_stream.end_capture()
            # A NULL graph means relaxed-mode capture was silently invalidated
            # (e.g. an in-capture sync); replaying it would corrupt memory.
            if graph is None:
                raise RuntimeError("CUDA graph capture was invalidated; cannot build a graph runner")
            graph.upload(capture_stream)

            # Every device address the exec graph baked in must stay alive at
            # that address for as long as the graph can replay: the captured
            # kernels write the owned ``inp``/``out`` buffers by raw pointer,
            # and cupy frees a buffer's device block (and destroys the capture
            # stream) when the Python object is GC'd. ``out`` is already held
            # by the closures, but ``inp`` is referenced only as the integer
            # ``dst_ptr``, so without an explicit reference it would be
            # collected and its block recycled under allocator churn, making
            # replay alias live memory. Bind both as a never-reassigned
            # keyword default so they live exactly as long as the returned
            # runner, at zero per-call cost and with no signature impact for
            # one-positional callers.
            _keepalive = (capture_stream, inp)
            if dense:

                def run_graph_dense(
                    input_data: cupy.ndarray, *, _keepalive: object = _keepalive
                ) -> tuple[cupy.ndarray, cupy.ndarray]:
                    stream = get_stream()
                    memcpy_async(dst_ptr, int(input_data.data.ptr), nbytes, d2d, stream.ptr)
                    graph.launch(stream)
                    _relabel()
                    return out, count

                return run_graph_dense

            def run_graph_raw(input_data: cupy.ndarray, *, _keepalive: object = _keepalive) -> cupy.ndarray:
                stream = get_stream()
                memcpy_async(dst_ptr, int(input_data.data.ptr), nbytes, d2d, stream.ptr)
                graph.launch(stream)
                return out

            return run_graph_raw

        if dense:

            def run_dense(input_data: cupy.ndarray) -> tuple[cupy.ndarray, cupy.ndarray]:
                _label(input_data)
                _relabel()
                return out, count

            return run_dense

        def run_raw(input_data: cupy.ndarray) -> cupy.ndarray:
            _label(input_data)
            return out

        return run_raw

"""Pin Warp before an entrypoint imports EmbodiChain or DexSim."""

from __future__ import annotations

import os


SIM_GPU_ENV = "ROBOSYN_SIM_GPU_ID"


def pin_warp_from_env() -> None:
    """Make the configured physical CUDA device current for Warp imports.

    DexSim imports ``dexsim.hpc`` at module import time; that module loads
    internal Warp kernels on Warp's current device. The simulator's physical
    GPU must therefore be selected before importing DexSim, not later when its
    world configuration is constructed.
    """
    value = os.environ.get(SIM_GPU_ENV)
    if value is None:
        return

    gpu_id = int(value)
    if gpu_id < 0:
        raise ValueError(f"{SIM_GPU_ENV} must be non-negative, got {value!r}")

    import warp as wp

    # Runtime.__init__ prints a device greeting by reading total_memory for
    # each CUDA Device. That Python property calls Warp's ctypes
    # wp_cuda_device_get_memory_info binding, which temporarily retains the
    # queried CUDA primary context. With DexSim's physical IDs unmasked, the
    # default cuda:0 query opens the prohibited GPU0 context. The greeting is
    # diagnostics only, so suppress it before initialization rather than
    # changing Warp's Device memory-reporting semantics globally.
    wp.config.quiet = True
    wp.init()
    wp.set_device(f"cuda:{gpu_id}")

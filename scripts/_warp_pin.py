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

    wp.init()
    wp.set_device(f"cuda:{gpu_id}")

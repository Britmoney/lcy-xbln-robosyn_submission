"""Regression for Warp startup before DexSim imports it."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace


PIN_MODULE = Path(__file__).resolve().parents[3] / "scripts" / "_warp_pin.py"


def _load_pin_module():
    spec = importlib.util.spec_from_file_location("test_warp_pin_module", PIN_MODULE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    calls: list[tuple[str, object]] = []
    fake_warp = SimpleNamespace(config=SimpleNamespace(quiet=False))

    def init() -> None:
        # `quiet` must be set before Runtime.__init__, where Warp otherwise
        # calls Device.total_memory through its native ctypes binding.
        calls.append(("init", fake_warp.config.quiet))

    fake_warp.init = init
    fake_warp.set_device = lambda device: calls.append(("set_device", device))

    prior_warp = sys.modules.get("warp")
    prior_gpu = os.environ.get("ROBOSYN_SIM_GPU_ID")
    try:
        sys.modules["warp"] = fake_warp
        os.environ["ROBOSYN_SIM_GPU_ID"] = "4"
        _load_pin_module().pin_warp_from_env()
        assert calls == [("init", True), ("set_device", "cuda:4")]
    finally:
        if prior_warp is None:
            sys.modules.pop("warp", None)
        else:
            sys.modules["warp"] = prior_warp
        if prior_gpu is None:
            os.environ.pop("ROBOSYN_SIM_GPU_ID", None)
        else:
            os.environ["ROBOSYN_SIM_GPU_ID"] = prior_gpu


if __name__ == "__main__":
    main()
    print("Warp pin suppresses init memory greeting before selecting SIM GPU: PASS")

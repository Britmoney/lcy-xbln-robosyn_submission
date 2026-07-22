"""Standalone contract checks for PI0.5 checkpoint asset resolution."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from pi_model import (
    EMBODICHAIN_INFERENCE_KEYS,
    make_embodichain_inference_payload,
    resolve_checkpoint_assets,
    resolve_policy_gpu_sharding,
)


def _make_asset(checkpoint_dir: Path, asset_id: str) -> None:
    asset_dir = checkpoint_dir / "assets" / asset_id
    asset_dir.mkdir(parents=True)
    (asset_dir / "norm_stats.json").write_text("{}")


def _expect_error(exception_type: type[Exception], message: str, callback) -> None:
    try:
        callback()
    except exception_type as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"Expected {exception_type.__name__}")


def _check_policy_gpu_env_contract() -> None:
    previous = os.environ.pop("ROBOSYN_POLICY_GPU", None)
    try:
        assert resolve_policy_gpu_sharding() is None
        os.environ["ROBOSYN_POLICY_GPU"] = "not-a-gpu"
        _expect_error(ValueError, "must be an integer physical GPU ID", resolve_policy_gpu_sharding)
    finally:
        if previous is None:
            os.environ.pop("ROBOSYN_POLICY_GPU", None)
        else:
            os.environ["ROBOSYN_POLICY_GPU"] = previous


def _check_native_inference_payload() -> None:
    # Keep this list synchronized with EmbodiChainInputs in
    # src/openpi/policies/libero_policy.py, which indexes these raw keys during
    # inference after the training-only RepackTransform has been skipped.
    expected_keys = {
        "observation/image",
        "observation/left_wrist_image",
        "observation/right_wrist_image",
        "observation/state",
        "prompt",
    }
    assert EMBODICHAIN_INFERENCE_KEYS == expected_keys

    front = np.full((480, 640, 3), 11, dtype=np.uint8)
    right = np.full((480, 640, 3), 22, dtype=np.uint8)
    left = np.full((480, 640, 3), 33, dtype=np.uint8)
    payload = make_embodichain_inference_payload(
        [front, right, left],
        np.arange(14, dtype=np.float64),
        "Click the bell",
    )

    assert set(payload) == expected_keys
    for key in (
        "observation/image",
        "observation/left_wrist_image",
        "observation/right_wrist_image",
    ):
        assert payload[key].shape == (480, 640, 3)
        assert payload[key].dtype == np.uint8
    assert payload["observation/image"][0, 0, 0] == 11
    assert payload["observation/left_wrist_image"][0, 0, 0] == 33
    assert payload["observation/right_wrist_image"][0, 0, 0] == 22
    assert payload["observation/state"].shape == (14,)
    assert payload["observation/state"].dtype == np.float32
    assert payload["prompt"] == "Click the bell"


def main() -> None:
    _check_policy_gpu_env_contract()
    _check_native_inference_payload()
    _expect_error(ValueError, "checkpoint_path", lambda: resolve_checkpoint_assets(None))

    with tempfile.TemporaryDirectory() as temp_dir:
        checkpoint_dir = Path(temp_dir) / "one"
        _make_asset(checkpoint_dir, "only_asset")
        assert resolve_checkpoint_assets(checkpoint_dir) == (checkpoint_dir.resolve(), "only_asset")

    with tempfile.TemporaryDirectory() as temp_dir:
        checkpoint_dir = Path(temp_dir) / "empty"
        (checkpoint_dir / "assets").mkdir(parents=True)
        _expect_error(ValueError, "available directories: []", lambda: resolve_checkpoint_assets(checkpoint_dir))

    with tempfile.TemporaryDirectory() as temp_dir:
        checkpoint_dir = Path(temp_dir) / "ambiguous"
        _make_asset(checkpoint_dir, "a")
        _make_asset(checkpoint_dir, "b")
        _expect_error(
            ValueError,
            "available directories: ['a', 'b']",
            lambda: resolve_checkpoint_assets(checkpoint_dir),
        )
        assert resolve_checkpoint_assets(checkpoint_dir, "a") == (checkpoint_dir.resolve(), "a")


if __name__ == "__main__":
    main()
    print("adapter native inference payload and checkpoint asset resolution: PASS")

"""PI0.5 policy wrapper used by the RoboSynChallenge adapter."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np


# EmbodiChainInputs in src/openpi/policies/libero_policy.py indexes these keys
# directly during policy inference; the training-only RepackTransform is skipped.
EMBODICHAIN_INFERENCE_KEYS = frozenset(
    {
        "observation/image",
        "observation/left_wrist_image",
        "observation/right_wrist_image",
        "observation/state",
        "prompt",
    }
)


def _as_uint8_hwc_image(image: np.ndarray) -> np.ndarray:
    """Preserve raw camera pixels in the HWC uint8 format used at inference."""
    image_array = np.asarray(image)
    if image_array.ndim != 3 or image_array.shape[-1] != 3:
        raise ValueError(f"PI0.5 images must be HWC RGB arrays, got shape {image_array.shape}")
    if np.issubdtype(image_array.dtype, np.floating):
        image_array = 255 * image_array
    return image_array.astype(np.uint8, copy=False)


def make_embodichain_inference_payload(
    img_arr: list[np.ndarray], state: np.ndarray, prompt: str | None
) -> dict[str, np.ndarray | str | None]:
    """Build the raw input consumed by ``EmbodiChainInputs`` at inference.

    Camera images stay at their environment resolution (480x640 in the validated
    DexSim path); the model's ``ResizeImages(224, 224)`` transform resizes them.
    """
    if len(img_arr) != 3:
        raise ValueError(f"PI0.5 requires exactly three camera images, got {len(img_arr)}")
    img_front, img_right, img_left = img_arr
    state_array = np.asarray(state, dtype=np.float32).reshape(-1)
    if state_array.shape != (14,):
        raise ValueError(f"PI0.5 requires a 14-D robot state, got shape {state_array.shape}")
    return {
        "observation/image": _as_uint8_hwc_image(img_front),
        "observation/left_wrist_image": _as_uint8_hwc_image(img_left),
        "observation/right_wrist_image": _as_uint8_hwc_image(img_right),
        "observation/state": state_array,
        "prompt": prompt,
    }


def resolve_policy_gpu_sharding() -> object | None:
    """Select the one physical JAX GPU designated by the evaluation launcher.

    ``restore_params`` otherwise creates a replicated mesh over ``jax.devices()``,
    which places a full checkpoint copy on every visible GPU. DexSim needs all
    devices visible so it can use the same physical ordinal for CUDA and Vulkan;
    this explicit sharding pin avoids a conflicting CUDA-visible-device mask.
    """
    raw_gpu_id = os.environ.get("ROBOSYN_POLICY_GPU")
    if raw_gpu_id is None:
        return None
    try:
        gpu_id = int(raw_gpu_id)
    except ValueError as error:
        raise ValueError(f"ROBOSYN_POLICY_GPU must be an integer physical GPU ID, got {raw_gpu_id!r}") from error

    import jax

    matching_devices = [device for device in jax.devices("gpu") if device.id == gpu_id]
    if len(matching_devices) != 1:
        available_ids = [device.id for device in jax.devices("gpu")]
        raise ValueError(
            f"ROBOSYN_POLICY_GPU={gpu_id} is not a unique visible JAX GPU; available physical IDs: {available_ids}"
        )
    return jax.sharding.SingleDeviceSharding(matching_devices[0])


def resolve_checkpoint_assets(
    checkpoint_path: str | Path | None,
    checkpoint_asset_id: str | None = None,
) -> tuple[Path, str]:
    """Resolve the checkpoint and its validated normalization-stat asset ID.

    A checkpoint must provide its normalization statistics under
    ``assets/<asset_id>/norm_stats.json``. When no asset ID is supplied, the
    checkpoint must contain exactly one asset directory so evaluation cannot
    accidentally select an unrelated dataset's normalization statistics.
    """
    if checkpoint_path is None or not str(checkpoint_path).strip():
        raise ValueError("checkpoint_path is required and cannot be empty")

    checkpoint_dir = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"PI0.5 checkpoint directory not found: {checkpoint_dir}")

    assets_dir = checkpoint_dir / "assets"
    asset_dirs = (
        sorted(path.name for path in assets_dir.iterdir() if path.is_dir())
        if assets_dir.is_dir()
        else []
    )
    requested_asset_id = str(checkpoint_asset_id).strip() if checkpoint_asset_id is not None else ""

    if requested_asset_id:
        asset_id = requested_asset_id
        if asset_id not in asset_dirs:
            raise FileNotFoundError(
                f"Checkpoint asset '{asset_id}' was requested under {assets_dir}; "
                f"available directories: {asset_dirs}"
            )
    elif len(asset_dirs) == 1:
        asset_id = asset_dirs[0]
    else:
        raise ValueError(
            f"Expected exactly one checkpoint asset directory under {assets_dir} when checkpoint_asset_id "
            f"is not provided; available directories: {asset_dirs}"
        )

    norm_stats_path = assets_dir / asset_id / "norm_stats.json"
    if not norm_stats_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint norm stats are required at {norm_stats_path}; "
            f"available directories under {assets_dir}: {asset_dirs}"
        )

    return checkpoint_dir, asset_id


class PI0:
    def __init__(
        self,
        train_config_name: str,
        model_name: str,
        checkpoint_id: int,
        pi0_step: int,
        *,
        checkpoint_path: str,
        checkpoint_asset_id: str | None = None,
        pytorch_device: str = "cuda",
        policy_server_port: int | None = None,
    ) -> None:
        self.train_config_name = train_config_name
        self.model_name = model_name
        self.checkpoint_id = checkpoint_id
        self.pi0_step = pi0_step

        checkpoint_dir, asset_id = resolve_checkpoint_assets(checkpoint_path, checkpoint_asset_id)
        self.checkpoint_asset_id = asset_id

        if policy_server_port is not None:
            # The evaluator process has DexSim's unmasked physical CUDA/Vulkan
            # context. Keep JAX isolated in a separately masked policy server.
            from openpi_client.websocket_client_policy import WebsocketClientPolicy

            self.policy = WebsocketClientPolicy(host="127.0.0.1", port=policy_server_port)
            print(f"Connected to PI0.5 policy server on port {policy_server_port}")
        else:
            # Keep this module importable for checkpoint-layout validation without
            # importing the JAX/OpenPI model stack.
            from openpi.policies import policy_config as _policy_config
            from openpi.training import config as _config

            config = _config.get_config(self.train_config_name)
            config = dataclasses.replace(
                config,
                data=dataclasses.replace(
                    config.data,
                    assets=dataclasses.replace(config.data.assets, asset_id=asset_id),
                ),
            )
            self.policy = _policy_config.create_trained_policy(
                config,
                checkpoint_dir,
                pytorch_device=pytorch_device,
                sharding=resolve_policy_gpu_sharding(),
            )
            print(f"Loaded PI0.5 checkpoint: {checkpoint_dir} (norm-stat asset: {asset_id})")

        self.img_size = (224, 224)
        self.observation_window: dict | None = None
        self.instruction: str | None = None

    def set_img_size(self, img_size: tuple[int, int]) -> None:
        self.img_size = img_size

    def set_language(self, instruction: str | None) -> None:
        self.instruction = instruction

    def update_observation_window(self, img_arr: list[np.ndarray], state: np.ndarray) -> None:
        self.observation_window = make_embodichain_inference_payload(
            img_arr,
            state,
            self.instruction,
        )

    def get_action(self) -> np.ndarray:
        if self.observation_window is None:
            raise RuntimeError("update_observation_window must be called before get_action")
        actions = np.asarray(self.policy.infer(self.observation_window)["actions"])
        if actions.ndim != 2 or actions.shape[0] == 0:
            raise ValueError(f"PI0.5 returned invalid action chunk shape: {actions.shape}")
        return actions

    def reset_obsrvationwindows(self) -> None:
        # Keep the misspelled public method for compatibility with the existing adapter.
        self.instruction = None
        self.observation_window = None

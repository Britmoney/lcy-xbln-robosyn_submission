"""PI0.5 policy wrapper used by the RoboSynChallenge adapter."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np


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
    ) -> None:
        self.train_config_name = train_config_name
        self.model_name = model_name
        self.checkpoint_id = checkpoint_id
        self.pi0_step = pi0_step

        checkpoint_dir, asset_id = resolve_checkpoint_assets(checkpoint_path, checkpoint_asset_id)
        self.checkpoint_asset_id = asset_id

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
        img_front, img_right, img_left = img_arr
        self.observation_window = {
            "state": np.asarray(state),
            "images": {
                "cam_high": np.transpose(img_front, (2, 0, 1)),
                "cam_left_wrist": np.transpose(img_left, (2, 0, 1)),
                "cam_right_wrist": np.transpose(img_right, (2, 0, 1)),
            },
            "prompt": self.instruction,
        }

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

"""PI0.5 adapter for the RoboSynChallenge unified evaluator."""

from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np
import torch

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)
if parent_directory not in sys.path:
    sys.path.insert(0, parent_directory)

from pi_model import PI0


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _as_done(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(value.any().item())
    if isinstance(value, np.ndarray):
        return bool(value.any())
    return bool(value)


def _format_env_action(action: np.ndarray, env: Any) -> torch.Tensor:
    """Validate and convert one policy action to the environment tensor."""
    action_array = np.asarray(action, dtype=np.float32).reshape(-1)
    env_action_dim = int(np.prod(env.unwrapped.single_action_space.shape))
    if action_array.shape[0] != env_action_dim:
        raise ValueError(
            f"Policy action has dim {action_array.shape[0]}, but env expects exactly {env_action_dim}. "
            "Refusing to silently truncate an embodiment/schema mismatch."
        )

    # EmbodiChain's runtime environment is CPU-owned; it transfers actions to
    # native simulation internally. Do not materialize an incidental cuda:0
    # tensor when a physical DexSim GPU is selected elsewhere.
    action_tensor = torch.as_tensor(action_array, dtype=torch.float32, device="cpu")
    return action_tensor.unsqueeze(0)


def encode_obs(obs: dict[str, Any]) -> tuple[list[np.ndarray], np.ndarray]:
    """Convert an EmbodiChain observation to the three-view PI0.5 input."""
    img_front = _to_numpy(obs["sensor"]["cam_high"]["color"])[0, ..., :3]
    img_left = _to_numpy(obs["sensor"]["cam_left_wrist"]["color"])[0, ..., :3]
    img_right = _to_numpy(obs["sensor"]["cam_right_wrist"]["color"])[0, ..., :3]
    state = _to_numpy(obs["robot"]["qpos"])[0]
    return [img_front, img_right, img_left], state


def get_model(usr_args: dict[str, Any]) -> PI0:
    """Create a PI0.5 wrapper from the deploy configuration."""
    train_config_name = usr_args.get("train_config_name")
    model_name = usr_args.get("model_name")
    checkpoint_id = int(usr_args.get("checkpoint_id", 30000))
    pi0_step = int(usr_args.get("pi0_step", 10))
    pytorch_device = str(usr_args.get("pytorch_device", "cuda"))
    checkpoint_path = usr_args.get("checkpoint_path")
    checkpoint_asset_id = usr_args.get("checkpoint_asset_id")
    policy_server_port = usr_args.get("policy_server_port")

    if not train_config_name or not model_name:
        raise ValueError("train_config_name and model_name are required")
    if checkpoint_path is None or not str(checkpoint_path).strip():
        raise ValueError("checkpoint_path is required in usr_args and cannot be empty")
    if pi0_step <= 0:
        raise ValueError(f"pi0_step must be positive, got {pi0_step}")

    return PI0(
        train_config_name=str(train_config_name),
        model_name=str(model_name),
        checkpoint_id=checkpoint_id,
        pi0_step=pi0_step,
        checkpoint_path=str(checkpoint_path),
        checkpoint_asset_id=str(checkpoint_asset_id) if checkpoint_asset_id is not None else None,
        pytorch_device=pytorch_device,
        policy_server_port=int(policy_server_port) if policy_server_port is not None else None,
    )


def eval(env: Any, model: PI0, obs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Infer one action chunk and execute at most ``model.pi0_step`` actions."""
    if not getattr(model, "_logged_env_action_device", False):
        print(f"PI0.5 action tensors use CPU; env.unwrapped.device={env.unwrapped.device}")
        model._logged_env_action_device = True
    if model.observation_window is None:
        model.set_language(getattr(env, "_current_instruction", None))

    img_arr, state = encode_obs(obs)
    model.update_observation_window(img_arr, state)

    actions = model.get_action()
    execute_count = min(model.pi0_step, actions.shape[0])
    if execute_count <= 0:
        raise ValueError("PI0.5 returned an empty action chunk")

    final_obs = obs
    info: dict[str, Any] = {}
    timed_out = False
    for action in actions[:execute_count]:
        action_tensor = _format_env_action(action, env)
        final_obs, _reward, terminated, truncated, info = env.step(action_tensor)
        timed_out = _as_done(truncated)
        if _as_done(terminated) or timed_out:
            break

        img_arr, state = encode_obs(final_obs)
        model.update_observation_window(img_arr, state)

    return final_obs, info, timed_out


def reset_model(model: PI0) -> None:
    model.reset_obsrvationwindows()

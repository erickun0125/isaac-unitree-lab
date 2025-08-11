# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0  
import torch


def check_touch_success(env, threshold: float = 0.01, warmup_steps: int = 10):
    """Success if the red block moved more than `threshold` from its per-episode initial position.

    - Baseline is set to the object's position during the first `warmup_steps` of each episode.
    - During the warm-up window, success is always False to avoid immediate resets after randomization.
    """
    try:
        object_pos = env.scene["object"].data.root_pos_w  # (num_envs, 3)
        num_envs = env.num_envs
        device = env.device

        # Initialize per-episode baseline if missing or wrong shape
        if not hasattr(env, "_touch_init_object_pos") or env._touch_init_object_pos.shape[0] != num_envs:
            env._touch_init_object_pos = object_pos.clone()
            return torch.zeros(num_envs, dtype=torch.bool, device=device)

        # Read episode progress; if unavailable, treat as warm-up on first call only
        warmup_mask = None
        try:
            prog = env.episode_length_buf  # (num_envs,)
            warmup_mask = (prog <= warmup_steps)
            if warmup_mask.any():
                # Update baseline during warm-up to reflect randomized start
                env._touch_init_object_pos[warmup_mask] = object_pos[warmup_mask]
        except Exception:
            # If progress buffer unavailable, assume warm-up on first invocation and set baseline
            if torch.all(env._touch_init_object_pos == object_pos):
                return torch.zeros(num_envs, dtype=torch.bool, device=device)

        # Compute movement since baseline
        moved = torch.norm(object_pos - env._touch_init_object_pos, dim=-1)
        touched = moved > threshold
        # Suppress success during warm-up window
        if warmup_mask is not None:
            touched = torch.where(warmup_mask, torch.zeros_like(touched), touched)
        return touched
    except Exception as e:
        print(f"[WARNING] Failed to check touch success by episode motion: {e}")
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def check_object_fallen(env):
    """Check if the red block has fallen too low (z < -0.1)"""
    try:
        object_pos = env.scene["object"].data.root_pos_w
        fallen = object_pos[:, 2] < -0.1
        return fallen
    except Exception as e:
        print(f"[WARNING] Failed to check object fallen: {e}")
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def time_limit(env, max_steps: int = 200):
    """Terminate episode when per-env step count reaches max_steps."""
    try:
        prog = env.episode_length_buf
        return prog >= max_steps
    except Exception:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

__all__ = [
    "check_touch_success",
    "check_object_fallen",
    "time_limit",
] 
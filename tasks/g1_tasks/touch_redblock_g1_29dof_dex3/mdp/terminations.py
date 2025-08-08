# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0  
import torch
from isaaclab.managers import SceneEntityCfg

def check_touch_success(env):
    """Check if the robot's end effector has touched the red block (using middle finger link to match IK)."""
    try:
        # Get robot end effector position
        robot_entity_cfg = SceneEntityCfg(
            "robot", 
            joint_names=[".*"],
            body_names=["right_hand_middle_1_link"]  # End effector body name (consistent with IK)
        )
        robot_entity_cfg.resolve(env.scene)
        robot = env.scene["robot"]
        
        # Get end effector position in world frame
        ee_pose_w = robot.data.body_pose_w[:, robot_entity_cfg.body_ids[0]]
        ee_pos_w = ee_pose_w[:, 0:3]  # Extract position only
        
        # Get red block position
        object_pos = env.scene["object"].data.root_pos_w
        
        # Calculate distance between end effector and object
        distance = torch.norm(ee_pos_w - object_pos, dim=-1)
        print(f"Dist_terminate: {distance}")
        # Define touch threshold (1cm)
        touch_threshold = 0.09
        
        # Check if end effector is close enough to the object
        touched = distance < touch_threshold
        
        return touched
        
    except Exception as e:
        print(f"[WARNING] Failed to check touch success: {e}")
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

def check_object_fallen(env):
    """Check if the red block has fallen too low (z < -0.1)"""
    try:
        # Get red block position
        object_pos = env.scene["object"].data.root_pos_w
        
        # Check if z position is below threshold
        fallen = object_pos[:, 2] < -0.1  # z < -0.1
        
        return fallen
        
    except Exception as e:
        print(f"[WARNING] Failed to check object fallen: {e}")
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

def time_limit(env, max_steps: int = 200):
    """Terminate episode when per-env step count reaches max_steps."""
    try:
        prog = env.episode_length_buf  # (num_envs,)
        return prog >= max_steps
    except Exception:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

__all__ = [
    "check_touch_success",
    "check_object_fallen",
    "time_limit",
] 
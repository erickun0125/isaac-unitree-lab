# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
from action_provider.action_base import ActionProvider
from typing import Optional
import torch
from typing import Callable
import numpy as np


def create_trajectory_generator():
    """Create trajectory generator"""
    def trajectory_generator(env, step_count):
        """Generate dynamic dual-arm trajectory - waving motion"""
        all_joint_names = env.scene["robot"].data.joint_names
        full_action = torch.zeros(len(all_joint_names), device=env.device)
        
        # Get simulation time
        current_time = env.sim.current_time
        
        # Motion parameters
        period = 3.0  # 3 second period
        amplitude = 0.8  # Increase amplitude to 0.8 radians (about 45 degrees)
        
        # Calculate time-dependent motion
        t = torch.tensor(current_time, device=env.device)
        
        # Define arm joint mapping
        arm_joint_mapping = {
            "left_shoulder_pitch_joint": 0,
            "left_shoulder_roll_joint": 1, 
            "left_shoulder_yaw_joint": 2,
            "left_elbow_joint": 3,
            "left_wrist_roll_joint": 4,
            "left_wrist_pitch_joint": 5,
            "left_wrist_yaw_joint": 6,
            "right_shoulder_pitch_joint": 7,
            "right_shoulder_roll_joint": 8,
            "right_shoulder_yaw_joint": 9,
            "right_elbow_joint": 10,
            "right_wrist_roll_joint": 11,
            "right_wrist_pitch_joint": 12,
            "right_wrist_yaw_joint": 13
        }
        
        # Generate dynamic angles
        sin_wave = amplitude * torch.sin(2 * torch.pi * t / period)
        cos_wave = amplitude * torch.cos(2 * torch.pi * t / period)
        
        # Left arm waving motion
        left_angles = [
            0.5 + sin_wave,     # left_shoulder_pitch_joint - forward/backward swing
            0.8 + cos_wave,     # left_shoulder_roll_joint - up/down wave
            0.3 * sin_wave,     # left_shoulder_yaw_joint - slight rotation
            1.0 + 0.5 * cos_wave, # left_elbow_joint - elbow bend
            0.0,                # left_wrist_roll_joint
            0.2 * sin_wave,     # left_wrist_pitch_joint - wrist swing
            0.0,                # left_wrist_yaw_joint
        ]
        
        # Right arm waving motion in opposite direction
        right_angles = [
            0.5 - sin_wave,     # right_shoulder_pitch_joint - opposite direction
            0.8 - cos_wave,     # right_shoulder_roll_joint - opposite direction
            -0.3 * sin_wave,    # right_shoulder_yaw_joint - opposite rotation
            1.0 + 0.5 * sin_wave, # right_elbow_joint - different phase
            0.0,                # right_wrist_roll_joint
            -0.2 * sin_wave,    # right_wrist_pitch_joint - opposite swing
            0.0,                # right_wrist_yaw_joint
        ]
        
        # Combine left and right arm angles
        target_angles = left_angles + right_angles
        
        # Fill joint angles
        for i, name in enumerate(all_joint_names):
            if name in arm_joint_mapping:
                idx = arm_joint_mapping[name]
                if idx < len(target_angles):
                    full_action[i] = target_angles[idx]
        
        return full_action.unsqueeze(0)
    
    return trajectory_generator


def create_trajectory_generator2():
    """Create trajectory generator for right arm only motion"""
    def trajectory_generator(env, step_count):
        """Generate trajectory with left arm stationary and only right arm moving"""
        all_joint_names = env.scene["robot"].data.joint_names
        full_action = torch.zeros(len(all_joint_names), device=env.device)
        
        # Get simulation time
        current_time = env.sim.current_time
        
        # Motion parameters
        period = 2.0  # 2 second period for faster motion
        amplitude = 0.6  # Amplitude of 0.6 radians (about 34 degrees)
        
        # Calculate time-dependent motion
        t = torch.tensor(current_time, device=env.device)
        
        # Define arm joint mapping
        arm_joint_mapping = {
            "left_shoulder_pitch_joint": 0,
            "left_shoulder_roll_joint": 1, 
            "left_shoulder_roll_joint": 2,
            "left_elbow_joint": 3,
            "left_wrist_roll_joint": 4,
            "left_wrist_pitch_joint": 5,
            "left_wrist_yaw_joint": 6,
            "right_shoulder_pitch_joint": 7,
            "right_shoulder_roll_joint": 8,
            "right_shoulder_yaw_joint": 9,
            "right_elbow_joint": 10,
            "right_wrist_roll_joint": 11,
            "right_wrist_pitch_joint": 12,
            "right_wrist_yaw_joint": 13
        }
        
        # Generate dynamic angles for right arm only
        sin_wave = amplitude * torch.sin(2 * torch.pi * t / period)
        cos_wave = amplitude * torch.cos(2 * torch.pi * t / period)
        
        # Left arm - keep stationary (neutral position)
        left_angles = [
            0.3,                # left_shoulder_pitch_joint - neutral position
            0.0,                # left_shoulder_roll_joint - neutral position
            0.0,                # left_shoulder_yaw_joint - neutral position
            0.8,                # left_elbow_joint - slight bend
            0.0,                # left_wrist_roll_joint - neutral position
            0.0,                # left_wrist_pitch_joint - neutral position
            0.0,                # left_wrist_yaw_joint - neutral position
        ]
        
        # Right arm - dynamic motion
        right_angles = [
            0.3 + sin_wave,     # right_shoulder_pitch_joint - forward/backward swing
            0.0 + cos_wave,     # right_shoulder_roll_joint - up/down wave
            0.0 + 0.2 * sin_wave, # right_shoulder_yaw_joint - slight rotation
            0.8 + 0.3 * cos_wave, # right_elbow_joint - elbow bend
            0.0,                # right_wrist_roll_joint - neutral position
            0.0 + 0.1 * sin_wave, # right_wrist_pitch_joint - slight wrist swing
            0.0,                # right_wrist_yaw_joint - neutral position
        ]
        
        # Combine left and right arm angles
        target_angles = left_angles + right_angles
        
        # Fill joint angles
        for i, name in enumerate(all_joint_names):
            if name in arm_joint_mapping:
                idx = arm_joint_mapping[name]
                if idx < len(target_angles):
                    full_action[i] = target_angles[idx]
        
        return full_action.unsqueeze(0)
    
    return trajectory_generator








class TrajectoryActionProvider(ActionProvider):
    """Action provider based on trajectory generation"""
    
    def __init__(self, trajectory_generator: Callable):
        super().__init__("TrajectoryActionProvider")
        self.trajectory_generator = trajectory_generator
        self.step_count = 0
    
    def get_action(self, env) -> Optional[torch.Tensor]:
        """Get action from trajectory generator"""
        try:
            action = self.trajectory_generator(env, self.step_count)
            self.step_count += 1
            return action
        except Exception as e:
            print(f"[{self.name}] Failed to get trajectory action: {e}")
            return None
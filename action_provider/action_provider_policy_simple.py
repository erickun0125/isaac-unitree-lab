# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
import torch
import numpy as np
from typing import Optional
from action_provider.action_base import ActionProvider


class SimplePolicyActionProvider(ActionProvider):
    """Simplified policy action provider for testing without GR00T dependencies"""
    
    def __init__(self, checkpoint_path: str = None, device: str = "cuda"):
        super().__init__("SimplePolicyActionProvider")
        self.checkpoint_path = checkpoint_path or "dummy_policy"
        self.device = device
        self.step_count = 0
        
        print(f"[{self.name}] Initialized simple policy (dummy) from {self.checkpoint_path}")
        
        # Setup joint mapping for Unitree G1 with Dex3
        self._setup_joint_mapping()
        
    def _setup_joint_mapping(self):
        """Setup joint mapping from policy action to Unitree G1 simulation"""
        # Simulation joint names for G1 with Dex3
        self.sim_joint_groups = {
            "left_leg": [
                "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
                "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint"
            ],
            "right_leg": [
                "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
                "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint"
            ],
            "waist": [
                "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"
            ],
            "left_arm": [
                "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
                "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"
            ],
            "left_hand": [
                "left_hand_thumb_0_joint", "left_hand_thumb_1_joint", "left_hand_thumb_2_joint",
                "left_hand_middle_0_joint", "left_hand_middle_1_joint",
                "left_hand_index_0_joint", "left_hand_index_1_joint"
            ],
            "right_arm": [
                "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
                "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"
            ],
            "right_hand": [
                "right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
                "right_hand_middle_0_joint", "right_hand_middle_1_joint",
                "right_hand_index_0_joint", "right_hand_index_1_joint"
            ]
        }
    
    def _generate_dummy_action(self, env) -> torch.Tensor:
        """Generate dummy actions for testing purposes"""
        all_joint_names = env.scene["robot"].data.joint_names
        joint_to_index = {name: i for i, name in enumerate(all_joint_names)}
        
        # Initialize full action tensor
        full_action = torch.zeros(len(all_joint_names), device=env.device)
        
        # Generate simple sine wave motions for arms only
        time_factor = self.step_count * 0.01
        arm_amplitude = 0.3
        
        # Left arm motion
        for i, joint_name in enumerate(self.sim_joint_groups["left_arm"]):
            if joint_name in joint_to_index:
                sim_idx = joint_to_index[joint_name]
                # Create different phase for each joint
                phase = i * 0.5
                full_action[sim_idx] = arm_amplitude * np.sin(time_factor + phase)
        
        # Right arm motion (opposite phase)
        for i, joint_name in enumerate(self.sim_joint_groups["right_arm"]):
            if joint_name in joint_to_index:
                sim_idx = joint_to_index[joint_name]
                # Create different phase for each joint (opposite to left)
                phase = i * 0.5 + np.pi
                full_action[sim_idx] = arm_amplitude * np.sin(time_factor + phase)
        
        # Simple hand closing/opening motion
        hand_amplitude = 0.2
        hand_motion = hand_amplitude * (np.sin(time_factor * 0.5) + 1) / 2  # 0 to hand_amplitude
        
        for joint_name in self.sim_joint_groups["left_hand"]:
            if joint_name in joint_to_index:
                sim_idx = joint_to_index[joint_name]
                full_action[sim_idx] = hand_motion
                
        for joint_name in self.sim_joint_groups["right_hand"]:
            if joint_name in joint_to_index:
                sim_idx = joint_to_index[joint_name]
                full_action[sim_idx] = hand_motion
        print(f"[{self.name}] Generated dummy action at step {self.step_count}")
        print(f"Action: {full_action.cpu().numpy()}")
        self.step_count += 1   
        return full_action.unsqueeze(0)
    
    def get_action(self, env) -> Optional[torch.Tensor]:
        """Get dummy action for testing"""
        try:
            self.step_count += 1
            
            # Generate dummy action
            action = self._generate_dummy_action(env)
            
            # Print status every 100 steps
            if self.step_count % 100 == 0:
                print(f"[{self.name}] Step {self.step_count}: Generated dummy action")
            
            return action
            
        except Exception as e:
            print(f"[{self.name}] Get policy action failed: {e}")
            return None
    
    def cleanup(self):
        """Clean up resources"""
        print(f"[{self.name}] Simple policy cleanup completed")


# Legacy class for backward compatibility
class PolicyActionProvider(SimplePolicyActionProvider):
    """Legacy PolicyActionProvider - redirects to SimplePolicyActionProvider"""
    
    def __init__(self, policy_model=None, observation_processor=None, checkpoint_path=None, device="cuda"):
        # Ignore legacy parameters and use Simple implementation
        super().__init__(checkpoint_path=checkpoint_path, device=device)
        print(f"[{self.name}] Using Simple policy implementation (avoiding GR00T dependencies)")
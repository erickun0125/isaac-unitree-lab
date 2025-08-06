import torch
import numpy as np
from action_provider.action_base import ActionProvider


class IKControllerActionProvider(ActionProvider):
    """Action provider using IsaacLab's Differential IK controller for precise red block tracking"""
    
    def __init__(self):
        """Initialize the IK controller action provider"""
        super().__init__("IKControllerActionProvider")
        print("[INFO] Initialized IK Controller Action Provider")
    
    def get_action(self, env):
        """Generate action using Differential IK for precise red block tracking"""
        # Use internal step counter
        if not hasattr(self, 'step_count'):
            self.step_count = 0
        else:
            self.step_count += 1
        
        all_joint_names = env.scene["robot"].data.joint_names
        full_action = torch.zeros(len(all_joint_names), device=env.device)
        
        # Get current joint positions
        current_joint_pos = env.scene["robot"].data.joint_pos[0]  # Shape: (num_joints,)

        # Get red block position from environment
        object_pos = env.scene["object"].data.root_pos_w[0]  # Get object position
        # Get current end effector position and orientation using correct IsaacLab API
        try:
            from isaaclab.managers import SceneEntityCfg
            from isaaclab.utils.math import subtract_frame_transforms
            
            # Define robot entity configuration for G1 robot
            robot_entity_cfg = SceneEntityCfg(
                "robot", 
                joint_names=[".*"],  # All joints
                body_names=["right_hand_index_1_link"]  # End effector body name
            )
            
            # Resolve the scene entities
            robot_entity_cfg.resolve(env.scene)
            
            # Get robot data
            robot = env.scene["robot"]
            
            # Obtain the frame index of the end-effector
            if robot.is_fixed_base:
                ee_jacobi_idx = robot_entity_cfg.body_ids[0] - 1
            else:
                ee_jacobi_idx = robot_entity_cfg.body_ids[0]
            
            # Get end effector pose in world frame
            ee_pose_w = robot.data.body_pose_w[:, robot_entity_cfg.body_ids[0]]
            root_pose_w = robot.data.root_pose_w
            
            # Compute end effector pose in root frame
            ee_pos_b, ee_quat_b = subtract_frame_transforms(
                root_pose_w[:, 0:3], root_pose_w[:, 3:7], 
                ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
            )
            
        except Exception as e:
            print(f"[WARNING] Failed to get end effector pose: {e}")
            return None
        
        # Get Jacobian matrix using correct IsaacLab API
        try:
            # Get Jacobian from robot's PhysX view
            jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, robot_entity_cfg.joint_ids]
        except Exception as e:
            print(f"[WARNING] Failed to get Jacobian: {e}")
            return None
        
        # Calculate target end effector position in root frame
        # Convert object position from world frame to root frame
        try:
            # Get robot root position in world frame
            robot_root_pos_w = root_pose_w[0, 0:3]
            robot_root_quat_w = root_pose_w[0, 3:7]
            
            # Convert object position to root frame
            object_pos_root, _ = subtract_frame_transforms(
                robot_root_pos_w, robot_root_quat_w,
                object_pos, torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
            )
            offset_with_object = object_pos_root + torch.tensor([0.1, 0.0, 0.0], device=env.device)
            
            # Dynamic interpolation ratio based on distance
            # Closer distance = higher ratio (faster convergence)
            # Farther distance = lower ratio (smoother motion)
            distance = torch.norm(ee_pos_b - offset_with_object)
            base_ratio = 0.9
            distance_factor = torch.clamp(0.05 / (0.05 + distance), 0.05, 0.9)  # Clamp between 5% and 30%
            interpolation_ratio = base_ratio * distance_factor
            print(f"[DEBUG] Interpolation ratio: {interpolation_ratio}")
            # Target position with dynamic interpolation
            target_ee_pos_root = (1 - interpolation_ratio) * ee_pos_b + interpolation_ratio * offset_with_object
            
        except Exception as e:
            print(f"[WARNING] Failed to convert coordinates: {e}")
            return None
        
        # Use Differential IK to compute joint position changes
        try:
            # Import IsaacLab's Differential IK controller
            from isaaclab.controllers.differential_ik import DifferentialIKController
            from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
            
            # Create IK controller configuration with more conservative parameters
            ik_cfg = DifferentialIKControllerCfg(
                command_type="position",
                use_relative_mode=False,
                ik_method="dls",  # Damped least squares for stability
                ik_params={"lambda_val": 0.1}  # Increased damping for stability
            )
            
            # Create IK controller
            ik_controller = DifferentialIKController(ik_cfg, num_envs=1, device=env.device)
            
            # Set target position command
            ik_controller.set_command(
                command=target_ee_pos_root.unsqueeze(0),  # Add batch dimension
                ee_pos=ee_pos_b.unsqueeze(0),
                ee_quat=ee_quat_b.unsqueeze(0)
            )
            
            # Get joint positions for the controlled joints
            joint_pos = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]
            
            # Compute target joint positions
            target_joint_pos = ik_controller.compute(
                ee_pos=ee_pos_b.unsqueeze(0),
                ee_quat=ee_quat_b.unsqueeze(0),
                jacobian=jacobian,
                joint_pos=joint_pos
            )
            
            # Extract target joint positions and ensure they are reasonable
            target_joint_pos = target_joint_pos.squeeze(0)  # Remove batch dimension
            
            # Ensure target_joint_pos is 1D
            if len(target_joint_pos.shape) > 1:
                target_joint_pos = target_joint_pos.flatten()
            
            # Clamp joint positions to reasonable ranges
            target_joint_pos = torch.clamp(target_joint_pos, -3.14, 3.14)  # ±π radians
            
            # Create a full joint position vector for all joints
            full_target_joint_pos = current_joint_pos.clone()
            
            # Apply IK results only to the controlled joints
            for i, joint_idx in enumerate(robot_entity_cfg.joint_ids):
                if joint_idx < len(full_target_joint_pos) and i < len(target_joint_pos):
                    full_target_joint_pos[joint_idx] = target_joint_pos[i]
            
        except ImportError as e:
            print(f"[WARNING] IsaacLab Differential IK not available: {e}")
            return None
                
        except Exception as e:
            print(f"[WARNING] Exception in IK computation: {e}")
            return None
        
        # Define arm joint indices for G1 robot
        # Based on the joint mapping from action_provider_gr00t.py
        arm_joint_indices = {
            "left_arm": [11, 15, 19, 21, 23, 25, 27],     # left arm joints
            "right_arm": [12, 16, 20, 22, 24, 26, 28],    # right arm joints
            "left_hand": [31, 37, 41, 30, 36, 29, 35],    # left hand joints
            "right_hand": [34, 40, 42, 33, 39, 32, 38]    # right hand joints
        }
        
        # Apply IK solution only to right arm joints (keep left arm stationary)
        for i, joint_idx in enumerate(arm_joint_indices["right_arm"]):
            if joint_idx < len(full_target_joint_pos) and joint_idx < len(full_action):
                full_action[joint_idx] = full_target_joint_pos[joint_idx]
        
        # Keep left arm in neutral position
        left_arm_neutral = torch.tensor([0.3, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0], device=env.device)
        for i, joint_idx in enumerate(arm_joint_indices["left_arm"]):
            if joint_idx < len(full_action):
                full_action[joint_idx] = left_arm_neutral[i]
        
        # Keep hands in neutral position
        left_hand_neutral = torch.zeros(7, device=env.device)
        right_hand_neutral = torch.zeros(7, device=env.device)
        
        for i, joint_idx in enumerate(arm_joint_indices["left_hand"]):
            if joint_idx < len(full_action):
                full_action[joint_idx] = left_hand_neutral[i]
        
        for i, joint_idx in enumerate(arm_joint_indices["right_hand"]):
            if joint_idx < len(full_action):
                full_action[joint_idx] = right_hand_neutral[i]
        
        return full_action.unsqueeze(0) 
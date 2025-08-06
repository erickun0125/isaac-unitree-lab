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
            
        print(f"[DEBUG] Step {self.step_count}: Starting IK trajectory generation")
        
        all_joint_names = env.scene["robot"].data.joint_names
        full_action = torch.zeros(len(all_joint_names), device=env.device)
        
        print(f"[DEBUG] Total joints: {len(all_joint_names)}")
        
        # Get current joint positions
        try:
            current_joint_pos = env.scene["robot"].data.joint_pos[0]  # Shape: (num_joints,)
            print(f"[DEBUG] Current joint positions shape: {current_joint_pos.shape}")
        except Exception as e:
            print(f"[DEBUG] Failed to get current joint positions: {e}")
            current_joint_pos = torch.zeros(len(all_joint_names), device=env.device)
        
        # Get red block position from environment
        try:
            object_pos = env.scene["object"].data.root_pos_w[0]  # Get object position
            print(f"[DEBUG] Red block position (world): {object_pos}")
        except Exception as e:
            print(f"[DEBUG] Failed to get red block position: {e}")
            object_pos = torch.tensor([-4.25, -4.05, 0.84], device=env.device)
            print(f"[DEBUG] Using fallback object position: {object_pos}")
        
        # Get current end effector position and orientation using correct IsaacLab API
        try:
            from isaaclab.managers import SceneEntityCfg
            from isaaclab.utils.math import subtract_frame_transforms
            
            # Define robot entity configuration for G1 robot
            robot_entity_cfg = SceneEntityCfg(
                "robot", 
                joint_names=[".*"],  # All joints
                body_names=["right_hand_index_0_link"]  # End effector body name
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
            
            print(f"[DEBUG] End effector body ID: {robot_entity_cfg.body_ids[0]}")
            print(f"[DEBUG] End effector Jacobian index: {ee_jacobi_idx}")
            
            # Get end effector pose in world frame
            ee_pose_w = robot.data.body_pose_w[:, robot_entity_cfg.body_ids[0]]
            root_pose_w = robot.data.root_pose_w
            
            print(f"[DEBUG] EE pose in world frame: {ee_pose_w[0]}")
            print(f"[DEBUG] Root pose in world frame: {root_pose_w[0]}")
            
            # Compute end effector pose in root frame
            ee_pos_b, ee_quat_b = subtract_frame_transforms(
                root_pose_w[:, 0:3], root_pose_w[:, 3:7], 
                ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
            )
            
            print(f"[DEBUG] Current EE position (root frame): {ee_pos_b[0]}")
            print(f"[DEBUG] Current EE quaternion (root frame): {ee_quat_b[0]}")
            
        except Exception as e:
            print(f"[DEBUG] Failed to get end effector pose: {e}")
            import traceback
            traceback.print_exc()
            # Fallback: estimate end effector position from joint positions
            ee_pos_b = torch.tensor([0.3, -0.15, 0.12], device=env.device)  # Approximate position in root frame
            ee_quat_b = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)  # Default orientation
            print(f"[DEBUG] Using fallback EE position: {ee_pos_b}")
        
        # Get Jacobian matrix using correct IsaacLab API
        try:
            # Get Jacobian from robot's PhysX view
            jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, robot_entity_cfg.joint_ids]
            print(f"[DEBUG] Jacobian shape: {jacobian.shape}")
            print(f"[DEBUG] Jacobian first few elements: {jacobian[0, :3, :5]}")  # First 3 rows, first 5 columns
        except Exception as e:
            print(f"[DEBUG] Failed to get Jacobian: {e}")
            import traceback
            traceback.print_exc()
            # Fallback: create a simple Jacobian approximation
            num_joints = len(all_joint_names)
            jacobian = torch.eye(6, num_joints, device=env.device) * 0.1  # Simple approximation
            print(f"[DEBUG] Using fallback Jacobian shape: {jacobian.shape}")
        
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
            
            # Target position slightly above the object in root frame
            target_ee_pos_root = object_pos_root + torch.tensor([0.0, 0.0, 0.15], device=env.device)
            
            print(f"[DEBUG] Object pos (root frame): {object_pos_root}")
            print(f"[DEBUG] Target EE pos (root frame): {target_ee_pos_root}")
            
        except Exception as e:
            print(f"[DEBUG] Failed to convert coordinates: {e}")
            # Fallback: use simple offset
            target_ee_pos_root = ee_pos_b + torch.tensor([0.0, 0.0, 0.1], device=env.device)
            print(f"[DEBUG] Using fallback target position: {target_ee_pos_root}")
        
        # Use Differential IK to compute joint position changes
        try:
            print(f"[DEBUG] Attempting to import IsaacLab Differential IK...")
            # Import IsaacLab's Differential IK controller
            from isaaclab.controllers.differential_ik import DifferentialIKController
            from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
            print(f"[DEBUG] Successfully imported IsaacLab Differential IK")
            
            # Create IK controller configuration with more conservative parameters
            ik_cfg = DifferentialIKControllerCfg(
                command_type="position",
                use_relative_mode=False,
                ik_method="dls",  # Damped least squares for stability
                ik_params={"lambda_val": 0.5}  # Increased damping for stability
            )
            print(f"[DEBUG] Created IK config: {ik_cfg}")
            
            # Create IK controller
            ik_controller = DifferentialIKController(ik_cfg, num_envs=1, device=env.device)
            print(f"[DEBUG] Created IK controller")
            
            # Set target position command
            ik_controller.set_command(
                command=target_ee_pos_root.unsqueeze(0),  # Add batch dimension
                ee_pos=ee_pos_b.unsqueeze(0),
                ee_quat=ee_quat_b.unsqueeze(0)
            )
            print(f"[DEBUG] Set IK command successfully")
            
            # Get joint positions for the controlled joints
            joint_pos = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]
            
            # Compute target joint positions
            target_joint_pos = ik_controller.compute(
                ee_pos=ee_pos_b.unsqueeze(0),
                ee_quat=ee_quat_b.unsqueeze(0),
                jacobian=jacobian,
                joint_pos=joint_pos
            )
            print(f"[DEBUG] IK computation successful")
            
            # Extract target joint positions and ensure they are reasonable
            print(f"[DEBUG] Raw target joint positions shape: {target_joint_pos.shape}")
            target_joint_pos = target_joint_pos.squeeze(0)  # Remove batch dimension
            print(f"[DEBUG] After squeeze target joint positions shape: {target_joint_pos.shape}")
            
            # Ensure target_joint_pos is 1D
            if len(target_joint_pos.shape) > 1:
                target_joint_pos = target_joint_pos.flatten()
                print(f"[DEBUG] After flatten target joint positions shape: {target_joint_pos.shape}")
            
            # Clamp joint positions to reasonable ranges
            target_joint_pos = torch.clamp(target_joint_pos, -3.14, 3.14)  # ±π radians
            
            print(f"[DEBUG] Target joint positions shape: {target_joint_pos.shape}")
            print(f"[DEBUG] Target joint positions (clamped): {target_joint_pos[:10]}...")  # First 10 joints
            
            # Create a full joint position vector for all joints
            full_target_joint_pos = current_joint_pos.clone()
            
            # Apply IK results only to the controlled joints
            print(f"[DEBUG] Controlled joint IDs: {robot_entity_cfg.joint_ids}")
            print(f"[DEBUG] Target joint positions length: {len(target_joint_pos)}")
            
            controlled_joints_applied = 0
            for i, joint_idx in enumerate(robot_entity_cfg.joint_ids):
                if joint_idx < len(full_target_joint_pos) and i < len(target_joint_pos):
                    full_target_joint_pos[joint_idx] = target_joint_pos[i]
                    controlled_joints_applied += 1
                    print(f"[DEBUG] Applied IK to controlled joint {joint_idx}: {target_joint_pos[i]}")
            
            print(f"[DEBUG] Applied IK to {controlled_joints_applied} controlled joints")
            
        except ImportError as e:
            print(f"[DEBUG] ImportError in IsaacLab IK: {e}")
            # Fallback to simple IK if IsaacLab IK is not available
            print("Warning: IsaacLab Differential IK not available, using simple IK fallback")
            
            # Simple IK approximation
            position_error = target_ee_pos_root - ee_pos_b
            position_error_norm = torch.norm(position_error)
            print(f"[DEBUG] Position error: {position_error}, norm: {position_error_norm}")
            
            if position_error_norm > 0.01:  # Only move if error is significant
                # Simple proportional control
                kp = 0.1
                delta_joint_pos = kp * jacobian[:3, :].T @ position_error
                full_target_joint_pos = current_joint_pos + delta_joint_pos
                print(f"[DEBUG] Simple IK applied, delta: {torch.norm(delta_joint_pos)}")
            else:
                full_target_joint_pos = current_joint_pos
                print(f"[DEBUG] Position error too small, keeping current joint positions")
                
        except Exception as e:
            print(f"[DEBUG] Exception in IK computation: {e}")
            import traceback
            traceback.print_exc()
            # Fallback to current joint positions
            full_target_joint_pos = current_joint_pos
            print(f"[DEBUG] Using current joint positions as fallback")
        
        # Define arm joint indices for G1 robot
        # Based on the joint mapping from action_provider_gr00t.py
        arm_joint_indices = {
            "left_arm": [11, 15, 19, 21, 23, 25, 27],     # left arm joints
            "right_arm": [12, 16, 20, 22, 24, 26, 28],    # right arm joints
            "left_hand": [31, 37, 41, 30, 36, 29, 35],    # left hand joints
            "right_hand": [34, 40, 42, 33, 39, 32, 38]    # right hand joints
        }
        
        print(f"[DEBUG] Arm joint indices: {arm_joint_indices}")
        
        # Apply IK solution only to right arm joints (keep left arm stationary)
        right_arm_applied = 0
        for i, joint_idx in enumerate(arm_joint_indices["right_arm"]):
            if joint_idx < len(full_target_joint_pos) and joint_idx < len(full_action):
                full_action[joint_idx] = full_target_joint_pos[joint_idx]
                right_arm_applied += 1
                print(f"[DEBUG] Applied IK to right arm joint {joint_idx}: {full_target_joint_pos[joint_idx]}")
        
        print(f"[DEBUG] Applied IK to {right_arm_applied} right arm joints")
        
        # Keep left arm in neutral position
        left_arm_neutral = torch.tensor([0.3, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0], device=env.device)
        left_arm_applied = 0
        for i, joint_idx in enumerate(arm_joint_indices["left_arm"]):
            if joint_idx < len(full_action):
                full_action[joint_idx] = left_arm_neutral[i]
                left_arm_applied += 1
                print(f"[DEBUG] Applied neutral to left arm joint {joint_idx}: {left_arm_neutral[i]}")
        
        print(f"[DEBUG] Applied neutral to {left_arm_applied} left arm joints")
        
        # Keep hands in neutral position
        left_hand_neutral = torch.zeros(7, device=env.device)
        right_hand_neutral = torch.zeros(7, device=env.device)
        
        left_hand_applied = 0
        for i, joint_idx in enumerate(arm_joint_indices["left_hand"]):
            if joint_idx < len(full_action):
                full_action[joint_idx] = left_hand_neutral[i]
                left_hand_applied += 1
        
        right_hand_applied = 0
        for i, joint_idx in enumerate(arm_joint_indices["right_hand"]):
            if joint_idx < len(full_action):
                full_action[joint_idx] = right_hand_neutral[i]
                right_hand_applied += 1
        
        print(f"[DEBUG] Applied neutral to {left_hand_applied} left hand joints, {right_hand_applied} right hand joints")
        
        # Print final action summary
        print(f"[DEBUG] Final action shape: {full_action.shape}")
        print(f"[DEBUG] Final action norm: {torch.norm(full_action)}")
        print(f"[DEBUG] Final action range: [{full_action.min():.3f}, {full_action.max():.3f}]")
        
        if self.step_count % 100 == 0:  # Print detailed info every 100 steps
            print(f"[DEBUG] === Step {self.step_count} Summary ===")
            print(f"[DEBUG] Object pos (world): {object_pos}")
            print(f"[DEBUG] Target EE pos (root): {target_ee_pos_root}")
            print(f"[DEBUG] Current EE pos (root): {ee_pos_b}")
            print(f"[DEBUG] Position error: {torch.norm(target_ee_pos_root - ee_pos_b):.3f}")
            print(f"[DEBUG] =================================")
        
        return full_action.unsqueeze(0) 
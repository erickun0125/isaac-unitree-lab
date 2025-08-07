import torch
import numpy as np
from action_provider.action_base import ActionProvider


class IKControllerActionProvider(ActionProvider):
    """Action provider using IsaacLab's Differential IK controller for precise red block tracking"""
    
    def __init__(self):
        """Initialize the IK controller action provider"""
        super().__init__("IKControllerActionProvider")
        print("[INFO] Initialized IK Controller Action Provider")
        # Initialize left arm trajectory parameters
        self.left_arm_trajectory_step = 0
        self.left_arm_trajectory_duration = 500  # 500 timesteps
        self.left_arm_target_config = torch.tensor([
            0.0,           # left_shoulder_pitch_joint
            0.5 * np.pi,   # left_shoulder_roll_joint
            0.0,           # left_shoulder_yaw_joint
            0.5 * np.pi,   # left_elbow_joint
            0.0,           # left_wrist_roll_joint
            0.0,           # left_wrist_pitch_joint
            0.0            # left_wrist_yaw_joint
        ])
        
        # Initialize right arm trajectory parameters
        self.right_arm_trajectory_step = 0
        self.right_arm_trajectory_duration = 300  # 300 timesteps for right arm
        self.initial_ee_pos = None
        self.target_ee_pos = None
        self.trajectory_initialized = False
    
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
                body_names=["right_hand_middle_1_link"]  # End effector body name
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
            # Ensure jacobian has correct shape: (num_envs, 6, num_controlled_joints)
            if len(jacobian.shape) != 3:
                print(f"[WARNING] Unexpected jacobian shape: {jacobian.shape}")
                return None
            print(f"[DEBUG] Jacobian shape: {jacobian.shape}")
        except Exception as e:
            print(f"[WARNING] Failed to get Jacobian: {e}")
            return None
        
        # Calculate target end effector position using straight-line trajectory
        try:
            # Get robot root position in world frame
            robot_root_pos_w = root_pose_w[0, 0:3]
            robot_root_quat_w = root_pose_w[0, 3:7]
            
            # Convert object position to root frame
            object_pos_root, _ = subtract_frame_transforms(
                robot_root_pos_w, robot_root_quat_w,
                object_pos, torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
            )
            
            # Initialize trajectory if not done yet
            if not self.trajectory_initialized:
                self.initial_ee_pos = ee_pos_b.clone()
                self.target_ee_pos = object_pos_root.clone()
                self.trajectory_initialized = True
                print(f"[INFO] Initialized right arm trajectory")
                print(f"[INFO] Initial EE position: {self.initial_ee_pos}")
                print(f"[INFO] Target EE position: {self.target_ee_pos}")
            
            # Calculate straight-line trajectory progress
            if self.right_arm_trajectory_step < self.right_arm_trajectory_duration:
                progress = self.right_arm_trajectory_step / self.right_arm_trajectory_duration
                # Use smooth interpolation (ease-in-out)
                smooth_progress = 0.5 * (1 - np.cos(progress * np.pi))
                target_ee_pos_root = self.initial_ee_pos + smooth_progress * (self.target_ee_pos - self.initial_ee_pos)
                
                self.right_arm_trajectory_step += 1
                print(f"[DEBUG] Right arm trajectory progress: {progress:.2f} ({self.right_arm_trajectory_step}/{self.right_arm_trajectory_duration})")
            else:
                # Trajectory completed, use target position
                target_ee_pos_root = self.target_ee_pos
                print(f"[DEBUG] Right arm trajectory completed, using target position")
            
            print(f"[DEBUG] Current EE pos: {ee_pos_b}")
            print(f"[DEBUG] Target EE position: {target_ee_pos_root}")
            
        except Exception as e:
            print(f"[WARNING] Failed to calculate trajectory: {e}")
            return None
        
        # Use Differential IK to compute joint position changes
        try:
            # Import IsaacLab's Differential IK controller
            from isaaclab.controllers.differential_ik import DifferentialIKController
            from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
            
            # Create IK controller configuration
            ik_cfg = DifferentialIKControllerCfg(
                command_type="position",
                use_relative_mode=False,
                ik_method="dls",  # Damped least squares for stability
                ik_params={"lambda_val": 0.1}  # Damping parameter
            )
            
            # Create IK controller
            ik_controller = DifferentialIKController(ik_cfg, num_envs=1, device=env.device)
            
            # Set target position command (ensure correct dimensions)
            target_ee_pos_root_batch = target_ee_pos_root.unsqueeze(0)  # Shape: (1, 3)
            ee_pos_b_batch = ee_pos_b.unsqueeze(0)  # Shape: (1, 3)
            ee_quat_b_batch = ee_quat_b.unsqueeze(0)  # Shape: (1, 4)
            
            # Set command for the IK controller
            ik_controller.set_command(
                command=target_ee_pos_root_batch,  # Target position
                ee_pos=ee_pos_b_batch,  # Current EE position
                ee_quat=ee_quat_b_batch  # Current EE orientation
            )
            
            # Get joint positions for the controlled joints
            joint_pos = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]  # Shape: (1, num_controlled_joints)
            
            # Compute target joint positions
            target_joint_pos = ik_controller.compute(
                ee_pos=ee_pos_b_batch,
                ee_quat=ee_quat_b_batch,
                jacobian=jacobian,  # Shape: (1, 6, num_controlled_joints)
                joint_pos=joint_pos  # Shape: (1, num_controlled_joints)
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
                if joint_idx < len(full_target_joint_pos) and joint_idx < len(target_joint_pos):
                    full_target_joint_pos[joint_idx] = target_joint_pos[i]
            
            print(f"[DEBUG] Applied IK to {len(robot_entity_cfg.joint_ids)} controlled joints")
            
        except ImportError as e:
            print(f"[WARNING] IsaacLab Differential IK not available: {e}")
            return None
                
        except Exception as e:
            print(f"[WARNING] Exception in IK computation: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        # Define arm joint indices for G1 robot
        # Based on the joint mapping from action_provider_gr00t.py
        arm_joint_indices = {
            "left_arm": [11, 15, 19, 21, 23, 25, 27],     # left arm joints
            "right_arm": [12, 16, 20, 22, 24, 26, 28],    # right arm joints
            "left_hand": [31, 37, 41, 30, 36, 29, 35],    # left hand joints
            "right_hand": [34, 40, 42, 33, 39, 32, 38]    # right hand joints
        }
        
        # Apply IK solution only to right arm joints
        for i, joint_idx in enumerate(arm_joint_indices["right_arm"]):
            if joint_idx < len(full_target_joint_pos) and joint_idx < len(full_action):
                full_action[joint_idx] = full_target_joint_pos[joint_idx]
        
        # Generate smooth left arm trajectory over 500 timesteps
        left_arm_current = torch.tensor([
            current_joint_pos[arm_joint_indices["left_arm"][0]],  # left_shoulder_pitch_joint
            current_joint_pos[arm_joint_indices["left_arm"][1]],  # left_shoulder_roll_joint
            current_joint_pos[arm_joint_indices["left_arm"][2]],  # left_shoulder_yaw_joint
            current_joint_pos[arm_joint_indices["left_arm"][3]],  # left_elbow_joint
            current_joint_pos[arm_joint_indices["left_arm"][4]],  # left_wrist_roll_joint
            current_joint_pos[arm_joint_indices["left_arm"][5]],  # left_wrist_pitch_joint
            current_joint_pos[arm_joint_indices["left_arm"][6]]   # left_wrist_yaw_joint
        ], device=env.device)
        
        # Calculate interpolation progress (0 to 1)
        if self.left_arm_trajectory_step < self.left_arm_trajectory_duration:
            progress = self.left_arm_trajectory_step / self.left_arm_trajectory_duration
            # Use smooth interpolation (ease-in-out)
            smooth_progress = 0.5 * (1 - np.cos(progress * np.pi))
            
            # Interpolate between current and target positions
            left_arm_target = self.left_arm_target_config.to(env.device)
            left_arm_interpolated = left_arm_current + smooth_progress * (left_arm_target - left_arm_current)
            
            # Apply interpolated positions to left arm joints
            for i, joint_idx in enumerate(arm_joint_indices["left_arm"]):
                if joint_idx < len(full_action):
                    full_action[joint_idx] = left_arm_interpolated[i]
            
            self.left_arm_trajectory_step += 1
            print(f"[DEBUG] Left arm trajectory progress: {progress:.2f} ({self.left_arm_trajectory_step}/{self.left_arm_trajectory_duration})")
        else:
            # Trajectory completed, use target configuration
            for i, joint_idx in enumerate(arm_joint_indices["left_arm"]):
                if joint_idx < len(full_action):
                    full_action[joint_idx] = self.left_arm_target_config[i].to(env.device)
        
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
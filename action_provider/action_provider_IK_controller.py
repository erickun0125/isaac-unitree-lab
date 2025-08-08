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
        self.left_arm_trajectory_duration = 100  # 500 timesteps
        self.left_arm_target_config = torch.tensor([
            0.0,           # left_shoulder_pitch_joint
            0.5 * np.pi,   # left_shoulder_roll_joint
            0.0,           # left_shoulder_yaw_joint
            0.5 * np.pi,   # left_elbow_joint
            0.0,           # left_wrist_roll_joint
            0.0,           # left_wrist_pitch_joint
            0.0            # left_wrist_yaw_joint
        ])
        # Initialize stabilization parameters
        self.ik_blend_alpha = 0.2  # 0..1 blend toward IK target each step
        self.max_delta_per_step = 0.05  # rad per step clamp to limit oscillations
        # World-frame offset applied to the object's position (x, y, z). Negative x moves target backward.
        self.object_offset_w = torch.tensor([[-0.1, 0.0, 0.0]], dtype=torch.float32)
        
        # Initialize right arm trajectory parameters
        self.right_arm_trajectory_step = 0
        self.right_arm_trajectory_duration = 50
        self.target_ee_pos = None
        self.trajectory_initialized = False
        # Detect episode resets by monitoring sudden object position jumps
        self.last_object_pos_w = None
        self.reset_detect_threshold = 0.03  # 3 cm shift indicates a new episode/object reset
        # Task-space axis weights to prioritize x-axis (wx, wy, wz)
        self.axis_weights = torch.tensor([3.0, 1.0, 1.0], dtype=torch.float32)
    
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

        # Get red block position from environment (batched)
        object_pos_w = env.scene["object"].data.root_pos_w[:, 0:3]  # Shape: (1, 3)
        print(f"[INFO] object_pos_w: {object_pos_w}")
        # Apply world-frame offset to object position
        object_pos_w = object_pos_w + self.object_offset_w.to(env.device)
        # Detect episode reset via object position jump and reinitialize trajectory
        if self.last_object_pos_w is None:
            self.last_object_pos_w = object_pos_w.clone()
        else:
            if torch.norm(object_pos_w - self.last_object_pos_w) > self.reset_detect_threshold:
                # Reset trajectory state for new episode
                self.trajectory_initialized = False
                self.right_arm_trajectory_step = 0
                self.last_object_pos_w = object_pos_w.clone()
        
        # Get current end effector position and orientation using correct IsaacLab API
        try:
            from isaaclab.managers import SceneEntityCfg
            from isaaclab.utils.math import subtract_frame_transforms
            
            # Define robot entity configuration for G1 robot - restrict to RIGHT ARM joints only
            robot_entity_cfg = SceneEntityCfg(
                "robot", 
                joint_names=[
                    "right_shoulder_.*_joint",
                    "right_elbow_joint",
                    "right_wrist_.*_joint",
                ],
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
            
            # Get end effector pose in world frame (batched)
            ee_pose_w = robot.data.body_pose_w[:, robot_entity_cfg.body_ids[0]]  # (1, 7)
            root_pose_w = robot.data.root_pose_w  # (1, 7)
            
            # Compute end effector pose in root frame (batched -> returns (1,3)/(1,4))
            ee_pos_b, ee_quat_b = subtract_frame_transforms(
                root_pose_w[:, 0:3], root_pose_w[:, 3:7], 
                ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
            )
            
        except Exception as e:
            print(f"[WARNING] Failed to get end effector pose: {e}")
            return None
        
        # Get Jacobian matrix using correct IsaacLab API and RIGHT ARM joint IDs only
        try:
            jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, robot_entity_cfg.joint_ids]
            # Ensure jacobian has correct shape: (num_envs, 6, num_controlled_joints)
            if len(jacobian.shape) != 3:
                print(f"[WARNING] Unexpected jacobian shape: {jacobian.shape}")
                return None
        except Exception as e:
            print(f"[WARNING] Failed to get Jacobian: {e}")
            return None
        
        # Calculate target end effector position using straight-line trajectory (batched)
        try:
            # Get robot root position in world frame (batched)
            robot_root_pos_w = root_pose_w[:, 0:3]  # (1, 3)
            robot_root_quat_w = root_pose_w[:, 3:7]  # (1, 4)
            
            # Convert object position to root frame (batched)
            identity_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device)
            object_pos_root, _ = subtract_frame_transforms(
                robot_root_pos_w, robot_root_quat_w,
                object_pos_w, identity_quat
            )  # (1, 3)
            
            # Initialize trajectory if not done yet (start of episode)
            if not self.trajectory_initialized:
                self.initial_ee_pos = ee_pos_b.clone()          # (1, 3)
                self.target_ee_pos = object_pos_root.clone()    # (1, 3)
                self.trajectory_initialized = True
                print(f"[INFO] Initialized right arm trajectory for new episode")
                # print(f"[INFO] Initial EE position: {self.initial_ee_pos}")
                # print(f"[INFO] Target EE position: {self.target_ee_pos}")
            
            # Calculate straight-line trajectory progress
            if self.right_arm_trajectory_step < self.right_arm_trajectory_duration:
                progress = self.right_arm_trajectory_step / self.right_arm_trajectory_duration
                linear_progress = progress
                target_ee_pos_root = self.initial_ee_pos + linear_progress * (self.target_ee_pos - self.initial_ee_pos)  # (1, 3)
                self.right_arm_trajectory_step += 1
            else:
                target_ee_pos_root = self.target_ee_pos  # (1, 3)
        except Exception as e:
            print(f"[WARNING] Failed to calculate trajectory: {e}")
            return None
        
        # Use Differential IK to compute joint position changes
        try:
            from isaaclab.controllers.differential_ik import DifferentialIKController
            from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
            
            # Create IK controller configuration
            ik_cfg = DifferentialIKControllerCfg(
                command_type="position",
                use_relative_mode=False,
                ik_method="dls",  # Damped least squares for stability
                ik_params={"lambda_val": 0.1}
            )
            
            # Create IK controller
            ik_controller = DifferentialIKController(ik_cfg, num_envs=1, device=env.device)
            
            # Set target position command (already batched as (1,3)/(1,4))
            ik_controller.set_command(
                command=target_ee_pos_root,  # (1, 3)
                ee_pos=ee_pos_b,              # (1, 3)
                ee_quat=ee_quat_b             # (1, 4)
            )
            
            # Get joint positions for the controlled RIGHT ARM joints
            joint_pos = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]  # (1, num_controlled_joints)
            
            # Compute target joint positions with task-space axis prioritization (weighted DLS on position rows)
            # Prepare weighted task-space error and Jacobian rows (x-priority)
            weights = self.axis_weights.to(env.device).view(1, 3)           # (1,3)
            pos_error = (target_ee_pos_root - ee_pos_b)                      # (1,3)
            e_w = pos_error * weights                                        # (1,3)
            J_pos = jacobian[:, 0:3, :]                                      # (1,3,nJ)
            J_w = J_pos * weights.unsqueeze(-1)                               # (1,3,nJ)
            # Damped least-squares solve: delta = J^T (J J^T + λ^2 I)^-1 e
            lambda_val = ik_cfg.ik_params.get("lambda_val", 0.1)
            J_w_T = torch.transpose(J_w, 1, 2)                                # (1,nJ,3)
            I3 = torch.eye(3, device=env.device).unsqueeze(0)                 # (1,3,3)
            A = J_w @ J_w_T + (lambda_val ** 2) * I3                          # (1,3,3)
            delta = J_w_T @ torch.inverse(A) @ e_w.unsqueeze(-1)              # (1,nJ,1)
            target_joint_pos = joint_pos + delta.squeeze(-1)                  # (1,nJ)
            
            # Blend toward the target to reduce oscillations
            target_joint_pos = (1.0 - self.ik_blend_alpha) * joint_pos + self.ik_blend_alpha * target_joint_pos
            
            # Extract target joint positions and ensure shape is (num_controlled_joints,)
            target_joint_pos = target_joint_pos.squeeze(0)
            if len(target_joint_pos.shape) > 1:
                target_joint_pos = target_joint_pos.flatten()
            
            # Clamp per-step delta to avoid large swings
            current_right = current_joint_pos[robot_entity_cfg.joint_ids]
            delta = target_joint_pos - current_right
            delta = torch.clamp(delta, -self.max_delta_per_step, self.max_delta_per_step)
            target_joint_pos = current_right + delta
            
            # Clamp joint positions to reasonable ranges
            target_joint_pos = torch.clamp(target_joint_pos, -3.14, 3.14)
            
            # Create a full joint position vector for all joints
            full_target_joint_pos = current_joint_pos.clone()
            
            # Apply IK results only to the RIGHT ARM controlled joints resolved in the entity cfg
            for i, joint_idx in enumerate(robot_entity_cfg.joint_ids):
                if joint_idx < len(full_target_joint_pos) and i < len(target_joint_pos):
                    full_target_joint_pos[joint_idx] = target_joint_pos[i]
        except ImportError as e:
            print(f"[WARNING] IsaacLab Differential IK not available: {e}")
            return None
        except Exception as e:
            print(f"[WARNING] Exception in IK computation: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        # Define arm joint indices for G1 robot (left arm only for auxiliary motion)
        arm_joint_indices = {
            "left_arm": [11, 15, 19, 21, 23, 25, 27],     # left arm joints
            "right_arm": [12, 16, 20, 22, 24, 26, 28],    # kept for reference; RIGHT arm now resolved dynamically
            "left_hand": [31, 37, 41, 30, 36, 29, 35],    # left hand joints
            "right_hand": [34, 40, 42, 33, 39, 32, 38]    # right hand joints
        }
        
        # Fill the action vector with RIGHT ARM targets from full_target_joint_pos using resolved IDs
        for joint_idx in robot_entity_cfg.joint_ids:
            if joint_idx < len(full_action):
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
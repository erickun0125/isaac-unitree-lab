# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0

"""
GR00T Action Provider for Unitree G1 Robot with DEX3 Hands

This module provides integration between NVIDIA GR00T VLA policy and Unitree G1 simulation,
handling joint mapping, observation processing, and action execution.
"""

import sys
import os
import torch
import numpy as np
from typing import Optional, Dict, Any
from pathlib import Path

from action_provider.action_base import ActionProvider

# Add Isaac-GR00T to path
gr00t_path = Path(__file__).parent.parent.parent / "Isaac-GR00T"
if str(gr00t_path) not in sys.path:
    sys.path.insert(0, str(gr00t_path))

# Set PYTHONPATH environment variable as well
os.environ['PYTHONPATH'] = str(gr00t_path) + ':' + os.environ.get('PYTHONPATH', '')

try:
    import gr00t
    from gr00t.model.policy import Gr00tPolicy
    from gr00t.experiment.data_config import DATA_CONFIG_MAP
    from gr00t.data.embodiment_tags import EmbodimentTag
    GR00T_AVAILABLE = True
except ImportError as e:
    print(f"GR00T import failed: {e}")
    GR00T_AVAILABLE = False


class GR00TActionProvider(ActionProvider):
    """GR00T policy action provider for Unitree G1 robot simulation"""
    
    def __init__(self, checkpoint_path: str, device: str = "cuda", embodiment_tag: str = "new_embodiment", task_description: str = "Pick up the cylinder and place it in the target location"):
        super().__init__("GR00TActionProvider")
        
        if not GR00T_AVAILABLE:
            raise ImportError("GR00T is not available. Please ensure Isaac-GR00T is properly installed.")
        
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.embodiment_tag = embodiment_tag
        self.task_description = task_description
        self.step_count = 0
        # Use state_horizon=1 as expected by GR00T model
        self.state_horizon = 1
        self.action_horizon = 16
        
        # Action queue for storing multiple actions from policy inference
        from collections import deque
        self.action_queue = deque()  # Queue to store actions from policy
        self.inference_count = 0     # Count of policy inferences
        
        print(f"[{self.name}] Task description: '{self.task_description}'")
        
        print(f"[{self.name}] Initializing GR00T policy from {self.checkpoint_path}")
        
        # Load GR00T policy
        self._load_policy()
        
        # Setup joint mapping for Unitree G1
        self._setup_joint_mapping()
        
        # Validate model after loading
        self._validate_model()
        
        print(f"[{self.name}] GR00T policy initialized successfully")
        
    def _check_checkpoint_future_tokens(self, model_path: str):
        """Check if future_tokens.weight exists in checkpoint safetensors files"""
        try:
            from pathlib import Path
            from safetensors import safe_open
            
            print(f"[{self.name}] Checking checkpoint for future_tokens.weight...")
            checkpoint_path = Path(model_path)
            safetensors_files = list(checkpoint_path.glob("*.safetensors"))
            
            if not safetensors_files:
                print(f"[{self.name}] No safetensors files found in {model_path}")
                return False
            
            found_future_tokens = False
            for file_path in safetensors_files:
                try:
                    with safe_open(str(file_path), framework="pt", device="cpu") as f:
                        keys = f.keys()
                        future_tokens_found = "action_head.future_tokens.weight" in keys
                        if future_tokens_found:
                            tensor = f.get_tensor("action_head.future_tokens.weight")
                            print(f"[{self.name}] ✅ Found future_tokens.weight in {file_path.name} (shape: {tensor.shape})")
                            found_future_tokens = True
                        else:
                            print(f"[{self.name}] ❌ No future_tokens.weight in {file_path.name}")
                except Exception as e:
                    print(f"[{self.name}] Error reading {file_path.name}: {e}")
            
            if not found_future_tokens:
                print(f"[{self.name}] ⚠️  WARNING: No future_tokens.weight found in any checkpoint files!")
                print(f"[{self.name}] This is a known issue (see Isaac-GR00T PR #246)")
                print(f"[{self.name}] Will initialize future_tokens.weight manually after model loading")
            
            return found_future_tokens
            
        except Exception as e:
            print(f"[{self.name}] Error checking checkpoint: {e}")
            return False
    
    def _load_policy(self):
        """Load GR00T policy model"""
        try:
            # Check checkpoint for future_tokens.weight first
            #self._check_checkpoint_future_tokens(self.checkpoint_path)
            
            # Use unitree_g1 config for Unitree G1
            data_config = DATA_CONFIG_MAP["unitree_g1"]
            modality_config = data_config.modality_config()
            modality_transform = data_config.transform()
            
            # Initialize GR00T policy
            self.policy = Gr00tPolicy(
                model_path=self.checkpoint_path,
                embodiment_tag=self.embodiment_tag,
                modality_config=modality_config,
                modality_transform=modality_transform,
                denoising_steps=4,  # Use 4 denoising steps for faster inference
                device=self.device,
            )
            
            # Check for uninitialized weights and try to fix
            #self._check_and_fix_model_weights()
            
            print(f"[{self.name}] GR00T policy loaded successfully")
            
        except Exception as e:
            print(f"[{self.name}] Failed to load GR00T policy: {e}")
            raise
    
    def _check_and_fix_model_weights(self):
        """Check for uninitialized weights and attempt to fix them"""
        try:
            print(f"[{self.name}] Checking model weights for NaN/uninitialized values...")
            
            model = self.policy.model
            nan_params = []
            total_params = 0
            
            # Check all model parameters
            for name, param in model.named_parameters():
                total_params += param.numel()
                if torch.isnan(param).any():
                    nan_params.append(name)
                    print(f"[{self.name}] Found NaN in parameter: {name}")
            
            if nan_params:
                print(f"[{self.name}] WARNING: Found {len(nan_params)} parameters with NaN values!")
                print(f"[{self.name}] Attempting to initialize problematic weights...")
                
                # Initialize problematic weights using GR00T's method
                for name, param in model.named_parameters():
                    if name in nan_params:
                        if 'future_tokens.weight' in name:
                            # Use the exact same initialization as GR00T FlowmatchingActionHead
                            torch.nn.init.normal_(param, mean=0.0, std=0.02)
                            print(f"[{self.name}] Reinitialized {name} with normal(0.0, 0.02)")
                        elif 'weight' in name:
                            torch.nn.init.xavier_normal_(param)
                            print(f"[{self.name}] Reinitialized {name} with xavier_normal")
                        elif 'bias' in name:
                            torch.nn.init.zeros_(param)
                            print(f"[{self.name}] Reinitialized {name} with zeros")
                
                print(f"[{self.name}] Reinitialized {len(nan_params)} problematic parameters")
            else:
                print(f"[{self.name}] All {total_params} parameters are properly initialized")
                
            # Additional check: Verify future_tokens.weight is properly initialized
            if hasattr(model, 'action_head') and hasattr(model.action_head, 'future_tokens'):
                future_tokens = model.action_head.future_tokens.weight
                if torch.isnan(future_tokens).any():
                    print(f"[{self.name}] WARNING: future_tokens.weight still contains NaN after initialization")
                    # Force reinitialize with GR00T's exact method
                    torch.nn.init.normal_(future_tokens, mean=0.0, std=0.02)
                    print(f"[{self.name}] Force reinitialized future_tokens.weight")
                else:
                    print(f"[{self.name}] future_tokens.weight is properly initialized (shape: {future_tokens.shape})")
                    
        except Exception as e:
            print(f"[{self.name}] Error checking model weights: {e}")
            import traceback
            traceback.print_exc()
    
    def _setup_joint_mapping(self):
        """
        Setup joint mapping from GR00T action to Unitree G1 simulation.
        
        This method establishes the mapping between GR00T policy outputs (28 joints)
        and the simulation joint indices for the Unitree G1 robot with DEX3 hands.
        
        The mapping is based on:
        1. GR00T policy structure: unitree_g1__modality.json (28 joints total)
        2. Simulation joint order: verified with debug_joint_order() 
        3. Joint indices from g1_29dof_state.py and actual simulation
        
        Joint Groups:
        - Arms: 14 joints (7 left + 7 right)
        - Hands: 14 joints (7 left + 7 right) 
        - Total: 28 joints for GR00T policy
        
        Note: Legs and waist joints are not used by GR00T policy.
        """
        # GR00T action indices based on unitree_g1__modality.json
        # Only use arm and hand joints for unitree_g1 config
        self.gr00t_joint_groups = {
            "left_arm": {"start": 0, "end": 7},    # 7 joints
            "right_arm": {"start": 7, "end": 14},  # 7 joints 
            "left_hand": {"start": 14, "end": 21}, # 7 joints
            "right_hand": {"start": 21, "end": 28} # 7 joints
        }
        
        # Simulation joint names for G1 with Dex3/Inspire hands
        self.sim_joint_groups = {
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
        
        # Actual joint indices in simulation based on debugging results and g1_29dof_state.py
        # Joint order is interleaved (left/right alternating), not sequential
        # Based on boy_joint_indices from g1_29dof_state.py: [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28]
        self.sim_joint_indices = {
            "left_leg": [0, 3, 6, 9, 13, 17],        # left_hip_pitch, left_hip_roll, left_hip_yaw, left_knee, left_ankle_pitch, left_ankle_roll
            "right_leg": [1, 4, 7, 10, 14, 18],      # right_hip_pitch, right_hip_roll, right_hip_yaw, right_knee, right_ankle_pitch, right_ankle_roll
            "waist": [2, 5, 8],                      # waist_yaw, waist_roll, waist_pitch
            "left_arm": [11, 15, 19, 21, 23, 25, 27], # left_shoulder_pitch, left_shoulder_roll, left_shoulder_yaw, left_elbow, left_wrist_roll, left_wrist_pitch, left_wrist_yaw
            "right_arm": [12, 16, 20, 22, 24, 26, 28], # right_shoulder_pitch, right_shoulder_roll, right_shoulder_yaw, right_elbow, right_wrist_roll, right_wrist_pitch, right_wrist_yaw
            "left_hand": [31, 37, 41, 30, 36, 29, 35], # left_hand_thumb_0, left_hand_thumb_1, left_hand_thumb_2, left_hand_middle_0, left_hand_middle_1, left_hand_index_0, left_hand_index_1
            "right_hand": [34, 40, 42, 33, 39, 32, 38] # right_hand_thumb_0, right_hand_thumb_1, right_hand_thumb_2, right_hand_middle_0, right_hand_middle_1, right_hand_index_0, right_hand_index_1
        }
    
    def _validate_model(self):
        """Validate the GR00T model with dummy data to check for NaN issues"""
        try:
            print(f"[{self.name}] Validating GR00T model...")
            
            # Create dummy GR00T input with known good values
            dummy_gr00t_input = {
                "state.left_arm": np.zeros((1, 7), dtype=np.float32),
                "state.right_arm": np.zeros((1, 7), dtype=np.float32), 
                "state.left_hand": np.zeros((1, 7), dtype=np.float32),
                "state.right_hand": np.zeros((1, 7), dtype=np.float32),
                "video.rs_view": np.zeros((1, 480, 640, 3), dtype=np.uint8),  # Correct resolution: (480, 640)
                "annotation.human.task_description": ["Pick up the object"]  # Text wrapped in list for temporal dimension
            }
            
            print(f"[{self.name}] Testing with dummy input (correct resolution: 480x640)...")
            
            # Test the model
            with torch.no_grad():
                dummy_gr00t_action = self.policy.get_action(dummy_gr00t_input)
                
                # Check for NaN in dummy output
                for key, value in dummy_gr00t_action.items():
                    if hasattr(value, 'shape') and isinstance(value, (torch.Tensor, np.ndarray)):
                        if isinstance(value, torch.Tensor):
                            value_np = value.detach().cpu().numpy()
                        else:
                            value_np = value
                        
                        nan_count = np.sum(np.isnan(value_np))
                        if nan_count > 0:
                            print(f"[{self.name}] WARNING: Model produces NaN even with dummy input!")
                            print(f"[{self.name}] {key}: {nan_count} NaN values out of {value_np.size}")
                            return False
                        else:
                            print(f"[{self.name}] {key}: OK (no NaN values)")
                
            print(f"[{self.name}] Model validation passed!")
            return True
            
        except Exception as e:
            print(f"[{self.name}] Model validation failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _get_sim_observations(self, env) -> Optional[Dict[str, Any]]:
        """Collect raw observations from simulation environment (keep as torch tensors)"""
        try:
            # Get robot state (joint positions) - keep as torch tensor
            robot = env.scene["robot"]
            joint_pos_data = robot.data.joint_pos
            
            # Safe indexing - keep as tensor
            if hasattr(joint_pos_data, 'shape') and len(joint_pos_data.shape) > 0 and joint_pos_data.shape[0] > 0:
                joint_pos = joint_pos_data[0]  # Keep as torch tensor
            else:
                joint_pos = torch.zeros(43, dtype=torch.float32, device=env.device)
            
            # Get camera image from environment - keep as torch tensor
            rgb_image = None
            camera_names = ["front_camera", "left_wrist_camera", "right_wrist_camera"]
            
            # Try to find an available camera
            for camera_name in camera_names:
                if camera_name in env.scene.keys():
                    try:
                        camera_data = env.scene[camera_name].data.output["rgb"]
                        
                        if camera_data is not None and len(camera_data.shape) >= 3:
                            # Take the first batch if batched: [batch, height, width, channels]
                            if len(camera_data.shape) == 4:
                                rgb_image = camera_data[0]
                            else:
                                rgb_image = camera_data
                            
                            # Ensure correct shape (H, W, C) and keep as torch tensor
                            if len(rgb_image.shape) == 3 and rgb_image.shape[2] in [3, 4]:
                                # If RGBA, convert to RGB
                                if rgb_image.shape[2] == 4:
                                    rgb_image = rgb_image[:, :, :3]
                                break
                    
                    except Exception as camera_error:
                        continue
            
            # If no camera found, create dummy image as torch tensor
            if rgb_image is None:
                rgb_image = torch.zeros((480, 640, 3), dtype=torch.float32, device=env.device)
            
            # Use the actual task description text
            task_description = self.task_description
            
            return {
                "joint_positions": joint_pos,           # Raw 43-joint positions as torch tensor
                "rgb_image": rgb_image,                  # Raw camera image as torch tensor (H, W, C)
                "task_description": task_description     # Task description string
            }
            
        except Exception as e:
            print(f"[{self.name}] Failed to collect simulation observations: {e}")
            return None

    def _convert_to_gr00t_observation(self, sim_observation: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Convert simulation observation to GR00T policy input format.
        
        This method transforms raw simulation data into the structured format 
        expected by the GR00T policy, including:
        
        1. Joint state extraction: Only arms/hands (28 joints) from 43 total sim joints
        2. Image format conversion: torch tensor -> numpy uint8 with temporal dimension
        3. Task description formatting: String -> list format for temporal consistency
        
        Args:
            sim_observation: Dict containing:
                - "joint_positions": torch.Tensor with 43 joint positions
                - "rgb_image": torch.Tensor (H, W, C) with camera image
                - "task_description": str with task description
        
        Returns:
            Dict with GR00T policy format:
                - "state.left_arm": (1, 7) joint positions
                - "state.right_arm": (1, 7) joint positions  
                - "state.left_hand": (1, 7) joint positions
                - "state.right_hand": (1, 7) joint positions
                - "video.rs_view": (1, H, W, 3) uint8 image
                - "annotation.human.task_description": [str] task description
        """
        """Convert simulation observation to GR00T policy input format"""
        try:
            joint_pos = sim_observation["joint_positions"]  # torch tensor
            rgb_image = sim_observation["rgb_image"]         # torch tensor
            task_description = sim_observation["task_description"]
            
            # Convert joint positions from torch tensor to numpy
            if isinstance(joint_pos, torch.Tensor):
                joint_pos_np = joint_pos.detach().cpu().numpy()
            else:
                joint_pos_np = joint_pos
            
            # Convert image from torch tensor to numpy
            if isinstance(rgb_image, torch.Tensor):
                rgb_image_np = rgb_image.detach().cpu().numpy()
                
                # Ensure the image is in the correct format (uint8, RGB)
                if rgb_image_np.dtype != np.uint8:
                    # Convert from float [0,1] to uint8 [0,255] if needed
                    if rgb_image_np.max() <= 1.0:
                        rgb_image_np = (rgb_image_np * 255).astype(np.uint8)
                    else:
                        rgb_image_np = rgb_image_np.astype(np.uint8)
            else:
                rgb_image_np = rgb_image
            
            # Extract only the joints needed for GR00T (arms and hands - 28 dimensions total)
            # Use the actual joint indices from simulation based on debugging results
            state_dict = {}
            
            if len(joint_pos_np) >= 43:
                # Extract joints using the correct indices
                state_dict["left_arm"] = joint_pos_np[self.sim_joint_indices["left_arm"]]     # indices [11, 15, 19, 21, 23, 25, 27]
                state_dict["right_arm"] = joint_pos_np[self.sim_joint_indices["right_arm"]]   # indices [12, 16, 20, 22, 24, 26, 28]
                state_dict["left_hand"] = joint_pos_np[self.sim_joint_indices["left_hand"]]   # indices [31, 37, 41, 30, 36, 29, 35]
                state_dict["right_hand"] = joint_pos_np[self.sim_joint_indices["right_hand"]] # indices [34, 40, 42, 33, 39, 32, 38]
            else:
                # Default values if not enough joints
                state_dict["left_arm"] = np.zeros(7, dtype=np.float32)
                state_dict["right_arm"] = np.zeros(7, dtype=np.float32)
                state_dict["left_hand"] = np.zeros(7, dtype=np.float32)
                state_dict["right_hand"] = np.zeros(7, dtype=np.float32)
            
            # Return data in the format expected by GR00T policy transforms
            # Add temporal dimension (T=1) for each modality as expected by GR00T
            gr00t_observation = {
                "state.left_arm": state_dict["left_arm"][np.newaxis, :],      # (1, 7)
                "state.right_arm": state_dict["right_arm"][np.newaxis, :],    # (1, 7)
                "state.left_hand": state_dict["left_hand"][np.newaxis, :],    # (1, 7)
                "state.right_hand": state_dict["right_hand"][np.newaxis, :],  # (1, 7)
                "video.rs_view": rgb_image_np[np.newaxis, :, :, :],           # (1, H, W, C)
                "annotation.human.task_description": [task_description]       # text wrapped in list
            }
            
            return gr00t_observation
            
        except Exception as e:
            print(f"[{self.name}] Failed to convert to GR00T observation: {e}")
            return None

    def _convert_to_sim_action(self, gr00t_action: Dict[str, Any], env) -> Optional[torch.Tensor]:
        """
        Map GR00T action to simulation joint space.
        
        This method converts GR00T policy outputs (28 joint actions) to the full 
        simulation action space (43 joints). Only arm and hand joints are controlled,
        while leg and waist joints remain at their default values (zeros).
        
        Args:
            gr00t_action: Dict containing GR00T policy outputs:
                - "action.left_arm": (batch, horizon, 7) arm joint actions
                - "action.right_arm": (batch, horizon, 7) arm joint actions
                - "action.left_hand": (batch, horizon, 7) hand joint actions  
                - "action.right_hand": (batch, horizon, 7) hand joint actions
            env: Simulation environment for joint name lookup
            
        Returns:
            torch.Tensor: (1, 43) full simulation action tensor, or None if failed
            
        Note:
            - Uses joint name mapping from self.sim_joint_groups
            - Takes first action from policy horizon (action[0])
            - Uncontrolled joints (legs/waist) default to zero
        """
        try:
            # Get all joint names from simulation (cache this if called frequently)
            all_joint_names = env.scene["robot"].data.joint_names
            
            # Initialize full action tensor (43 joints) - zeros for uncontrolled joints
            full_action = torch.zeros(len(all_joint_names), device=env.device, dtype=torch.float32)
            
            # Pre-built joint name to index mapping for efficiency
            if not hasattr(self, '_joint_to_index'):
                self._joint_to_index = {name: i for i, name in enumerate(all_joint_names)}
            
            # Map each joint group from GR00T action to simulation
            for group_name in ["left_arm", "right_arm", "left_hand", "right_hand"]:
                action_key = f"action.{group_name}"
                
                if action_key not in gr00t_action:
                    print(f"[{self.name}] Warning: Missing action key {action_key}")
                    continue
                
                # Get action for this group
                group_action = gr00t_action[action_key]
                
                # Convert to tensor if needed
                if isinstance(group_action, np.ndarray):
                    group_action = torch.from_numpy(group_action).to(env.device)
                
                # Extract first action from sequence: [batch, horizon, joints] -> [joints]
                if len(group_action.shape) == 3:  # (batch, action_horizon, joint_dim)
                    group_action_vec = group_action[0, 0, :]  # Take first batch, first timestep
                elif len(group_action.shape) == 2:  # (action_horizon, joint_dim)
                    group_action_vec = group_action[0, :]  # Take first timestep
                else:  # Already (joint_dim,)
                    group_action_vec = group_action
                
                # Map to simulation joints
                if group_name in self.sim_joint_groups:
                    sim_joint_names = self.sim_joint_groups[group_name]
                    
                    for i, joint_name in enumerate(sim_joint_names):
                        if joint_name in self._joint_to_index and i < len(group_action_vec):
                            sim_idx = self._joint_to_index[joint_name]
                            full_action[sim_idx] = group_action_vec[i]
                else:
                    print(f"[{self.name}] Warning: No simulation joint mapping for {group_name}")
            
            return full_action.unsqueeze(0)  # Add batch dimension: [43] -> [1, 43]
            
        except Exception as e:
            print(f"[{self.name}] Failed to map action: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def get_action(self, env) -> Optional[torch.Tensor]:
        """
        Get action from GR00T policy given current environment state.
        
        This method implements action queue mechanism:
        1. If action queue is empty, run policy inference to generate H actions
        2. Store H actions in queue and return the first one
        3. For subsequent calls, return actions from queue until empty
        4. Only run new inference when queue is depleted
        
        Args:
            env: Simulation environment instance
            
        Returns:
            torch.Tensor: (1, 43) action tensor for simulation, or None if failed
            
        Note:
            - Reduces policy inference frequency by factor of action_horizon (16x)
            - Maintains temporal consistency by using sequential actions
            - Falls back to immediate inference if queue mechanism fails
        """
        try:
            self.step_count += 1
            
            # Initialize joint mapping on first call
            if not hasattr(self, '_joint_name_to_index'):
                self._initialize_joint_mapping(env)
            
            # Check if we have actions in queue
            if len(self.action_queue) > 0:
                # Use next action from queue
                sim_action = self.action_queue.popleft()
                
                return sim_action
            
            # Queue is empty - need to run policy inference
            print(f"[{self.name}] Action queue empty, running policy inference #{self.inference_count + 1}...")
            self.inference_count += 1
            
            # Step 1: Collect raw observations from simulation environment
            sim_observation = self._get_sim_observations(env)
            if sim_observation is None:
                return None
            
            # Step 2: Convert simulation observation to GR00T format
            gr00t_observation = self._convert_to_gr00t_observation(sim_observation)
            if gr00t_observation is None:
                return None
            
            # Step 3: Get action sequence from GR00T policy (returns H=16 actions)
            gr00t_action = self.policy.get_action(gr00t_observation)
            
            # Check GR00T action for NaN/Inf values (GR00T returns numpy arrays)
            for key, value in gr00t_action.items():
                if isinstance(value, np.ndarray):
                    # Check for NaN/Inf in numpy array
                    nan_count = np.sum(np.isnan(value))
                    inf_count = np.sum(np.isinf(value))
                    
                    if nan_count > 0:
                        print(f"[{self.name}] ERROR: {nan_count} NaN values in {key}")
                    if inf_count > 0:
                        print(f"[{self.name}] ERROR: {inf_count} Inf values in {key}")
            
            # Step 4: Convert all H actions to simulation format and store in queue
            actions_generated = 0
            
            # First, determine the actual action horizon from the GR00T output (numpy arrays)
            actual_horizon = 1  # Default to 1 if we can't determine
            for key, value in gr00t_action.items():
                if isinstance(value, np.ndarray) and len(value.shape) == 2:
                    # GR00T returns (horizon, joints) = (16, 7)
                    if value.shape[0] == self.action_horizon:
                        actual_horizon = value.shape[0]
                        break
                        
            for step_idx in range(actual_horizon):
                # Extract action for this timestep from each joint group
                timestep_action = {}
                valid_groups = 0
                
                for group_name in ["left_arm", "right_arm", "left_hand", "right_hand"]:
                    action_key = f"action.{group_name}"
                    if action_key in gr00t_action:
                        group_action = gr00t_action[action_key]
                        
                        # Extract action for this timestep: GR00T returns numpy arrays
                        # Expected shape: (horizon, joints) = (16, 7)
                        extracted_action = None
                        
                        if isinstance(group_action, np.ndarray):
                            if len(group_action.shape) == 2:
                                if group_action.shape[0] == self.action_horizon:  # (horizon, joints)
                                    extracted_action = group_action[step_idx:step_idx+1, :]
                                elif step_idx == 0:  # (batch, joints) - only use for first step
                                    extracted_action = group_action
                            elif len(group_action.shape) == 1 and step_idx == 0:  # (joints,) - only for first step
                                extracted_action = group_action[np.newaxis, :]
                        else:
                            print(f"[{self.name}] WARNING: Unexpected action type {type(group_action)} for {action_key}")
                        
                        if extracted_action is not None:
                            timestep_action[action_key] = extracted_action
                            valid_groups += 1
                        else:
                            print(f"[{self.name}] WARNING: Could not extract action for {action_key} at step {step_idx}")
                
                # Convert this timestep's action to simulation format
                if valid_groups > 0:
                    sim_action = self._convert_to_sim_action(timestep_action, env)
                    if sim_action is not None:
                        self.action_queue.append(sim_action)
                        actions_generated += 1
                else:
                    print(f"[{self.name}] WARNING: No valid actions for timestep {step_idx}")
                    break  # Stop if we can't extract valid actions
            
            print(f"[{self.name}] Generated {actions_generated}/{actual_horizon} actions from policy inference #{self.inference_count}")
            
            # Return the first action from the newly populated queue
            if len(self.action_queue) > 0:
                sim_action = self.action_queue.popleft()
                return sim_action
            else:
                print(f"[{self.name}] WARNING: Failed to generate any valid actions!")
                return None
            
        except Exception as e:
            print(f"[{self.name}] Failed to get action: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def get_queue_status(self) -> Dict[str, Any]:
        """Get current action queue status"""
        return {
            "queue_length": len(self.action_queue) if hasattr(self, 'action_queue') else 0,
            "inference_count": getattr(self, 'inference_count', 0),
            "step_count": getattr(self, 'step_count', 0),
            "efficiency": (self.step_count / self.inference_count) if hasattr(self, 'inference_count') and self.inference_count > 0 else 0
        }
    
    def clear_action_queue(self):
        """Clear the action queue (useful for reset/debugging)"""
        if hasattr(self, 'action_queue'):
            queue_size = len(self.action_queue)
            self.action_queue.clear()
            print(f"[{self.name}] Manually cleared action queue (had {queue_size} actions)")
    
    def cleanup(self):
        """Clean up resources"""
        # Clear action queue
        if hasattr(self, 'action_queue'):
            self.action_queue.clear()
            print(f"[{self.name}] Cleared action queue")
        
        print(f"[{self.name}] Total policy inferences: {getattr(self, 'inference_count', 0)}")
        print(f"[{self.name}] Total steps: {getattr(self, 'step_count', 0)}")
        if hasattr(self, 'inference_count') and self.inference_count > 0:
            inference_efficiency = self.step_count / self.inference_count
            print(f"[{self.name}] Inference efficiency: {inference_efficiency:.1f} steps/inference")
        
        print(f"[{self.name}] GR00T policy cleanup completed")

    def debug_joint_order(self, env):
        """Debug function to print joint names and their indices"""
        try:
            robot = env.scene["robot"]
            joint_names = robot.data.joint_names
            
            print(f"[{self.name}] Total joints: {len(joint_names)}")
            print(f"[{self.name}] Joint order from robot.data.joint_names:")
            
            for i, joint_name in enumerate(joint_names):
                print(f"[{self.name}] {i:2d}: {joint_name}")
            
            # Also check if we can get joint positions to verify the shape
            joint_pos = robot.data.joint_pos
            print(f"[{self.name}] Joint positions shape: {joint_pos.shape}")
            
            # Map joint names to our expected groups using our sim_joint_indices
            print(f"\n[{self.name}] Mapping to our joint groups:")
            
            # Check our sim_joint_indices mapping
            for group_name, indices in self.sim_joint_indices.items():
                print(f"[{self.name}] {group_name}:")
                for i, idx in enumerate(indices):
                    if idx < len(joint_names):
                        joint_name = joint_names[idx]
                        expected_name = self.sim_joint_groups[group_name][i] if group_name in self.sim_joint_groups and i < len(self.sim_joint_groups[group_name]) else "N/A"
                        match_status = "✓" if joint_name == expected_name else "✗"
                        print(f"[{self.name}]   index {idx}: {joint_name} (expected: {expected_name}) {match_status}")
                    else:
                        print(f"[{self.name}]   index {idx}: INDEX OUT OF RANGE")
                        
        except Exception as e:
            print(f"[{self.name}] Error in debug_joint_order: {e}")
            import traceback
            traceback.print_exc()
    
    def _initialize_joint_mapping(self, env):
        """Initialize joint name to index mapping from environment (for action mapping only)"""
        try:
            robot = env.scene["robot"]
            joint_names = robot.data.joint_names
            
            # Create joint name to index mapping for action mapping
            self._joint_name_to_index = {name: i for i, name in enumerate(joint_names)}
            
            print(f"[{self.name}] Initialized joint mapping with {len(joint_names)} joints")
            
            # Debug: Print joint order for verification
            if not hasattr(self, '_joint_order_printed'):
                self.debug_joint_order(env)
                self._joint_order_printed = True
                
        except Exception as e:
            print(f"[{self.name}] Failed to initialize joint mapping: {e}")
            self._joint_name_to_index = {}
    
# Legacy compatibility
class PolicyActionProvider(GR00TActionProvider):
    """Legacy PolicyActionProvider - redirects to GR00TActionProvider"""
    
    def __init__(self, policy_model=None, observation_processor=None, checkpoint_path=None, device="cuda"):
        if checkpoint_path is None:
            checkpoint_path = "/home/eric/sequor_robotics/sequor_vla/Isaac-GR00T/checkpoints/checkpoint-15000"
        super().__init__(checkpoint_path=checkpoint_path, device=device)
        print(f"[{self.name}] Using GR00T policy implementation")
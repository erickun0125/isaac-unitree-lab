# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0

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
        
        print(f"[{self.name}] Task description: '{self.task_description}'")
        
        # Initialize current observation (only current frame, no history)
        self.current_observation = {
            "video": None,
            "state": None,
            "annotation": None
        }
        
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
            self._check_checkpoint_future_tokens(self.checkpoint_path)
            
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
            self._check_and_fix_model_weights()
            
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
        """Setup joint mapping from GR00T action to Unitree G1 simulation"""
        # GR00T action indices based on unitree_g1__modality.json
        # Only use arm and hand joints for unitree_g1 config
        self.gr00t_joint_groups = {
            "left_arm": {"start": 0, "end": 7},    # 7 joints
            "right_arm": {"start": 7, "end": 14},  # 7 joints 
            "left_hand": {"start": 14, "end": 21}, # 7 joints
            "right_hand": {"start": 21, "end": 28} # 7 joints
        }
        
        # Simulation joint names for G1 with Dex3/Inspire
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
        
        # Full joint mapping for simulation (43 joints total)
        self.full_sim_joint_groups = {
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
    
    def _collect_observations(self, env) -> Dict[str, Any]:
        """Collect observations from the environment"""
        try:
            # Get robot state (joint positions)
            robot = env.scene["robot"]
            joint_pos_data = robot.data.joint_pos
            
            # Safe indexing
            if hasattr(joint_pos_data, 'shape') and len(joint_pos_data.shape) > 0 and joint_pos_data.shape[0] > 0:
                joint_pos = joint_pos_data[0].cpu().numpy()
            else:
                print(f"[{self.name}] Using default joint positions")
                joint_pos = np.zeros(43, dtype=np.float32)
            
            # Extract only the joints needed for GR00T (arms and hands - 28 dimensions total)
            state_dict = {}
            
            # Map from full 43-joint simulation to GR00T's expected joint groups
            if len(joint_pos) >= 43:
                # Extract joints based on full_sim_joint_groups indices
                state_dict["left_arm"] = joint_pos[15:22]    # 7 joints
                state_dict["right_arm"] = joint_pos[29:36]   # 7 joints  
                state_dict["left_hand"] = joint_pos[22:29]   # 7 joints
                state_dict["right_hand"] = joint_pos[36:43]  # 7 joints
            else:
                # Default values if not enough joints
                state_dict["left_arm"] = np.zeros(7, dtype=np.float32)
                state_dict["right_arm"] = np.zeros(7, dtype=np.float32)
                state_dict["left_hand"] = np.zeros(7, dtype=np.float32)
                state_dict["right_hand"] = np.zeros(7, dtype=np.float32)
            
            # Get real camera images from the environment
            rgb_image = self._get_camera_image(env)
            
            # Use the actual task description text instead of hardcoded 0
            task_description = self.task_description
            
            return {
                "state": state_dict,
                "video": rgb_image,
                "annotation": task_description
            }
            
        except Exception as e:
            print(f"[{self.name}] Failed to collect observations: {e}")
            return None
    
    def _get_camera_image(self, env) -> np.ndarray:
        """Get camera image from the environment"""
        try:
            # List of possible camera names in order of preference
            camera_names = ["front_camera", "left_wrist_camera", "right_wrist_camera"]
            
            # Try to find an available camera
            for camera_name in camera_names:
                if camera_name in env.scene.keys():
                    try:
                        # Get RGB image from camera
                        camera_data = env.scene[camera_name].data.output["rgb"]
                        
                        if camera_data is not None and len(camera_data.shape) >= 3:
                            # Take the first batch if batched: [batch, height, width, channels]
                            if len(camera_data.shape) == 4:
                                rgb_image = camera_data[0].cpu().numpy()
                            else:
                                rgb_image = camera_data.cpu().numpy()
                            
                            # Ensure the image is in the correct format (uint8, RGB)
                            if rgb_image.dtype != np.uint8:
                                # Convert from float [0,1] to uint8 [0,255] if needed
                                if rgb_image.max() <= 1.0:
                                    rgb_image = (rgb_image * 255).astype(np.uint8)
                                else:
                                    rgb_image = rgb_image.astype(np.uint8)
                            
                            # Ensure correct shape (H, W, C)
                            if len(rgb_image.shape) == 3 and rgb_image.shape[2] in [3, 4]:
                                # If RGBA, convert to RGB
                                if rgb_image.shape[2] == 4:
                                    rgb_image = rgb_image[:, :, :3]
                                
                                print(f"[{self.name}] Using camera '{camera_name}' with shape: {rgb_image.shape}")
                                return rgb_image
                    
                    except Exception as camera_error:
                        print(f"[{self.name}] Failed to get image from {camera_name}: {camera_error}")
                        continue
            
            # If no camera found or all failed, list available scene entities
            print(f"[{self.name}] No suitable camera found. Available scene entities: {list(env.scene.keys())}")
            
            # Try any entity with 'camera' in the name
            for entity_name in env.scene.keys():
                if 'camera' in entity_name.lower():
                    try:
                        camera_data = env.scene[entity_name].data.output["rgb"]
                        if camera_data is not None:
                            if len(camera_data.shape) == 4:
                                rgb_image = camera_data[0].cpu().numpy()
                            else:
                                rgb_image = camera_data.cpu().numpy()
                            
                            if rgb_image.dtype != np.uint8:
                                if rgb_image.max() <= 1.0:
                                    rgb_image = (rgb_image * 255).astype(np.uint8)
                                else:
                                    rgb_image = rgb_image.astype(np.uint8)
                            
                            if len(rgb_image.shape) == 3 and rgb_image.shape[2] >= 3:
                                rgb_image = rgb_image[:, :, :3]
                                print(f"[{self.name}] Using fallback camera '{entity_name}' with shape: {rgb_image.shape}")
                                return rgb_image
                                
                    except Exception as e:
                        continue
            
            # If still no camera found, create dummy image
            print(f"[{self.name}] No camera images available, using dummy image")
            return np.zeros((480, 640, 3), dtype=np.uint8)
            
        except Exception as e:
            print(f"[{self.name}] Failed to get camera image: {e}")
            return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def _prepare_policy_input(self) -> Dict[str, Any]:
        """Prepare input for GR00T policy"""
        try:
            if self.current_observation["state"] is None:
                print(f"[{self.name}] No current observation available")
                return None
            
            # Prepare state data - GR00T expects concatenated state arrays with proper keys
            state_dict = self.current_observation["state"]
            
            # Check for NaN/Inf in state data and ensure proper dtype with normalization
            for group_name, joint_data in state_dict.items():
                # Ensure float32 dtype
                joint_data = joint_data.astype(np.float32)
                
                # Clip extreme values to prevent numerical issues
                joint_data = np.clip(joint_data, -10.0, 10.0)
                
                # Replace any remaining NaN/Inf with zeros
                if np.any(np.isnan(joint_data)) or np.any(np.isinf(joint_data)):
                    print(f"[{self.name}] WARNING: NaN/Inf detected in {group_name}, replacing with zeros")
                    joint_data = np.nan_to_num(joint_data, nan=0.0, posinf=0.0, neginf=0.0)
                
                # Apply gentle normalization (assuming joint angles in radians)
                # Normalize to roughly [-1, 1] range for better numerical stability
                joint_data = np.tanh(joint_data)
                
                state_dict[group_name] = joint_data
                print(f"[{self.name}] {group_name} stats: min={np.min(joint_data):.4f}, max={np.max(joint_data):.4f}, mean={np.mean(joint_data):.4f}")
            
            # GR00T Transform expects concatenated state, not individual joint groups
            # Concatenate all joint groups in the expected order: left_arm, right_arm, left_hand, right_hand
            concatenated_state = np.concatenate([
                state_dict["left_arm"],    # 7 joints
                state_dict["right_arm"],   # 7 joints
                state_dict["left_hand"],   # 7 joints
                state_dict["right_hand"]   # 7 joints
            ], axis=0)  # Total: 28 joints
            
            print(f"[{self.name}] Concatenated state shape: {concatenated_state.shape}")
            
            # Add temporal dimension for state_horizon=1: (28,) -> (1, 28)
            state_input = concatenated_state[np.newaxis, :].astype(np.float32)
            
            # Prepare video data
            video_data = self.current_observation["video"]
            
            # GR00T model expects video resolution (480, 640) - do NOT resize to 224x224
            target_height, target_width = 480, 640
            
            # Resize video to model expected size (480, 640) if needed
            if video_data.shape[:2] != (target_height, target_width):
                from PIL import Image
                # Convert to PIL Image, resize, and convert back
                pil_image = Image.fromarray(video_data)
                pil_image = pil_image.resize((target_width, target_height), Image.LANCZOS)
                video_data = np.array(pil_image, dtype=np.uint8)
                print(f"[{self.name}] Resized video from original to {target_height}x{target_width}")
            
            # Ensure uint8 dtype
            if video_data.dtype != np.uint8:
                # If it's float in [0,1], convert to uint8
                if video_data.max() <= 1.0:
                    video_data = (video_data * 255).astype(np.uint8)
                else:
                    video_data = np.clip(video_data, 0, 255).astype(np.uint8)
            
            # Check video data
            if np.any(np.isnan(video_data.astype(np.float32))):
                print(f"[{self.name}] WARNING: NaN detected in video data")
                video_data = np.zeros((target_height, target_width, 3), dtype=np.uint8)
                print(f"[{self.name}] Replaced video with zeros")
            
            print(f"[{self.name}] Video stats: min={np.min(video_data)}, max={np.max(video_data)}, mean={np.mean(video_data):.2f}, shape={video_data.shape}")
            
            # Add temporal dimension: (H, W, C) -> (1, H, W, C)
            video_input = video_data[np.newaxis, :, :, :]
            
            # Prepare annotation data - GR00T expects raw text with temporal dimension
            annotation_data = self.current_observation["annotation"]
            # GR00T Transform expects text string wrapped in a list for temporal dimension
            # Following the pattern from eval_lerobot.py: text -> [text]
            
            # Prepare policy input in the format expected by GR00T transform
            policy_input = {
                "state.left_arm": state_input[:, 0:7],      # (1, 7)
                "state.right_arm": state_input[:, 7:14],    # (1, 7)
                "state.left_hand": state_input[:, 14:21],   # (1, 7)
                "state.right_hand": state_input[:, 21:28],  # (1, 7)
                "video.rs_view": video_input,               # (1, H, W, C)
                "annotation.human.task_description": [annotation_data]  # text wrapped in list for temporal dimension
            }
            
            print(f"[{self.name}] Prepared policy input successfully")
            for key, value in policy_input.items():
                if hasattr(value, 'shape'):
                    print(f"  {key}: {value.shape}, dtype: {value.dtype}")
                    # Final check for NaN/Inf in policy input (only for numeric data)
                    if isinstance(value, np.ndarray) and value.dtype in [np.float32, np.float64]:
                        if np.any(np.isnan(value)):
                            print(f"    ERROR: NaN in {key}")
                            return None
                        if np.any(np.isinf(value)):
                            print(f"    ERROR: Inf in {key}")
                            return None
                else:
                    # Handle text annotations
                    if isinstance(value, str):
                        print(f"  {key}: text='{value[:50]}...' (length: {len(value)})")
                    elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], str):
                        text = value[0]
                        print(f"  {key}: text_list='{text[:50]}...' (length: {len(text)})")
                    else:
                        print(f"  {key}: {type(value)}")
            
            return policy_input
            
        except Exception as e:
            print(f"[{self.name}] Failed to prepare policy input: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _map_action_to_simulation(self, gr00t_action: Dict[str, Any], env) -> torch.Tensor:
        """Map GR00T action to simulation joint space"""
        try:
            # GR00T returns individual action keys for each joint group
            # Expected keys: "action.left_arm", "action.right_arm", "action.left_hand", "action.right_hand"
            
            print(f"[{self.name}] GR00T action keys: {list(gr00t_action.keys())}")
            
            # Get all joint names from simulation
            all_joint_names = env.scene["robot"].data.joint_names
            joint_to_index = {name: i for i, name in enumerate(all_joint_names)}
            
            # Initialize full action tensor (43 joints)
            full_action = torch.zeros(len(all_joint_names), device=env.device)
            
            # Map each joint group from GR00T action to simulation
            for group_name in ["left_arm", "right_arm", "left_hand", "right_hand"]:
                action_key = f"action.{group_name}"
                
                if action_key in gr00t_action:
                    # Get action for this group - shape is (batch, action_horizon, joint_dim)
                    group_action = gr00t_action[action_key]
                    
                    # Convert to tensor if it's numpy array
                    if isinstance(group_action, np.ndarray):
                        group_action = torch.from_numpy(group_action).to(env.device)
                    
                    print(f"[{self.name}] {action_key} shape: {group_action.shape}")
                    
                    # Handle different tensor shapes
                    if len(group_action.shape) == 3:  # (batch, action_horizon, joint_dim)
                        group_action_vec = group_action[0, 0, :]  # Take first batch, first action: (joint_dim,)
                    elif len(group_action.shape) == 2:  # (action_horizon, joint_dim)
                        group_action_vec = group_action[0, :]  # Take first action: (joint_dim,)
                    else:  # (joint_dim,)
                        group_action_vec = group_action
                    
                    print(f"[{self.name}] {action_key} action_vec shape: {group_action_vec.shape}")
                    
                    # Get simulation joint names for this group
                    if group_name in self.sim_joint_groups:
                        sim_joint_names = self.sim_joint_groups[group_name]
                        
                        # Map to simulation joints
                        for i, joint_name in enumerate(sim_joint_names):
                            if joint_name in joint_to_index and i < len(group_action_vec):
                                sim_idx = joint_to_index[joint_name]
                                # Ensure we're assigning a scalar value
                                action_value = group_action_vec[i].item() if group_action_vec[i].numel() == 1 else group_action_vec[i]
                                full_action[sim_idx] = action_value
                    else:
                        print(f"[{self.name}] Warning: No simulation joint mapping for {group_name}")
                else:
                    print(f"[{self.name}] Warning: Missing action key {action_key}")
            
            print(f"[{self.name}] Mapped action successfully, full_action shape: {full_action.shape}")
            return full_action.unsqueeze(0)  # Add batch dimension
            
        except Exception as e:
            print(f"[{self.name}] Failed to map action: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def get_action(self, env) -> Optional[torch.Tensor]:
        """Get action from GR00T policy"""
        try:
            self.step_count += 1
            
            # Collect current observations
            obs = self._collect_observations(env)
            if obs is None:
                return None
            
            # Update current observation (no history needed)
            self.current_observation = obs
            
            # Prepare policy input
            policy_input = self._prepare_policy_input()
            if policy_input is None:
                return None
            print(f"[{self.name}] policy_input: {policy_input}")
            # Get action from GR00T policy
            gr00t_action = self.policy.get_action(policy_input)
            
            print(f"[{self.name}] gr00t_action keys: {list(gr00t_action.keys())}")
            
            # Check GR00T action for NaN/Inf values
            for key, value in gr00t_action.items():
                if hasattr(value, 'shape'):
                    print(f"[{self.name}] {key} shape: {value.shape}, dtype: {value.dtype}")
                    if isinstance(value, (torch.Tensor, np.ndarray)):
                        # Convert to numpy if torch tensor
                        if isinstance(value, torch.Tensor):
                            value_np = value.detach().cpu().numpy()
                        else:
                            value_np = value
                        
                        # Check for NaN/Inf
                        nan_count = np.sum(np.isnan(value_np))
                        inf_count = np.sum(np.isinf(value_np))
                        
                        if nan_count > 0:
                            print(f"[{self.name}] ERROR: {nan_count} NaN values in {key}")
                            print(f"[{self.name}] Sample values: {value_np.flatten()[:10]}")
                        if inf_count > 0:
                            print(f"[{self.name}] ERROR: {inf_count} Inf values in {key}")
                        
                        # Print statistics
                        if nan_count == 0 and inf_count == 0:
                            print(f"[{self.name}] {key} stats: min={np.min(value_np):.4f}, max={np.max(value_np):.4f}, mean={np.mean(value_np):.4f}")
                        else:
                            # Filter out NaN/Inf for stats
                            valid_values = value_np[~(np.isnan(value_np) | np.isinf(value_np))]
                            if len(valid_values) > 0:
                                print(f"[{self.name}] {key} valid stats: min={np.min(valid_values):.4f}, max={np.max(valid_values):.4f}, mean={np.mean(valid_values):.4f}")
                            else:
                                print(f"[{self.name}] {key} has NO valid values!")
            
            # Map to simulation joint space
            sim_action = self._map_action_to_simulation(gr00t_action, env)
            
            if sim_action is not None:
                # Check final simulation action for NaN/Inf
                sim_action_np = sim_action.detach().cpu().numpy()
                nan_count = np.sum(np.isnan(sim_action_np))
                inf_count = np.sum(np.isinf(sim_action_np))
                
                if nan_count > 0:
                    print(f"[{self.name}] ERROR: {nan_count} NaN values in final sim_action")
                    print(f"[{self.name}] Replacing NaN with zeros...")
                    sim_action = torch.nan_to_num(sim_action, nan=0.0, posinf=0.0, neginf=0.0)
                
                if inf_count > 0:
                    print(f"[{self.name}] ERROR: {inf_count} Inf values in final sim_action")
                    sim_action = torch.nan_to_num(sim_action, nan=0.0, posinf=0.0, neginf=0.0)
                
                print(f"[{self.name}] Final sim_action stats: min={torch.min(sim_action):.4f}, max={torch.max(sim_action):.4f}, mean={torch.mean(sim_action):.4f}")
            
            # Print status every 100 steps
            if self.step_count % 100 == 0:
                print(f"[{self.name}] Step {self.step_count}: Generated GR00T action")
            
            return sim_action
            
        except Exception as e:
            print(f"[{self.name}] Get GR00T action failed: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def cleanup(self):
        """Clean up resources"""
        print(f"[{self.name}] GR00T policy cleanup completed")

    def _validate_model(self):
        """Validate the GR00T model with dummy data to check for NaN issues"""
        try:
            print(f"[{self.name}] Validating GR00T model...")
            
            # Create dummy data with known good values - use correct video resolution!
            dummy_input = {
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
                dummy_action = self.policy.get_action(dummy_input)
                
                # Check for NaN in dummy output
                for key, value in dummy_action.items():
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


# Legacy compatibility
class PolicyActionProvider(GR00TActionProvider):
    """Legacy PolicyActionProvider - redirects to GR00TActionProvider"""
    
    def __init__(self, policy_model=None, observation_processor=None, checkpoint_path=None, device="cuda"):
        if checkpoint_path is None:
            checkpoint_path = "/home/eric/sequor_robotics/sequor_vla/Isaac-GR00T/checkpoints/checkpoint-15000"
        super().__init__(checkpoint_path=checkpoint_path, device=device)
        print(f"[{self.name}] Using GR00T policy implementation")
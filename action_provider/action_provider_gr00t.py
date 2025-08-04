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
    
    def __init__(self, checkpoint_path: str, device: str = "cuda", embodiment_tag: str = "new_embodiment"):
        super().__init__("GR00TActionProvider")
        
        if not GR00T_AVAILABLE:
            raise ImportError("GR00T is not available. Please ensure Isaac-GR00T is properly installed.")
        
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.embodiment_tag = embodiment_tag
        self.step_count = 0
        self.history_length = 4  # Typical history length for GR00T
        
        # Initialize observation history
        self.observation_history = {
            "video": [],
            "state": [],
            "annotation": []
        }
        
        print(f"[{self.name}] Initializing GR00T policy from {self.checkpoint_path}")
        
        # Load GR00T policy
        self._load_policy()
        
        # Setup joint mapping for Unitree G1
        self._setup_joint_mapping()
        
        print(f"[{self.name}] GR00T policy initialized successfully")
        
    def _load_policy(self):
        """Load GR00T policy model"""
        try:
            # Use fourier_gr1_arms_only config for Unitree G1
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
            
            print(f"[{self.name}] GR00T policy loaded successfully")
            
        except Exception as e:
            print(f"[{self.name}] Failed to load GR00T policy: {e}")
            raise
    
    def _setup_joint_mapping(self):
        """Setup joint mapping from GR00T action to Unitree G1 simulation"""
        # GR00T action indices based on unitree_g1__modality.json
        self.gr00t_joint_groups = {
            "left_leg": {"start": 0, "end": 6},
            "right_leg": {"start": 6, "end": 12},
            "waist": {"start": 12, "end": 15},
            "left_arm": {"start": 15, "end": 22},
            "left_hand": {"start": 22, "end": 29},
            "right_arm": {"start": 29, "end": 36},
            "right_hand": {"start": 36, "end": 43}
        }
        
        # Simulation joint names for G1 with Dex3/Inspire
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
    
    def _collect_observations(self, env) -> Dict[str, Any]:
        """Collect observations from the environment"""
        try:
            # Get robot state (joint positions)
            robot = env.scene["robot"]
            joint_pos_data = robot.data.joint_pos
            
            # 디버깅 정보 출력
            print(f"[{self.name}] joint_pos_data shape: {joint_pos_data.shape}")
            print(f"[{self.name}] joint_pos_data type: {type(joint_pos_data)}")
            
            # 안전한 인덱싱
            if hasattr(joint_pos_data, 'shape') and len(joint_pos_data.shape) > 0 and joint_pos_data.shape[0] > 0:
                joint_pos = joint_pos_data[0].cpu().numpy()
            else:
                # 빈 데이터인 경우 기본값 사용
                print(f"[{self.name}] Using default joint positions")
                joint_pos = np.zeros(43, dtype=np.float32)
            
            # Get camera images (if available) - 더 안전한 카메라 접근
            rgb_image = None
            
            # 카메라 접근을 완전히 건너뛰고 더미 이미지 사용
            print(f"[{self.name}] Skipping camera access to avoid errors")
            rgb_image = np.zeros((480, 640, 3), dtype=np.uint8)
            
            if rgb_image is None:
                # Create dummy image if no camera found
                print(f"[{self.name}] No camera found, using dummy image")
                rgb_image = np.zeros((480, 640, 3), dtype=np.uint8)
            
            # Create task description (dummy for now)
            task_description = 0  # Could be mapped from task name
            
            return {
                "state": joint_pos,
                "video": rgb_image,
                "annotation": task_description
            }
            
        except Exception as e:
            print(f"[{self.name}] Failed to collect observations: {e}")
            print(f"[{self.name}] Available scene entities: {list(env.scene.keys())}")
            return None
    
    def _update_history(self, obs: Dict[str, Any]):
        """Update observation history"""
        try:
            # Add current observation to history
            self.observation_history["state"].append(obs["state"])
            self.observation_history["video"].append(obs["video"])
            self.observation_history["annotation"].append(obs["annotation"])
            
            # Keep only recent history
            for key in self.observation_history:
                if len(self.observation_history[key]) > self.history_length:
                    self.observation_history[key] = self.observation_history[key][-self.history_length:]
            
        except Exception as e:
            print(f"[{self.name}] Failed to update history: {e}")
    
    def _prepare_policy_input(self) -> Dict[str, Any]:
        """Prepare input for GR00T policy"""
        try:
            # Check if we have enough history
            if len(self.observation_history["state"]) < self.history_length:
                # Pad with zeros if not enough history
                current_state = self.observation_history["state"][-1] if self.observation_history["state"] else np.zeros(43)
                current_video = self.observation_history["video"][-1] if self.observation_history["video"] else np.zeros((480, 640, 3), dtype=np.uint8)
                current_annotation = self.observation_history["annotation"][-1] if self.observation_history["annotation"] else 0
                
                # Pad history
                while len(self.observation_history["state"]) < self.history_length:
                    self.observation_history["state"].insert(0, current_state)
                    self.observation_history["video"].insert(0, current_video)
                    self.observation_history["annotation"].insert(0, current_annotation)
            
            # 최소 1개의 시퀀스 보장
            if len(self.observation_history["state"]) == 0:
                print(f"[{self.name}] No observation history, creating default")
                self.observation_history["state"] = [np.zeros(43)]
                self.observation_history["video"] = [np.zeros((480, 640, 3), dtype=np.uint8)]
                self.observation_history["annotation"] = [0]
            
            # Stack history into temporal dimension
            state_history = np.stack(self.observation_history["state"], axis=0)  # (T, state_dim)
            video_history = np.stack(self.observation_history["video"], axis=0)  # (T, H, W, C)
            annotation_history = np.array(self.observation_history["annotation"])  # (T,)
            
            # 시퀀스 길이 검증
            print(f"[{self.name}] State history shape: {state_history.shape}")
            if state_history.shape[0] == 0:
                print(f"[{self.name}] Empty state history, using default")
                state_history = np.zeros((1, 43))
                video_history = np.zeros((1, 480, 640, 3), dtype=np.uint8)
                annotation_history = np.array([0])
            
            # 배치 차원 추가 (GR00T 모델이 기대하는 형태)
            print(f"[{self.name}] Before adding batch dimension - state: {state_history.shape}, video: {video_history.shape}")
            state_history = state_history[np.newaxis, :, :]  # (1, T, state_dim)
            video_history = video_history[np.newaxis, :, :, :, :]  # (1, T, H, W, C)
            annotation_history = annotation_history[np.newaxis, :]  # (1, T)
            print(f"[{self.name}] After adding batch dimension - state: {state_history.shape}, video: {video_history.shape}")
            
            # Prepare policy input format - GR00T 모델이 기대하는 형태로 수정
            # 시퀀스 길이 검증 후 관절 그룹화
            print(f"[{self.name}] State history shape before slicing: {state_history.shape}")
            
            if state_history.shape[1] > 0:  # 시퀀스 길이 확인
                policy_input = {
                    "state.left_arm": state_history[:, :, 15:22],  # left_arm joints (7개)
                    "state.right_arm": state_history[:, :, 29:36],  # right_arm joints (7개)
                    "state.left_hand": state_history[:, :, 22:29],  # left_hand joints (7개)
                    "state.right_hand": state_history[:, :, 36:43],  # right_hand joints (7개)
                    "video.rs_view": video_history,
                    "annotation.human.task_description": annotation_history
                }
                print(f"[{self.name}] Created policy input with valid state history")
            else:
                # 기본값 사용
                print(f"[{self.name}] Using default policy input")
                policy_input = {
                    "state.left_arm": np.zeros((1, 1, 7)),
                    "state.right_arm": np.zeros((1, 1, 7)),
                    "state.left_hand": np.zeros((1, 1, 7)),
                    "state.right_hand": np.zeros((1, 1, 7)),
                    "video.rs_view": video_history,
                    "annotation.human.task_description": annotation_history
                }
            
            return policy_input
            
        except Exception as e:
            print(f"[{self.name}] Failed to prepare policy input: {e}")
            return None
    
    def _map_action_to_simulation(self, gr00t_action: Dict[str, Any], env) -> torch.Tensor:
        """Map GR00T action to simulation joint space"""
        try:
            # Extract action tensor
            action_tensor = gr00t_action["action"]  # Shape: (action_horizon, action_dim)
            
            # Use the first action in the horizon
            if len(action_tensor.shape) > 1:
                action_vec = action_tensor[0]  # Take first action
            else:
                action_vec = action_tensor
            
            # Get all joint names from simulation
            all_joint_names = env.scene["robot"].data.joint_names
            joint_to_index = {name: i for i, name in enumerate(all_joint_names)}
            
            # Initialize full action tensor
            full_action = torch.zeros(len(all_joint_names), device=env.device)
            
            # Map each joint group
            for group_name, gr00t_indices in self.gr00t_joint_groups.items():
                sim_joint_names = self.sim_joint_groups[group_name]
                
                start_idx = gr00t_indices["start"]
                end_idx = gr00t_indices["end"]
                
                # Extract GR00T action for this group
                gr00t_group_action = action_vec[start_idx:end_idx]
                
                # Map to simulation joints
                for i, joint_name in enumerate(sim_joint_names):
                    if joint_name in joint_to_index and i < len(gr00t_group_action):
                        sim_idx = joint_to_index[joint_name]
                        full_action[sim_idx] = gr00t_group_action[i]
            
            return full_action.unsqueeze(0)  # Add batch dimension
            
        except Exception as e:
            print(f"[{self.name}] Failed to map action: {e}")
            return None
    
    def get_action(self, env) -> Optional[torch.Tensor]:
        """Get action from GR00T policy"""
        try:
            self.step_count += 1
            
            # Collect current observations
            obs = self._collect_observations(env)
            if obs is None:
                return None
            
            # Update observation history
            self._update_history(obs)
            
            # Prepare policy input
            policy_input = self._prepare_policy_input()
            if policy_input is None:
                return None
            #print(f"[{self.name}] policy_input: {policy_input}")
            # Get action from GR00T policy
            gr00t_action = self.policy.get_action(policy_input)
            
            # Map to simulation joint space
            sim_action = self._map_action_to_simulation(gr00t_action, env)
            
            # Print status every 100 steps
            if self.step_count % 100 == 0:
                print(f"[{self.name}] Step {self.step_count}: Generated GR00T action")
            
            return sim_action
            
        except Exception as e:
            print(f"[{self.name}] Get GR00T action failed: {e}")
            return None
    
    def cleanup(self):
        """Clean up resources"""
        print(f"[{self.name}] GR00T policy cleanup completed")


# Legacy compatibility
class PolicyActionProvider(GR00TActionProvider):
    """Legacy PolicyActionProvider - redirects to GR00TActionProvider"""
    
    def __init__(self, policy_model=None, observation_processor=None, checkpoint_path=None, device="cuda"):
        if checkpoint_path is None:
            checkpoint_path = "/home/eric/sequor_robotics/sequor_vla/Isaac-GR00T/checkpoints/checkpoint-15000"
        super().__init__(checkpoint_path=checkpoint_path, device=device)
        print(f"[{self.name}] Using GR00T policy implementation")
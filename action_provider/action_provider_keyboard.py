# action_provider/action_provider_keyboard.py (새로 생성)
import pygame
import torch
import numpy as np
from action_provider.action_base import ActionProvider
from typing import Optional

class KeyboardActionProvider(ActionProvider):
    """키보드 기반 액션 제공자"""
    
    def __init__(self):
        super().__init__("KeyboardActionProvider")
        pygame.init()
        pygame.display.set_mode((400, 300))
        pygame.display.set_caption("Robot Keyboard Control")
        
        # 현재 관절 각도 (증분 제어용)
        self.current_angles = {
            # 좌팔
            "left_shoulder_pitch": 0.0,
            "left_shoulder_roll": 0.0, 
            "left_elbow": 0.0,
            # 우팔
            "right_shoulder_pitch": 0.0,
            "right_shoulder_roll": 0.0,
            "right_elbow": 0.0,
            # 덱스터러스 핸드 (간단화)
            "left_hand_close": 0.0,
            "right_hand_close": 0.0,
        }
        
        self.step_size = 0.05  # 각 키 누름당 각도 변화량
        
        print("키보드 제어 활성화!")
        print("조작법:")
        print("Q/A: 좌측 어깨 pitch")
        print("W/S: 좌측 어깨 roll") 
        print("E/D: 좌측 팔꿈치")
        print("U/J: 우측 어깨 pitch")
        print("I/K: 우측 어깨 roll")
        print("O/L: 우측 팔꿈치")
        print("Z/X: 좌측 핸드 열기/닫기")
        print("N/M: 우측 핸드 열기/닫기")
        print("ESC: 종료")
    
    def get_action(self, env) -> Optional[torch.Tensor]:
        # 키보드 이벤트 처리
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
        
        keys = pygame.key.get_pressed()
        
        # 키 입력에 따른 각도 업데이트
        if keys[pygame.K_q]:
            self.current_angles["left_shoulder_pitch"] += self.step_size
        if keys[pygame.K_a]:
            self.current_angles["left_shoulder_pitch"] -= self.step_size
            
        if keys[pygame.K_w]:
            self.current_angles["left_shoulder_roll"] += self.step_size
        if keys[pygame.K_s]:
            self.current_angles["left_shoulder_roll"] -= self.step_size
            
        if keys[pygame.K_e]:
            self.current_angles["left_elbow"] += self.step_size
        if keys[pygame.K_d]:
            self.current_angles["left_elbow"] -= self.step_size
            
        # 우측 팔
        if keys[pygame.K_u]:
            self.current_angles["right_shoulder_pitch"] += self.step_size
        if keys[pygame.K_j]:
            self.current_angles["right_shoulder_pitch"] -= self.step_size
            
        if keys[pygame.K_i]:
            self.current_angles["right_shoulder_roll"] += self.step_size
        if keys[pygame.K_k]:
            self.current_angles["right_shoulder_roll"] -= self.step_size
            
        if keys[pygame.K_o]:
            self.current_angles["right_elbow"] += self.step_size
        if keys[pygame.K_l]:
            self.current_angles["right_elbow"] -= self.step_size
            
        # 핸드 제어
        if keys[pygame.K_z]:
            self.current_angles["left_hand_close"] = min(1.0, self.current_angles["left_hand_close"] + 0.1)
        if keys[pygame.K_x]:
            self.current_angles["left_hand_close"] = max(0.0, self.current_angles["left_hand_close"] - 0.1)
            
        if keys[pygame.K_n]:
            self.current_angles["right_hand_close"] = min(1.0, self.current_angles["right_hand_close"] + 0.1)
        if keys[pygame.K_m]:
            self.current_angles["right_hand_close"] = max(0.0, self.current_angles["right_hand_close"] - 0.1)
        
        # ESC 키로 종료
        if keys[pygame.K_ESCAPE]:
            return None
        
        # 전체 관절 액션 구성
        all_joint_names = env.scene["robot"].data.joint_names
        full_action = torch.zeros(len(all_joint_names), device=env.device)
        
        # 관절 매핑 (실제 관절 이름에 맞춰 수정 필요)
        joint_mapping = {
            "left_shoulder_pitch_joint": self.current_angles["left_shoulder_pitch"],
            "left_shoulder_roll_joint": self.current_angles["left_shoulder_roll"],
            "left_elbow_joint": self.current_angles["left_elbow"],
            "right_shoulder_pitch_joint": self.current_angles["right_shoulder_pitch"],
            "right_shoulder_roll_joint": self.current_angles["right_shoulder_roll"],
            "right_elbow_joint": self.current_angles["right_elbow"],
        }
        
        # 덱스터러스 핸드 매핑 (간단화)
        hand_close_value = self.current_angles["left_hand_close"]
        dex3_joints = [
            "left_hand_thumb_0_joint", "left_hand_thumb_1_joint", "left_hand_thumb_2_joint",
            "left_hand_middle_0_joint", "left_hand_middle_1_joint",
            "left_hand_index_0_joint", "left_hand_index_1_joint"
        ]
        for joint in dex3_joints:
            joint_mapping[joint] = hand_close_value * 0.5  # 적절한 스케일링
            
        hand_close_value = self.current_angles["right_hand_close"]
        right_dex3_joints = [
            "right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
            "right_hand_middle_0_joint", "right_hand_middle_1_joint", 
            "right_hand_index_0_joint", "right_hand_index_1_joint"
        ]
        for joint in right_dex3_joints:
            joint_mapping[joint] = hand_close_value * 0.5
        
        # 관절 인덱스에 맞춰 액션 설정
        for i, joint_name in enumerate(all_joint_names):
            if joint_name in joint_mapping:
                full_action[i] = joint_mapping[joint_name]
        
        return full_action.unsqueeze(0)
# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0  

import torch
from dataclasses import MISSING

import isaaclab.envs.mdp as base_mdp
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
# Reuse mdp (observations/terminations) from the redblock env
from tasks.g1_tasks.touch_redblock_g1_29dof_dex3 import mdp

from tasks.common_config import G129dofRobotBaseCfg, CameraPresets
from robots.unitree import G129_CFG_WITH_DEX3_BASE_FIX
from tasks.common_event.event_manager import SimpleEvent, SimpleEventManager
from tasks.common_scene.base_scene_pickplace_redblock import TableRedBlockSceneCfg
import isaaclab.sim as sim_utils


@configclass
class DualBlockSceneCfg(TableRedBlockSceneCfg):
    """Scene with both red and blue blocks present."""
    # Define red object explicitly as 'object' with unified default position
    object = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=[-4.2, -4.05, 0.836],
            rot=[1, 0, 0, 0]
        ),
        spawn=sim_utils.CuboidCfg(
            size=(0.06, 0.06, 0.06),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=-0.15),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.01,
                rest_offset=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.0, 0.0), metallic=0
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="max",
                restitution_combine_mode="min",
                static_friction=10,
                dynamic_friction=1.5,
                restitution=0.01,
            ),
        ),
    )
    # Add a blue object (standalone definition) with the same unified default position
    object_blue = RigidObjectCfg(
        prim_path="/World/envs/env_.*/ObjectBlue",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=[-4.2, -4.05, 0.836],
            rot=[1, 0, 0, 0]
        ),
        spawn=sim_utils.CuboidCfg(
            size=(0.06, 0.06, 0.06),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.15),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.01,
                rest_offset=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.0, 0.0, 1.0), metallic=0
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="max",
                restitution_combine_mode="min",
                static_friction=10,
                dynamic_friction=1.5,
                restitution=0.01,
            ),
        ),
    )
    # Add the humanoid robot (same base config as touch_redblock)
    robot: ArticulationCfg = G129dofRobotBaseCfg.get_base_config(
        init_pos=(-4.2, -3.7, 0.76),
        init_rot=(0.7071, 0, 0, -0.7071),
        include_waist=False,
        hand_type="dex3",
        base_config=G129_CFG_WITH_DEX3_BASE_FIX,
        custom_joint_pos={
            # right arm
            "right_shoulder_pitch_joint": 0.0,
            "right_shoulder_roll_joint": 0.0,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 0.0,
            "right_wrist_roll_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "right_wrist_yaw_joint": 0.0,
            # left arm
            "left_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint": 0.0,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.0,
            "left_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
        },
    )
    # Cameras
    front_camera = CameraPresets.g1_front_camera()
    left_wrist_camera = CameraPresets.left_dex3_wrist_camera()
    right_wrist_camera = CameraPresets.right_dex3_wrist_camera()


@configclass
class ActionsCfg:
    joint_pos = base_mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=1.0, use_default_offset=True)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        robot_joint_state = ObsTerm(func=mdp.get_robot_boy_joint_states)
        robot_gipper_state = ObsTerm(func=mdp.get_robot_dex3_joint_states)
        camera_image = ObsTerm(func=mdp.get_camera_image)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    success = DoneTerm(func=mdp.check_touch_success)
    time_limit = DoneTerm(func=mdp.time_limit, params={"max_steps": 400})


@configclass
class EventCfg:
    reset_scene = EventTermCfg(
        func=base_mdp.reset_scene_to_default,
        mode="reset",
        params={"reset_joint_targets": True},
    )
    reset_red_object = EventTermCfg(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": [-0.2, -0.05], "y": [-0.2, -0.1]},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )
    reset_blue_object = EventTermCfg(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": [0.05, 0.13], "y": [-0.14, -0.13]},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object_blue"),
        },
    )


@configclass
class TouchRedOrBlueG129DEX3EnvCfg(ManagerBasedRLEnvCfg):
    scene: DualBlockSceneCfg = DualBlockSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events = EventCfg()
    commands = None
    rewards = None
    curriculum = None

    target_block: str = "blue"  # "red" or "blue"

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 4.0
        self.sim.dt = 0.002
        self.sim.render_interval = 1
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 32 * 1024
        self.sim.physx.friction_correlation_distance = 0.003
        self.sim.physx.enable_ccd = True
        self.sim.physx.gpu_constraint_solver_heavy_spring_enabled = True
        self.sim.physx.num_substeps = 4
        self.sim.physx.contact_offset = 0.01
        self.sim.physx.rest_offset = 0.001
        self.sim.physx.num_position_iterations = 16
        self.sim.physx.num_velocity_iterations = 4

        self.event_manager = SimpleEventManager()
        self.event_manager.register("reset_all_self", SimpleEvent(
            func=lambda env: base_mdp.reset_scene_to_default(
                env,
                torch.arange(env.num_envs, device=env.device))
        ))

        # Configure success function per selected block, with per-asset baselines and warm-up
        def success_fn(env):
            asset_name = "object_blue" if self.target_block == "blue" else "object"
            obj = env.scene[asset_name]
            object_pos = obj.data.root_pos_w
            num_envs = env.num_envs
            device = env.device
            attr_name = f"_touch_init_pos__{asset_name}"
            if not hasattr(env, attr_name) or getattr(env, attr_name).shape[0] != num_envs:
                setattr(env, attr_name, object_pos.clone())
                return torch.zeros(num_envs, dtype=torch.bool, device=device)
            baseline = getattr(env, attr_name)
            warmup_steps = 10
            try:
                prog = env.episode_length_buf
                warmup_mask = (prog <= warmup_steps)
                if warmup_mask.any():
                    baseline[warmup_mask] = object_pos[warmup_mask]
            except Exception:
                warmup_mask = None
            moved = torch.norm(object_pos - baseline, dim=-1)
            touched = moved > 0.01
            if warmup_mask is not None:
                touched = torch.where(warmup_mask, torch.zeros_like(touched), touched)
            return touched

        self.terminations.success.func = success_fn

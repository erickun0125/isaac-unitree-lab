import torch
import numpy as np
from action_provider.action_base import ActionProvider


class SimpleTrajectoryGenerator:
    """Generates a clipped absolute EE position target in robot root frame.
    Command = current_ee_pos + clip(object_pos - current_ee_pos, max_step_m).
    """
    def __init__(self, max_step_m: float = 0.03):
        self.max_step_m = max_step_m

    def compute_target(self, ee_pos_b: torch.Tensor, object_pos_b: torch.Tensor) -> torch.Tensor:
        # ee_pos_b, object_pos_b: (1, 3)
        delta = object_pos_b - ee_pos_b
        dist = torch.norm(delta, dim=1, keepdim=True) + 1e-8
        step = torch.clamp(dist, max=self.max_step_m)
        direction = delta / dist
        return ee_pos_b + direction * step  # (1, 3)


class LeftArmTrajectoryController:
    """Interpolates the left arm joints from current toward a fixed target configuration over a duration.
    Uses smooth ease-in-out interpolation by default.
    """
    LEFT_ARM_JOINTS_ORDER = [
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ]

    def __init__(self, target_config: torch.Tensor, duration_steps: int = 200, use_smooth: bool = True):
        self.target_config = target_config  # shape (7,)
        self.duration_steps = duration_steps
        self.use_smooth = use_smooth
        self.step = 0

    def reset(self):
        self.step = 0

    def apply(self, full_action: torch.Tensor, current_joint_pos: torch.Tensor, joint_names: list[str]):
        # Build name->index map
        name_to_idx = {name: i for i, name in enumerate(joint_names)}
        # Gather current positions for left-arm joints in fixed order
        indices = []
        current = []
        for name in self.LEFT_ARM_JOINTS_ORDER:
            if name in name_to_idx:
                idx = name_to_idx[name]
                indices.append(idx)
                current.append(current_joint_pos[idx])
        if len(indices) != len(self.LEFT_ARM_JOINTS_ORDER):
            # Missing joints; skip left arm control
            return
        current = torch.stack(current)  # (7,)
        # Interpolation factor
        if self.step < self.duration_steps:
            progress = float(self.step) / float(self.duration_steps)
            alpha = 0.5 * (1.0 - np.cos(progress * np.pi)) if self.use_smooth else progress
            interp = current + alpha * (self.target_config.to(current.device) - current)
            self.step += 1
        else:
            interp = self.target_config.to(current.device)
        # Write into action
        for i, idx in enumerate(indices):
            if idx < len(full_action):
                full_action[idx] = interp[i]


class DifferentialIKSolver:
    """Thin wrapper over IsaacLab Differential IK to compute joint targets for a target EE position."""
    def __init__(self, device: str, ik_method: str = "dls", lambda_val: float = 0.1):
        from isaaclab.controllers.differential_ik import DifferentialIKController
        from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
        ik_cfg = DifferentialIKControllerCfg(
            command_type="position",
            use_relative_mode=False,
            ik_method=ik_method,
            ik_params={"lambda_val": lambda_val} if ik_method == "dls" else None,
        )
        self._controller = DifferentialIKController(ik_cfg, num_envs=1, device=device)

    def solve(
        self,
        ee_pos_b: torch.Tensor,
        ee_quat_b: torch.Tensor,
        target_ee_pos_b: torch.Tensor,
        jacobian: torch.Tensor,
        joint_pos: torch.Tensor,
    ) -> torch.Tensor:
        # Set command and compute joint targets
        self._controller.set_command(command=target_ee_pos_b, ee_pos=ee_pos_b, ee_quat=ee_quat_b)
        return self._controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)  # (1, num_joints)


class IKControllerActionProvider(ActionProvider):
    """Action provider using IsaacLab's Differential IK with a simple trajectory generator."""
    
    def __init__(self):
        super().__init__("IKControllerActionProvider")
        print("[INFO] Initialized IK Controller Action Provider (modular)")
        # World-frame offset applied to the object's position (x, y, z). Negative x moves target backward.
        self.object_offset_w = torch.tensor([[-0.18, -0.09, 0.01]], dtype=torch.float32)
        # Trajectory generator (clipped straight-line in root frame)
        self.traj_gen = SimpleTrajectoryGenerator(max_step_m=0.03)
        # Left arm controller (original behavior)
        self.left_arm_controller = LeftArmTrajectoryController(
            target_config=torch.tensor([
                0.0,            # left_shoulder_pitch_joint
                0.5 * np.pi,    # left_shoulder_roll_joint
                0.0,            # left_shoulder_yaw_joint
                0.5 * np.pi,    # left_elbow_joint
                0.0,            # left_wrist_roll_joint
                0.0,            # left_wrist_pitch_joint
                0.0,            # left_wrist_yaw_joint
            ], dtype=torch.float32),
            duration_steps=100,
            use_smooth=True,
        )
        # IK solver
        self.ik_solver = None  # created on first use with proper device
        # Joint selection (right arm only)
        self._right_arm_joint_patterns = [
            "right_shoulder_.*_joint",
            "right_elbow_joint",
            "right_wrist_.*_joint",
        ]
        self._ee_body_name = "right_hand_middle_1_link"
        # Target selection ("red" -> 'object', "blue" -> 'object_blue' when available)
        self.target_block = "red"
        # Debug visualization flags
        self.enable_debug_markers = False
        self._obj_marker = None
        self._ee_marker = None
        self._goal_marker = None
        self._viz_counter = 0
        self._viz_interval = 5
    
    def _ensure_solver(self, device: str):
        if self.ik_solver is None:
            self.ik_solver = DifferentialIKSolver(device=device, ik_method="dls", lambda_val=0.1)

    def _select_object_key(self, env) -> str:
        # Prefer env.cfg.target_block if available
        try:
            tgt = getattr(getattr(env, "cfg", object()), "target_block", None)
        except Exception:
            tgt = None
        target = (tgt or self.target_block or "red").lower()
        if target == "blue":
            try:
                _ = env.scene["object_blue"]
                return "object_blue"
            except Exception:
                pass
        # default to red
        return "object"

    def get_action(self, env):
        # Prepare empty full action (absolute joint targets)
        joint_names = env.scene["robot"].data.joint_names
        full_action = torch.zeros(len(joint_names), device=env.device)

        # Current joint positions
        current_joint_pos = env.scene["robot"].data.joint_pos[0]

        # Select target object entity and get its world position (then apply optional offset)
        obj_key = self._select_object_key(env)
        try:
            object_pos_w = env.scene[obj_key].data.root_pos_w[:, 0:3]
        except Exception:
            # Fallback to red
            object_pos_w = env.scene["object"].data.root_pos_w[:, 0:3]
        object_pos_w = object_pos_w + self.object_offset_w.to(env.device)
        # Resolve scene entities and kinematics quantities
        try:
            from isaaclab.managers import SceneEntityCfg
            from isaaclab.utils.math import subtract_frame_transforms, combine_frame_transforms
            self._ensure_solver(env.device)

            robot_entity_cfg = SceneEntityCfg(
                "robot",
                joint_names=self._right_arm_joint_patterns,
                body_names=[self._ee_body_name],
            )
            robot_entity_cfg.resolve(env.scene)
            robot = env.scene["robot"]

            # End-effector body index for Jacobian
            if robot.is_fixed_base:
                ee_jacobi_idx = robot_entity_cfg.body_ids[0] - 1
            else:
                ee_jacobi_idx = robot_entity_cfg.body_ids[0]

            # EE pose and root pose (world)
            ee_pose_w = robot.data.body_pose_w[:, robot_entity_cfg.body_ids[0]]
            root_pose_w = robot.data.root_pose_w
            # Convert to root frame
            ee_pos_b, ee_quat_b = subtract_frame_transforms(
                root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
            )
            identity_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device)
            object_pos_b, _ = subtract_frame_transforms(
                root_pose_w[:, 0:3], root_pose_w[:, 3:7], object_pos_w, identity_quat
            )

            # Jacobian and joint subset
            jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, robot_entity_cfg.joint_ids]
            joint_pos = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]

            # Debug markers: visualize object_pos_b (converted back to world), ee pose, and later goal
            if self.enable_debug_markers:
                try:
                    from isaaclab.markers import VisualizationMarkers
                    from isaaclab.markers.config import FRAME_MARKER_CFG
                    if self._obj_marker is None:
                        fm = FRAME_MARKER_CFG.copy()
                        fm.markers["frame"].scale = (0.06, 0.06, 0.06)
                        self._obj_marker = VisualizationMarkers(fm.replace(prim_path="/Visuals/obj_pos_b"))
                        self._ee_marker = VisualizationMarkers(fm.replace(prim_path="/Visuals/ee_pos"))
                        self._goal_marker = VisualizationMarkers(fm.replace(prim_path="/Visuals/goal_pos_b"))
                    # object_pos_b back to world for viz
                    obj_pos_w_viz, obj_quat_w_viz = combine_frame_transforms(
                        root_pose_w[:, 0:3], root_pose_w[:, 3:7], object_pos_b, identity_quat
                    )
                    if (self._viz_counter % self._viz_interval) == 0:
                        self._obj_marker.visualize(obj_pos_w_viz, obj_quat_w_viz)
                        self._ee_marker.visualize(ee_pose_w[:, 0:3], ee_pose_w[:, 3:7])
                    self._viz_counter += 1
                except Exception:
                    pass
        except Exception as e:
            print(f"[WARNING] IK setup failed: {e}")
            return None

        # Trajectory: clipped straight-line toward object
        target_ee_pos_b = self.traj_gen.compute_target(ee_pos_b, object_pos_b)

        # IK solve to get right-arm joint targets
        try:
            target_joint_pos = self.ik_solver.solve(
                ee_pos_b=ee_pos_b,
                ee_quat_b=ee_quat_b,
                target_ee_pos_b=target_ee_pos_b,
                jacobian=jacobian,
                joint_pos=joint_pos,
            )  # (1, num_right_joints)
            target_joint_pos = target_joint_pos.squeeze(0)
            # Fill action with right-arm targets
            for i, j_idx in enumerate(robot_entity_cfg.joint_ids):
                if j_idx < len(full_action) and i < len(target_joint_pos):
                    full_action[j_idx] = target_joint_pos[i]
            # Visualize goal (target_ee_pos_b converted to world)
            if self.enable_debug_markers and self._goal_marker is not None:
                try:
                    from isaaclab.utils.math import combine_frame_transforms
                    identity_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device)
                    goal_pos_w, goal_quat_w = combine_frame_transforms(
                        root_pose_w[:, 0:3], root_pose_w[:, 3:7], target_ee_pos_b, identity_quat
                    )
                    if (self._viz_counter % self._viz_interval) == 0:
                        self._goal_marker.visualize(goal_pos_w, goal_quat_w)
                except Exception:
                    pass
        except Exception as e:
            print(f"[WARNING] IK solve failed: {e}")
            return None

        # Apply left arm trajectory (kept from original behavior)
        self.left_arm_controller.apply(
            full_action=full_action,
            current_joint_pos=current_joint_pos,
            joint_names=joint_names,
        )

        return full_action.unsqueeze(0) 
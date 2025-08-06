# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0  

import gymnasium as gym
import os

from . import touch_redblock_g1_29dof_dex3_joint_env_cfg


gym.register(
    id="Isaac-Touch-RedBlock-G129-Dex3-Joint",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": touch_redblock_g1_29dof_dex3_joint_env_cfg.TouchRedBlockG129DEX3BaseFixEnvCfg,
    },
    disable_env_checker=True,
) 
# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0  

import gymnasium as gym

from . import touch_red_or_blue_block_g1_29dof_dex3_joint_env_cfg


gym.register(
    id="Isaac-Touch-RedOrBlueBlock-G129-Dex3-Joint",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": touch_red_or_blue_block_g1_29dof_dex3_joint_env_cfg.TouchRedOrBlueG129DEX3EnvCfg,
    },
    disable_env_checker=True,
)

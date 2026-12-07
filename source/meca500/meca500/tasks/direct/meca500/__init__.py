# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# Copyright (c) 2025-2026, Bilal Nazeer
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Meca500 reaching task (direct workflow)."""

import gymnasium as gym

from . import agents

_KWARGS = {
    "env_cfg_entry_point": f"{__name__}.meca500_env_cfg:Meca500ReachEnvCfg",
    "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_amp_cfg.yaml",
    "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
}

gym.register(
    id="Isaac-Reach-Meca500-Direct-v0",
    entry_point=f"{__name__}.meca500_env:Meca500ReachEnv",
    disable_env_checker=True,
    kwargs=_KWARGS,
)

# Original task id, kept so existing commands and logs keep working.
gym.register(
    id="Template-Meca500-Direct-v0",
    entry_point=f"{__name__}.meca500_env:Meca500ReachEnv",
    disable_env_checker=True,
    kwargs=_KWARGS,
)

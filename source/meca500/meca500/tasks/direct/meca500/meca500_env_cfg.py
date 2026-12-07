# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

# Meca500 robot config (source/meca500/meca500/robots/meca500.py)
from meca500.robots.meca500 import MECA500_CFG


@configclass
class Meca500ReachEnvCfg(DirectRLEnvCfg):
    # === Environment timing =====================================================
    # decimation: how many physics steps we run per RL action
    decimation = 2
    # episode length in seconds before timeout/reset
    episode_length_s = 5.0

    # === RL space sizes =========================================================
    # We assume 6-DOF controllable joints on the Meca500.
    # Action: per-joint delta position command.
    action_space = 6

    # Observation is:
    #   q (6): joint positions [rad] (can be absolute or offset from home in env code)
    #   dq (6): joint velocities [rad/s]
    #   goal_pos (3): target sphere position [m] in robot base frame
    # NOTE: we do NOT include end-effector pose directly in obs.
    observation_space = 15

    # No privileged teacher state.
    state_space = 0

    # === Simulation config ======================================================
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=decimation,
    )

    # === Robot config ===========================================================
    # We instance one Meca500 per env, under this prim path pattern.
    robot_cfg: ArticulationCfg = MECA500_CFG.replace(
        prim_path="/World/envs/env_.*/Robot",
    )

    # === Scene / Vectorized env layout =========================================
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=10,
        env_spacing=4.0,
        replicate_physics=True,
    )

    # === Task parameters ========================================================

    # Control mode:
    # The policy outputs normalized actions a_i in [-1, 1].
    # We interpret that as a desired delta in joint position target:
    #   q_desired_next = q_desired_current + action_scale * a_i
    #
    # (The low-level controller in the env will clamp to joint limits.)
    action_scale = 0.05  # [rad] max delta per joint per action step

    # Target spawn:
    # We spawn a goal sphere at reset.
    # It is uniformly sampled in a hemisphere of radius 0.30 m
    # around the robot base frame origin, with z >= 0 (i.e. above the base plane).
    target_radius = 0.30        # meters
    target_hemisphere_only = True  # only z >= 0

    # Reward scales:
    # We'll compute distance between the 6th link (tool flange) and the target.
    # Then build reward like:
    #   rew = rew_scale_alive
    #       + rew_scale_distance * distance
    #       + rew_scale_action_reg * ||action||^2
    #
    rew_scale_alive = 1.0          # alive bonus each step
    rew_scale_distance = -2.0      # distance penalty (meters -> negative reward)
    rew_scale_action_reg = -0.01   # regularize large joint updates
    rew_scale_terminated = -5.0    # penalty if we early-terminate "badly"

    # Success / termination:
    # Episode can end early if we get close enough to the goal with the 6th link.
    success_threshold = 0.02       # [m] distance from link_6 to target counts as success
    joint_limit_margin = 0.05      # [rad] if we're within this of a joint limit -> bad termination

    # Reset state distribution:
    # Start near home each episode.
    q_home = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # nominal "home" pose
    q_noise_range = 0.05                     # +/- rad noise added at reset per joint

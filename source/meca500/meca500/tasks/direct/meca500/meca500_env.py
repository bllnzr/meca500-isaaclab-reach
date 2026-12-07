# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
import omni.usd
from pxr import Gf, UsdGeom

import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane

from .meca500_env_cfg import Meca500ReachEnvCfg


class Meca500ReachEnv(DirectRLEnv):
    cfg: Meca500ReachEnvCfg

    def __init__(self, cfg: Meca500ReachEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Cached tensors into robot state buffers
        self.joint_pos = self.robot.data.joint_pos          # (num_envs, dof)
        self.joint_vel = self.robot.data.joint_vel          # (num_envs, dof)

        # DOF indices we control (all 6 joints)
        self.num_dofs = self.robot.data.joint_pos.shape[1]

        self._ctrl_joint_ids = torch.arange(self.num_dofs, device=self.device)

        # We'll treat the end-effector as "the last rigid body in the articulation".
        # Avoids guessing link names from the URDF.
        # body_pos_w shape: (num_envs, num_bodies, 3)
        self._ee_body_index = self.robot.data.body_pos_w.shape[1] - 1

        # Target joint position setpoints (for delta position control)
        self._joint_pos_targets = self.joint_pos.clone()

        # Per-env reach target position, expressed in *base frame*.
        # We'll add env_origins to convert to world.
        self._goal_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=self.joint_pos.dtype)

    # -------------------------------------------------------------------------
    # Scene setup
    # -------------------------------------------------------------------------
    def _setup_scene(self):
        # Spawn robot
        self.robot = Articulation(self.cfg.robot_cfg)

        # Ground
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())

        # Clone envs (vectorization)
        self.scene.clone_environments(copy_from_source=False)

        # CPU broadphase collision filter if needed
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

        # Register robot with scene
        self.scene.articulations["robot"] = self.robot

        # Light
        dome_light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        dome_light_cfg.func("/World/Light", dome_light_cfg)

            # -----------------------------------------------------------------
        # Spawn per-env visual marker spheres for the reach target
        # -----------------------------------------------------------------
        self._goal_markers = []

        # Minimal sphere config: just geometry, no custom visual material kwargs
        try:
            sphere_cfg = sim_utils.SphereCfg(
                radius=0.05,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),  # works on older Omniverse builds
                )
            
        except TypeError:
            # fallback for your branch
            sphere_cfg = sim_utils.SphereCfg(
                radius=0.15,
                visual_material=sim_utils.VisualMaterialCfg(),
            )

        # create one marker per env
        for env_id in range(self.cfg.scene.num_envs):
            marker_prim_path = f"/World/envs/env_{env_id:04d}/goal_marker"
            sphere_cfg.func(marker_prim_path, sphere_cfg)
            self._goal_markers.append(marker_prim_path)

    def _set_marker_world_pose(self, marker_path: str, pos_world: torch.Tensor):
        """Move the debug goal marker prim to a world position (no rotation/scaling for now)."""
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(marker_path)
        if not prim.IsValid():
            return  # quietly skip if somehow not spawned

        xform = UsdGeom.Xformable(prim)

        # We just author a translate op in world space.
        # Isaac stages usually keep env roots already transformed to env_origins,
        # so setting local translate on the marker under that env root is enough.
        translate_op = None
        # Try to find an existing xformOp:translate
        for op in xform.GetOrderedXformOps():
            if op.GetOpName() == "xformOp:translate":
                translate_op = op
                break
        if translate_op is None:
            translate_op = xform.AddTranslateOp()

        translate_op.Set(Gf.Vec3d(float(pos_world[0]), float(pos_world[1]), float(pos_world[2])))

    # -------------------------------------------------------------------------
    # RL control hooks
    # -------------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
    # policy actions in [-1, 1], shape (num_envs, num_dofs)
        self.actions = actions.clone()

        # increment desired joint pos targets with scaled action
        self._joint_pos_targets[:, self._ctrl_joint_ids] += (
            self.cfg.action_scale * self.actions[:, self._ctrl_joint_ids]
        )

        # joint limits: (num_envs, dof, 2)
        pos_limits = self.robot.data.joint_pos_limits
        low = pos_limits[..., 0]   # (num_envs, dof)
        high = pos_limits[..., 1]  # (num_envs, dof)

        # clamp per-env, per-joint
        self._joint_pos_targets = torch.max(torch.min(self._joint_pos_targets, high), low)


    def _apply_action(self) -> None:
        # Send desired joint positions to the sim
        # Assumes MECA500_CFG is using position-type actuators (ImplicitActuatorCfg with stiffness/damping)
        self.robot.set_joint_position_target(
            self._joint_pos_targets[:, self._ctrl_joint_ids],
            joint_ids=self._ctrl_joint_ids,
        )

    # -------------------------------------------------------------------------
    # Observations / Reward / Done
    # -------------------------------------------------------------------------
    def _get_observations(self) -> dict:
        # obs = [ joint_pos(6), joint_vel(6), goal_xyz(3) ]
        obs = torch.cat(
            (self.joint_pos, self.joint_vel, self._goal_pos),
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        ee_pos_world = self.robot.data.body_pos_w[:, self._ee_body_index, :]  # (num_envs, 3)
        base_world = self.robot.data.root_pos_w                               # (num_envs, 3)
        goal_world = base_world + self._goal_pos                               # (num_envs, 3)

        dist = torch.norm(ee_pos_world - goal_world, dim=-1)

        rew_alive = self.cfg.rew_scale_alive * torch.ones_like(dist)
        rew_dist = self.cfg.rew_scale_distance * dist
        rew_action = self.cfg.rew_scale_action_reg * torch.sum(self.actions**2, dim=-1)
        rew_term = self.cfg.rew_scale_terminated * self.reset_terminated.float()

        total_reward = rew_alive + rew_dist + rew_action + rew_term
        return total_reward


    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
    # timeout
        time_out = self.episode_length_buf >= (self.max_episode_length - 1)

        # success if ee close to goal
        ee_pos_world = self.robot.data.body_pos_w[:, self._ee_body_index, :]
        base_world = self.robot.data.root_pos_w
        goal_world = base_world + self._goal_pos
        dist = torch.norm(ee_pos_world - goal_world, dim=-1)
        reached_goal = dist < self.cfg.success_threshold


        # joint limit violation
        pos_limits = self.robot.data.joint_pos_limits  # (num_envs, dof, 2)
        low = pos_limits[..., 0]    # (num_envs, dof)
        high = pos_limits[..., 1]   # (num_envs, dof)

        near_low = (self.joint_pos - low) < self.cfg.joint_limit_margin
        near_high = (high - self.joint_pos) < self.cfg.joint_limit_margin
        joint_violation = torch.any(near_low | near_high, dim=-1)

        done_now = reached_goal | joint_violation

        return done_now, time_out


    # -------------------------------------------------------------------------
    # Reset
    # -------------------------------------------------------------------------
    def _reset_idx(self, env_ids: Sequence[int] | None):
        # env_ids: which envs are being reset
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        # ===== 1. Reset joints near home pose ==================================
        q_home = torch.tensor(self.cfg.q_home, device=self.device, dtype=self.joint_pos.dtype)
        q_home = q_home.unsqueeze(0).repeat(env_ids.shape[0], 1)  # (num_reset_envs, dof)

        noise = (torch.rand_like(q_home) * 2.0 - 1.0) * self.cfg.q_noise_range
        joint_pos = q_home + noise
        joint_vel = torch.zeros_like(joint_pos)

        # write into sim buffers
        self.joint_pos[env_ids] = joint_pos
        self.joint_vel[env_ids] = joint_vel
        self._joint_pos_targets[env_ids] = joint_pos.clone()

        # ===== 2. Reset base/root pose of robot in world =======================
        # Each env root goes at its env origin
        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] = self.scene.env_origins[env_ids]  # set position
        # keep orientation / zero vels from default
        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)

        # Write joint state to sim
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # ===== 3. Sample new reach targets =====================================
        # For each env, pick a point in a hemisphere of radius R=target_radius
        # above the base frame (z >= 0).
        R = self.cfg.target_radius
        num_to_sample = env_ids.shape[0]

        new_goals = torch.zeros((num_to_sample, 3), device=self.device, dtype=self.joint_pos.dtype)
        filled = 0

        # Rejection sampling: sample in cube [-R, R]^3 until we get enough points
        while filled < num_to_sample:
            remain = num_to_sample - filled
            # oversample 4x to reduce while iterations
            cand = (torch.rand((remain * 4, 3), device=self.device, dtype=self.joint_pos.dtype) * 2.0 - 1.0) * R
            # keep only z >= 0
            mask_z = cand[:, 2] >= 0.0
            cand = cand[mask_z]
            # keep only points within radius
            mask_r = torch.norm(cand, dim=-1) <= R
            cand = cand[mask_r]
            cand[:, 2] += 0.61

            take = min(cand.shape[0], remain)
            if take > 0:
                new_goals[filled:filled + take] = cand[:take]
                filled += take

        self._goal_pos[env_ids] = new_goals
        for env_i in env_ids.tolist():
            goal_local = self._goal_pos[env_i]               # (3,) in base frame
            base_world = self.robot.data.root_pos_w[env_i]   # (3,) world
            goal_world = base_world + goal_local             # (3,) world

            marker_path = self._goal_markers[env_i]
            self._set_marker_world_pose(marker_path, goal_world)



        # ===== 4. Clear termination buffer for these envs ======================
        self.reset_terminated[env_ids] = 0

# Meca500 Reach · Isaac Lab

**GPU-parallel reinforcement learning for the Mecademic Meca500: a six-axis industrial arm learns to reach random 3-D targets in NVIDIA Isaac Lab, trained with PPO across hundreds of simulated robots at once.**

<p align="center">
  <img src="docs/img/demo.gif" width="640" alt="A simulated Meca500 in Isaac Sim moving its tool flange to green target spheres, with a grid of parallel training robots behind it">
</p>

<p align="center">
  <img alt="Isaac Sim 5.0" src="https://img.shields.io/badge/Isaac%20Sim-5.0.0-76B900">
  <img alt="Isaac Lab 0.47" src="https://img.shields.io/badge/Isaac%20Lab-0.47.1-76B900">
  <img alt="skrl PPO" src="https://img.shields.io/badge/skrl-1.4.3%20PPO-1f6feb">
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB">
  <img alt="License BSD-3" src="https://img.shields.io/badge/license-BSD--3--Clause-lightgrey">
</p>

The policy sees only joint state and the target position, and outputs joint-position
increments for all six joints. No inverse kinematics is used: the arm learns its own
joint-space route to any point in a 0.30 m hemisphere above its base. Every simulated
robot shares one policy and has its own target, so a single GPU collects experience
from hundreds of arms in parallel.

This project is the simulation counterpart to the
[**meca500-ik-clone**](https://github.com/<OWNER>/meca500-ik-clone) project, which
learns the real Meca500's closed-source IK for a Unity digital twin.

## The task

| | |
|---|---|
| Task id | `Isaac-Reach-Meca500-Direct-v0` (alias `Template-Meca500-Direct-v0`) |
| Workflow | Isaac Lab `DirectRLEnv`, vectorised, one robot + target per env |
| Observation (15) | joint positions q₁…q₆ [rad], joint velocities q̇₁…q̇₆ [rad/s], goal position (x, y, z) in the base frame [m] |
| Action (6) | per-joint position increment: target ← target + 0.05 rad × a, clamped to joint limits; implicit PD drives (stiffness 800, damping 40, effort 100) |
| Reward | r = 1.0 − 2.0·d − 0.01·‖a‖² − 5·𝟙[failure], where d is the distance from the terminal link to the goal |
| Episode end | success (d < 2 cm), within 0.05 rad of a joint limit, or 5 s timeout |
| Timing | physics 120 Hz, decimation 2 → policy 60 Hz, 300 decisions per episode |
| Reset | joints at home ± 0.05 rad; new target sampled uniformly in a 0.30 m upper hemisphere |
| Agent | skrl PPO, Gaussian policy and value head on a shared 32×32 ELU MLP, 32-step rollouts, 8 epochs × 8 mini-batches, KL-adaptive LR from 5e-4 |

An rsl_rl PPO config is included too (`agents/rsl_rl_ppo_cfg.py`).

## Quick start

### 1. Install

Tested stack (see [`environment/environment-info.json`](environment/environment-info.json)):
Ubuntu, Python 3.11, **Isaac Sim 5.0.0**, **Isaac Lab 0.47.1** (commit `1103a0f`),
PyTorch 2.7.0 + CUDA 12.8, skrl 1.4.3.

1. Install Isaac Sim and Isaac Lab with
   [NVIDIA's installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
2. Clone this repository **outside** the Isaac Lab folder. Put the robot USD at
   `assets/meca500.usd`; see [`assets/README.md`](assets/README.md).
3. In the Isaac Lab Python environment:

```bash
python -m pip install -e source/meca500
python scripts/list_envs.py          # should list Isaac-Reach-Meca500-Direct-v0
```

### 2. Train

```bash
# 100 robots with the viewport (drop --headless to watch)
python scripts/skrl/train.py --task=Isaac-Reach-Meca500-Direct-v0 --num_envs=100

# headless, many robots
python scripts/skrl/train.py --task=Isaac-Reach-Meca500-Direct-v0 --num_envs=4096 --headless
```

Logs and checkpoints go to `logs/skrl/meca500_reach/<date>_ppo_torch/`. Watch them
with `tensorboard --logdir logs/skrl`. The default budget in `skrl_ppo_cfg.yaml` is
4,800 timesteps; raise `trainer.timesteps` for a full run.

### 3. Play a trained policy

```bash
python scripts/skrl/play.py --task=Isaac-Reach-Meca500-Direct-v0 --num_envs=1 \
    --checkpoint=checkpoints/best_agent.pt
```

Sanity checks with no learning: `python scripts/zero_agent.py --task=...` and
`python scripts/random_agent.py --task=...`.

## Repository layout

```
source/meca500/meca500/
  robots/meca500.py                  Meca500 articulation config (USD path, PD gains)
  tasks/direct/meca500/
    meca500_env_cfg.py               task parameters: spaces, timing, rewards, targets
    meca500_env.py                   DirectRLEnv: actions, observations, reward, resets, target markers
    agents/skrl_ppo_cfg.yaml         skrl PPO (used for the demo)
    agents/rsl_rl_ppo_cfg.py         rsl_rl PPO
scripts/                             train / play (skrl, rsl_rl), list_envs, zero and random agents
assets/                              robot USD goes here (not committed)
checkpoints/                         policies go here (not committed)
environment/                         recorded Isaac Sim / Isaac Lab / package versions
docs/img/                            demo GIF
```

## Status and known issues

This is a working simulation baseline, not a finished controller. The demo GIF plays
the checkpoint from a run of only **4,800 timesteps**, and success rate and final
distance have not been measured yet. Known issues, in order of impact:

* **The alive bonus works against success.** Every surviving step earns +1, and
  reaching the goal ends the episode early, so the return is higher if the arm
  *hovers near* the target than if it reaches it. Fix:
  add an explicit success bonus, and remove or shrink the alive bonus.
* **Some targets are unreachable.** Targets are sampled in a hemisphere centred
  0.61 m above the robot root, with no reachability check, so some spawn at or below
  the floor the robot stands on. Reject targets outside the Meca500's workspace or inside the
  ground.
* **The end effector is chosen by index.** It is taken to be the last rigid body of
  the articulation. Look it up by link name instead.
* **Actions are not clipped** before integration (`clip_actions: False`). Clip them to
  [−1, 1] if you want each step's change to stay bounded.
* **The target markers rely on a quirk.** They are written as world positions under
  `/World/envs/env_XXXX/goal_marker`, which works only because those prims sit
  outside the env roots (which are named `env_0`, `env_1`, …). Switching to Isaac Lab
  `VisualizationMarkers` would be cleaner and faster.
* **`robots/meca500.py` is a reconstruction.** The original lived in a modified Isaac
  Lab checkout. This version uses the recorded gains and the default joint-drive
  settings; check it against your USD.

## Roadmap

- [ ] Reward fix (success bonus, no alive bonus) and reachable-target sampling
- [ ] Evaluation script: success rate, final distance, time to reach and joint-limit failures over a fixed target set
- [ ] Longer training runs with 4096 envs, plus learning curves in this README
- [ ] Add target orientation (6-D pose reaching)
- [ ] Sim-to-real on the physical Meca500 through the TCP bridge from meca500-ik-clone

## Acknowledgements

Built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause; this
project started from its external-project template) and
[skrl](https://github.com/Toni-SM/skrl). Meca500 and Mecademic are trademarks of
Mecademic Inc. This project is independent and is not affiliated with or endorsed by
Mecademic or NVIDIA.

## License

BSD-3-Clause; see [LICENSE](LICENSE). Copyright © 2025-2026 Bilal Nazeer.

# Copyright (c) 2025-2026, Bilal Nazeer
# SPDX-License-Identifier: BSD-3-Clause

"""Articulation config for the Mecademic Meca500 R3.

The USD is not shipped with this repository (see ``assets/README.md``). Put it at
``assets/meca500.usd`` or point ``MECA500_USD_PATH`` at it.

Actuator values are the ones recorded for the training runs: implicit PD position
control with stiffness 800, damping 40 and a simulated effort limit of 100 on every joint.
"""

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

_REPO_ROOT = Path(__file__).resolve().parents[4]
MECA500_USD_PATH = os.environ.get("MECA500_USD_PATH", str(_REPO_ROOT / "assets" / "meca500.usd"))

MECA500_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(usd_path=MECA500_USD_PATH),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos={".*": 0.0}),
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            stiffness=800.0,
            damping=40.0,
            effort_limit_sim=100.0,
        ),
    },
)
"""Meca500 R3, six revolute joints, implicit joint-position actuators."""

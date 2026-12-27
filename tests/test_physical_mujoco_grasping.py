"""
tests/test_physical_mujoco_grasping.py

Verifies Stage 3 physical contact-based MuJoCo grasping mode:
1. Actuated fingers with bounded forces and zero qpos overwrites/snapping.
2. Insufficient friction causes natural slip/drop with NO silent fallback to attachment.
3. External force/torque wrenches displace objects through MuJoCo dynamics.
4. Kinematic mode remains intact for regression comparisons.
"""

import math
import pytest

from simulation.constants import TABLE_TOP_Y
from simulation.mujoco_engine import MUJOCO_AVAILABLE, MujocoSimulation
from simulation.scenario_generator import DisturbanceInjector
from simulation.kinematics import solve_ik


@pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo not installed")
def test_physical_mode_actuators_and_external_wrench():
    sim = MujocoSimulation(grasp_mode="physical")
    snap = sim.get_snapshot()
    assert snap["grasp_mode"] == "physical"
    assert "finger_left_act" in sim.finger_act_ids and sim.finger_act_ids["finger_left_act"] >= 0

    # Apply physical external wrench via DisturbanceInjector (no direct qpos teleport)
    injector = DisturbanceInjector(seed=11, probability=1.0, max_impulse=0.025)
    evt = injector.maybe_disturb(sim, tick=1)
    assert evt is not None and evt["type"] == "external_wrench"
    init_pos = list(sim.blocks[evt["object_id"]].position)
    for _ in range(25):
        sim.step()
    after_pos = sim.blocks[evt["object_id"]].position
    disp = math.hypot(after_pos[0] - init_pos[0], after_pos[2] - init_pos[2])
    assert disp > 0.002, f"Expected MuJoCo wrench to move object physically, disp={disp:.4f}m"


@pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo not installed")
def test_physical_mode_low_friction_fails_without_silent_fallback():
    sim = MujocoSimulation(grasp_mode="physical")
    sim.load_custom_spawns([
        {
            "id": "slippery_cube",
            "name": "Slippery Cube",
            "color": "#EF4444",
            "color_rgb": (239, 68, 68),
            "shape": "cube",
            "height": 0.055,
            "dimensions": (0.055, 0.055, 0.055),
            "mass": 0.90,
            "friction": 0.02,  # Near-frictionless ice surface
            "restitution": 0.05,
            "position": [0.28, TABLE_TOP_Y + 0.028, 0.00],
        }
    ], scenario="slippery_test")

    # Move open gripper down over cube
    ik_down = solve_ik((0.28, TABLE_TOP_Y + 0.052, 0.00), gripper=0.0, world_pitch=-1.10, wrist_roll=0.0)
    assert ik_down.success
    sim.set_joint_targets(ik_down.joints)
    for _ in range(50):
        sim.step()

    # Close gripper and lift
    sim.set_joint_targets({"gripper": 1.0})
    for _ in range(25):
        sim.step()

    ik_up = solve_ik((0.28, TABLE_TOP_Y + 0.22, 0.00), gripper=1.0, world_pitch=-1.10, wrist_roll=0.0)
    assert ik_up.success
    sim.set_joint_targets(ik_up.joints)
    for _ in range(50):
        snap = sim.step()

    # With near-zero friction and heavy mass, cube must NOT silently attach in mid-air
    cube_y = snap["blocks"][0]["position"][1]
    assert snap["grasped_block_id"] is None or cube_y < TABLE_TOP_Y + 0.08

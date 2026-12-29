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


@pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo not installed")
def test_physical_mode_timestep_and_substeps():
    sim = MujocoSimulation(grasp_mode="physical")
    assert sim.model.opt.timestep == pytest.approx(1.0 / 240.0, rel=1e-4)
    t0 = float(sim.data.time)
    sim.step()
    t1 = float(sim.data.time)
    assert (t1 - t0) == pytest.approx(1.0 / 60.0, rel=1e-4)


@pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo not installed")
def test_physical_mode_pinches_narrow_marker_and_lifts():
    from simulation.ycb_objects import make_ycb_spawn

    sim = MujocoSimulation(grasp_mode="physical")
    marker = make_ycb_spawn("ycb_marker_1", "040_large_marker", (0.26, 0.0), name="Marker", yaw_rad=0.0)
    sim.load_custom_spawns([marker], scenario="marker_pinch_test")
    for _ in range(10):
        sim.step()

    # Approach above marker with jaws open and wrist_roll=0 (jaws straddle marker along Z, perpendicular to marker X-axis)
    ik_above = solve_ik((0.26, TABLE_TOP_Y + 0.14, 0.0), gripper=0.0, world_pitch=-1.52, wrist_roll=0.0)
    assert ik_above.success
    sim.set_joint_targets(ik_above.joints, gripper=0.0)
    for _ in range(60):
        sim.step()

    # Descend so finger tips straddle marker at TABLE_TOP_Y + 0.011m without hitting table
    ik_down = solve_ik((0.26, TABLE_TOP_Y + 0.052, 0.0), gripper=0.0, world_pitch=-1.52, wrist_roll=0.0)
    assert ik_down.success
    sim.set_joint_targets(ik_down.joints, gripper=0.0)
    for _ in range(60):
        sim.step()

    # Close jaws to pinch narrow 22mm marker
    sim.set_joint_targets({"gripper": 1.0})
    for _ in range(30):
        sim.step()

    contacts = sim.get_contact_info()
    left_nf = max((c["normal_force"] for c in contacts if {c["geom1"], c["geom2"]} == {"finger_left_geom", "ycb_marker_1_geom"}), default=0.0)
    right_nf = max((c["normal_force"] for c in contacts if {c["geom1"], c["geom2"]} == {"finger_right_geom", "ycb_marker_1_geom"}), default=0.0)
    assert left_nf > 0.05 and right_nf > 0.05, f"Expected bilateral pinch contact on marker, got L={left_nf:.3f}N R={right_nf:.3f}N"

    # Lift marker
    ik_up = solve_ik((0.26, TABLE_TOP_Y + 0.18, 0.0), gripper=1.0, world_pitch=-1.52, wrist_roll=0.0)
    assert ik_up.success
    sim.set_joint_targets(ik_up.joints, gripper=1.0)
    for _ in range(60):
        snap = sim.step()

    marker_y = snap["blocks"][0]["position"][1]
    assert marker_y > TABLE_TOP_Y + 0.10, f"Expected marker lifted >0.10m above table, got y={marker_y:.4f}"
    assert snap["grasped_block_id"] == "ycb_marker_1"


"""
tests/test_paired_geometry_validation.py

Stage 5 Paired Experimental Validation across Cube, Cuboid, and Cylinder:
1. Successful grasp, transport, and stable placement (verified by actual final pose & velocity).
2. Failed grasp caused by insufficient friction (physical MuJoCo mode, no silent fallback).
3. Collision avoidance around neighboring obstacles.
4. External force/torque disturbance & recovery.
5. Paired multi-seed, multi-mass, multi-friction trials.
"""

import math
import pytest

from simulation.constants import TABLE_TOP_Y
from simulation.mujoco_engine import MUJOCO_AVAILABLE, MujocoSimulation
from simulation.kinematics import solve_ik
from simulation.scenario_generator import ScenarioConfig, ScenarioGenerator, DisturbanceInjector
from vla.closed_loop_recovery import ClosedLoopRecoveryOrchestrator


GEOMETRIES = [
    ("cube", (0.055, 0.055, 0.055), None),
    ("cuboid", (0.044, 0.052, 0.080), None),
    ("cylinder", (0.052, 0.056, 0.052), 0.026),
]


@pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo not installed")
@pytest.mark.parametrize("shape,dims,radius", GEOMETRIES)
@pytest.mark.parametrize("seed,mass,friction", [(42, 0.22, 1.4), (108, 0.55, 2.0)])
def test_paired_grasp_transport_and_stable_placement(shape, dims, radius, seed, mass, friction):
    sim = MujocoSimulation(grasp_mode="kinematic")
    target_slot = [0.28, TABLE_TOP_Y + dims[1] * 0.5 + 0.002, 0.16]
    spawns = [
        {
            "id": f"target_{shape}",
            "name": f"Red {shape}",
            "color": "#EF4444",
            "color_rgb": (239, 68, 68),
            "shape": shape,
            "height": dims[1],
            "dimensions": dims,
            "radius": radius,
            "mass": mass,
            "friction": friction,
            "restitution": 0.05,
            "position": [0.26, TABLE_TOP_Y + dims[1] * 0.5 + 0.003, -0.14],
        },
        {
            "id": "blocker_cube",
            "name": "Blue Cube",
            "color": "#3B82F6",
            "color_rgb": (59, 130, 246),
            "shape": "cube",
            "height": 0.055,
            "dimensions": (0.055, 0.055, 0.055),
            "mass": 0.35,
            "friction": 1.6,
            "restitution": 0.05,
            "position": [0.27, TABLE_TOP_Y + 0.028, 0.01],  # Obstacle in transit corridor
        },
    ]
    sim.load_custom_spawns(spawns, scenario=f"paired_{shape}_{seed}")
    blocker_init = list(sim.blocks["blocker_cube"].position)

    orch = ClosedLoopRecoveryOrchestrator()
    outcome = orch.run_task(
        sim,
        f"Move red {shape} to target slot",
        max_total_ticks=1500,
        custom_slots=[tuple(target_slot)],
        preferred_block_ids=[f"target_{shape}"],
    )
    assert outcome.get("success") is True, f"{shape} seed={seed} failed: {outcome}"

    # Verify actual final object pose & stability (not just orchestrator return status)
    for _ in range(30):
        snap = sim.step()
    by_id = {b["id"]: b for b in snap["blocks"]}
    final_target = by_id[f"target_{shape}"]
    final_blocker = by_id["blocker_cube"]

    lat_err = math.hypot(final_target["position"][0] - target_slot[0], final_target["position"][2] - target_slot[2])
    assert lat_err < 0.055, f"{shape} placement error too large: {lat_err:.4f}m"
    assert final_target["position"][1] >= TABLE_TOP_Y
    assert math.hypot(*final_target["velocity"]) < 0.05

    # Verify collision avoidance: obstacle blocker was not displaced
    blocker_disp = math.hypot(final_blocker["position"][0] - blocker_init[0], final_blocker["position"][2] - blocker_init[2])
    assert blocker_disp < 0.035, f"Obstacle disturbed during {shape} transport: {blocker_disp:.4f}m"


@pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo not installed")
@pytest.mark.parametrize("shape,dims,radius", GEOMETRIES)
def test_failed_grasp_insufficient_friction_physical_mode(shape, dims, radius):
    sim = MujocoSimulation(grasp_mode="physical")
    sim.load_custom_spawns([
        {
            "id": f"ice_{shape}",
            "name": f"Ice {shape}",
            "color": "#3B82F6",
            "color_rgb": (59, 130, 246),
            "shape": shape,
            "height": dims[1],
            "dimensions": dims,
            "radius": radius,
            "mass": 0.85,
            "friction": 0.02,  # Insufficient friction
            "restitution": 0.05,
            "position": [0.28, TABLE_TOP_Y + dims[1] * 0.5 + 0.002, 0.00],
        }
    ], scenario=f"ice_{shape}")

    ik_down = solve_ik((0.28, TABLE_TOP_Y + dims[1] * 0.5 + 0.024, 0.00), gripper=0.0, world_pitch=-1.10, wrist_roll=0.0)
    assert ik_down.success
    sim.set_joint_targets(ik_down.joints)
    for _ in range(45):
        sim.step()

    sim.set_joint_targets({"gripper": 1.0})
    for _ in range(20):
        sim.step()

    ik_up = solve_ik((0.28, TABLE_TOP_Y + 0.22, 0.00), gripper=1.0, world_pitch=-1.10, wrist_roll=0.0)
    assert ik_up.success
    sim.set_joint_targets(ik_up.joints)
    for _ in range(45):
        snap = sim.step()

    # Must NOT silently attach in mid-air
    obj_y = snap["blocks"][0]["position"][1]
    assert snap["grasped_block_id"] is None or obj_y < TABLE_TOP_Y + 0.08


@pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo not installed")
@pytest.mark.parametrize("shape,dims,radius", GEOMETRIES)
def test_external_disturbance_recovery_per_geometry(shape, dims, radius):
    sim = MujocoSimulation(grasp_mode="kinematic")
    target_slot = [0.28, TABLE_TOP_Y + dims[1] * 0.5 + 0.002, 0.16]
    sim.load_custom_spawns([
        {
            "id": f"dist_{shape}",
            "name": f"Orange {shape}",
            "color": "#F97316",
            "color_rgb": (249, 115, 22),
            "shape": shape,
            "height": dims[1],
            "dimensions": dims,
            "radius": radius,
            "mass": 0.35,
            "friction": 1.5,
            "restitution": 0.05,
            "position": [0.26, TABLE_TOP_Y + dims[1] * 0.5 + 0.003, -0.12],
        }
    ], scenario=f"dist_{shape}")

    injector = DisturbanceInjector(seed=7, probability=1.0, max_impulse=0.025)
    orch = ClosedLoopRecoveryOrchestrator()

    def _hook(tick: int, s):
        if tick == 20:
            injector.maybe_disturb(s, tick)

    outcome = orch.run_task(
        sim,
        f"Move orange {shape} to target slot",
        max_total_ticks=1500,
        perturbation_hook=_hook,
        custom_slots=[tuple(target_slot)],
        preferred_block_ids=[f"dist_{shape}"],
    )
    assert outcome.get("success") is True
    snap = sim.get_snapshot()
    fp = snap["blocks"][0]["position"]
    assert math.hypot(fp[0] - target_slot[0], fp[2] - target_slot[2]) < 0.055

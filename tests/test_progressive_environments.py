"""
tests/test_progressive_environments.py

Comprehensive validation for AERO Progressive Environment Complexity:
1. Unified object representation & privileged vs non-privileged separation.
2. Independent geometry & physics validation (cube, cuboid, cylinder, disk, sphere, prism, pyramid).
3. Non-cube perception dimension estimation & ExecutionMonitor roll/slip/tip detection.
4. Deterministic seeded ScenarioGenerator (Levels 1, 2, 3) & DisturbanceInjector.
5. ProgressiveTaskSuite feasible task generation & MuJoCo closed-loop execution.
6. TrajectoryRecorder structured logging & privileged-state isolation.
7. Real measured MuJoCo step performance across Levels 1, 2, and 3.
"""

import json
import math
import time
import pytest

from simulation.constants import TABLE_TOP_Y
from simulation.object_model import (
    ObjectGeometry,
    SimObjectState,
    PerceivedObject,
    compute_grasp_candidates,
    compute_placement_constraints,
)
from simulation.physics_engine import RobotArmSimulation
from simulation.mujoco_engine import MUJOCO_AVAILABLE, MujocoSimulation
from simulation.camera import SimulationCamera, SimulationRobotStateSensor
from simulation.scenario_generator import ScenarioConfig, ScenarioGenerator, DisturbanceInjector
from perception.detector import BlockColorDetector
from perception.localisation import Object3DLocalizer
from perception.tracker import MultiObjectTracker
from perception.models import TrackedObject
from vla.execution_monitor import ExecutionMonitor
from vla.primitive_skills import PrimitiveSkillExecutor
from vla.recursive_dag_planner import Subgoal
from vla.closed_loop_recovery import ClosedLoopRecoveryOrchestrator
from vla.task_suite import ProgressiveTaskSuite
from vla.trajectory_recorder import TrajectoryRecorder


def test_unified_object_representation_and_ungraspable_rejection():
    cuboid = ObjectGeometry(shape="cuboid", dimensions=(0.042, 0.050, 0.088))
    assert cuboid.is_graspable() is True
    cands = compute_grasp_candidates(cuboid)
    assert len(cands) >= 1
    assert cands[0].jaw_span == pytest.approx(0.042, abs=1e-4)

    oversized = ObjectGeometry(shape="cuboid", dimensions=(0.110, 0.050, 0.120))
    assert oversized.is_graspable() is False
    assert compute_grasp_candidates(oversized) == []

    sphere = ObjectGeometry(shape="sphere", dimensions=(0.050, 0.050, 0.050), radius=0.025)
    pc = compute_placement_constraints(sphere)
    assert pc.stackable_top is False
    assert pc.roll_prone is True

    # PrimitiveSkillExecutor must reject ungraspable wide objects rather than forcing execution
    sim = RobotArmSimulation()
    sim.load_custom_spawns([
        {
            "id": "wide_box",
            "name": "Wide Box",
            "color": "#EF4444",
            "color_rgb": (239, 68, 68),
            "shape": "cuboid",
            "height": 0.050,
            "dimensions": (0.110, 0.050, 0.120),
            "position": [0.28, TABLE_TOP_Y + 0.028, 0.00],
        }
    ])
    executor = PrimitiveSkillExecutor()
    sg = Subgoal(
        id="sg_wide",
        parent_id=None,
        level=1,
        skill_type="PICK_AND_PLACE",
        description="Pick wide box",
        parameters={"block_id": "wide_box", "target_slot": [0.28, TABLE_TOP_Y + 0.028, 0.15]},
        required_objects=["wide_box"],
        preconditions=[],
        desired_effects=[],
        dependencies=[],
    )
    assert executor.subgoal_to_plan_steps(sim, sg) == []


@pytest.mark.parametrize("shape,dims,radius", [
    ("cube", (0.055, 0.055, 0.055), None),
    ("cuboid", (0.042, 0.052, 0.082), None),
    ("cylinder", (0.052, 0.058, 0.052), 0.026),
    ("disk", (0.064, 0.022, 0.064), 0.032),
    ("sphere", (0.050, 0.050, 0.050), 0.025),
    ("prism", (0.054, 0.054, 0.068), None),
    ("pyramid", (0.055, 0.055, 0.055), None),
])
def test_each_supported_geometry_in_physics_and_mujoco(shape, dims, radius):
    spawn = {
        "id": f"test_{shape}",
        "name": f"Red {shape}",
        "color": "#EF4444",
        "color_rgb": (239, 68, 68),
        "shape": shape,
        "height": dims[1],
        "dimensions": dims,
        "radius": radius,
        "mass": 0.30,
        "friction": 1.6,
        "restitution": 0.08,
        "position": [0.28, TABLE_TOP_Y + dims[1] * 0.5 + 0.002, 0.00],
    }

    sim_p = RobotArmSimulation()
    sim_p.load_custom_spawns([spawn], scenario=f"geom_{shape}")
    snap_p = sim_p.step()
    b_p = snap_p["blocks"][0]
    assert b_p["shape"] == shape
    assert tuple(b_p["dimensions"]) == pytest.approx(dims, abs=1e-3)

    if MUJOCO_AVAILABLE:
        sim_m = MujocoSimulation()
        sim_m.load_custom_spawns([spawn], scenario=f"geom_{shape}")
        for _ in range(20):
            snap_m = sim_m.step()
        b_m = snap_m["blocks"][0]
        assert b_m["shape"] == shape
        assert b_m["position"][1] >= TABLE_TOP_Y


def test_perception_estimates_non_cube_dimensions_and_monitor_detects_anomalies():
    sim = RobotArmSimulation()
    sim.load_custom_spawns([
        {
            "id": "obj_disk",
            "name": "Green Disk",
            "color": "#22C55E",
            "color_rgb": (34, 197, 94),
            "shape": "disk",
            "height": 0.022,
            "dimensions": (0.064, 0.022, 0.064),
            "radius": 0.032,
            "position": [0.28, TABLE_TOP_Y + 0.011, 0.00],
        }
    ])
    cam = SimulationCamera(sim)
    obs = cam.capture()
    dets = BlockColorDetector().detect(obs)
    assert len(dets) == 1
    dets = Object3DLocalizer().localize(dets, obs)
    # Estimated height should reflect disk (~0.022m) rather than hardcoded 0.055m
    assert dets[0].dimensions[1] < 0.035

    # ExecutionMonitor roll/slip/tip detection
    monitor = ExecutionMonitor()
    t0 = TrackedObject(track_id="track_1", class_name="block", color_name="yellow", color_rgb=(250, 204, 21), position=[0.25, 0.745, 0.00], dimensions=(0.05, 0.05, 0.05))
    t1 = TrackedObject(track_id="track_1", class_name="block", color_name="yellow", color_rgb=(250, 204, 21), position=[0.31, 0.745, 0.00], dimensions=(0.05, 0.05, 0.05), velocity=[0.25, 0.0, 0.0])
    res = monitor.monitor_object_stability([t1], [t0], active_track_id=None)
    assert res["stable"] is False
    assert any(a["event"] == "ROLL_OR_DISPLACEMENT" for a in res["anomalies"])


@pytest.mark.parametrize("level", [1, 2, 3])
def test_scenario_generator_reproducibility_and_validation(level):
    cfg1 = ScenarioConfig(level=level, seed=1234, num_objects=6)
    cfg2 = ScenarioConfig(level=level, seed=1234, num_objects=6)
    s1 = ScenarioGenerator(cfg1).generate()
    s2 = ScenarioGenerator(cfg2).generate()

    assert s1["valid"] is True
    assert s1["spawns"] == s2["spawns"]
    assert len(s1["spawns"]) == 6

    if level >= 2:
        shapes = {o["shape"] for o in s1["spawns"]}
        assert len(shapes) >= 3


def test_progressive_task_suite_and_trajectory_recorder(tmp_path):
    cfg = ScenarioConfig(level=3, seed=77, num_objects=5)
    gen = ScenarioGenerator(cfg)
    sim = MujocoSimulation() if MUJOCO_AVAILABLE else RobotArmSimulation()
    scene = gen.apply_to_sim(sim)

    snap0 = sim.get_snapshot()
    sort_shape = ProgressiveTaskSuite.build_sort_by_shape(snap0["blocks"])
    sort_color = ProgressiveTaskSuite.build_sort_by_color(snap0["blocks"])
    retrieve = ProgressiveTaskSuite.build_retrieve_from_clutter(snap0["blocks"])
    clear_ws = ProgressiveTaskSuite.build_clear_workspace(snap0["blocks"])

    assert sort_shape.feasible is True
    assert sort_color.feasible is True
    assert retrieve.feasible is True
    assert clear_ws.feasible is True

    # Execute retrieve_from_clutter on a target and record structured trajectory
    cam = SimulationCamera(sim)
    robot_sensor = SimulationRobotStateSensor(sim)
    detector = BlockColorDetector()
    localizer = Object3DLocalizer()
    tracker = MultiObjectTracker()
    recorder = TrajectoryRecorder(seed=cfg.seed, scenario_config=cfg.to_dict(), enabled=True)

    obs0 = cam.capture()
    tracks0 = tracker.update(localizer.localize(detector.detect(obs0), obs0))
    rs0 = robot_sensor.get_state()

    target_id = retrieve.target_object_ids[0]
    target_slot = retrieve.target_slots[target_id]
    orch = ClosedLoopRecoveryOrchestrator()
    # Run closed-loop execution for this subgoal
    outcome = orch.run_task(
        sim,
        retrieve.description,
        max_total_ticks=1500,
        custom_slots=[target_slot],
        preferred_block_ids=[target_id],
    )

    obs1 = cam.capture()
    tracks1 = tracker.update(localizer.localize(detector.detect(obs1), obs1))
    recorder.record_step(
        sim_timestamp=sim.tick * 0.0167,
        initial_camera=obs0,
        initial_tracks=tracks0,
        robot_state=rs0,
        action_name="PICK_AND_PLACE",
        action_params={"block_id": target_id, "target_slot": list(target_slot)},
        next_camera=obs1,
        next_tracks=tracks1,
        outcome=outcome,
        collisions_and_failures=orch.anomaly_events,
        privileged_sim=sim,
    )

    obs_only = recorder.to_dict(include_privileged_eval=False)
    assert "privileged_eval_state" not in obs_only["steps"][0]
    full_dict = recorder.to_dict(include_privileged_eval=True)
    assert "objects" in full_dict["steps"][0]["privileged_eval_state"]

    out_file = tmp_path / "traj.jsonl"
    recorder.export_jsonl(str(out_file), include_privileged_eval=False)
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["seed"] == 77
    assert "privileged_eval_state" not in parsed


def test_disturbance_injector_and_measured_step_performance():
    cfg = ScenarioConfig(level=3, seed=99, num_objects=6)
    sim = MujocoSimulation() if MUJOCO_AVAILABLE else RobotArmSimulation()
    ScenarioGenerator(cfg).apply_to_sim(sim)

    injector = DisturbanceInjector(seed=99, probability=1.0, max_impulse=0.015)
    evt = injector.maybe_disturb(sim, tick=10)
    assert evt is not None and evt["old_position"] != evt["new_position"]

    # Measure real simulation step throughput across Level 1, 2, 3
    timings = {}
    for lvl in (1, 2, 3):
        ScenarioGenerator(ScenarioConfig(level=lvl, seed=42, num_objects=6)).apply_to_sim(sim)
        t0 = time.perf_counter()
        for _ in range(120):
            sim.step()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_tick = elapsed_ms / 120.0
        timings[f"level_{lvl}"] = {
            "ms_per_tick": round(ms_per_tick, 3),
            "hz": round(1000.0 / max(1e-6, ms_per_tick), 2),
        }
        assert ms_per_tick > 0.0
    print(f"\n[Measured Sim Performance]: {timings}")

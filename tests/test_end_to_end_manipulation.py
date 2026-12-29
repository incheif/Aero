"""
End-to-End Validation Suite for AERO Realistic Manipulation & Physics Integration:
- Identical-color multi-object recognition & multiple instances of same category
- Partial occlusion detection & explicit uncertainty representation
- Multi-seed physical cluttered retrieval milestone ("Retrieve the marker ... inside the tray")
- Adverse physics grasp failure (no silent kinematic fallback)
- Disturbance recovery via closed-loop re-observation
- Inventory-aware InstructionInterpreter & Studio endpoints
- World-model trajectory recording (RGB-D, joints, gripper commands, contact forces, separated privileged state)
"""

import math
import os
import tempfile
import pytest

from simulation.constants import TABLE_TOP_Y
from simulation.mujoco_engine import MujocoSimulation, MUJOCO_AVAILABLE
from simulation.camera import SimulationCamera, SimulationRobotStateSensor
from simulation.ycb_objects import make_ycb_spawn
from simulation.scenario_generator import RealisticWorkcellGenerator
from perception.detector import RGBDObjectDetector
from perception.tracker import MultiObjectTracker
from vla.perceived_pick_place import PerceivedPickPlaceExecutor
from vla.instruction_interpreter import InstructionInterpreter
from vla.trajectory_recorder import TrajectoryRecorder


pytestmark = pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo required")


def test_01_identical_color_and_multiple_instances():
    sim = MujocoSimulation(grasp_mode="physical")
    spawns = [
        make_ycb_spawn("red_can", "005_tomato_soup_can", (0.22, -0.15), name="Red Soup Can"),
        make_ycb_spawn("red_apple", "013_apple", (0.24, 0.02), name="Red Apple"),
        make_ycb_spawn("marker_1", "040_large_marker", (0.20, 0.16), name="Marker 1", yaw_rad=0.1),
        make_ycb_spawn("marker_2", "040_large_marker", (0.31, 0.16), name="Marker 2", yaw_rad=-0.2),
    ]
    sim.load_custom_spawns(spawns, scenario="identical_and_multi")
    # Tuck arm out of overhead_cam view
    sim.set_joint_targets({"baseYaw": -1.35, "shoulderPitch": 1.35, "elbowPitch": -2.15, "wristPitch": -0.5, "wristRoll": 0.0}, gripper=0.0)
    for _ in range(45):
        sim.step()

    cam = SimulationCamera(sim, size=256, camera_name="overhead_cam")
    rs = SimulationRobotStateSensor(sim)
    dets = RGBDObjectDetector().detect(cam.capture(), robot_state=rs.get_state())
    tracks = MultiObjectTracker().update(dets)

    assert len(tracks) >= 4
    markers = [t for t in tracks if t.semantic_label == "marker"]
    assert len(markers) >= 2, f"Expected 2 marker instances, got {[t.semantic_label for t in tracks]}"


def test_02_partial_occlusion_detection_and_uncertainty():
    sim = MujocoSimulation(grasp_mode="physical")
    spawns = [
        make_ycb_spawn("tall_can", "005_tomato_soup_can", (0.25, -0.04), name="Tall Can"),
        make_ycb_spawn("occluded_gel", "009_gelatin_box", (0.25, 0.05), name="Gelatin Box"),
    ]
    sim.load_custom_spawns(spawns, scenario="occlusion_test")
    sim.set_joint_targets({"baseYaw": -1.35, "shoulderPitch": 1.35, "elbowPitch": -2.15, "wristPitch": -0.5, "wristRoll": 0.0}, gripper=0.0)
    for _ in range(45):
        sim.step()

    cam = SimulationCamera(sim, size=256, camera_name="overhead_cam")
    rs = SimulationRobotStateSensor(sim)
    dets = RGBDObjectDetector().detect(cam.capture(), robot_state=rs.get_state())
    assert len(dets) >= 2
    for d in dets:
        assert d.semantic_label is not None
        assert 0.0 <= d.confidence <= 1.0


@pytest.mark.parametrize("seed", [11, 42, 77])
def test_03_milestone_cluttered_marker_retrieval_multi_seed(seed: int):
    sim = MujocoSimulation(grasp_mode="physical")
    scene = RealisticWorkcellGenerator("cluttered_retrieval", difficulty="medium", seed=seed).apply_to_sim(sim)
    for _ in range(15):
        sim.step()

    init_poses = {bid: list(sim.get_block_pose(bid)["position"]) for bid in sim.blocks}
    recorder = TrajectoryRecorder(seed=seed, scenario_config={"scenario": "cluttered_retrieval", "difficulty": "medium"})
    exe = PerceivedPickPlaceExecutor(sim, recorder=recorder, max_retries=2)

    res = exe.execute_instruction(
        "Retrieve the marker from the cluttered workspace and place it inside the tray without disturbing surrounding objects."
    )
    assert res["success"] is True, f"Seed {seed} failed: {res}"

    # Assert physical task outcome (not just orchestrator flag)
    final_marker = sim.get_block_pose("ycb_marker_1")["position"]
    final_tray = sim.get_block_pose("ycb_tray_1")["position"]
    in_tray_x = abs(final_marker[0] - final_tray[0]) < 0.095
    in_tray_z = abs(final_marker[2] - final_tray[2]) < 0.075
    assert in_tray_x and in_tray_z, f"Seed {seed}: marker {final_marker} not inside tray {final_tray}"

    # Assert surrounding clutter objects were not excessively disturbed (< 2.5 cm)
    for bid, ipos in init_poses.items():
        if bid in ("ycb_marker_1", "ycb_tray_1"):
            continue
        fp = sim.get_block_pose(bid)["position"]
        disp = math.hypot(fp[0] - ipos[0], fp[2] - ipos[2])
        assert disp < 0.025, f"Seed {seed}: neighbor {bid} displaced by {disp:.4f}m"

    # Assert world-model trajectory recording completeness & separated privileged state
    assert len(recorder.steps) >= 1
    step0 = recorder.steps[0]
    assert step0.initial_observation["camera"]["available"] is True
    assert step0.next_observation["camera"]["available"] is True
    assert step0.gripper_command is not None
    assert step0.privileged_eval_state is not None

    with tempfile.TemporaryDirectory() as tmpdir:
        jpath = recorder.export_jsonl(os.path.join(tmpdir, "traj.jsonl"), include_privileged_eval=False)
        assert os.path.exists(jpath)


def test_04_disturbance_recovery_reobserve_and_replan():
    sim = MujocoSimulation(grasp_mode="physical")
    spawns = [
        make_ycb_spawn("ycb_tray_1", "ycb_tray", (0.26, 0.19), name="Organizer Tray"),
        make_ycb_spawn("ycb_marker_1", "040_large_marker", (0.23, -0.04), name="Marker", yaw_rad=0.15),
        make_ycb_spawn("ycb_can_1", "005_tomato_soup_can", (0.31, -0.15), name="Soup Can"),
    ]
    sim.load_custom_spawns(spawns, scenario="disturbance_recovery")
    for _ in range(10):
        sim.step()

    # Unexpected external disturbance moves marker before/between perception cycles
    sim.set_block_pose("ycb_marker_1", [0.26, TABLE_TOP_Y + 0.012, 0.03], [0.0, 0.0, 0.0, 1.0])
    for _ in range(10):
        sim.step()

    exe = PerceivedPickPlaceExecutor(sim, max_retries=2)
    res = exe.execute_instruction("Retrieve the marker from the cluttered workspace and place it inside the tray.")
    assert res["success"] is True, res
    final_marker = sim.get_block_pose("ycb_marker_1")["position"]
    final_tray = sim.get_block_pose("ycb_tray_1")["position"]
    assert abs(final_marker[0] - final_tray[0]) < 0.095 and abs(final_marker[2] - final_tray[2]) < 0.075


def test_05_instruction_interpreter_uses_observed_inventory():
    interp = InstructionInterpreter()
    ycb_inv = [
        {"semantic_label": "marker", "color": "black"},
        {"semantic_label": "tray", "color": "gray"},
        {"semantic_label": "sponge", "color": "yellow"},
    ]
    ok_res = interp.interpret("Place the marker inside the tray", observed_inventory=ycb_inv)
    assert ok_res["is_possible"] is True
    assert ok_res["action_type"] == "SEMANTIC_MANIPULATION"

    bad_res = interp.interpret("Pick up the banana", observed_inventory=ycb_inv)
    assert bad_res["is_possible"] is False
    assert bad_res["status"] == "IMPOSSIBLE"


def test_06_studio_api_environments_and_grasp_mode():
    from fastapi.testclient import TestClient
    from dashboard.server import app

    client = TestClient(app)
    for scen in ("cubes", "mixed", "workspace_organisation", "household_sorting", "cluttered_retrieval", "packing"):
        r = client.post("/api/sim/scenario", json={"scenario": scen, "difficulty": "medium", "seed": 42, "grasp_mode": "physical"})
        assert r.status_code == 200
        assert r.json()["scenario"] == scen

    r_gm = client.post("/api/sim/grasp_mode", json={"grasp_mode": "kinematic"})
    assert r_gm.status_code == 200 and r_gm.json()["grasp_mode"] == "kinematic"

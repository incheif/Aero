"""
tests/test_mixed_shapes.py

Rigorous end-to-end tests for the Mixed Shapes world expansion:
1. Both RobotArmSimulation and MujocoSimulation support scenario="cubes" and scenario="mixed"
   with accurate shape/height/stackable_top metadata and 60 Hz performance.
2. SPOTSPlacementScorer rejects stacking onto non-flat shapes (sphere, pyramid) while
   accepting flat shapes (disk, cube) with shape-aware support heights.
3. InstructionInterpreter + SpatialGeometryResolver parse shape nouns (sphere/ball, disk/disc,
   pyramid) and reject impossible stacking commands cleanly.
4. Closed-loop physical execution successfully picks a tapered pyramid and places it on a
   low-profile green disk.
5. /api/sim/scenario switches the live Studio workcell cleanly between Cubes and Mixed Shapes.
"""

import math
import time
import pytest
from fastapi.testclient import TestClient

from simulation.constants import CUBE_HALF, CUBE_SIZE, DISK_HEIGHT, PYRAMID_HEIGHT, SPHERE_RADIUS, TABLE_TOP_Y
from simulation.physics_engine import RobotArmSimulation
from simulation.mujoco_engine import MUJOCO_AVAILABLE, MujocoSimulation
from vla.instruction_interpreter import InstructionInterpreter
from vla.spatial_geometry import SpatialGeometryEngine
from vla.spots_placement import SPOTSPlacementScorer
from vla.latent_action_scorer import LatentActionScorer
from vla.closed_loop_recovery import ClosedLoopRecoveryOrchestrator
from dashboard.server import app


def test_physics_engine_mixed_shapes_metadata_and_randomize():
    sim = RobotArmSimulation()
    sim.set_scenario("mixed")
    snap = sim.get_snapshot()
    assert snap["scenario"] == "mixed"
    by_id = {b["id"]: b for b in snap["blocks"]}
    assert by_id["block_magenta"]["shape"] == "cube"
    assert by_id["block_cyan"]["shape"] == "disk"
    assert by_id["block_yellow"]["shape"] == "sphere"
    assert by_id["block_emerald"]["shape"] == "disk"
    assert by_id["block_orange"]["shape"] == "pyramid"
    assert by_id["block_purple"]["shape"] == "cube"

    assert by_id["block_yellow"]["stackable_top"] is False
    assert by_id["block_orange"]["stackable_top"] is False
    assert by_id["block_emerald"]["stackable_top"] is True
    assert abs(by_id["block_emerald"]["height"] - DISK_HEIGHT) < 1e-4

    # Randomize & nudge preserve mixed shapes
    sim.reset_blocks(randomize=True, scenario="mixed")
    snap2 = sim.get_snapshot()
    by_id2 = {b["id"]: b for b in snap2["blocks"]}
    assert by_id2["block_yellow"]["shape"] == "sphere"
    assert by_id2["block_orange"]["shape"] == "pyramid"
    nudge = sim.nudge_random_block()
    assert nudge is not None and nudge["old_position"] != nudge["new_position"]

    # Switch back to cubes
    sim.set_scenario("cubes", randomize=False)
    snap3 = sim.get_snapshot()
    assert snap3["scenario"] == "cubes"
    assert all(b["shape"] == "cube" and b["stackable_top"] is True for b in snap3["blocks"])


@pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo not installed")
def test_mujoco_mixed_shapes_60hz_and_metadata():
    sim = MujocoSimulation()
    sim.set_scenario("mixed")
    snap = sim.get_snapshot()
    assert snap["scenario"] == "mixed"
    by_id = {b["id"]: b for b in snap["blocks"]}
    assert by_id["block_yellow"]["shape"] == "sphere"
    assert by_id["block_orange"]["shape"] == "pyramid"
    assert by_id["block_emerald"]["shape"] == "disk"
    assert abs(by_id["block_yellow"]["position"][1] - (TABLE_TOP_Y + SPHERE_RADIUS)) < 0.01

    t0 = time.perf_counter()
    for _ in range(60):
        sim.step()
    ms_per_tick = (time.perf_counter() - t0) * 1000.0 / 60.0
    assert ms_per_tick < 16.6, f"MuJoCo mixed shapes step exceeded 60 Hz budget: {ms_per_tick:.2f}ms/tick"

    nudge = sim.nudge_random_block()
    assert nudge is not None and nudge["old_position"] != nudge["new_position"]


def test_spots_rejects_non_stackable_shapes_and_accepts_disk():
    spots = SPOTSPlacementScorer(latent_scorer=LatentActionScorer())
    blocks = [
        {
            "id": "block_yellow",
            "position": [0.30, TABLE_TOP_Y + SPHERE_RADIUS, 0.00],
            "is_grasped": False,
            "shape": "sphere",
            "height": SPHERE_RADIUS * 2.0,
            "stackable_top": False,
        },
        {
            "id": "block_orange",
            "position": [0.30, TABLE_TOP_Y + PYRAMID_HEIGHT * 0.5, 0.14],
            "is_grasped": False,
            "shape": "pyramid",
            "height": PYRAMID_HEIGHT,
            "stackable_top": False,
        },
        {
            "id": "block_emerald",
            "position": [0.30, TABLE_TOP_Y + DISK_HEIGHT * 0.5, -0.14],
            "is_grasped": False,
            "shape": "disk",
            "height": DISK_HEIGHT,
            "stackable_top": True,
        },
    ]
    snap = {"blocks": blocks, "joints": {"baseYaw": 0.0, "shoulderPitch": 0.9, "elbowPitch": -1.8, "wristPitch": 0.8, "wristRoll": 0.0, "gripper": 0.0}}

    # Cannot stack onto sphere
    ok_sp, _, reason_sp = spots.evaluate_geometric_stability(
        (0.30, TABLE_TOP_Y + SPHERE_RADIUS * 2.0 + CUBE_HALF, 0.00),
        blocks,
        held_block_id="block_magenta",
    )
    assert ok_sp is False
    assert "sphere" in reason_sp.lower()
    res_sphere = spots.select_best_placement(
        (0.30, TABLE_TOP_Y + SPHERE_RADIUS * 2.0 + CUBE_HALF, 0.00),
        snap,
        held_block_id="block_magenta",
        allow_micro_refine=False,
    )
    assert res_sphere["is_stable"] is False

    # Cannot stack onto pyramid
    ok_py, _, reason_py = spots.evaluate_geometric_stability(
        (0.30, TABLE_TOP_Y + PYRAMID_HEIGHT + CUBE_HALF, 0.14),
        blocks,
        held_block_id="block_magenta",
    )
    assert ok_py is False
    assert "pyramid" in reason_py.lower()
    res_pyr = spots.select_best_placement(
        (0.30, TABLE_TOP_Y + PYRAMID_HEIGHT + CUBE_HALF, 0.14),
        snap,
        held_block_id="block_magenta",
        allow_micro_refine=False,
    )
    assert res_pyr["is_stable"] is False

    # Can stack onto flat green disk
    res_disk = spots.select_best_placement(
        (0.30, TABLE_TOP_Y + DISK_HEIGHT + CUBE_HALF, -0.14),
        snap,
        held_block_id="block_magenta",
        allow_micro_refine=False,
    )
    assert res_disk["is_stable"] is True


def test_nlu_and_geometry_mixed_shape_commands():
    interp = InstructionInterpreter()

    # Valid mixed-shape relative placements
    res1 = interp.interpret("Put the orange pyramid on top of the green disk")
    assert res1["is_possible"] is True
    assert res1["action_type"] == "RELATIVE_PLACE"
    assert res1["target_blocks"] == ["block_orange"]
    assert res1["anchor_blocks"] == ["block_emerald"]

    res2 = interp.interpret("Place the yellow ball next to the purple cube")
    assert res2["is_possible"] is True
    assert res2["action_type"] == "RELATIVE_PLACE"
    assert res2["target_blocks"] == ["block_yellow"]
    assert res2["anchor_blocks"] == ["block_purple"]

    # Impossible stacking onto sphere / pyramid
    bad1 = interp.interpret("Put the red cube on top of the yellow sphere")
    assert bad1["is_possible"] is False
    assert bad1["action_type"] == "REJECTED"

    bad2 = interp.interpret("Put the green disk on top of the orange pyramid")
    assert bad2["is_possible"] is False
    assert bad2["action_type"] == "REJECTED"

    # SpatialGeometryEngine computes exact height-aware target_y on top of green disk
    sim = RobotArmSimulation()
    sim.set_scenario("mixed")
    blocks = sim.get_snapshot()["blocks"]
    resolved = SpatialGeometryEngine.resolve_relative_placement(
        "Put the orange pyramid on top of the green disk",
        blocks,
    )
    assert resolved is not None
    assert resolved["subject_id"] == "block_orange"
    assert resolved["anchor_ids"] == ["block_emerald"]
    emerald_pos = next(b["position"] for b in blocks if b["id"] == "block_emerald")
    expected_y = emerald_pos[1] + DISK_HEIGHT * 0.5 + PYRAMID_HEIGHT * 0.5
    assert abs(resolved["target_slot"][1] - expected_y) < 0.002

    # SpatialGeometryEngine returns None when stacking on non-stackable sphere
    assert SpatialGeometryEngine.resolve_relative_placement(
        "Put the red cube on top of the yellow sphere",
        blocks,
    ) is None


def test_closed_loop_executes_pyramid_on_disk_in_mixed_scenario():
    sim = MujocoSimulation() if MUJOCO_AVAILABLE else RobotArmSimulation()
    sim.set_scenario("mixed")
    interp = InstructionInterpreter()
    orch = ClosedLoopRecoveryOrchestrator()

    cmd = "Put the orange pyramid on top of the green disk"
    res = interp.interpret(cmd)
    assert res["is_possible"] is True

    outcome = orch.run_task(sim, cmd, max_total_ticks=2500, interpretation=res)
    assert outcome.get("success") is True, f"Expected success, got: {outcome}"
    snap = sim.get_snapshot()
    by_id = {b["id"]: b for b in snap["blocks"]}
    pyr_pos = by_id["block_orange"]["position"]
    disk_pos = by_id["block_emerald"]["position"]
    assert math.hypot(pyr_pos[0] - disk_pos[0], pyr_pos[2] - disk_pos[2]) < 0.055, (
        f"pyr={pyr_pos}, disk={disk_pos}, outcome={outcome}"
    )
    assert pyr_pos[1] > disk_pos[1] + 0.015


def test_api_scenario_switch_endpoint():
    client = TestClient(app)
    r1 = client.post("/api/sim/scenario", json={"scenario": "mixed", "randomize": False, "session_id": "test_mixed_api"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "ok"
    assert d1["scenario"] == "mixed"

    r2 = client.post("/api/sim/scenario", json={"scenario": "cubes", "randomize": False, "session_id": "test_mixed_api"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "ok"
    assert d2["scenario"] == "cubes"

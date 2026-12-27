"""
tests/test_mujoco_studio_spots.py

Verifies the real-world upgrades on feat/real-world-mujoco-spots:
1. Live Studio UserSession defaults to MujocoSimulation within the 60 Hz (<16.6 ms/tick) budget,
   provides STS3215 actuator telemetry, and supports nudge_random_block().
2. SPOTSPlacementScorer + H-JEPA rejects unsupported overhangs / overlaps and refines staging slots.
3. Domain randomization and sensor noise options work via /api/sim/realism without breaking perception.
"""

import time
import pytest
from fastapi.testclient import TestClient

from simulation.constants import CUBE_HALF, CUBE_SIZE, TABLE_TOP_Y
from simulation.mujoco_engine import MUJOCO_AVAILABLE, MujocoSimulation
from vla.latent_action_scorer import LatentActionScorer
from vla.spots_placement import SPOTSPlacementScorer
from dashboard.server import UserSession, app


@pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo not installed")
def test_studio_session_uses_mujoco_at_60hz_with_nudge_and_actuators():
    sess = UserSession("test_mj_studio")
    assert isinstance(sess.sim, MujocoSimulation)
    assert sess.physics_backend == "mujoco"

    snap = sess.step()
    assert snap is not None
    assert "actuators" in snap and "peak_torque" in snap["actuators"]

    t0 = time.perf_counter()
    for _ in range(60):
        sess.step()
    ms_per_tick = (time.perf_counter() - t0) * 1000.0 / 60.0
    assert ms_per_tick < 16.6, f"MuJoCo session step exceeded 60 Hz budget: {ms_per_tick:.2f}ms/tick"

    nudge_res = sess.sim.nudge_random_block()
    assert nudge_res is not None
    assert nudge_res["old_position"] != nudge_res["new_position"]


def test_spots_placement_rejects_overhang_and_refines_overlap():
    scorer = LatentActionScorer()
    spots = SPOTSPlacementScorer(latent_scorer=scorer)

    y0 = TABLE_TOP_Y + CUBE_HALF
    y1 = y0 + CUBE_SIZE
    blocks = [
        {"id": "block_cyan", "position": [0.30, y0, 0.00], "is_grasped": False},
        {"id": "block_yellow", "position": [0.30, y0, 0.12], "is_grasped": False},
    ]
    snap = {"blocks": blocks, "joints": {"baseYaw": 0.0, "shoulderPitch": 0.9, "elbowPitch": -1.8, "wristPitch": 0.8, "wristRoll": 0.0, "gripper": 0.0}}

    # 1. Valid stacked pose directly over block_cyan
    res_good = spots.select_best_placement((0.30, y1, 0.00), snap, held_block_id="block_magenta", allow_micro_refine=False)
    assert res_good["is_stable"] is True

    # 2. Unsupported overhang mid-air
    res_bad = spots.select_best_placement((0.30, y1, 0.06), snap, held_block_id="block_magenta", allow_micro_refine=False)
    assert res_bad["is_stable"] is False

    # 3. Overlapping tabletop target gets refined away from block_cyan
    res_refined = spots.select_best_placement((0.30, y0, 0.045), snap, held_block_id="block_magenta", allow_micro_refine=True)
    assert res_refined["is_stable"] is True
    assert res_refined["refined"] is True


@pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo not installed")
def test_api_sim_realism_domain_randomization_and_sensor_noise():
    client = TestClient(app)
    resp = client.post(
        "/api/sim/realism",
        json={
            "session_id": "test_realism_sess",
            "domain_randomization": True,
            "rgb_noise_std": 2.5,
            "depth_noise_std": 0.003,
            "encoder_noise_std": 0.002,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["physics_backend"] == "mujoco"
    assert data["domain_randomization"] is True
    assert 0.75 <= data["domain_params"]["friction_scale"] <= 1.25
    assert 0.80 <= data["domain_params"]["mass_scale"] <= 1.25

    nudge_resp = client.post("/api/sim/nudge?session_id=test_realism_sess")
    assert nudge_resp.status_code == 200
    assert nudge_resp.json()["status"] == "ok"

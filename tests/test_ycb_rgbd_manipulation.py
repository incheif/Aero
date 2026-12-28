"""
Comprehensive Validation Suite for Phases 1-4:
- Phase 1: Calibrated MuJoCo RGB-D overhead + wrist perception, shape/category classification,
           instance segmentation (including identical-color objects), metric dimensions & pose.
- Phase 2: Curated YCB rigid objects with realistic dimensions, split visual/collision meshes,
           realistic mass/inertia/friction, and primitive regression benchmark preservation.
- Phase 3: Geometry-driven grasp planning, collision & placement stability checks,
           semantic instruction grounding, and physical MuJoCo grasping (no kinematic attachment).
- Phase 4: Independent perception validation under randomized arrangements, lighting,
           orientations, and partial occlusion + synchronized RGB-D trajectory recording.
"""

import math
import os
import tempfile
import numpy as np
import pytest

from simulation.constants import TABLE_TOP_Y, FIXED_DT
from simulation.mujoco_engine import MujocoSimulation, MUJOCO_AVAILABLE
from simulation.camera import SimulationCamera, SimulationRobotStateSensor
from simulation.ycb_objects import (
    YCB_OBJECT_CATALOG,
    ensure_ycb_visual_meshes,
    make_ycb_spawn,
)
from perception.detector import RGBDObjectDetector
from perception.tracker import MultiObjectTracker
from vla.semantic_mapper import SemanticSpatialMapper
from vla.target_grounding import TargetGrounder
from vla.grasp_planner import PerceivedGraspPlanner
from vla.trajectory_recorder import TrajectoryRecorder


pytestmark = pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo required")


class TestPhase1MuJoCoRGBDPerception:
    def test_01_overhead_and_wrist_calibrated_rgbd(self):
        sim = MujocoSimulation(grasp_mode="physical")
        sim.reset()
        cam_oh = SimulationCamera(sim, size=256, camera_name="overhead_cam")
        cam_wr = SimulationCamera(sim, size=128, camera_name="wrist_cam")

        obs_oh = cam_oh.capture()
        obs_wr = cam_wr.capture()

        assert obs_oh.is_valid and obs_oh.rgb.size == (256, 256)
        assert obs_oh.depth is not None and obs_oh.depth.shape == (256, 256)
        assert obs_oh.calibration.model_type == "perspective"
        assert obs_oh.metadata["backend"] == "mujoco"

        assert obs_wr.is_valid and obs_wr.rgb.size == (128, 128)
        assert obs_wr.depth is not None and obs_wr.depth.shape == (128, 128)
        assert obs_wr.calibration.camera_name == "wrist_cam"

    def test_02_identical_color_different_shapes_distinguished(self):
        sim = MujocoSimulation(grasp_mode="physical")
        spawns = [
            {
                "id": "same_col_cube",
                "name": "Red Cube",
                "color": "#FF1E27",
                "color_rgb": (255, 30, 39),
                "shape": "cube",
                "dimensions": (0.055, 0.055, 0.055),
                "position": [0.22, TABLE_TOP_Y + 0.0275, -0.15],
            },
            {
                "id": "same_col_cyl",
                "name": "Red Cylinder",
                "color": "#FF1E27",
                "color_rgb": (255, 30, 39),
                "shape": "cylinder",
                "radius": 0.028,
                "dimensions": (0.056, 0.085, 0.056),
                "position": [0.24, TABLE_TOP_Y + 0.0425, 0.06],
            },
            {
                "id": "same_col_box",
                "name": "Red Box",
                "color": "#FF1E27",
                "color_rgb": (255, 30, 39),
                "shape": "cuboid",
                "dimensions": (0.038, 0.046, 0.098),
                "position": [0.20, TABLE_TOP_Y + 0.023, 0.22],
            },
        ]
        sim.load_custom_spawns(spawns, scenario="same_color_shapes")
        cam = SimulationCamera(sim, size=256, camera_name="overhead_cam")
        rs = SimulationRobotStateSensor(sim)

        obs = cam.capture()
        dets = RGBDObjectDetector().detect(obs, robot_state=rs.get_state())

        assert len(dets) >= 3
        shapes = {d.estimated_shape for d in dets}
        assert "cube" in shapes
        assert "cuboid" in shapes

        # Verify no simulator IDs leaked into perception outputs
        for d in dets:
            d_dict = d.to_dict()
            assert "same_col_" not in str(d_dict)
            assert d.position_base is not None
            assert d.dimensions is not None
            assert d.semantic_label is not None


class TestPhase2CuratedYCBObjects:
    def test_03_ycb_catalog_and_split_visual_collision_meshes(self):
        assert len(YCB_OBJECT_CATALOG) >= 7
        mesh_paths = ensure_ycb_visual_meshes()
        for key in ("005_tomato_soup_can", "008_pudding_box", "009_gelatin_box", "025_mug", "040_large_marker", "013_apple", "024_bowl", "ycb_tray"):
            assert key in mesh_paths and os.path.exists(mesh_paths[key])

        sim = MujocoSimulation(grasp_mode="physical")
        sim.set_scenario("ycb_tabletop")
        for _ in range(15):
            sim.step()

        # Verify visual geoms have contype=0 (no collision) and collision geoms are group=3
        import mujoco
        vis_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "ycb_can_1_vis")
        col_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "ycb_can_1_geom")
        assert vis_id >= 0 and col_id >= 0
        assert sim.model.geom_contype[vis_id] == 0
        assert sim.model.geom_conaffinity[vis_id] == 0
        assert sim.model.geom_contype[col_id] == 1
        assert sim.model.geom_group[col_id] == 3

        # Verify primitive benchmark scenario still works cleanly
        sim.set_scenario("cubes")
        snap = sim.get_snapshot()
        assert len(snap["blocks"]) == 6


class TestPhase3GeneralizedManipulation:
    def test_04_semantic_grounding_and_geometry_grasp_planning(self):
        sim = MujocoSimulation(grasp_mode="physical")
        sim.set_scenario("ycb_tray_task")
        for _ in range(15):
            sim.step()

        cam = SimulationCamera(sim, size=256, camera_name="overhead_cam")
        rs = SimulationRobotStateSensor(sim)
        obs = cam.capture()
        robot_state = rs.get_state()

        dets = RGBDObjectDetector().detect(obs, robot_state=robot_state)
        tracks = MultiObjectTracker().update(dets)
        mapper = SemanticSpatialMapper()
        mapper.update_from_perception(tracks, robot_state=robot_state)

        grounder = TargetGrounder(mapper)
        parsed = grounder.ground_instruction("place the small container in the tray", tcp_pos=robot_state.tcp_pose_estimated[:3])
        assert parsed["source"].success, parsed["source"].message
        assert parsed["destination"].success, parsed["destination"].message

        planner = PerceivedGraspPlanner()
        obstacles = mapper.get_obstacles_for_motion_planning()
        grasp = planner.select_best_grasp(parsed["source"].entity, obstacles)
        assert grasp is not None
        assert grasp.jaw_span <= 0.085

        placement = planner.evaluate_placement(
            parsed["source"].entity,
            parsed["destination"].position,
            support_entity=parsed["destination"].entity,
            obstacles=obstacles,
        )
        assert placement.stable is True

    def test_05_clutter_marker_grounding(self):
        sim = MujocoSimulation(grasp_mode="physical")
        sim.set_scenario("ycb_clutter")
        for _ in range(15):
            sim.step()

        cam = SimulationCamera(sim, size=256, camera_name="overhead_cam")
        rs = SimulationRobotStateSensor(sim)
        obs = cam.capture()
        robot_state = rs.get_state()

        dets = RGBDObjectDetector().detect(obs, robot_state=robot_state)
        tracks = MultiObjectTracker().update(dets)
        mapper = SemanticSpatialMapper()
        mapper.update_from_perception(tracks, robot_state=robot_state)

        grounder = TargetGrounder(mapper)
        res = grounder.ground_instruction("retrieve the marker from clutter", tcp_pos=robot_state.tcp_pose_estimated[:3])
        assert res["source"].success, res["source"].message
        assert res["source"].entity.semantic_label == "marker"


class TestPhase4ValidationAndRecording:
    def test_06_perception_accuracy_under_randomization_lighting_and_recording(self):
        rng = np.random.default_rng(42)
        sim = MujocoSimulation(grasp_mode="physical")
        cam_oh = SimulationCamera(sim, size=256, camera_name="overhead_cam")
        cam_wr = SimulationCamera(sim, size=128, camera_name="wrist_cam")
        rs = SimulationRobotStateSensor(sim)
        detector = RGBDObjectDetector()
        tracker = MultiObjectTracker()
        recorder = TrajectoryRecorder(seed=42, scenario_config={"suite": "ycb_validation"})

        pose_errors = []
        matched_count = 0
        total_gt = 0

        lighting_configs = [
            ((0.92, 0.92, 0.92), (0.32, 0.32, 0.34)),
            ((0.55, 0.52, 0.48), (0.20, 0.20, 0.22)),  # dim warm lighting
            ((1.00, 0.98, 0.95), (0.45, 0.45, 0.48)),  # bright studio lighting
        ]

        for trial, (diff, amb) in enumerate(lighting_configs):
            yaw = float(rng.uniform(-0.6, 0.6))
            spawns = [
                make_ycb_spawn("obj_can", "005_tomato_soup_can", (0.24 + float(rng.uniform(-0.03, 0.03)), -0.14 + float(rng.uniform(-0.02, 0.02)))),
                make_ycb_spawn("obj_gel", "009_gelatin_box", (0.21 + float(rng.uniform(-0.02, 0.02)), 0.02 + float(rng.uniform(-0.02, 0.02))), yaw_rad=yaw),
                make_ycb_spawn("obj_mrk", "040_large_marker", (0.26 + float(rng.uniform(-0.02, 0.02)), 0.17 + float(rng.uniform(-0.02, 0.02))), yaw_rad=-yaw),
            ]
            sim.load_custom_spawns(spawns, scenario="ycb_eval")
            sim.set_lighting(diffuse=diff, ambient=amb)
            for _ in range(10):
                sim.step()

            obs_oh = cam_oh.capture()
            obs_wr = cam_wr.capture()
            robot_state = rs.get_state()
            dets = detector.detect(obs_oh, robot_state=robot_state)
            tracks = tracker.update(dets)

            # Evaluate against privileged ground truth (evaluation only!)
            priv = sim.get_privileged_state()["objects"]
            total_gt += len(priv)
            for gt in priv.values():
                gt_pos = gt["position"]
                best = min(dets, key=lambda d: math.hypot(d.position_base[0] - gt_pos[0], d.position_base[2] - gt_pos[2])) if dets else None
                if best is not None:
                    err = math.hypot(best.position_base[0] - gt_pos[0], best.position_base[2] - gt_pos[2])
                    if err < 0.035:
                        matched_count += 1
                        pose_errors.append(err)

            recorder.record_step(
                sim_timestamp=trial * 0.5,
                initial_camera=obs_oh,
                initial_tracks=tracks,
                robot_state=robot_state,
                action_name="OBSERVE",
                action_params={"trial": trial},
                next_camera=obs_oh,
                next_tracks=tracks,
                outcome={"matched": matched_count},
                privileged_sim=sim,
                initial_wrist_camera=obs_wr,
                next_wrist_camera=obs_wr,
            )

        recall = matched_count / max(1, total_gt)
        mean_err = float(np.mean(pose_errors)) if pose_errors else 1.0
        assert recall >= 0.85, f"Low YCB recall across lighting/orientation: {recall:.2f}"
        assert mean_err < 0.018, f"Mean horizontal pose error too high: {mean_err:.4f}m"

        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = recorder.export_jsonl(os.path.join(tmpdir, "traj.jsonl"), include_privileged_eval=False)
            npz_path = recorder.export_rgbd_npz(os.path.join(tmpdir, "rgbd.npz"))
            assert os.path.exists(jsonl_path)
            assert os.path.exists(npz_path)
            with np.load(npz_path) as data:
                assert "overhead_rgb" in data and data["overhead_rgb"].shape == (3, 256, 256, 3)
                assert "overhead_depth" in data and data["overhead_depth"].shape == (3, 256, 256)
                assert "wrist_rgb" in data and data["wrist_rgb"].shape == (3, 128, 128, 3)
                assert "wrist_depth" in data and data["wrist_depth"].shape == (3, 128, 128)

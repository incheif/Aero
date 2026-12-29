"""
Non-Privileged Perception-to-Planner Bridge.

Converts raw CameraObservation + RobotStateObservation into PerceivedObject
records and planner-compatible non-privileged object dicts so planning consumes
sensor estimates rather than privileged simulator ground truth.
"""

from typing import Dict, List, Optional, Any

from simulation.camera import SimulationCamera, SimulationRobotStateSensor
from simulation.object_model import (
    ObjectGeometry,
    PerceivedObject,
    compute_grasp_candidates,
    compute_placement_constraints,
)
from perception.detector import BlockColorDetector
from perception.localisation import Object3DLocalizer
from perception.tracker import MultiObjectTracker
from perception.models import TrackedObject


class PerceptionPipeline:
    """End-to-end sensor-only perception pipeline."""

    def __init__(self, sim: Any, camera_size: int = 256):
        self.camera = SimulationCamera(sim, size=camera_size)
        self.wrist_camera = SimulationCamera(sim, size=128, camera_name="wrist_cam")
        self.robot_sensor = SimulationRobotStateSensor(sim)
        self.detector = BlockColorDetector()
        self.localizer = Object3DLocalizer()
        self.tracker = MultiObjectTracker()

    def observe(self) -> Dict[str, Any]:
        cam_obs = self.camera.capture()
        robot_state = self.robot_sensor.get_state()
        dets = self.detector.detect(cam_obs)
        dets = self.localizer.localize(dets, cam_obs)
        tracks: List[TrackedObject] = self.tracker.update(dets)

        perceived: List[PerceivedObject] = []
        planner_blocks: List[Dict[str, Any]] = []
        for t in tracks:
            dims = t.dimensions
            rad = (0.5 * max(dims[0], dims[2])) if t.estimated_shape in ("cylinder", "disk", "sphere") else None
            geom = ObjectGeometry(shape=t.estimated_shape, dimensions=dims, radius=rad)
            gcands = compute_grasp_candidates(geom)
            pcons = compute_placement_constraints(geom)

            pobj = PerceivedObject(
                track_id=t.track_id,
                shape=t.estimated_shape,
                estimated_pose=list(t.position),
                estimated_dimensions=dims,
                confidence=t.confidence,
                color_name=t.color_name,
                grasp_candidates=gcands,
                placement_constraints=pcons,
            )
            perceived.append(pobj)

            # Planner-facing dict strictly derived from perception (no privileged flags)
            planner_blocks.append({
                "id": t.track_id,
                "name": f"{(t.color_name or 'Object').capitalize()} {t.estimated_shape.capitalize()}",
                "shape": t.estimated_shape,
                "color": t.color_name,
                "position": list(t.position),
                "rotation": list(t.orientation_quat),
                "dimensions": list(dims),
                "height": float(dims[1]),
                "confidence": float(t.confidence),
                "stackable_top": pcons.stackable_top,
                "graspable": geom.is_graspable(),
                "grasp_candidates": [g.to_dict() for g in gcands],
                "placement_constraints": pcons.to_dict(),
                "is_grasped": False,
            })

        return {
            "camera_obs": cam_obs,
            "robot_state": robot_state,
            "tracks": tracks,
            "perceived_objects": perceived,
            "planner_blocks": planner_blocks,
        }

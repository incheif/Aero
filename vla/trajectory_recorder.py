"""
Structured Trajectory Recorder for Future Action-Conditioned World Model Training.

Captures observation-action-outcome transitions strictly separating non-privileged
sensory/robot observations from privileged simulator ground-truth state.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
import json
import time
import numpy as np

from simulation.sensor_interfaces import CameraObservation, RobotStateObservation
from perception.models import TrackedObject


def summarize_camera_observation(obs: Optional[CameraObservation]) -> Dict[str, Any]:
    """Extracts a lightweight, non-privileged summary from CameraObservation."""
    if obs is None:
        return {"available": False}
    depth_stats = None
    if obs.depth is not None and isinstance(obs.depth, np.ndarray) and obs.depth.size > 0:
        valid = obs.depth[obs.depth < 1.99]
        depth_stats = {
            "min_m": round(float(np.min(valid)), 4) if valid.size > 0 else 2.0,
            "mean_m": round(float(np.mean(valid)), 4) if valid.size > 0 else 2.0,
            "occupied_pixels": int(valid.size),
        }
    return {
        "available": True,
        "tick": int(obs.tick),
        "timestamp": round(float(obs.timestamp), 4),
        "resolution": [int(obs.width), int(obs.height)],
        "depth_stats": depth_stats,
    }


def summarize_robot_state(robot_state: Optional[RobotStateObservation]) -> Dict[str, Any]:
    if robot_state is None:
        return {}
    return {
        "timestamp": round(float(robot_state.timestamp), 4),
        "joint_positions": [round(float(v), 5) for v in robot_state.joint_positions],
        "joint_velocities": [round(float(v), 5) for v in robot_state.joint_velocities],
        "gripper_position": round(float(robot_state.gripper_position), 4),
        "gripper_effort": round(float(robot_state.gripper_effort), 4),
        "tcp_pose_estimated": [round(float(v), 4) for v in robot_state.tcp_pose_estimated]
        if robot_state.tcp_pose_estimated
        else None,
    }


@dataclass
class TrajectoryStep:
    step_index: int
    sim_timestamp: float
    initial_observation: Dict[str, Any]
    robot_joint_state: Dict[str, Any]
    action: Dict[str, Any]
    next_observation: Dict[str, Any]
    outcome: Dict[str, Any]
    collisions_and_failures: List[Dict[str, Any]] = field(default_factory=list)
    # Strictly separated privileged simulator ground truth (evaluation only)
    privileged_eval_state: Optional[Dict[str, Any]] = None


class TrajectoryRecorder:
    """
    Optional structured recorder for collecting world-model-ready trajectories.
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        scenario_config: Optional[Dict[str, Any]] = None,
        enabled: bool = True,
        record_privileged_eval: bool = True,
    ):
        self.enabled = enabled
        self.record_privileged_eval = record_privileged_eval
        self.seed = seed
        self.scenario_config = scenario_config or {}
        self.created_at = time.time()
        self.steps: List[TrajectoryStep] = []

    def record_step(
        self,
        sim_timestamp: float,
        initial_camera: Optional[CameraObservation],
        initial_tracks: List[TrackedObject],
        robot_state: Optional[RobotStateObservation],
        action_name: str,
        action_params: Dict[str, Any],
        next_camera: Optional[CameraObservation],
        next_tracks: List[TrackedObject],
        outcome: Dict[str, Any],
        collisions_and_failures: Optional[List[Dict[str, Any]]] = None,
        privileged_sim: Optional[Any] = None,
    ) -> Optional[TrajectoryStep]:
        if not self.enabled:
            return None

        init_obs = {
            "camera": summarize_camera_observation(initial_camera),
            "perceived_objects": [t.to_dict() for t in initial_tracks],
        }
        next_obs = {
            "camera": summarize_camera_observation(next_camera),
            "perceived_objects": [t.to_dict() for t in next_tracks],
        }
        priv_eval = None
        if self.record_privileged_eval and privileged_sim is not None and hasattr(privileged_sim, "get_privileged_state"):
            priv_eval = privileged_sim.get_privileged_state()

        step = TrajectoryStep(
            step_index=len(self.steps),
            sim_timestamp=round(float(sim_timestamp), 4),
            initial_observation=init_obs,
            robot_joint_state=summarize_robot_state(robot_state),
            action={"name": action_name, "parameters": action_params},
            next_observation=next_obs,
            outcome=outcome,
            collisions_and_failures=list(collisions_and_failures or []),
            privileged_eval_state=priv_eval,
        )
        self.steps.append(step)
        return step

    def to_dict(self, include_privileged_eval: bool = True) -> Dict[str, Any]:
        serialized_steps = []
        for s in self.steps:
            d = asdict(s)
            if not include_privileged_eval:
                d.pop("privileged_eval_state", None)
            serialized_steps.append(d)
        return {
            "seed": self.seed,
            "scenario_config": self.scenario_config,
            "created_at": self.created_at,
            "num_steps": len(self.steps),
            "steps": serialized_steps,
        }

    def export_json(self, path: str, include_privileged_eval: bool = True) -> str:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(include_privileged_eval=include_privileged_eval), f, indent=2)
        return path

    def export_jsonl(self, path: str, include_privileged_eval: bool = True) -> str:
        with open(path, "w", encoding="utf-8") as f:
            for s in self.steps:
                d = asdict(s)
                d["seed"] = self.seed
                d["scenario_config"] = self.scenario_config
                if not include_privileged_eval:
                    d.pop("privileged_eval_state", None)
                f.write(json.dumps(d) + "\n")
        return path

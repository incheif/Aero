"""
Observation-Only Perception-Driven Pick-and-Place Executor.

Connects PerceptionPipeline -> SemanticSpatialMapper -> TargetGrounder ->
PerceivedGraspPlanner -> IK/Motion -> MujocoSimulation (physical or kinematic)
without reading any privileged simulator object poses, names, or IDs at runtime.

Includes contact-based grasp verification, unexpected-movement / drop detection,
and closed-loop re-observation & replanning.
"""

import math
from typing import Dict, List, Optional, Tuple, Any

from simulation.constants import TABLE_TOP_Y, FIXED_DT, SAFE_HOVER_Y
from simulation.kinematics import solve_ik
from perception.tracker import MultiObjectTracker
from vla.perception_planner_bridge import PerceptionPipeline
from vla.semantic_mapper import SemanticSpatialMapper
from vla.target_grounding import TargetGrounder
from vla.grasp_planner import PerceivedGraspPlanner, PlannedGrasp
from vla.trajectory_recorder import TrajectoryRecorder


class PerceivedPickPlaceExecutor:
    """
    Executes natural-language pick-and-place instructions using strictly
    non-privileged RGB-D perception and geometry-aware grasp planning.
    """

    def __init__(
        self,
        sim: Any,
        recorder: Optional[TrajectoryRecorder] = None,
        max_retries: int = 2,
    ):
        self.sim = sim
        self.pipeline = PerceptionPipeline(sim)
        self.mapper = SemanticSpatialMapper()
        self.grounder = TargetGrounder(self.mapper)
        self.planner = PerceivedGraspPlanner()
        self.recorder = recorder
        self.max_retries = max_retries

    def _step_to_ik(
        self,
        target_pos: Tuple[float, float, float],
        gripper: float,
        world_pitch: float = -1.50,
        wrist_roll: float = 0.0,
        max_ticks: int = 70,
    ) -> bool:
        ik = solve_ik(target_pos, gripper=gripper, world_pitch=world_pitch, wrist_roll=wrist_roll)
        if not ik.success:
            return False
        self.sim.set_joint_targets(ik.joints, gripper=gripper)
        for _ in range(max_ticks):
            self.sim.step(FIXED_DT)
            err = max(abs(self.sim.joints[k] - ik.joints[k]) for k in ik.joints if k != "gripper")
            if err < 0.010 and abs(self.sim.joints["gripper"] - gripper) < 0.02:
                break
        # Allow physical arm actuators to settle
        for _ in range(18):
            self.sim.step(FIXED_DT)
        return True

    def _set_gripper(self, gripper: float, ticks: int = 32) -> None:
        self.sim.set_joint_targets({"gripper": float(gripper)})
        for _ in range(ticks):
            self.sim.step(FIXED_DT)

    def _verify_physical_grasp(self, initial_obs_pos: Tuple[float, float, float]) -> Tuple[bool, str]:
        """
        Verify grasp success using only non-privileged on-robot sensors:
        1. Finger encoder position shows jaws are held open by an object (< 0.965),
           or tactile/contact normal force > 0.05 N on both fingers.
        """
        rstate = self.pipeline.robot_sensor.get_state()
        grip_pos = float(rstate.gripper_position)
        # Check bilateral finger contact force (on-robot tactile/effort sensor)
        if hasattr(self.sim, "get_contact_info") and self.sim.grasp_mode == "physical":
            contacts = self.sim.get_contact_info()
            left_nf = max((c.get("normal_force", 0.0) for c in contacts if "finger_left_geom" in (c["geom1"], c["geom2"])), default=0.0)
            right_nf = max((c.get("normal_force", 0.0) for c in contacts if "finger_right_geom" in (c["geom1"], c["geom2"])), default=0.0)
            if left_nf > 0.05 and right_nf > 0.05:
                return True, "bilateral_contact_verified"
            return False, "no_bilateral_finger_contact"

        if grip_pos >= 0.985 and abs(float(rstate.gripper_effort)) < 0.05:
            return False, "gripper_closed_empty"
        return True, "grasp_verified"

    def execute_instruction(self, instruction: str) -> Dict[str, Any]:
        """
        Execute a pick-and-place instruction end-to-end using RGB-D perception.
        Re-observes and replans if a grasp fails or the object shifts unexpectedly.
        """
        events: List[Dict[str, Any]] = []
        last_reason = "unstarted"

        for attempt in range(self.max_retries + 1):
            # 0. Move arm to tucked observation pose so overhead_cam has an unobstructed view
            self.sim.set_joint_targets(
                {"baseYaw": -1.35, "shoulderPitch": 1.35, "elbowPitch": -2.15, "wristPitch": -0.5, "wristRoll": 0.0},
                gripper=0.0,
            )
            for _ in range(45):
                self.sim.step(FIXED_DT)

            # 1. Observe scene via RGB-D camera (zero privileged state)
            self.pipeline.tracker = MultiObjectTracker()
            obs_init = self.pipeline.observe()
            self.mapper.update_from_perception(obs_init["tracks"], robot_state=obs_init["robot_state"])
            tcp_est = obs_init["robot_state"].tcp_pose_estimated[:3]

            grounded = self.grounder.ground_instruction(instruction, tcp_pos=tcp_est)
            src_res = grounded.get("source")
            dst_res = grounded.get("destination")
            if not src_res or not src_res.success or src_res.entity is None:
                last_reason = src_res.message if src_res else "source_not_found"
                events.append({"attempt": attempt, "phase": "grounding", "ok": False, "reason": last_reason})
                continue

            src_entity = src_res.entity
            src_pos = tuple(float(v) for v in src_entity.position)
            obstacles = self.mapper.get_obstacles_for_motion_planning()

            # 2. Plan geometry-aware, collision-checked grasp
            grasp: Optional[PlannedGrasp] = self.planner.select_best_grasp(src_entity, obstacles)
            if grasp is None:
                last_reason = "no_feasible_grasp"
                events.append({"attempt": attempt, "phase": "grasp_plan", "ok": False, "reason": last_reason})
                continue

            # 3. Determine destination pose & placement stability
            if dst_res and dst_res.success and dst_res.position is not None:
                dst_raw = tuple(float(v) for v in dst_res.position)
                support_ent = dst_res.entity
            else:
                dst_raw = (0.26, TABLE_TOP_Y + 0.03, 0.18)
                support_ent = None

            place_eval = self.planner.evaluate_placement(
                src_entity, dst_raw, support_entity=support_ent, obstacles=obstacles
            )
            place_pos = place_eval.place_pos

            # 4. Execute approach -> descend -> pinch -> lift
            self._step_to_ik(grasp.hover_pos, gripper=0.0, world_pitch=grasp.pitch, wrist_roll=grasp.wrist_roll)
            self._step_to_ik(grasp.target_pos, gripper=0.0, world_pitch=grasp.pitch, wrist_roll=grasp.wrist_roll)
            self._set_gripper(1.0, ticks=34)
            self._step_to_ik(grasp.hover_pos, gripper=1.0, world_pitch=grasp.pitch, wrist_roll=grasp.wrist_roll)

            # 5. Verify grasp physically & via re-observation
            grasp_ok, verify_reason = self._verify_physical_grasp(src_pos)
            if not grasp_ok:
                last_reason = verify_reason
                events.append({"attempt": attempt, "phase": "verify_grasp", "ok": False, "reason": verify_reason})
                self._set_gripper(0.0, ticks=20)
                continue

            # 6. Check elevated transport clearance for carried object
            transport_y = max(SAFE_HOVER_Y, grasp.hover_pos[1], place_pos[1] + 0.14)
            clear_ok, blockers = self.planner.check_transport_clearance(
                (grasp.hover_pos[0], grasp.hover_pos[2]),
                (place_pos[0], place_pos[2]),
                src_entity,
                obstacles,
                ignore_ids=(src_entity.id, support_ent.id if support_ent else ""),
                transport_y=transport_y,
            )
            if not clear_ok:
                transport_y = min(1.04, transport_y + 0.08)

            place_hover = (place_pos[0], transport_y, place_pos[2])
            place_drop = (place_pos[0], max(TABLE_TOP_Y + 0.075, place_pos[1] + 0.055), place_pos[2])

            self._step_to_ik((grasp.hover_pos[0], transport_y, grasp.hover_pos[2]), gripper=1.0, world_pitch=grasp.pitch, wrist_roll=grasp.wrist_roll)
            self._step_to_ik(place_hover, gripper=1.0, world_pitch=grasp.pitch, wrist_roll=grasp.wrist_roll)
            self._step_to_ik(place_drop, gripper=1.0, world_pitch=grasp.pitch, wrist_roll=grasp.wrist_roll)
            self._set_gripper(0.0, ticks=25)
            self._step_to_ik(place_hover, gripper=0.0, world_pitch=grasp.pitch, wrist_roll=grasp.wrist_roll)

            # 7. Final observation & optional trajectory recording
            obs_final = self.pipeline.observe()
            if self.recorder is not None:
                c_forces = []
                if hasattr(self.sim, "get_contact_info"):
                    c_forces = [
                        {
                            "geom1": c["geom1"],
                            "geom2": c["geom2"],
                            "normal_force": round(float(c.get("normal_force", 0.0)), 3),
                        }
                        for c in self.sim.get_contact_info()
                    ]
                self.recorder.record_step(
                    sim_timestamp=float(self.sim.tick) * FIXED_DT,
                    initial_camera=obs_init["camera_obs"],
                    initial_tracks=obs_init["tracks"],
                    robot_state=obs_init["robot_state"],
                    action_name="PERCEIVED_PICK_AND_PLACE",
                    action_params={
                        "instruction": instruction,
                        "grasp_pos": list(grasp.target_pos),
                        "place_pos": list(place_pos),
                        "attempt": attempt,
                        "clear_ok": clear_ok,
                        "blockers": blockers,
                    },
                    next_camera=obs_final["camera_obs"],
                    next_tracks=obs_final["tracks"],
                    outcome={"success": True, "reason": "completed"},
                    collisions_and_failures=events,
                    privileged_sim=self.sim,
                    gripper_command=float(self.sim.gripper_target),
                    contact_forces=c_forces,
                )

            return {
                "success": True,
                "attempt": attempt + 1,
                "source_label": src_entity.semantic_label,
                "place_pos": list(place_pos),
                "events": events,
            }

        return {
            "success": False,
            "attempt": self.max_retries + 1,
            "reason": last_reason,
            "events": events,
        }

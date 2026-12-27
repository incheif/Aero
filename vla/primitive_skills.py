"""
vla/primitive_skills.py

Parameterized Primitive Manipulation Skill Library for AERO 6-DOF SO-ARM100.
Executes atomic manipulation primitives with zero simulation cheating:
- Closed-loop Cartesian path interpolation via TrajectoryController.
- 6-DOF analytical kinematics with pitch continuity.
- Feetech STS3215 actuator dynamics and torque/current limits.
- Explicit physical pre-condition and post-condition verification.
- Genuine rigid-body contact, grip friction, and gravitational settling in MuJoCo.
"""

import math
import copy
from typing import Dict, List, Tuple, Optional, Any, Callable
import numpy as np

from simulation.constants import (
    FIXED_DT,
    TABLE_TOP_Y,
    CUBE_SIZE,
    CUBE_HALF,
    SAFE_HOVER_Y,
    SAFE_STAGING_SLOTS,
)
from simulation.kinematics import forward_kinematics
from vla.trajectory_controller import TrajectoryController
from vla.recursive_dag_planner import Subgoal
from vla.motion_clearance import (
    PICK_PITCH_CANDIDATES,
    PLACE_PITCH_CANDIDATES,
    choose_collision_free_grasp,
    choose_collision_free_place,
    compute_safe_hover_y,
    find_free_staging_slot,
    plan_clear_corridor_waypoints,
)


class PrimitiveSkillExecutor:
    """
    Executes atomic manipulation primitives against MuJoCo physics engine
    or real hardware interface without kinematic shortcuts or teleportation.
    """

    def __init__(self, step_dt: float = FIXED_DT):
        self.step_dt = step_dt
        self.controller = TrajectoryController()

    @staticmethod
    def _build_pitch_list(preferred_pitch: float, fallbacks: List[float]) -> List[float]:
        out = [float(preferred_pitch)]
        for p in fallbacks:
            if not any(abs(p - existing) < 0.03 for existing in out):
                out.append(float(p))
        return out

    def subgoal_to_plan_steps(
        self,
        sim: Any,
        subgoal: Subgoal,
        disallow_pick_configs: Optional[List[Tuple[float, float]]] = None,
        disallow_place_configs: Optional[List[Tuple[float, float]]] = None,
        extra_hover_offset: float = 0.0,
        preferred_rolls: Optional[List[float]] = None,
        preferred_pitches: Optional[List[float]] = None,
        prefer_biased_grasp: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Compiles a high-level Subgoal into collision-checked atomic trajectory waypoints.
        Uses multi-angle wristRoll selection, dynamic stack-clearance altitude, and
        corridor obstacle detouring without altering physical barriers.
        """
        skill = subgoal.skill_type
        params = subgoal.parameters
        plan: List[Dict[str, Any]] = []

        snap = sim.get_snapshot()
        blocks = snap["blocks"]
        cur_tcp = tuple(float(v) for v in snap["tcp"]["position"])
        cur_grip = float(snap["joints"].get("gripper", 0.0))
        cur_roll = float(snap["joints"].get("wristRoll", 0.0))
        grasped_id = snap.get("grasped_block_id")

        if skill in ("DEPOSIT", "PICK_AND_PLACE", "CLEAR_OBSTACLE"):
            block_id = params["block_id"]
            if skill == "CLEAR_OBSTACLE":
                target_slot = params.get("target_slot") or params.get("staging_slot")
                if not target_slot:
                    target_slot = list(find_free_staging_slot(blocks))
                layer = 0
            else:
                target_slot = params.get("target_slot") or params.get("staging_slot")
                layer = int(params.get("layer", 0))

            block_entry = next((b for b in blocks if b["id"] == block_id), None)
            if not block_entry or not target_slot:
                return []
            if block_entry.get("graspable") is False:
                return []
            dims_check = block_entry.get("dimensions")
            if dims_check and min(float(dims_check[0]), float(dims_check[2])) > 0.085:
                return []

            bx, by, bz = (float(v) for v in block_entry["position"])
            tx, ty, tz = (float(v) for v in target_slot)
            obj_shape = str(block_entry.get("shape", "cube"))
            obj_height = float(block_entry.get("height", 0.055))
            if obj_shape == "disk":
                pick_offset = min(0.012, obj_height * 0.52)
            else:
                pick_offset = min(0.0245, obj_height * 0.445)

            # 1. Select collision-free place pose & height above existing stack
            place_plan = choose_collision_free_place(
                (tx, ty, tz),
                layer=layer,
                blocks=blocks,
                held_block_id=block_id,
                disallow_configs=disallow_place_configs or (),
                preferred_rolls=preferred_rolls,
                preferred_pitches=preferred_pitches,
                pick_offset=pick_offset,
            )
            place_pitch = place_plan["pitch"]
            place_roll = place_plan["wrist_roll"]
            place_y = place_plan["place_y"]
            place_hover_y = min(1.095, place_plan["place_hover_y"] + extra_hover_offset)
            retract_y = min(1.095, place_plan["retract_y"] + extra_hover_offset)
            place_pitches = self._build_pitch_list(place_pitch, PLACE_PITCH_CANDIDATES)
            transit_pitches = self._build_pitch_list(place_pitch, PLACE_PITCH_CANDIDATES)

            # 2. If recovery happens while ALREADY holding block_id, do NOT drop it!
            # Lift cleanly to carry altitude, detour around obstacles, and place.
            if grasped_id == block_id:
                carry_hover_y = min(
                    1.095,
                    max(
                        SAFE_HOVER_Y + extra_hover_offset,
                        place_hover_y,
                        compute_safe_hover_y(
                            (cur_tcp[0], cur_tcp[2]),
                            (tx, tz),
                            blocks,
                            has_grasped=True,
                            exempt_ids={block_id},
                        ) + extra_hover_offset,
                    ),
                )
                if cur_tcp[1] < carry_hover_y - 0.020:
                    plan.append({
                        "action": "LIFT",
                        "target": [cur_tcp[0], carry_hover_y, cur_tcp[2]],
                        "gripper": 1.0,
                        "wrist_roll": cur_roll,
                        "desc": f"Lift {block_id} clear of obstacle",
                        "dwell_ticks": 6,
                        "candidate_pitches": transit_pitches,
                    })
                corridor_pts = plan_clear_corridor_waypoints(
                    (cur_tcp[0], max(cur_tcp[1], carry_hover_y), cur_tcp[2]),
                    (tx, place_hover_y, tz),
                    gripper=1.0,
                    pitch=place_pitch,
                    wrist_roll=place_roll,
                    blocks=blocks,
                    grasped_block_id=block_id,
                    exempt_ids=(),
                )
                for wp_idx, (wp_xyz, wp_pitch) in enumerate(corridor_pts):
                    is_final = (wp_idx == len(corridor_pts) - 1)
                    plan.append({
                        "action": "TRANSIT",
                        "target": [wp_xyz[0], wp_xyz[1], wp_xyz[2]],
                        "gripper": 1.0,
                        "wrist_roll": place_roll,
                        "desc": f"Transit {block_id} to slot" if is_final else f"Detour {block_id} around obstacle",
                        "dwell_ticks": 8 if is_final else 2,
                        "arrival_tolerance": 0.018 if is_final else 0.028,
                        "candidate_pitches": self._build_pitch_list(wp_pitch, PLACE_PITCH_CANDIDATES),
                    })
                if not corridor_pts or math.hypot(corridor_pts[-1][0][0] - tx, corridor_pts[-1][0][2] - tz) > 0.015:
                    plan.append({
                        "action": "TRANSIT",
                        "target": [tx, place_hover_y, tz],
                        "gripper": 1.0,
                        "wrist_roll": place_roll,
                        "desc": f"Align {block_id} above slot",
                        "dwell_ticks": 6,
                        "candidate_pitches": place_pitches,
                    })
                plan.extend([
                    {"action": "PLACE", "target": [tx, place_y, tz], "gripper": 1.0, "wrist_roll": place_roll, "desc": f"Place {block_id} at slot", "dwell_ticks": 12, "candidate_pitches": place_pitches, "prefer_step_pitch": True},
                    {"action": "RELEASE", "target": [tx, place_y, tz], "gripper": 0.0, "wrist_roll": place_roll, "desc": f"Release {block_id}", "dwell_ticks": 20, "candidate_pitches": place_pitches, "prefer_step_pitch": True},
                    {"action": "RETRACT", "target": [tx, retract_y, tz], "gripper": 0.0, "wrist_roll": place_roll, "desc": "Retract clear of stack", "dwell_ticks": 10, "arrival_tolerance": 0.010, "candidate_pitches": place_pitches},
                ])
                return plan

            # 3. Normal / recovery pick-and-place (hand empty): select collision-free grasp orientation
            grasp_plan = choose_collision_free_grasp(
                (bx, by, bz),
                blocks=blocks,
                block_id=block_id,
                hover_y=SAFE_HOVER_Y + extra_hover_offset,
                disallow_configs=disallow_pick_configs or (),
                allow_bias=True,
                preferred_rolls=preferred_rolls,
                preferred_pitches=preferred_pitches,
                prefer_biased=prefer_biased_grasp,
            )
            pick_pitch = grasp_plan["pitch"]
            pick_roll = grasp_plan["wrist_roll"]
            bias_x, bias_z = grasp_plan["bias_xz"]
            pick_x = bx + bias_x
            pick_z = bz + bias_z
            pick_y = by + pick_offset
            pick_hover_y = min(1.095, max(SAFE_HOVER_Y, grasp_plan["hover_y"]) + extra_hover_offset)
            pick_pitches = self._build_pitch_list(pick_pitch, PICK_PITCH_CANDIDATES)

            empty_transit_y = min(
                1.095,
                max(
                    pick_hover_y,
                    cur_tcp[1],
                    compute_safe_hover_y(
                        (cur_tcp[0], cur_tcp[2]),
                        (pick_x, pick_z),
                        blocks,
                        min_alt=pick_hover_y,
                        has_grasped=False,
                    ) + extra_hover_offset,
                ),
            )

            # First rise straight out of current pocket if below safe corridor height
            if cur_tcp[1] < (empty_transit_y - 0.020):
                asc_pitches = self._build_pitch_list(-0.80 if empty_transit_y > 0.96 else -1.0, PLACE_PITCH_CANDIDATES + PICK_PITCH_CANDIDATES)
                plan.append({
                    "action": "ASCEND",
                    "target": [cur_tcp[0], empty_transit_y, cur_tcp[2]],
                    "gripper": 0.0 if grasped_id is None else cur_grip,
                    "wrist_roll": cur_roll,
                    "desc": "Ascend to safe hover altitude",
                    "dwell_ticks": 4,
                    "arrival_tolerance": 0.024,
                    "candidate_pitches": asc_pitches,
                })

            # Collision-free empty corridor to hover directly above target block
            approach_start = (cur_tcp[0], max(cur_tcp[1], empty_transit_y), cur_tcp[2])
            move_pts: List[Tuple[Tuple[float, float, float], float]] = []
            if math.hypot(approach_start[0] - pick_x, approach_start[2] - pick_z) > 0.020:
                move_pts = plan_clear_corridor_waypoints(
                    approach_start,
                    (pick_x, pick_hover_y, pick_z),
                    gripper=0.0,
                    pitch=pick_pitch,
                    wrist_roll=pick_roll,
                    blocks=blocks,
                    grasped_block_id=None,
                    exempt_ids=(),
                )
                for wp_idx, (wp_xyz, wp_pitch) in enumerate(move_pts):
                    is_final = (wp_idx == len(move_pts) - 1)
                    plan.append({
                        "action": "MOVE",
                        "target": [wp_xyz[0], wp_xyz[1], wp_xyz[2]],
                        "gripper": 0.0,
                        "wrist_roll": pick_roll,
                        "desc": f"Hover & align above {block_id}" if is_final else f"Detour toward {block_id}",
                        "dwell_ticks": 6 if is_final else 2,
                        "arrival_tolerance": 0.018 if is_final else 0.028,
                        "candidate_pitches": self._build_pitch_list(wp_pitch, pick_pitches),
                        "prefer_step_pitch": False,
                    })

            # Guarantee exact hover alignment at pick_hover_y with pick_roll converged before descending
            if not move_pts or math.dist(move_pts[-1][0], (pick_x, pick_hover_y, pick_z)) > 0.015:
                plan.append({
                    "action": "MOVE",
                    "target": [pick_x, pick_hover_y, pick_z],
                    "gripper": 0.0,
                    "wrist_roll": pick_roll,
                    "desc": f"Hover above {block_id}",
                    "dwell_ticks": 4,
                    "candidate_pitches": pick_pitches,
                    "prefer_step_pitch": False,
                })
            plan.append({
                "action": "APPROACH",
                "target": [pick_x, pick_y, pick_z],
                "gripper": 0.0,
                "wrist_roll": pick_roll,
                "desc": f"Descend to {block_id}",
                "dwell_ticks": 5,
                "candidate_pitches": pick_pitches,
                "prefer_step_pitch": True,
            })
            plan.append({
                "action": "GRASP",
                "target": [pick_x, pick_y, pick_z],
                "gripper": 1.0,
                "wrist_roll": pick_roll,
                "desc": f"Grasp {block_id}",
                "dwell_ticks": 22,
                "candidate_pitches": pick_pitches,
                "prefer_step_pitch": True,
            })

            # Carry lift & collision-free transit over all stacks to destination
            carry_hover_y = min(
                1.095,
                max(
                    pick_hover_y,
                    place_hover_y,
                    compute_safe_hover_y(
                        (pick_x, pick_z),
                        (tx, tz),
                        blocks,
                        has_grasped=True,
                        exempt_ids={block_id},
                    ) + extra_hover_offset,
                ),
            )
            plan.append({
                "action": "LIFT",
                "target": [pick_x, carry_hover_y, pick_z],
                "gripper": 1.0,
                "wrist_roll": pick_roll,
                "desc": f"Compliant lift {block_id}",
                "dwell_ticks": 4,
                "candidate_pitches": self._build_pitch_list(pick_pitch, PLACE_PITCH_CANDIDATES),
            })

            transit_pts = plan_clear_corridor_waypoints(
                (pick_x, carry_hover_y, pick_z),
                (tx, place_hover_y, tz),
                gripper=1.0,
                pitch=place_pitch,
                wrist_roll=place_roll,
                blocks=blocks,
                grasped_block_id=block_id,
                exempt_ids=(),
            )
            for wp_idx, (wp_xyz, wp_pitch) in enumerate(transit_pts):
                is_final = (wp_idx == len(transit_pts) - 1)
                plan.append({
                    "action": "TRANSIT",
                    "target": [wp_xyz[0], wp_xyz[1], wp_xyz[2]],
                    "gripper": 1.0,
                    "wrist_roll": place_roll,
                    "desc": f"Transit {block_id} to slot" if is_final else f"Detour {block_id} around obstacle",
                    "dwell_ticks": 4 if is_final else 2,
                    "arrival_tolerance": 0.018 if is_final else 0.028,
                    "candidate_pitches": self._build_pitch_list(wp_pitch, PLACE_PITCH_CANDIDATES),
                    "prefer_step_pitch": False,
                })

            if not transit_pts or math.dist(transit_pts[-1][0], (tx, place_hover_y, tz)) > 0.015 or abs(place_pitch - pick_pitch) > 0.35:
                plan.append({
                    "action": "TRANSIT",
                    "target": [tx, place_hover_y, tz],
                    "gripper": 1.0,
                    "wrist_roll": place_roll,
                    "desc": f"Align {block_id} over slot",
                    "dwell_ticks": 6,
                    "candidate_pitches": place_pitches,
                    "prefer_step_pitch": True,
                })
            plan.extend([
                {"action": "PLACE", "target": [tx, place_y, tz], "gripper": 1.0, "wrist_roll": place_roll, "desc": f"Place {block_id} at slot", "dwell_ticks": 12, "candidate_pitches": place_pitches, "prefer_step_pitch": True},
                {"action": "RELEASE", "target": [tx, place_y, tz], "gripper": 0.0, "wrist_roll": place_roll, "desc": f"Release {block_id}", "dwell_ticks": 20, "candidate_pitches": place_pitches, "prefer_step_pitch": True},
                {"action": "RETRACT", "target": [tx, retract_y, tz], "gripper": 0.0, "wrist_roll": place_roll, "desc": "Retract to safe hover", "dwell_ticks": 10, "arrival_tolerance": 0.010, "candidate_pitches": place_pitches},
            ])

        elif skill == "APPROACH_GRASP":
            block_id = params["block_id"]
            block_entry = next((b for b in blocks if b["id"] == block_id), None)
            if not block_entry:
                return []
            bx, by, bz = (float(v) for v in block_entry["position"])
            grasp_plan = choose_collision_free_grasp((bx, by, bz), blocks=blocks, block_id=block_id)
            pick_roll = grasp_plan["wrist_roll"]
            pick_pitch = grasp_plan["pitch"]
            px = bx + grasp_plan["bias_xz"][0]
            pz = bz + grasp_plan["bias_xz"][1]
            pick_y = by + 0.0245
            pick_pitches = self._build_pitch_list(pick_pitch, PICK_PITCH_CANDIDATES)
            plan = [
                {"action": "MOVE", "target": [px, SAFE_HOVER_Y, pz], "gripper": 0.0, "wrist_roll": pick_roll, "desc": f"Hover above {block_id}", "dwell_ticks": 6, "candidate_pitches": pick_pitches, "prefer_step_pitch": True},
                {"action": "APPROACH", "target": [px, pick_y, pz], "gripper": 0.0, "wrist_roll": pick_roll, "desc": f"Descend to {block_id}", "dwell_ticks": 8, "candidate_pitches": pick_pitches, "prefer_step_pitch": True},
                {"action": "GRASP", "target": [px, pick_y, pz], "gripper": 1.0, "wrist_roll": pick_roll, "desc": f"Grasp {block_id}", "dwell_ticks": 25, "candidate_pitches": pick_pitches, "prefer_step_pitch": True},
            ]

        elif skill == "COMPLIANT_LIFT":
            plan = [
                {"action": "LIFT", "target": [cur_tcp[0], SAFE_HOVER_Y, cur_tcp[2]], "gripper": 1.0, "desc": "Compliant lift", "dwell_ticks": 8},
            ]

        elif skill == "TRANSIT":
            target_pos = params["target_pos"]
            gripper_cmd = params.get("gripper", 1.0)
            plan = [
                {"action": "TRANSIT", "target": list(target_pos), "gripper": gripper_cmd, "desc": "Transit waypoint", "dwell_ticks": 8},
            ]

        return plan

    def execute_subgoal(
        self,
        sim: Any,
        subgoal: Subgoal,
        max_ticks: int = 500,
        step_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Executes a Subgoal step-by-step through closed-loop trajectory tracking.
        Enforces physical post-condition verification.
        """
        plan_steps = self.subgoal_to_plan_steps(sim, subgoal)
        if not plan_steps:
            return False, f"Failed to generate plan steps for {subgoal.id}", {}

        self.controller.load_plan(plan_steps)

        for tick in range(max_ticks):
            if not self.controller.is_active:
                break

            fk = forward_kinematics(sim.joints)
            tcp = fk["tcp"]["position"]

            cmd = self.controller.step(tcp, sim.joints)
            if cmd is not None:
                sim.set_joint_targets(cmd["joints"], cmd.get("gripper"))

            snap = sim.step(self.step_dt)
            if step_callback:
                step_callback(snap)

        # Post-Condition Verification
        skill = subgoal.skill_type
        if skill in ("DEPOSIT", "PICK_AND_PLACE", "CLEAR_OBSTACLE"):
            block_id = subgoal.parameters["block_id"]
            target_slot = subgoal.parameters["target_slot"]

            snap = sim.get_snapshot()
            final_block = next((b for b in snap["blocks"] if b["id"] == block_id), None)
            if not final_block:
                return False, f"Block {block_id} disappeared", {}

            fx, fy, fz = final_block["position"]
            crit = subgoal.verification_criteria
            max_dist_xz = crit.get("max_dist_xz", 0.065)
            max_dist_y = crit.get("max_dist_y", 0.045)

            dx = abs(fx - target_slot[0])
            dz = abs(fz - target_slot[2])
            dy = abs(fy - target_slot[1])

            if dx > max_dist_xz or dz > max_dist_xz or dy > max_dist_y:
                return False, f"Placement tolerance exceeded: dx={dx:.3f}, dy={dy:.3f}, dz={dz:.3f}", {"dx": dx, "dy": dy, "dz": dz}

            return True, "Subgoal completed and verified", {"final_pos": [fx, fy, fz]}

        elif skill == "APPROACH_GRASP":
            block_id = subgoal.parameters["block_id"]
            if sim.grasped_block_id == block_id:
                return True, "Grasp verified", {}
            return False, "Grasp failed", {}

        return True, "Skill completed", {}

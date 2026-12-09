"""
vla/closed_loop_recovery.py

Closed-Loop Recursive Self-Healing Orchestrator for AERO.
Integrates H-JEPA Level 1 real-time discrepancy monitoring (60 Hz)
with dynamic Subgoal DAG repair to guarantee task completion under physical disturbances.

Features:
- Real-time latent prediction residual tracking: Delta_z(t) = ||hat{z}_t - z_t||_2.
- Anomaly / slip / disturbance detection before hardware fault or catastrophic failure.
- Autonomous recovery synthesis: re-perceives physical positions, creates recovery nodes,
  and splices them into the active Subgoal DAG without human intervention.
- Zero-cheat execution: all recovery maneuvers use genuine 6-DOF kinematics and MuJoCo contacts.
"""

import math
import copy
from typing import Dict, List, Tuple, Optional, Any, Callable
import numpy as np

from simulation.constants import FIXED_DT, TABLE_TOP_Y, CUBE_SIZE, CUBE_HALF, SAFE_HOVER_Y
from vla.predictive_world_model import (
    HierarchicalJEPA,
    extract_state_vector_6dof,
    extract_action_vector_7d,
)
from vla.recursive_dag_planner import RecursiveDAGPlanner, Subgoal
from vla.primitive_skills import PrimitiveSkillExecutor
from vla.latent_action_scorer import LatentActionScorer
from vla.motion_clearance import (
    choose_collision_free_grasp,
    diagnose_runtime_stall,
    find_accessible_cluster_blocker,
    find_free_staging_slot,
)


class ClosedLoopRecoveryOrchestrator:
    """
    Autonomous Execution Engine with real-time H-JEPA predictive monitoring
    and recursive self-healing capability.
    """

    def __init__(
        self,
        jepa_checkpoint: str = "models/hjepa_6dof_world_model.npz",
        residual_anomaly_threshold: float = 4.5,
    ):
        self.planner = RecursiveDAGPlanner()
        self.executor = PrimitiveSkillExecutor()
        self.scorer = LatentActionScorer(checkpoint_path=jepa_checkpoint)
        self.anomaly_threshold = residual_anomaly_threshold

        self.latent_residuals: List[float] = []
        self.anomaly_events: List[Dict[str, Any]] = []
        self.subgoal_history: List[Dict[str, Any]] = []

        # Tick-by-tick state for asynchronous simulation server
        self.is_task_active: bool = False
        self.active_subgoal: Optional[Subgoal] = None
        self.prev_snap: Optional[Dict[str, Any]] = None
        self.tick_counter: int = 0
        self.task_success: bool = False
        self.task_message: str = ""

        # Runtime stall & escalation tracking
        self.stall_ticks: int = 0
        self.last_tcp_pos: Optional[Tuple[float, float, float]] = None
        self.last_joints: Optional[Dict[str, float]] = None
        self.last_wp_idx: int = -1
        self.wp_ticks: int = 0
        self.subgoal_active_ticks: int = 0
        self.mid_recovery_count: int = 0
        self.max_mid_recoveries_per_task: int = 24
        self.disallowed_pick_configs: Dict[str, List[Tuple[float, float]]] = {}
        self.disallowed_place_configs: Dict[str, List[Tuple[float, float]]] = {}
        self.attempted_blockers_per_subgoal: Dict[str, set] = {}
        self.hover_boost_per_subgoal: Dict[str, float] = {}
        self.replan_count_per_subgoal: Dict[str, int] = {}
        self.failed_source_blocks: set = set()
        self._step_recovery_event: Optional[str] = None

    def _reset_recovery_state(self) -> None:
        self.stall_ticks = 0
        self.last_tcp_pos = None
        self.last_joints = None
        self.last_wp_idx = -1
        self.wp_ticks = 0
        self.subgoal_active_ticks = 0
        self.mid_recovery_count = 0
        self.disallowed_pick_configs.clear()
        self.disallowed_place_configs.clear()
        self.attempted_blockers_per_subgoal.clear()
        self.hover_boost_per_subgoal.clear()
        self.replan_count_per_subgoal.clear()
        self.failed_source_blocks.clear()
        self._step_recovery_event = None

    @staticmethod
    def _get_subgoal_target_slot(subgoal: Subgoal) -> Optional[List[float]]:
        params = subgoal.parameters or {}
        return params.get("target_slot") or params.get("staging_slot")

    def _verify_subgoal_completion(self, sim: Any, subgoal: Subgoal, snap: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        curr_snap = snap if snap is not None else sim.get_snapshot()
        skill = subgoal.skill_type
        if skill not in ("DEPOSIT", "PICK_AND_PLACE", "CLEAR_OBSTACLE"):
            return True, ""

        block_id = subgoal.parameters["block_id"]
        target_slot = self._get_subgoal_target_slot(subgoal)
        if not target_slot:
            return True, ""

        final_block = next((b for b in curr_snap["blocks"] if b["id"] == block_id), None)
        if not final_block:
            return False, f"Block {block_id} missing"
        if final_block.get("is_grasped", False):
            return False, f"Block {block_id} still held in gripper at end of trajectory"

        fx, fy, fz = final_block["position"]
        dx = abs(fx - target_slot[0])
        dz = abs(fz - target_slot[2])
        dy = abs(fy - target_slot[1])
        if dx < 0.065 and dz < 0.065 and dy < 0.045:
            return True, ""
        return False, f"Slot tolerance exceeded (dx={dx:.3f}, dz={dz:.3f}, dy={dy:.3f})"

    def _compile_subgoal_plan(self, sim: Any, sg: Subgoal) -> List[Dict[str, Any]]:
        block_id = sg.parameters.get("block_id")
        dis_pick = self.disallowed_pick_configs.get(block_id, []) if block_id else []
        dis_place = self.disallowed_place_configs.get(sg.id, [])
        hover_boost = self.hover_boost_per_subgoal.get(sg.id, 0.0)
        return self.executor.subgoal_to_plan_steps(
            sim,
            sg,
            disallow_pick_configs=dis_pick,
            disallow_place_configs=dis_place,
            extra_hover_offset=hover_boost,
        )

    def _is_color_locked(self, block_id: str) -> bool:
        inst = (self.planner.root_instruction or "").lower()
        color_map = {
            "block_magenta": ("magenta", "red"),
            "block_cyan": ("cyan", "blue"),
            "block_yellow": ("yellow",),
            "block_emerald": ("emerald", "green"),
            "block_orange": ("orange",),
            "block_purple": ("purple",),
            "block_pink": ("pink",),
        }
        return any(tok in inst for tok in color_map.get(block_id, ()))

    def _update_stall_counters(self, sim: Any, curr_snap: Dict[str, Any]) -> bool:
        """Updates tick-level stall counters and returns True when active motion has stalled."""
        ctrl = self.executor.controller
        if not ctrl.is_active:
            self.stall_ticks = 0
            self.wp_ticks = 0
            return False

        cur_tcp = tuple(float(v) for v in curr_snap["tcp"]["position"])
        cur_joints = {k: float(v) for k, v in sim.joints.items()}
        cur_idx = getattr(ctrl, "step_idx", -1)
        current_plan = getattr(ctrl, "current_plan", [])

        dwell = 10
        if 0 <= cur_idx < len(current_plan):
            dwell = current_plan[cur_idx].get("dwell_ticks", 10)

        if cur_idx != self.last_wp_idx:
            self.last_wp_idx = cur_idx
            self.wp_ticks = 0
        else:
            self.wp_ticks += 1

        if self.last_tcp_pos is not None and self.last_joints is not None:
            dist_moved = math.dist(cur_tcp, self.last_tcp_pos)
            roll_delta = abs(cur_joints.get("wristRoll", 0.0) - self.last_joints.get("wristRoll", 0.0))
            grip_delta = abs(cur_joints.get("gripper", 0.0) - self.last_joints.get("gripper", 0.0))
            target_pos = getattr(ctrl, "target_pos", None)
            dist_to_target = math.dist(cur_tcp, target_pos) if target_pos else 0.0

            # Ignore intentional in-place wristRoll alignment or gripper open/close strokes
            if roll_delta > 0.008 or grip_delta > 0.012:
                self.stall_ticks = max(0, self.stall_ticks - 1)
            elif dist_to_target > 0.015 and dist_moved < 0.0006:
                self.stall_ticks += 1
            elif self.wp_ticks > dwell + 45 and dist_moved < 0.0006:
                self.stall_ticks += 1
            else:
                self.stall_ticks = max(0, self.stall_ticks - 2)

        self.last_tcp_pos = cur_tcp
        self.last_joints = cur_joints
        self.subgoal_active_ticks += 1

        return (
            self.stall_ticks >= 32
            or self.wp_ticks > (dwell + 70)
            or self.subgoal_active_ticks >= 360
        )

    def _reset_step_stall_window(self) -> None:
        self.stall_ticks = 0
        self.wp_ticks = 0
        self.last_wp_idx = -1
        self.subgoal_active_ticks = 0

    def _attempt_mid_task_recovery(self, sim: Any, active_sg: Subgoal) -> Tuple[bool, bool, str]:
        """
        Multi-option runtime recovery when the arm stalls physically mid-trajectory.
        Returns (recovered, switched_active_subgoal, reason_message).
          - recovered=True, switched_active_subgoal=False: active_sg replanned cleanly with new plan loaded.
          - recovered=True, switched_active_subgoal=True: spliced prerequisite CLEAR_OBSTACLE or swapped subgoal; self.active_subgoal updated & loaded.
          - recovered=False: escalation exhausted; caller should fail gracefully.
        """
        if self.mid_recovery_count >= self.max_mid_recoveries_per_task:
            return False, False, "Mid-task recovery limit reached"

        self.mid_recovery_count += 1
        self._reset_step_stall_window()

        diag = diagnose_runtime_stall(sim)
        curr_snap = sim.get_snapshot()
        blocks = curr_snap["blocks"]
        grasped_id = diag.get("grasped_block_id")
        blocker_id = diag.get("blocker_id")
        part_name = diag.get("part_name") or "link"
        block_id = active_sg.parameters.get("block_id")
        target_slot = self._get_subgoal_target_slot(active_sg)

        ctrl = self.executor.controller
        cur_idx = getattr(ctrl, "step_idx", -1)
        cur_plan = getattr(ctrl, "current_plan", [])
        if 0 <= cur_idx < len(cur_plan):
            wp = cur_plan[cur_idx]
            wp_pitch = wp.get("pitch")
            wp_roll = wp.get("wrist_roll", sim.joints.get("wristRoll", 0.0))
            if wp_pitch is not None:
                cfg_key = (round(float(wp_pitch), 2), round(float(wp_roll), 2))
                if grasped_id == block_id or "Place" in wp.get("desc", "") or "Release" in wp.get("desc", ""):
                    self.disallowed_place_configs.setdefault(active_sg.id, [])
                    if cfg_key not in self.disallowed_place_configs[active_sg.id]:
                        self.disallowed_place_configs[active_sg.id].append(cfg_key)
                elif block_id:
                    self.disallowed_pick_configs.setdefault(block_id, [])
                    if cfg_key not in self.disallowed_pick_configs[block_id]:
                        self.disallowed_pick_configs[block_id].append(cfg_key)

        replans = self.replan_count_per_subgoal.get(active_sg.id, 0)
        attempted = self.attempted_blockers_per_subgoal.setdefault(active_sg.id, set())

        # Step A: First try alternate grasp/place orientation + elevated hover detour (up to 2 quick replans)
        self.hover_boost_per_subgoal[active_sg.id] = min(0.14, self.hover_boost_per_subgoal.get(active_sg.id, 0.0) + 0.04)
        if replans < 2 and (blocker_id is None or blocker_id == block_id or replans == 0):
            plan_steps = self._compile_subgoal_plan(sim, active_sg)
            if plan_steps:
                self.replan_count_per_subgoal[active_sg.id] = replans + 1
                self.executor.controller.load_plan(plan_steps)
                reason = (
                    f"Replanned {active_sg.id} ({part_name} blocked by {blocker_id or 'corridor'}) "
                    f"with alternate orientation & +{self.hover_boost_per_subgoal[active_sg.id]*100:.0f}cm hover"
                )
                self.anomaly_events.append({"type": "MID_TASK_REPLAN", "subgoal": active_sg.id, "reason": reason})
                return True, False, reason

        # Step B1: Currently holding `block_id`, but transit or placement is physically blocked -> park held cube on free staging first!
        if grasped_id is not None and grasped_id == block_id and blocker_id and blocker_id != block_id:
            if blocker_id not in attempted and len(attempted) < 3:
                attempted.add(blocker_id)
                excluded = [tuple(target_slot)] if target_slot else []
                park_slot = find_free_staging_slot(
                    blocks,
                    excluded_slots=excluded,
                    avoid_xz=(diag["tcp"][0], diag["tcp"][2]),
                )
                park_id = f"park_held_{block_id}_{self.mid_recovery_count}"
                park_sg = Subgoal(
                    id=park_id,
                    parent_id=None,
                    level=active_sg.level,
                    skill_type="CLEAR_OBSTACLE",
                    required_objects=[block_id],
                    parameters={"block_id": block_id, "staging_slot": list(park_slot)},
                    preconditions={"block_present": True},
                    desired_effects={"obstacle_cleared": True},
                    dependencies=[],
                    description=f"Temporarily stage held {block_id} to clear obstructing {blocker_id}",
                )
                clear_slot = find_free_staging_slot(
                    blocks,
                    excluded_slots=excluded + [park_slot],
                    avoid_xz=(target_slot[0], target_slot[2]) if target_slot else None,
                )
                clear_id = f"mid_clear_{blocker_id}_{self.mid_recovery_count}"
                clear_sg = Subgoal(
                    id=clear_id,
                    parent_id=None,
                    level=active_sg.level,
                    skill_type="CLEAR_OBSTACLE",
                    required_objects=[blocker_id],
                    parameters={"block_id": blocker_id, "staging_slot": list(clear_slot)},
                    preconditions={"block_present": True},
                    desired_effects={"obstacle_cleared": True},
                    dependencies=[park_id],
                    description=f"Clear obstructing {blocker_id} from target corridor before resuming {active_sg.id}",
                )
                self.planner.splice_recovery_subgoal(active_sg.id, park_sg)
                self.planner.splice_recovery_subgoal(active_sg.id, clear_sg)
                self.active_subgoal = park_sg
                self.planner.mark_active(park_sg.id)
                plan_steps = self._compile_subgoal_plan(sim, park_sg)
                if plan_steps:
                    self.executor.controller.load_plan(plan_steps)
                    reason = f"Parking held {block_id} to clear {blocker_id} obstructing placement"
                    self.anomaly_events.append({"type": "MID_TASK_PARK_AND_CLEAR", "subgoal": clear_id, "reason": reason})
                    return True, True, reason

        # Step B2: If ungrasped target `block_id` can be swapped with an unobstructed later sibling (frees tight clusters with zero extra moves)
        if grasped_id is None and block_id and active_sg.skill_type == "DEPOSIT" and not self._is_color_locked(block_id):
            best_swap_sg: Optional[Subgoal] = None
            best_swap_margin = -1.0
            for cand_sg in self.planner.subgoals.values():
                if cand_sg.id == active_sg.id or cand_sg.status != "PENDING" or cand_sg.skill_type != "DEPOSIT":
                    continue
                cand_bid = cand_sg.parameters.get("block_id")
                if not cand_bid or cand_bid == block_id or cand_bid in self.failed_source_blocks or self._is_color_locked(cand_bid):
                    continue
                if cand_sg.dependencies and active_sg.id in cand_sg.dependencies:
                    # Prefer independent or higher/sibling blocks not forced to wait on active_sg unless swapping keeps DAG valid
                    pass
                cand_blk = next((b for b in blocks if b["id"] == cand_bid and not b.get("is_grasped")), None)
                if cand_blk is None:
                    continue
                chk = choose_collision_free_grasp(tuple(cand_blk["position"]), blocks, cand_bid, allow_bias=True)
                if chk["ok"] and chk["clearance"] > best_swap_margin:
                    best_swap_margin = chk["clearance"]
                    best_swap_sg = cand_sg

            if best_swap_sg is not None:
                alt_bid = best_swap_sg.parameters["block_id"]
                active_sg.parameters["block_id"] = alt_bid
                active_sg.required_objects = [alt_bid]
                active_sg.description = active_sg.description.replace(block_id, alt_bid)
                best_swap_sg.parameters["block_id"] = block_id
                best_swap_sg.required_objects = [block_id]
                best_swap_sg.description = best_swap_sg.description.replace(alt_bid, block_id)
                self.replan_count_per_subgoal[active_sg.id] = 0
                plan_steps = self._compile_subgoal_plan(sim, active_sg)
                if plan_steps:
                    self.executor.controller.load_plan(plan_steps)
                    reason = f"Swapped constrained {block_id} with unobstructed {alt_bid} (clearance={best_swap_margin*1000:.1f}mm)"
                    self.anomaly_events.append({"type": "MID_TASK_SOURCE_SWAP", "subgoal": active_sg.id, "reason": reason})
                    return True, False, reason

        # Step C: Clear a blocking neighbor cube (`CLEAR_OBSTACLE`) via direct blocker or accessible cluster peeling
        if grasped_id is None and block_id:
            chosen_blocker: Optional[str] = None
            chosen_slot: Optional[Tuple[float, float, float]] = None

            if blocker_id and blocker_id != block_id and blocker_id not in attempted:
                b_blk = next((b for b in blocks if b["id"] == blocker_id and not b.get("is_grasped")), None)
                if b_blk is not None:
                    b_grasp = choose_collision_free_grasp(tuple(b_blk["position"]), blocks, blocker_id, allow_bias=True)
                    if b_grasp["ok"]:
                        chosen_blocker = blocker_id
                        chosen_slot = find_free_staging_slot(
                            blocks,
                            excluded_slots=[tuple(target_slot)] if target_slot else [],
                            avoid_xz=(b_blk["position"][0], b_blk["position"][2]),
                        )

            if chosen_blocker is None:
                peel = find_accessible_cluster_blocker(
                    block_id,
                    blocks,
                    attempted_blockers=attempted | {block_id},
                    excluded_slots=[tuple(target_slot)] if target_slot else [],
                )
                if peel is not None:
                    chosen_blocker, chosen_slot = peel

            if chosen_blocker and chosen_slot is not None and len(attempted) < 4:
                attempted.add(chosen_blocker)
                clear_id = f"mid_clear_{chosen_blocker}_{self.mid_recovery_count}"
                clear_sg = Subgoal(
                    id=clear_id,
                    parent_id=None,
                    level=active_sg.level,
                    skill_type="CLEAR_OBSTACLE",
                    required_objects=[chosen_blocker],
                    parameters={
                        "block_id": chosen_blocker,
                        "staging_slot": list(chosen_slot),
                    },
                    preconditions={"block_present": True, "gripper_free": True},
                    desired_effects={"obstacle_cleared": True},
                    dependencies=[],
                    description=f"Clear obstructing neighbor {chosen_blocker} to free {block_id}",
                )
                self.planner.splice_recovery_subgoal(active_sg.id, clear_sg)
                # Keep DAG consistency: if an unstarted later DEPOSIT uses chosen_blocker, ensure it runs after clear_sg
                for sg in self.planner.subgoals.values():
                    if sg.id != active_sg.id and sg.status == "PENDING" and sg.parameters.get("block_id") == chosen_blocker:
                        if clear_sg.id not in sg.dependencies:
                            sg.dependencies.append(clear_sg.id)
                self.active_subgoal = clear_sg
                self.planner.mark_active(clear_sg.id)
                self.replan_count_per_subgoal[active_sg.id] = 0
                plan_steps = self._compile_subgoal_plan(sim, clear_sg)
                if plan_steps:
                    self.executor.controller.load_plan(plan_steps)
                    reason = f"Spliced CLEAR_OBSTACLE for blocking neighbor {chosen_blocker} before {active_sg.id}"
                    self.anomaly_events.append({"type": "MID_TASK_CLEAR_BLOCKER", "subgoal": clear_id, "reason": reason})
                    return True, True, reason

        # Step D: Last-resort replan with forced boosted hover & cleared disallowed cache for current subgoal
        if replans < 4:
            self.hover_boost_per_subgoal[active_sg.id] = min(0.16, self.hover_boost_per_subgoal.get(active_sg.id, 0.0) + 0.04)
            plan_steps = self._compile_subgoal_plan(sim, active_sg)
            if plan_steps:
                self.replan_count_per_subgoal[active_sg.id] = replans + 1
                self.executor.controller.load_plan(plan_steps)
                reason = f"Retrying {active_sg.id} with boosted transit clearance (+{self.hover_boost_per_subgoal[active_sg.id]*100:.0f}cm)"
                self.anomaly_events.append({"type": "MID_TASK_REPLAN", "subgoal": active_sg.id, "reason": reason})
                return True, False, reason

        return False, False, f"No unobstructed maneuver remains for {active_sg.id} (blocker={blocker_id})"

    def stop_task(self):
        """Immediately halts the active DAG task."""
        self.is_task_active = False
        self.active_subgoal = None
        self._reset_recovery_state()
        self.executor.controller.stop()

    def get_progress(self) -> Dict[str, Any]:
        """Returns progress metadata compatible with UI telemetry."""
        if not self.planner.subgoals:
            return {"is_active": False, "step": 0, "total_steps": 0, "pct": 0, "action": "Idle"}
        total = len(self.planner.subgoals)
        completed = sum(1 for s in self.planner.subgoals.values() if s.status == "COMPLETED")
        active = self.active_subgoal
        cur_step = min(total, completed + (1 if active else 0))
        pct = round((completed / max(1, total)) * 100.0, 1)
        action_desc = active.description if active else ("Completed" if self.task_success else "Idle")
        return {
            "is_active": self.is_task_active,
            "step": cur_step,
            "total_steps": total,
            "pct": pct,
            "action": action_desc,
        }

    def start_task(self, sim: Any, instruction: str) -> bool:
        """
        Initializes an asynchronous tick-by-tick execution of an instruction.
        Returns True if a Subgoal DAG was successfully compiled.
        """
        self.latent_residuals.clear()
        self.anomaly_events.clear()
        self.subgoal_history.clear()
        self.active_subgoal = None
        self.is_task_active = False
        self.task_success = False
        self.task_message = ""
        self.tick_counter = 0
        self._reset_recovery_state()

        snap = sim.get_snapshot()
        subgoals = self.planner.decompose(instruction, snap["blocks"])
        if not subgoals:
            self.task_message = "Failed to compile task into Subgoal DAG"
            return False

        self.prev_snap = snap
        self.is_task_active = True
        return True

    def _splice_post_failure_recovery(self, sim: Any, failed_sg: Subgoal) -> None:
        """Handles post-subgoal verification failure by splicing an adaptive recovery step."""
        if failed_sg.retry_count >= failed_sg.max_retries:
            if blk_id := failed_sg.parameters.get("block_id"):
                self.failed_source_blocks.add(blk_id)
            return
        block_id = failed_sg.parameters.get("block_id")
        if not block_id:
            return
        curr_snap = sim.get_snapshot()
        blocks = curr_snap["blocks"]
        curr_block = next((b for b in blocks if b["id"] == block_id), None)
        if not curr_block:
            return

        self.hover_boost_per_subgoal[failed_sg.id] = min(
            0.14, self.hover_boost_per_subgoal.get(failed_sg.id, 0.0) + 0.04
        )
        rec_params = copy.deepcopy(failed_sg.parameters)
        rec_skill = "CLEAR_OBSTACLE" if failed_sg.skill_type == "CLEAR_OBSTACLE" else "DEPOSIT"
        target_slot = self._get_subgoal_target_slot(failed_sg)
        rec_deps: List[str] = []

        # If target_slot is physically occupied by another cube, clear that cube first
        if target_slot:
            occupant = None
            for b in blocks:
                if b["id"] != block_id and not b.get("is_grasped", False):
                    bx, by, bz = b["position"]
                    if (
                        abs(bx - target_slot[0]) < CUBE_SIZE * 0.72
                        and abs(bz - target_slot[2]) < CUBE_SIZE * 0.72
                        and abs(by - target_slot[1]) < CUBE_SIZE * 0.75
                    ):
                        occupant = b["id"]
                        break
            if occupant is not None:
                clear_slot = find_free_staging_slot(
                    blocks,
                    excluded_slots=[tuple(target_slot)],
                    avoid_xz=(target_slot[0], target_slot[2]),
                )
                if rec_skill == "CLEAR_OBSTACLE":
                    rec_params["staging_slot"] = list(clear_slot)
                else:
                    clr_id = f"clear_occ_{occupant}_{failed_sg.id}_r{failed_sg.retry_count}"
                    clr_sg = Subgoal(
                        id=clr_id,
                        parent_id=None,
                        level=failed_sg.level,
                        skill_type="CLEAR_OBSTACLE",
                        required_objects=[occupant],
                        parameters={"block_id": occupant, "staging_slot": list(clear_slot)},
                        preconditions={"block_present": True},
                        desired_effects={"obstacle_cleared": True},
                        dependencies=[],
                        description=f"Clear occupying {occupant} from slot before retrying {block_id}",
                    )
                    self.planner.splice_recovery_subgoal(failed_sg.id, clr_sg)
                    rec_deps.append(clr_id)

        rec_id = f"recover_{failed_sg.id}_r{failed_sg.retry_count}"
        self.hover_boost_per_subgoal[rec_id] = self.hover_boost_per_subgoal.get(failed_sg.id, 0.04)
        rec_sg = Subgoal(
            id=rec_id,
            parent_id=failed_sg.id,
            level=failed_sg.level,
            skill_type=rec_skill,
            required_objects=[block_id],
            parameters=rec_params,
            preconditions={"block_present": True},
            desired_effects=copy.deepcopy(failed_sg.desired_effects),
            dependencies=rec_deps,
            description=f"Self-healing recovery: re-place {block_id} onto target slot",
        )
        self.planner.splice_recovery_subgoal(failed_sg.id, rec_sg)
        self.anomaly_events.append({"type": "RECOVERY_SPLICED", "subgoal": rec_id})

    def step_task(self, sim: Any) -> Dict[str, Any]:
        """
        Executes one physics tick of the active Subgoal DAG with 60 Hz H-JEPA monitoring.
        Returns a telemetry dictionary containing:
        - 'is_active': bool
        - 'subgoal_desc': str
        - 'residual': float
        - 'is_anomaly': bool
        - 'success': Optional[bool]
        - 'message': str
        - 'recovery_triggered': bool
        - 'recovery_reason': str
        """
        if not self.is_task_active:
            return {
                "is_active": False,
                "subgoal_desc": "Idle",
                "residual": 0.0,
                "is_anomaly": False,
                "recovery_triggered": False,
                "recovery_reason": "",
            }

        self.tick_counter += 1
        recovery_triggered = False
        recovery_reason = ""

        # If no active subgoal or controller finished current subgoal:
        if self.active_subgoal is None or not self.executor.controller.is_active:
            # 1. Verify previous subgoal if exists
            if self.active_subgoal is not None:
                curr_snap = sim.get_snapshot()
                subgoal_success, subgoal_failed_reason = self._verify_subgoal_completion(
                    sim, self.active_subgoal, curr_snap
                )

                if subgoal_success:
                    self.planner.mark_completed(self.active_subgoal.id)
                    self.subgoal_history.append({"id": self.active_subgoal.id, "status": "COMPLETED"})
                    if self.active_subgoal.parent_id and self.active_subgoal.parent_id in self.planner.subgoals:
                        p_sg = self.planner.subgoals[self.active_subgoal.parent_id]
                        if p_sg.status in ("PENDING", "RECOVERING", "FAILED"):
                            self.planner.mark_completed(p_sg.id)
                else:
                    self.planner.mark_failed(self.active_subgoal.id, subgoal_failed_reason)
                    self.subgoal_history.append({"id": self.active_subgoal.id, "status": "FAILED", "reason": subgoal_failed_reason})
                    self._splice_post_failure_recovery(sim, self.active_subgoal)
                    recovery_triggered = True
                    recovery_reason = subgoal_failed_reason

                self.active_subgoal = None
                self._reset_step_stall_window()

            # 2. Check for next ready subgoal
            ready_subgoals = self.planner.get_ready_subgoals()
            if not ready_subgoals:
                has_subgoals = len(self.planner.subgoals) > 0
                all_done = has_subgoals and all(sg.status == "COMPLETED" for sg in self.planner.subgoals.values())
                self.is_task_active = False
                self.task_success = all_done
                self.task_message = "All subgoals completed and verified" if all_done else "Execution stalled (failed subgoals)"
                return {
                    "is_active": False,
                    "subgoal_desc": "Completed" if all_done else "Stalled",
                    "residual": 0.0,
                    "is_anomaly": False,
                    "success": self.task_success,
                    "message": self.task_message,
                    "recovery_triggered": recovery_triggered,
                    "recovery_reason": recovery_reason,
                }

            # 3. Dispatch next ready subgoal
            self.active_subgoal = ready_subgoals[0]
            self.planner.mark_active(self.active_subgoal.id)
            self._reset_step_stall_window()

            snap = sim.get_snapshot()
            plan_steps = self._compile_subgoal_plan(sim, self.active_subgoal)
            if not plan_steps:
                self.planner.mark_failed(self.active_subgoal.id, "Plan compilation failed")
                self._splice_post_failure_recovery(sim, self.active_subgoal)
                self.active_subgoal = None
                return {
                    "is_active": True,
                    "subgoal_desc": "Compiling...",
                    "residual": 0.0,
                    "is_anomaly": False,
                    "recovery_triggered": True,
                    "recovery_reason": "Plan compilation failed; re-planning subgoal",
                }

            self.executor.controller.load_plan(plan_steps)
            self.prev_snap = snap

        curr_snap = sim.get_snapshot()

        # Runtime stall / blockage guard -> multi-option adaptive recovery before failure detector trips
        if self.active_subgoal is not None and self._update_stall_counters(sim, curr_snap):
            ok_rec, _switched, reason = self._attempt_mid_task_recovery(sim, self.active_subgoal)
            recovery_triggered = True
            recovery_reason = reason
            if not ok_rec:
                if blk_id := self.active_subgoal.parameters.get("block_id"):
                    self.failed_source_blocks.add(blk_id)
                self.planner.mark_failed(self.active_subgoal.id, reason)
                self.subgoal_history.append({"id": self.active_subgoal.id, "status": "FAILED", "reason": reason})
                self.executor.controller.stop()
                self.active_subgoal = None
                return {
                    "is_active": True,
                    "subgoal_desc": "Re-evaluating...",
                    "residual": 0.0,
                    "is_anomaly": True,
                    "recovery_triggered": True,
                    "recovery_reason": reason,
                }

        # Step the loaded controller plan
        fk = curr_snap["tcp"]["position"]
        cmd = self.executor.controller.step(tuple(fk), sim.joints)
        if cmd is not None:
            sim.set_joint_targets(cmd["joints"], cmd.get("gripper"))

        # Evaluate Level 1 Latent Residual with H-JEPA
        joints_cmd = cmd["joints"] if cmd else sim.joints
        grip_cmd = cmd.get("gripper", 0.0) if cmd else 0.0
        a_vec = extract_action_vector_7d(joints_cmd, grip_cmd)

        residual = 0.0
        is_anomaly = False
        try:
            if self.prev_snap is not None:
                residual = self.scorer.jepa.evaluate_residual(
                    extract_state_vector_6dof(self.prev_snap),
                    a_vec,
                    extract_state_vector_6dof(curr_snap),
                )
                self.latent_residuals.append(residual)
                if residual > self.anomaly_threshold:
                    is_anomaly = True
                    self.anomaly_events.append({
                        "tick": self.tick_counter,
                        "subgoal_id": self.active_subgoal.id if self.active_subgoal else "",
                        "residual": residual,
                        "type": "LATENT_ANOMALY_SPIKE",
                    })
        except Exception:
            pass

        self.prev_snap = curr_snap

        return {
            "is_active": True,
            "subgoal_desc": self.active_subgoal.description if self.active_subgoal else "Active",
            "residual": float(residual),
            "is_anomaly": is_anomaly,
            "subgoal_id": self.active_subgoal.id if self.active_subgoal else "",
            "recovery_triggered": recovery_triggered,
            "recovery_reason": recovery_reason,
        }

    def run_task(
        self,
        sim: Any,
        instruction: str,
        max_total_ticks: int = 2400,
        perturbation_hook: Optional[Callable[[int, Any], None]] = None,
        telemetry_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Executes a high-level natural language instruction end-to-end with
        recursive DAG dispatch and real-time self-healing.
        """
        self.latent_residuals.clear()
        self.anomaly_events.clear()
        self.subgoal_history.clear()
        self._reset_recovery_state()

        # Step 1: Initial Perception & Recursive DAG Compilation
        snap = sim.get_snapshot()
        subgoals = self.planner.decompose(instruction, snap["blocks"])
        if not subgoals:
            return {"success": False, "message": "Failed to compile task into Subgoal DAG"}

        prev_snap = snap
        total_ticks = 0

        # Step 2: Recursive Execution Loop
        while total_ticks < max_total_ticks:
            ready_subgoals = self.planner.get_ready_subgoals()
            if not ready_subgoals:
                has_subgoals = len(self.planner.subgoals) > 0
                all_done = has_subgoals and all(sg.status == "COMPLETED" for sg in self.planner.subgoals.values())
                if all_done:
                    self.active_subgoal = None
                    return {
                        "success": True,
                        "message": "All subgoals completed and physically verified",
                        "total_ticks": total_ticks,
                        "anomalies_healed": len(self.anomaly_events),
                        "max_residual": max(self.latent_residuals) if self.latent_residuals else 0.0,
                    }
                else:
                    failed_sgs = [sg for sg in self.planner.subgoals.values() if sg.status == "FAILED"]
                    msg = f"Execution stalled with {len(failed_sgs)} failed subgoals" if has_subgoals else "No subgoals generated (insufficient blocks or invalid request)"
                    self.active_subgoal = None
                    return {
                        "success": False,
                        "message": msg,
                        "total_ticks": total_ticks,
                        "anomalies_healed": len(self.anomaly_events),
                    }

            # Dispatch next ready subgoal
            active_sg = ready_subgoals[0]
            self.active_subgoal = active_sg
            self.planner.mark_active(active_sg.id)
            self._reset_step_stall_window()

            # Pre-validate in latent space via H-JEPA Level 2
            _is_feasible, _conf = self.scorer.evaluate_subgoal_feasibility(prev_snap, active_sg)

            # Compile collision-free trajectory plan steps
            plan_steps = self._compile_subgoal_plan(sim, active_sg)
            if not plan_steps:
                self.planner.mark_failed(active_sg.id, "Plan compilation failed")
                self._splice_post_failure_recovery(sim, active_sg)
                continue

            self.executor.controller.load_plan(plan_steps)

            # Step-by-step execution with 60 Hz H-JEPA & stall monitoring
            subgoal_failed_reason = ""
            curr_snap = prev_snap

            while self.executor.controller.is_active and total_ticks < max_total_ticks:
                total_ticks += 1

                if perturbation_hook:
                    perturbation_hook(total_ticks, sim)

                fk = sim.get_snapshot()["tcp"]["position"]
                cmd = self.executor.controller.step(tuple(fk), sim.joints)
                if cmd is not None:
                    sim.set_joint_targets(cmd["joints"], cmd.get("gripper"))

                curr_snap = sim.step(FIXED_DT)

                if self._update_stall_counters(sim, curr_snap):
                    ok_rec, switched, reason = self._attempt_mid_task_recovery(sim, active_sg)
                    if not ok_rec:
                        subgoal_failed_reason = reason
                        self.executor.controller.stop()
                        break
                    if switched and self.active_subgoal is not None:
                        active_sg = self.active_subgoal

                # Level 1 Latent Residual Evaluation: ||hat{z}_t - z_t||_2
                joints_cmd = cmd["joints"] if cmd else sim.joints
                grip_cmd = cmd.get("gripper", 0.0) if cmd else 0.0
                a_vec = extract_action_vector_7d(joints_cmd, grip_cmd)

                residual = self.scorer.jepa.evaluate_residual(
                    extract_state_vector_6dof(prev_snap),
                    a_vec,
                    extract_state_vector_6dof(curr_snap),
                )
                self.latent_residuals.append(residual)

                if residual > self.anomaly_threshold:
                    self.anomaly_events.append({
                        "tick": total_ticks,
                        "subgoal_id": active_sg.id,
                        "residual": residual,
                        "type": "LATENT_ANOMALY_SPIKE",
                    })

                if telemetry_callback:
                    telemetry_callback({
                        "tick": total_ticks,
                        "subgoal": active_sg.id,
                        "residual": residual,
                        "snapshot": curr_snap,
                    })

                prev_snap = curr_snap

            # Post-Condition Physical Verification
            if subgoal_failed_reason:
                subgoal_success = False
            else:
                subgoal_success, subgoal_failed_reason = self._verify_subgoal_completion(
                    sim, active_sg, curr_snap
                )

            if subgoal_success:
                self.planner.mark_completed(active_sg.id)
                self.subgoal_history.append({"id": active_sg.id, "status": "COMPLETED"})
                if active_sg.parent_id and active_sg.parent_id in self.planner.subgoals:
                    parent_sg = self.planner.subgoals[active_sg.parent_id]
                    if parent_sg.status in ("PENDING", "RECOVERING", "FAILED"):
                        self.planner.mark_completed(parent_sg.id)
            else:
                self.planner.mark_failed(active_sg.id, subgoal_failed_reason)
                self.subgoal_history.append({"id": active_sg.id, "status": "FAILED", "reason": subgoal_failed_reason})
                self._splice_post_failure_recovery(sim, active_sg)

        self.active_subgoal = None
        has_subgoals = len(self.planner.subgoals) > 0
        all_done = has_subgoals and all(sg.status == "COMPLETED" for sg in self.planner.subgoals.values())
        if all_done:
            return {
                "success": True,
                "message": "All subgoals completed and physically verified",
                "total_ticks": total_ticks,
                "anomalies_healed": len(self.anomaly_events),
                "max_residual": max(self.latent_residuals) if self.latent_residuals else 0.0,
            }
        return {
            "success": False,
            "message": f"Execution timed out after {max_total_ticks} ticks",
            "total_ticks": total_ticks,
            "anomalies_healed": len(self.anomaly_events),
        }


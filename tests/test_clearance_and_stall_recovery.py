"""
Tests for collision-aware grasp/place orientation, dynamic stack clearance,
multi-option stall recovery, and clean resignation on impossible traps.
"""

import math
import pytest

from simulation.constants import (
    TABLE_TOP_Y,
    CUBE_HALF,
    CUBE_SIZE,
    STACK_ORIGIN,
    SAFE_STAGING_SLOTS,
    generate_random_block_spawns,
)
from simulation.physics_engine import RobotArmSimulation
from simulation.kinematics import solve_ik
from vla.motion_clearance import choose_collision_free_grasp, find_free_staging_slot
from vla.recursive_dag_planner import RecursiveDAGPlanner, Subgoal
from vla.closed_loop_recovery import ClosedLoopRecoveryOrchestrator
from vla.agents.failure_detector import FailureDetectorAgent


def _set_blocks(sim: RobotArmSimulation, coords_map: dict) -> None:
    sim.reset(randomize=False)
    for bid, pos in coords_map.items():
        if bid in sim.blocks:
            sim.blocks[bid].position = [float(pos[0]), float(pos[1]), float(pos[2])]
            sim.blocks[bid].is_grasped = False


def _run_with_failure_detector(
    sim: RobotArmSimulation,
    instruction: str,
    max_ticks: int = 2600,
):
    orch = ClosedLoopRecoveryOrchestrator()
    fd = FailureDetectorAgent()
    started = orch.start_task(sim, instruction)
    assert started is True, f"Failed to start DAG for {instruction!r}"
    fd.start_monitoring(instruction)

    failure = None
    ticks = 0
    for ticks in range(max_ticks):
        res = orch.step_task(sim)
        if res.get("recovery_triggered"):
            fd.notify_recovery_action(res.get("recovery_reason", ""))
        sim.step()
        fail = fd.evaluate(sim=sim, controller=orch.executor.controller, orchestrator=orch)
        if fail and fail.get("failed"):
            failure = fail
            break
        if not orch.is_task_active:
            break

    return orch, fd, failure, ticks


def test_wrist_roll_clears_tight_two_side_pinch():
    y0 = TABLE_TOP_Y + CUBE_HALF
    blocks = [
        {"id": "block_cyan", "position": [0.24, y0, -0.18], "is_grasped": False},
        {"id": "block_purple", "position": [0.24, y0, -0.114], "is_grasped": False},
        {"id": "block_yellow", "position": [0.24, y0, -0.246], "is_grasped": False},
    ]
    grasp = choose_collision_free_grasp((0.24, y0, -0.18), blocks, "block_cyan", allow_bias=True)
    assert grasp["ok"] is True
    assert abs(grasp["wrist_roll"]) > 0.25, f"Expected rotated wristRoll to clear Z-flanking cubes, got {grasp}"
    assert grasp["clearance"] >= 0.001

    sim = RobotArmSimulation()
    _set_blocks(sim, {
        "block_cyan": (0.24, y0, -0.18),
        "block_purple": (0.24, y0, -0.114),
        "block_yellow": (0.24, y0, -0.246),
        "block_magenta": (0.14, y0, 0.16),
        "block_emerald": (0.26, y0, 0.20),
        "block_orange": (0.30, y0, 0.10),
    })
    orch, _fd, failure, _ticks = _run_with_failure_detector(
        sim, "Pick up the cyan block and place it on the target pad.", max_ticks=900
    )
    assert failure is None, f"Unexpected failure detector trip: {failure}"
    assert orch.task_success is True
    cyan_pos = sim.blocks["block_cyan"].position
    assert math.hypot(cyan_pos[0] - STACK_ORIGIN[0], cyan_pos[2] - STACK_ORIGIN[2]) < 0.04


def test_three_side_box_in_peels_blocker_for_ordered_pick():
    y0 = TABLE_TOP_Y + CUBE_HALF
    sim = RobotArmSimulation()
    _set_blocks(sim, {
        "block_cyan": (0.24, y0, -0.10),
        "block_purple": (0.24, y0, -0.036),
        "block_yellow": (0.24, y0, -0.164),
        "block_magenta": (0.304, y0, -0.10),
        "block_emerald": (0.16, y0, 0.20),
        "block_orange": (0.28, y0, 0.16),
    })
    orch, _fd, failure, _ticks = _run_with_failure_detector(
        sim, "Pick up the cyan block and place it on the target pad.", max_ticks=1800
    )
    assert failure is None, f"Unexpected failure detector trip: {failure}"
    assert orch.task_success is True
    clear_subgoals = [sg for sg in orch.planner.subgoals.values() if sg.skill_type == "CLEAR_OBSTACLE"]
    assert len(clear_subgoals) >= 1, "Expected CLEAR_OBSTACLE prerequisite/recovery to peel a flanking cube"
    cyan_pos = sim.blocks["block_cyan"].position
    assert math.hypot(cyan_pos[0] - STACK_ORIGIN[0], cyan_pos[2] - STACK_ORIGIN[2]) < 0.04


def test_clear_obstacle_staging_slot_avoids_occupied_and_no_keyerror():
    y0 = TABLE_TOP_Y + CUBE_HALF
    blocks = []
    for idx, slot in enumerate(SAFE_STAGING_SLOTS[:3]):
        blocks.append({"id": f"occ_{idx}", "position": [slot[0], y0, slot[2]], "is_grasped": False})
    free_slot = find_free_staging_slot(blocks)
    for slot in SAFE_STAGING_SLOTS[:3]:
        assert math.hypot(free_slot[0] - slot[0], free_slot[2] - slot[2]) >= 0.08

    # End-to-end execution of standalone CLEAR_OBSTACLE subgoal with staging_slot only (no target_slot key)
    sim = RobotArmSimulation()
    sim.reset(randomize=False)
    orch = ClosedLoopRecoveryOrchestrator()
    orch.planner.clear()
    sg = Subgoal(
        id="clear_test_0",
        parent_id="root",
        level=1,
        skill_type="CLEAR_OBSTACLE",
        required_objects=["block_cyan"],
        parameters={"block_id": "block_cyan", "staging_slot": [free_slot[0], y0, free_slot[2]]},
        preconditions={},
        desired_effects={"obstacle_cleared": True},
        dependencies=[],
        description="Stage block_cyan cleanly without target_slot key",
    )
    orch.planner.subgoals[sg.id] = sg
    orch.is_task_active = True
    for _ in range(700):
        orch.step_task(sim)
        sim.step()
        if not orch.is_task_active:
            break
    assert orch.task_success is True
    pos = sim.blocks["block_cyan"].position
    assert math.hypot(pos[0] - free_slot[0], pos[2] - free_slot[2]) < 0.05


def test_default_five_layer_and_corridor_tower_complete_without_stall():
    sim = RobotArmSimulation()
    orch, _fd, failure, _ticks = _run_with_failure_detector(
        sim, "Build a 5 layer tower with all 5 blocks on the target pad.", max_ticks=2600
    )
    assert failure is None, f"5-layer tower tripped FailureDetectorAgent: {failure}"
    assert orch.task_success is True
    deposited_y = [
        sim.blocks[sg.parameters["block_id"]].position[1]
        for sg in orch.planner.subgoals.values()
        if sg.skill_type == "DEPOSIT"
    ]
    assert len(deposited_y) == 5
    assert max(deposited_y) >= TABLE_TOP_Y + CUBE_HALF + 4 * CUBE_SIZE - 0.025


def test_randomized_layout_five_layer_succeeds():
    y0 = TABLE_TOP_Y + CUBE_HALF
    sim = RobotArmSimulation()
    sim.reset(randomize=False)
    for b_info in generate_random_block_spawns(seed=3):
        sim.blocks[b_info["id"]].position = [b_info["position"][0], y0, b_info["position"][2]]
        sim.blocks[b_info["id"]].is_grasped = False

    orch, _fd, failure, _ticks = _run_with_failure_detector(
        sim, "Build a 5 layer tower with all 5 blocks on the target pad.", max_ticks=3200
    )
    assert failure is None, f"Randomized 5-layer tripped FailureDetectorAgent: {failure}"
    assert orch.task_success is True


def test_impossible_cage_resigns_cleanly_within_bounds():
    # Out-of-reach block + walled target cannot be stacked and must terminate cleanly instead of hanging
    y0 = TABLE_TOP_Y + CUBE_HALF
    sim = RobotArmSimulation()
    _set_blocks(sim, {
        "block_cyan": (0.85, y0, 0.0),
        "block_magenta": (0.14, y0, 0.16),
        "block_yellow": (0.20, y0, -0.18),
        "block_emerald": (0.24, y0, 0.12),
        "block_orange": (0.34, y0, -0.06),
        "block_purple": (0.20, y0, -0.27),
    })
    orch, _fd, _failure, ticks = _run_with_failure_detector(
        sim, "Pick up the cyan block and place it on the target pad.", max_ticks=1500
    )
    assert orch.task_success is False
    assert orch.is_task_active is False or _failure is not None
    assert ticks < 1500
    assert orch.mid_recovery_count <= orch.max_mid_recoveries_per_task


def test_physics_impassability_still_blocks_unplanned_straight_sweep():
    # Confirms physics_engine._enforce_arm_block_impassability remains intact (no phase-through cheat)
    y0 = TABLE_TOP_Y + CUBE_HALF
    sim = RobotArmSimulation()
    _set_blocks(sim, {
        "block_cyan": (0.26, y0, 0.05),
        "block_purple": (0.26, y0, -0.025),
    })
    ik = solve_ik((0.26, y0 + 0.024, -0.025), gripper=0.0, world_pitch=-1.25, wrist_roll=0.0)
    assert ik.success
    sim.set_joint_targets(ik.joints, gripper=0.0)
    for _ in range(120):
        sim.step()
    # Arm jaws/wrist should not pass freely through block_cyan without detour/roll
    tcp = sim.get_snapshot()["tcp"]["position"]
    assert tcp[2] > -0.01 or tcp[1] > y0 + 0.035, "Expected physical impassability to prevent phase-through"

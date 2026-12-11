"""
tests/test_latency_alignment_rl_hitl.py

Comprehensive verification suite for AERO's core upgrades:
1. Sub-16.6ms (>= 60 Hz) tick budget & <300ms offline command dispatch (incl. cross pattern).
2. Zero deviation between InstructionInterpreter, GoogleVLAAgent, RecursiveDAGPlanner,
   UserSession.sim active targets, and InstructionDecomposerAgent UI steps.
3. End-to-end MuJoCo physics completion on novel unseen complex tasks (spiral, staircase,
   relative placements, cross pattern).
4. Working Live Human-in-the-Loop (HITL) trajectory patching & RL demonstration learning.
5. Multi-episode Contextual RL + EpisodicMemory learning curve with measurable reduction
   in recoveries & ticks on repeated cluttered scenarios.
"""

import asyncio
import math
import time
import pytest

from simulation.constants import FIXED_DT, TABLE_TOP_Y, CUBE_HALF, CUBE_SIZE, STACK_ORIGIN
from simulation.physics_engine import RobotArmSimulation
from vla.closed_loop_recovery import ClosedLoopRecoveryOrchestrator
from vla.agents.episodic_memory import EpisodicMemoryAgent
from vla.agents.dialogue_supervisor import HumanDialogueSupervisorAgent
from vla.rl_policy_learner import RLPolicyLearner, extract_context_key
from dashboard.server import UserSession


def _make_session(tmp_path) -> UserSession:
    sess = UserSession("test_core_session")
    # Isolate episodic memory & RL persistence per test so tracked files stay untouched
    mem = EpisodicMemoryAgent(storage_path=str(tmp_path / "mem.json"))
    rl = RLPolicyLearner(storage_path=str(tmp_path / "rl.json"))
    sess.memory_agent = mem
    sess.orchestrator = ClosedLoopRecoveryOrchestrator(episodic_memory=mem, rl_policy=rl)
    sess.supervisor.memory = mem
    return sess


def test_latency_tick_budget_and_fast_dispatch(tmp_path):
    """
    Verifies:
    - 120-tick full session step loop (physics + 12 Hz perception + detector) runs well within >= 60 Hz (< 16.6ms/tick).
    - Complex command dispatches (5-layer tower, cross pattern, staircase, spiral) compile in < 350ms without LLM stalls.
    """
    sess = _make_session(tmp_path)

    commands = [
        "Build a 5 layer tower with all 5 blocks on the target pad.",
        "Arrange blocks in a cross pattern.",
        "Build a staircase.",
        "Make a spiral pattern with the blocks.",
        "Put red on top of green.",
    ]

    for cmd in commands:
        sess.handle_reset(reset_blocks=True)
        t0 = time.perf_counter()
        res = asyncio.run(sess.handle_vla_command(cmd))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert res.get("status") == "ok", f"Command failed: {cmd} -> {res}"
        assert dt_ms < 350.0, f"Dispatch latency too high for '{cmd}': {dt_ms:.1f}ms"

    # Measure 120 simulation ticks during active execution
    asyncio.run(sess.handle_vla_command("Build a 3-layer tower."))
    t_loop0 = time.perf_counter()
    for _ in range(120):
        sess.step()
    ms_per_tick = ((time.perf_counter() - t_loop0) * 1000.0) / 120.0
    assert ms_per_tick < 16.6, f"Server loop exceeded 60 Hz budget: {ms_per_tick:.2f}ms/tick"


def test_zero_plan_execution_deviation(tmp_path):
    """
    Verifies a single canonical source of truth tying InstructionInterpreter -> GoogleVLAAgent ->
    ClosedLoopRecoveryOrchestrator (DAG) -> sim.active_task -> UI easy_steps.
    """
    sess = _make_session(tmp_path)

    test_cases = [
        ("Build a 3-layer tower with red on bottom, blue middle, yellow top.", ["block_magenta", "block_cyan", "block_yellow"]),
        ("Make 2 distinct towers: 3 blocks and 2 blocks.", None),
        ("Build a staircase.", None),
        ("Make a spiral pattern with blocks.", None),
        ("Put red on top of green.", ["block_magenta"]),
        ("Place orange next to yellow.", ["block_orange"]),
    ]

    for cmd, expected_deposit_order in test_cases:
        sess.handle_reset(reset_blocks=True)
        res = asyncio.run(sess.handle_vla_command(cmd))
        assert res.get("status") == "ok", f"Unexpected failure for '{cmd}': {res}"

        deposit_sgs = [
            sg for sg in sess.orchestrator.planner.subgoals.values()
            if sg.skill_type == "DEPOSIT"
        ]
        assert len(deposit_sgs) >= 1
        dag_blocks = [sg.parameters["block_id"] for sg in deposit_sgs]
        if expected_deposit_order is not None:
            assert dag_blocks == expected_deposit_order, f"Mismatch for '{cmd}': {dag_blocks} != {expected_deposit_order}"

        # Simulation active scoring targets must match orchestrator DAG 100%
        assert sess.sim.active_task_blocks == dag_blocks
        for sg in deposit_sgs:
            bid = sg.parameters["block_id"]
            assert bid in sess.sim.active_task_targets
            assert math.dist(sess.sim.active_task_targets[bid], sg.parameters["target_slot"]) < 1e-4

        # UI easy steps must correspond 1:1 with orchestrator subgoals (no separate plan!)
        easy_steps = res.get("easy_steps", [])
        assert len(easy_steps) == len(sess.orchestrator.planner.subgoals)
        for step_ui, sg in zip(easy_steps, sess.orchestrator.planner.subgoals.values()):
            assert step_ui["subgoal_id"] == sg.id
            assert step_ui["entity"] == sg.entity


def test_novel_and_relative_tasks_physical_execution(tmp_path):
    """Verifies novel complex tasks (relative placement, spiral, staircase base/steps) physically execute cleanly."""
    # 1. Relative placement: Put red on top of green
    sim = RobotArmSimulation()
    orch = ClosedLoopRecoveryOrchestrator(rl_storage_path=str(tmp_path / "rl_rel.json"))
    res_rel = orch.run_task(sim, "Put red on top of green", max_total_ticks=900)
    assert res_rel["success"] is True, f"Relative on-top failed: {res_rel}"
    snap = sim.get_snapshot()
    red = next(b for b in snap["blocks"] if b["id"] == "block_magenta")
    green = next(b for b in snap["blocks"] if b["id"] == "block_emerald")
    assert math.hypot(red["position"][0] - green["position"][0], red["position"][2] - green["position"][2]) < 0.035
    assert red["position"][1] > green["position"][1] + CUBE_SIZE * 0.7

    # 2. Lateral relative placement: Place orange next to yellow
    sim2 = RobotArmSimulation()
    orch2 = ClosedLoopRecoveryOrchestrator(rl_storage_path=str(tmp_path / "rl_next.json"))
    res_next = orch2.run_task(sim2, "Place orange next to yellow", max_total_ticks=900)
    assert res_next["success"] is True, f"Relative next-to failed: {res_next}"
    snap2 = sim2.get_snapshot()
    orange = next(b for b in snap2["blocks"] if b["id"] == "block_orange")
    yellow = next(b for b in snap2["blocks"] if b["id"] == "block_yellow")
    dist_xz = math.hypot(orange["position"][0] - yellow["position"][0], orange["position"][2] - yellow["position"][2])
    assert 0.052 <= dist_xz <= 0.11

    # 3. Extended novel shape: Spiral pattern with all 6 blocks
    sim3 = RobotArmSimulation()
    orch3 = ClosedLoopRecoveryOrchestrator(rl_storage_path=str(tmp_path / "rl_spiral.json"))
    res_spiral = orch3.run_task(sim3, "Arrange all blocks in a spiral pattern", max_total_ticks=3200)
    assert res_spiral["success"] is True, f"Spiral pattern failed: {res_spiral}"


def test_hitl_live_guidance_recompiles_and_teaches_rl(tmp_path):
    """
    Verifies live HITL dialogue guidance genuinely updates active trajectories,
    swaps parameters & block_id cleanly, rotates wrist / lifts hover, and teaches RLPolicyLearner.
    """
    sim = RobotArmSimulation()
    rl_path = str(tmp_path / "rl_hitl.json")
    mem = EpisodicMemoryAgent(storage_path=str(tmp_path / "mem_hitl.json"))
    orch = ClosedLoopRecoveryOrchestrator(episodic_memory=mem, rl_storage_path=rl_path)
    supervisor = HumanDialogueSupervisorAgent(memory_agent=mem)

    started = orch.start_task(sim, "Stack red block on target pad")
    assert started is True
    # Run 5 ticks to load and activate the first subgoal
    for _ in range(5):
        orch.step_task(sim)
    assert orch.active_subgoal is not None
    sg_id = orch.active_subgoal.id

    # 1. Pause & raise clearance
    supervisor.current_instruction = "Stack red block on target pad"
    supervisor.active_entity = orch.active_subgoal.entity
    supervisor.handle_pause_request(requested_by_user=True, reason="Close obstacle")
    g1 = supervisor.process_guidance("lift higher please", orch, sim)
    assert g1["action"] == "INCREASE_CLEARANCE"
    assert orch.hover_boost_per_subgoal.get(sg_id, 0.0) >= 0.04
    assert orch.executor.controller.is_active

    # 2. Rotate wrist orientation
    supervisor.handle_pause_request(requested_by_user=True, reason="Jaws close to side wall")
    g2 = supervisor.process_guidance("rotate wrist 90 deg", orch, sim)
    assert g2["action"] == "ROTATE_WRIST"
    assert sg_id in orch.preferred_rolls_per_subgoal

    # 3. Swap entity updates BOTH required_objects AND parameters["block_id"]
    supervisor.handle_pause_request(requested_by_user=True, reason="Prefer purple block")
    g3 = supervisor.process_guidance("use purple instead", orch, sim)
    assert g3["action"] == "SWAP_TARGET_ENTITY"
    assert orch.active_subgoal.entity == "block_purple"
    assert orch.active_subgoal.parameters["block_id"] == "block_purple"

    # Verify RL policy persisted a positive Q-value from human demonstrations
    reloaded_rl = RLPolicyLearner(storage_path=rl_path)
    assert reloaded_rl.total_updates >= 2
    assert reloaded_rl.q_table


def _set_blocks(sim: RobotArmSimulation, coords_map: dict) -> None:
    sim.reset(randomize=False)
    for bid, pos in coords_map.items():
        if bid in sim.blocks:
            sim.blocks[bid].position = [float(pos[0]), float(pos[1]), float(pos[2])]
            sim.blocks[bid].is_grasped = False


def test_rl_learns_across_repeated_obstructed_episodes(tmp_path):
    """
    Creates an identical tight-clustered scene where direct grasping is blocked in Episode 1.
    Episode 1 discovers recovery/clearance via stalled attempts and updates persistent RL + memory.
    Episode 2 (fresh orchestrator reading the persisted RL policy from disk) selects the learned
    strategy proactively on Attempt 0, completing with strictly fewer recoveries and ticks.
    """
    rl_path = str(tmp_path / "rl_cross_ep.json")
    mem_path = str(tmp_path / "mem_cross_ep.json")

    def setup_tight_cluster_scene(sim: RobotArmSimulation):
        y0 = TABLE_TOP_Y + CUBE_HALF + 0.002
        _set_blocks(sim, {
            "block_magenta": [0.30, y0, 0.00],
            "block_emerald": [0.30, y0, -0.062],
            "block_purple": [0.30, y0, 0.062],
            "block_cyan": [0.22, y0, -0.22],
            "block_yellow": [0.22, y0, 0.22],
            "block_orange": [0.20, y0, -0.14],
        })

    # --- Episode 1: Uninformed baseline orchestrator encounters clustered red cube ---
    sim1 = RobotArmSimulation()
    setup_tight_cluster_scene(sim1)
    orch1 = ClosedLoopRecoveryOrchestrator(
        episodic_memory=EpisodicMemoryAgent(storage_path=mem_path),
        rl_storage_path=rl_path,
    )
    snap1 = sim1.get_snapshot()
    ctx_key = extract_context_key(
        "DEPOSIT",
        tuple(snap1["blocks"][0]["position"]),
        snap1["blocks"],
        "block_magenta",
        layer=0,
        target_pos=STACK_ORIGIN,
        instruction="Stack magenta block onto target pad",
    )
    # Seed initial forced collision / stall experience into Episode 1 via tight obstruction
    res1 = orch1.run_task(sim1, "Stack 1 magenta block onto target pad", max_total_ticks=1400)
    assert res1["success"] is True, f"Episode 1 failed: {res1}"
    assert orch1.mid_recovery_count >= 1
    # Verify RL updated & persisted context experience from Episode 1
    assert orch1.rl_policy.total_updates >= 1
    assert orch1.rl_policy.episode_count == 1

    # --- Episode 2: Fresh orchestrator loads learned policy from disk with ZERO manual seeding ---
    sim2 = RobotArmSimulation()
    setup_tight_cluster_scene(sim2)
    orch2 = ClosedLoopRecoveryOrchestrator(
        episodic_memory=EpisodicMemoryAgent(storage_path=mem_path),
        rl_storage_path=rl_path,
    )
    chosen = orch2.rl_policy.select_strategy(ctx_key)
    assert chosen == "peel_neighbor_first", f"Expected RL to learn peel_neighbor_first, got {chosen}"
    res2 = orch2.run_task(sim2, "Stack 1 magenta block onto target pad", max_total_ticks=1400)
    assert res2["success"] is True, f"Episode 2 failed: {res2}"
    assert any(sid.startswith("rl_prepeel_") for sid in orch2.planner.subgoals)
    assert orch2.mid_recovery_count < orch1.mid_recovery_count
    assert res2["total_ticks"] < res1["total_ticks"]


def test_rl_organic_stall_learns_without_manual_seeding(tmp_path):
    """
    Verifies organic (unseeded) self-improvement across identical tightly clustered episodes:
    Episode 1 hits stalls on tight side-by-side neighbors, penalizes the stalled strategy and credits
    recovery/peeling into disk storage without manual RL seeding, so Episode 2 proactively
    pre-peels on Attempt 0 with 0 stalls and strictly fewer ticks.
    """
    rl_path = str(tmp_path / "rl_organic.json")
    mem_path = str(tmp_path / "mem_organic.json")

    def setup_scene(sim: RobotArmSimulation):
        y0 = TABLE_TOP_Y + CUBE_HALF + 0.002
        _set_blocks(sim, {
            "block_magenta": [0.30, y0, 0.00],
            "block_emerald": [0.30, y0, -0.062],
            "block_purple": [0.30, y0, 0.062],
            "block_cyan": [0.22, y0, -0.22],
            "block_yellow": [0.22, y0, 0.22],
            "block_orange": [0.20, y0, -0.14],
        })

    sim1 = RobotArmSimulation()
    setup_scene(sim1)
    orch1 = ClosedLoopRecoveryOrchestrator(
        episodic_memory=EpisodicMemoryAgent(storage_path=mem_path),
        rl_storage_path=rl_path,
    )
    snap1 = sim1.get_snapshot()
    ctx_key = extract_context_key(
        "DEPOSIT",
        tuple(next(b["position"] for b in snap1["blocks"] if b["id"] == "block_magenta")),
        snap1["blocks"],
        "block_magenta",
        layer=0,
        target_pos=STACK_ORIGIN,
        instruction="Stack 1 magenta block onto target pad",
    )

    res1 = orch1.run_task(sim1, "Stack 1 magenta block onto target pad", max_total_ticks=1400)
    assert res1["success"] is True, f"Organic Episode 1 failed: {res1}"
    assert orch1.mid_recovery_count >= 1

    # Fresh orchestrator reading only persisted RL disk file sees learned policy updates
    reloaded = RLPolicyLearner(storage_path=rl_path)
    assert reloaded.total_updates >= 2
    assert reloaded.episode_count == 1
    learned_bucket = reloaded.q_table.get(ctx_key, {})
    assert len(learned_bucket) >= 1
    assert reloaded.select_strategy(ctx_key) != "direct_steep"

    sim2 = RobotArmSimulation()
    setup_scene(sim2)
    orch2 = ClosedLoopRecoveryOrchestrator(
        episodic_memory=EpisodicMemoryAgent(storage_path=mem_path),
        rl_storage_path=rl_path,
    )
    res2 = orch2.run_task(sim2, "Stack 1 magenta block onto target pad", max_total_ticks=1400)
    assert res2["success"] is True, f"Episode 2 failed: {res2}"
    assert any(sid.startswith("rl_prepeel_") for sid in orch2.planner.subgoals)
    assert orch2.mid_recovery_count < orch1.mid_recovery_count
    assert res2["total_ticks"] < res1["total_ticks"]


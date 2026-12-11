"""
vla/rl_policy_learner.py

Persistent Contextual Reinforcement Learning (Tabular Q / UCB1 Contextual Bandit)
with Hierarchical Context Generalization for AERO Manipulation.

Learns which physical manipulation strategy works best for specific local geometric
configurations (tight neighbor clusters, orthogonal vs axial blockers, tall obstacles
in transit corridors, upper tower tiers) across repeated episodes and Human-in-the-Loop
(HITL) demonstrations. Zero simulation shortcuts: learned policies strictly parameterize
IK grasp/place preferences, hover altitudes, or proactive cluster peeling.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from simulation.constants import ARM_MOUNT, CUBE_SIZE, TABLE_TOP_Y

RL_STRATEGIES: Tuple[str, ...] = (
    "direct_steep",
    "perp_wrist_roll",
    "biased_offset",
    "elevated_corridor",
    "peel_neighbor_first",
)


def _extract_block_pos(b: Any) -> Tuple[Optional[str], Tuple[float, float, float], bool]:
    if isinstance(b, dict):
        bid = b.get("id")
        pos = b.get("position", (0.0, 0.0, 0.0))
        grasped = bool(b.get("is_grasped", False))
    else:
        bid = getattr(b, "id", None)
        pos = getattr(b, "position", (0.0, 0.0, 0.0))
        grasped = bool(getattr(b, "is_grasped", False))
    return bid, (float(pos[0]), float(pos[1]), float(pos[2])), grasped


def detect_task_family(instruction: str) -> str:
    cmd = (instruction or "").lower()
    if any(w in cmd for w in ("stair", "staircase", "stairway")):
        return "stair"
    if any(w in cmd for w in ("distinct tower", "2 tower", "two tower", "3 tower", "three tower", "dual tower")):
        return "multi_tower"
    if "pyramid" in cmd:
        return "pyramid"
    if any(w in cmd for w in ("train", "line", "row")):
        return "train"
    if any(w in cmd for w in ("tower", "stack", "layer")):
        return "tower"
    if any(w in cmd for w in ("cross", "triangle", "circle", "square", "diamond", "spiral", "zigzag", "diagonal", "grid", "letter")):
        return "shape"
    if any(w in cmd for w in ("on top", "next to", "beside", "between", "left of", "right of")):
        return "relative"
    return "general"


def extract_context_key(
    skill_type: str,
    block_pos: Optional[Tuple[float, float, float]],
    blocks: List[Any],
    block_id: Optional[str],
    layer: int = 0,
    target_pos: Optional[Tuple[float, float, float]] = None,
    instruction: str = "",
) -> str:
    """
    Discretizes the local geometric scene around (block_id, target_pos) into a
    structured Markov context string for tabular RL lookup & generalization.
    """
    skill = "CLEAR_OBSTACLE" if skill_type == "CLEAR_OBSTACLE" else "DEPOSIT"
    tier_tag = "L0" if layer <= 0 else ("L1" if layer == 1 else "L2p")

    clutter_tag = "clear"
    axis_tag = "none"
    corridor_tag = "low"

    if block_pos is not None:
        bx, _, bz = block_pos
        nearest_d = 999.0
        nearest_dx = 0.0
        nearest_dz = 0.0
        for b in blocks:
            oid, (ox, _, oz), grasped = _extract_block_pos(b)
            if not oid or oid == block_id or grasped:
                continue
            d = math.hypot(ox - bx, oz - bz)
            if d < nearest_d:
                nearest_d = d
                nearest_dx = abs(ox - bx)
                nearest_dz = abs(oz - bz)

        if nearest_d < 0.082:
            clutter_tag = "tight"
        elif nearest_d < 0.130:
            clutter_tag = "near"

        if clutter_tag in ("tight", "near"):
            if nearest_dx >= nearest_dz * 1.25:
                axis_tag = "x"
            elif nearest_dz >= nearest_dx * 1.25:
                axis_tag = "z"
            else:
                axis_tag = "diag"

    # Check corridor obstacles between block_pos and target_pos (or near target_pos)
    if blocks:
        sx, sz = (block_pos[0], block_pos[2]) if block_pos else (0.35, 0.0)
        ex, ez = (target_pos[0], target_pos[2]) if target_pos else (sx, sz)
        abx, abz = ex - sx, ez - sz
        ab_len_sq = abx * abx + abz * abz
        max_top = TABLE_TOP_Y
        for b in blocks:
            oid, (ox, oy, oz), grasped = _extract_block_pos(b)
            if not oid or oid == block_id or grasped:
                continue
            if ab_len_sq < 1e-8:
                dist = math.hypot(ox - sx, oz - sz)
            else:
                t = max(0.0, min(1.0, ((ox - sx) * abx + (oz - sz) * abz) / ab_len_sq))
                dist = math.hypot(ox - (sx + t * abx), oz - (sz + t * abz))
            if dist <= 0.12:
                max_top = max(max_top, oy + CUBE_SIZE * 0.5)
        if max_top > TABLE_TOP_Y + CUBE_SIZE * 1.35:
            corridor_tag = "tall"

    family = detect_task_family(instruction)
    return f"{skill}|t{tier_tag}|{clutter_tag}|ax_{axis_tag}|{corridor_tag}|{family}"


def coarse_context_key(context_key: str) -> str:
    """
    Maps a fine 6-part context key onto a family-invariant coarse key
    `(skill|clutter|axis|corridor)` so experience generalizes across task types.
    """
    parts = context_key.split("|")
    if len(parts) >= 5:
        return f"{parts[0]}|{parts[2]}|{parts[3]}|{parts[4]}"
    return context_key


class RLPolicyLearner:
    """
    Contextual RL policy over geometric manipulation strategies.
    Combines tabular Q-value updates with hierarchical fine-to-coarse transfer
    and persists learned Q-values to disk.
    """

    def __init__(
        self,
        storage_path: Optional[str] = "models/rl_policy.json",
        explore: bool = False,
        ucb_c: float = 0.65,
    ):
        if storage_path == "models/rl_policy.json" and os.environ.get("PYTEST_CURRENT_TEST"):
            storage_path = None
        self.storage_path = storage_path
        self.explore = explore
        self.ucb_c = ucb_c
        # q_table[context_key][strategy] -> {"q": float, "visits": int, "successes": int, "avg_ticks": float}
        self.q_table: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.episode_count: int = 0
        self.total_updates: int = 0
        self._load()

    def _load(self) -> None:
        if not self.storage_path:
            return
        path = Path(self.storage_path)
        if not path.exists():
            return
        try:
            with path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                self.q_table = raw.get("q_table", {}) if isinstance(raw.get("q_table"), dict) else {}
                self.episode_count = int(raw.get("episode_count", 0))
                self.total_updates = int(raw.get("total_updates", 0))
        except Exception:
            self.q_table = {}

    def save(self) -> None:
        if not self.storage_path:
            return
        path = Path(self.storage_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "episode_count": self.episode_count,
                "total_updates": self.total_updates,
                "q_table": self.q_table,
            }
            fd, tmp_name = tempfile.mkstemp(prefix="rl_policy_", suffix=".tmp", dir=str(path.parent))
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp_name, path)
        except Exception:
            pass

    @staticmethod
    def compute_subgoal_reward(
        success: bool,
        ticks: int,
        mid_recoveries: int = 0,
        retries: int = 0,
        human_guided: bool = False,
    ) -> float:
        """Dense physical outcome reward encouraging first-try, fast, stall-free success."""
        base = 1.0 if success else -1.5
        speed_pen = 0.002 * min(max(0, int(ticks)), 450)
        rec_pen = 0.35 * max(0, int(mid_recoveries)) + 0.50 * max(0, int(retries))
        hitl_pen = 0.25 if human_guided else 0.0
        return round(base - speed_pen - rec_pen - hitl_pen, 4)

    def _lookup_entry(self, ctx: str, strategy: str) -> Optional[Dict[str, Any]]:
        bucket = self.q_table.get(ctx)
        if not bucket:
            return None
        return bucket.get(strategy)

    def _blended_score(self, context_key: str, strategy: str) -> Tuple[float, int]:
        fine = self._lookup_entry(context_key, strategy)
        c_key = coarse_context_key(context_key)
        coarse = self._lookup_entry(c_key, strategy) if c_key != context_key else None

        fine_visits = int(fine.get("visits", 0)) if fine else 0
        coarse_visits = int(coarse.get("visits", 0)) if coarse else 0

        if fine_visits > 0 and coarse_visits > 0:
            q_val = 0.75 * float(fine["q"]) + 0.25 * float(coarse["q"])
            visits = fine_visits
        elif fine_visits > 0:
            q_val = float(fine["q"])
            visits = fine_visits
        elif coarse_visits > 0:
            q_val = float(coarse["q"])
            visits = coarse_visits
        else:
            q_val = 0.0
            visits = 0
        return q_val, visits

    def select_strategy(
        self,
        context_key: str,
        disallowed: Iterable[str] = (),
        explore: Optional[bool] = None,
    ) -> str:
        """
        Selects the best strategy arm for `context_key` using blended fine/coarse Q-values
        and optional UCB1 exploration bonus. Unvisited states deterministically pick
        `"direct_steep"` when exploitation is active so baseline open execution stays zero-overhead.
        """
        disallowed_set = set(disallowed)
        candidates = [s for s in RL_STRATEGIES if s not in disallowed_set]
        if not candidates:
            return "direct_steep"

        use_explore = self.explore if explore is None else bool(explore)
        c_key = coarse_context_key(context_key)
        fine_bucket = self.q_table.get(context_key, {})
        coarse_bucket = self.q_table.get(c_key, {})
        total_visits = sum(int(v.get("visits", 0)) for v in fine_bucket.values())
        if total_visits == 0:
            total_visits = sum(int(v.get("visits", 0)) for v in coarse_bucket.values())

        best_strat = candidates[0]
        best_val = -1e9
        any_learned = total_visits > 0

        default_q, _ = self._blended_score(context_key, "direct_steep") if "direct_steep" in candidates else (0.0, 0)
        for idx, strat in enumerate(candidates):
            q_val, visits = self._blended_score(context_key, strat)
            if use_explore:
                ucb = self.ucb_c * math.sqrt(math.log(total_visits + 2.0) / float(visits + 1))
                score = q_val + ucb
            else:
                # Only beat default "direct_steep" with actually tested/proven strategies
                if not any_learned and idx == 0:
                    return strat
                if visits == 0 and strat != "direct_steep":
                    score = min(-1.0, default_q - 0.1)
                else:
                    score = q_val + (1e-4 if strat == "direct_steep" else 0.0)
            if score > best_val:
                best_val = score
                best_strat = strat

        return best_strat

    def _update_single(
        self,
        key: str,
        strategy: str,
        reward: float,
        ticks: int,
        success: bool,
        lr_scale: float = 1.0,
    ) -> None:
        bucket = self.q_table.setdefault(key, {})
        entry = bucket.setdefault(
            strategy,
            {"q": 0.0, "visits": 0, "successes": 0, "avg_ticks": 0.0},
        )
        visits = int(entry["visits"]) + 1
        alpha = max(0.25, 1.0 / float(visits)) * lr_scale
        old_q = float(entry["q"])
        entry["q"] = round(old_q + alpha * (reward - old_q), 5)
        entry["visits"] = visits
        if success:
            entry["successes"] = int(entry.get("successes", 0)) + 1
        prev_ticks = float(entry.get("avg_ticks", 0.0))
        if ticks > 0:
            entry["avg_ticks"] = round(((prev_ticks * (visits - 1)) + ticks) / float(visits), 2)

    def update(
        self,
        context_key: str,
        strategy: str,
        reward: float,
        ticks: int = 0,
        success: bool = True,
        persist: bool = True,
    ) -> None:
        """Updates Q-values on both fine context and coarse generalization key."""
        if strategy not in RL_STRATEGIES:
            return
        self._update_single(context_key, strategy, reward, ticks, success, lr_scale=1.0)
        c_key = coarse_context_key(context_key)
        if c_key != context_key:
            self._update_single(c_key, strategy, reward, ticks, success, lr_scale=0.65)
        self.total_updates += 1
        if persist:
            self.save()

    def record_human_demonstration(
        self,
        context_key: str,
        guidance_action: str,
        superseded_strategy: Optional[str] = None,
        persist: bool = True,
    ) -> str:
        """
        Converts an operator HITL correction into an immediate policy update:
        penalizes `superseded_strategy` and reinforces the strategy implied by `guidance_action`.
        """
        mapping = {
            "ROTATE_WRIST": "perp_wrist_roll",
            "LIFT_HIGHER": "elevated_corridor",
            "CLEAR_BLOCKER": "peel_neighbor_first",
            "RETRY_BIASED": "biased_offset",
            "RETRY": "perp_wrist_roll",
        }
        taught_strategy = mapping.get(str(guidance_action).upper(), "elevated_corridor")
        if superseded_strategy and superseded_strategy != taught_strategy:
            self.update(context_key, superseded_strategy, reward=-0.85, ticks=160, success=False, persist=False)
        self.update(context_key, taught_strategy, reward=1.25, ticks=70, success=True, persist=persist)
        return taught_strategy

    @staticmethod
    def strategy_to_adaptation(
        strategy: str,
        block_pos: Optional[Tuple[float, float, float]],
        blocks: List[Any],
        block_id: Optional[str],
    ) -> Dict[str, Any]:
        """
        Translates an RL strategy arm into geometric compilation parameters for
        PrimitiveSkillExecutor & ClosedLoopRecoveryOrchestrator.
        """
        adapt: Dict[str, Any] = {
            "strategy": strategy,
            "hover_boost": 0.0,
            "preferred_rolls": None,
            "preferred_pitches": None,
            "prefer_biased_grasp": False,
            "proactive_peel": False,
        }
        if strategy == "perp_wrist_roll":
            adapt["hover_boost"] = 0.02
            if block_pos is not None:
                bx, _, bz = block_pos
                best_n = None
                best_d = 999.0
                for b in blocks:
                    oid, (ox, _, oz), grasped = _extract_block_pos(b)
                    if not oid or oid == block_id or grasped:
                        continue
                    d = math.hypot(ox - bx, oz - bz)
                    if d < best_d:
                        best_d = d
                        best_n = (ox, oz)
                if best_n is not None:
                    raw_yaw = math.atan2(-(bz - ARM_MOUNT[2]), bx - ARM_MOUNT[0])
                    n_ang = math.atan2(-(best_n[1] - bz), best_n[0] - bx)
                    perp_roll = math.atan2(math.sin(n_ang - raw_yaw), math.cos(n_ang - raw_yaw))
                    adapt["preferred_rolls"] = [perp_roll, perp_roll + math.pi * 0.5, perp_roll - math.pi * 0.5]
            if not adapt["preferred_rolls"]:
                adapt["preferred_rolls"] = [1.57, -1.57, 0.785, -0.785]
        elif strategy == "biased_offset":
            adapt["hover_boost"] = 0.02
            adapt["prefer_biased_grasp"] = True
            adapt["preferred_pitches"] = [-1.15, -1.35, -0.85, -1.25]
        elif strategy == "elevated_corridor":
            adapt["hover_boost"] = 0.07
            adapt["preferred_pitches"] = [-1.05, -0.80, -1.25, -1.35]
        elif strategy == "peel_neighbor_first":
            adapt["hover_boost"] = 0.02
            adapt["proactive_peel"] = True
        return adapt

    def get_summary(self) -> Dict[str, Any]:
        return {
            "contexts_learned": len(self.q_table),
            "episode_count": self.episode_count,
            "total_updates": self.total_updates,
            "explore": self.explore,
        }

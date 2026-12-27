"""
vla/spots_placement.py

SPOTS-inspired (Stable Placement of Objects with Reasoning) candidate pose sampler
and H-JEPA latent stability verifier for AERO.

Samples candidate placement coordinates around a target slot, checks physical
support-footprint stability, boundary safety, and neighbor clearance, and scores
each physically viable candidate using H-JEPA latent action scoring.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

from simulation.constants import (
    CUBE_HALF,
    CUBE_SIZE,
    TABLE_HALF_EXTENTS,
    TABLE_TOP_Y,
    TABLE_WALL_HALF_THICKNESS,
)


class SPOTSPlacementScorer:
    """
    Evaluates and refines placement poses by combining geometric support/clearance
    checks with H-JEPA latent stability scoring.
    """

    def __init__(self, latent_scorer: Optional[Any] = None):
        self.scorer = latent_scorer

    @staticmethod
    def _within_table_bounds(cx: float, cz: float) -> bool:
        half_x, _, half_z = TABLE_HALF_EXTENTS
        margin = TABLE_WALL_HALF_THICKNESS + CUBE_HALF + 0.005
        return (-half_x + margin <= cx <= half_x - margin) and (-half_z + margin <= cz <= half_z - margin)

    @staticmethod
    def evaluate_geometric_stability(
        candidate_xyz: Tuple[float, float, float],
        blocks: List[Dict[str, Any]],
        held_block_id: Optional[str] = None,
    ) -> Tuple[bool, float, str]:
        """
        Scores physical support and lateral clearance at `candidate_xyz`.
        Returns (is_stable, score_0_to_1, reason).
        """
        cx, cy, cz = (float(v) for v in candidate_xyz)
        if not SPOTSPlacementScorer._within_table_bounds(cx, cz):
            return False, -1.0, "Out of tabletop bounds"

        # Check lateral overlap with any ungrasped object at the same tier
        min_lat_margin = 1.0
        for b in blocks:
            bid = b.get("id")
            if not bid or bid == held_block_id or b.get("is_grasped", False):
                continue
            bx, by, bz = (float(v) for v in b["position"])
            b_height = float(b.get("height", CUBE_SIZE))
            if abs(by - cy) < min(b_height, CUBE_SIZE) * 0.85 and (cy - by) < (b_height * 0.5 + 0.008):
                dx = abs(bx - cx) - CUBE_SIZE
                dz = abs(bz - cz) - CUBE_SIZE
                gap = max(dx, dz)
                if gap < 0.001:
                    return False, -0.8, f"Overlaps {bid}"
                min_lat_margin = min(min_lat_margin, math.hypot(max(0.0, dx), max(0.0, dz)))

        # Check vertical support if placing above table surface (layer >= 1)
        is_elevated = cy > (TABLE_TOP_Y + 0.040)
        support_score = 1.0
        if is_elevated:
            under_blocks = []
            best_support_offset = float("inf")
            for b in blocks:
                bid = b.get("id")
                if not bid or bid == held_block_id or b.get("is_grasped", False):
                    continue
                bx, by, bz = (float(v) for v in b["position"])
                b_height = float(b.get("height", CUBE_SIZE))
                if 0.012 <= (cy - by) <= (max(b_height, CUBE_SIZE) * 1.35):
                    off = math.hypot(cx - bx, cz - bz)
                    if off <= 0.045 and (b.get("stackable_top") is False or b.get("shape") in ("sphere", "pyramid")):
                        b_shape = b.get("shape", "object")
                        return False, -0.75, f"Cannot stack on non-flat {b_shape} ({bid})"
                    under_blocks.append((bx, bz, off))
                    if off < best_support_offset:
                        best_support_offset = off

            # Allow single-column support (<= 26mm) OR valid 2-cube pyramid/bridge support (2 blocks within 42mm)
            bridge_supported = sum(1 for _, _, off in under_blocks if off <= 0.042) >= 2
            if best_support_offset > 0.026 and not bridge_supported:
                return False, -0.6, f"Unsupported overhang (offset={best_support_offset*1000:.1f}mm)"
            eff_offset = best_support_offset if best_support_offset <= 0.026 else 0.015
            support_score = max(0.15, 1.0 - (eff_offset / 0.028))

        clearance_bonus = min(0.25, max(0.0, min_lat_margin) * 2.5)
        return True, round(support_score + clearance_bonus, 4), "Stable"

    def select_best_placement(
        self,
        target_xyz: Tuple[float, float, float],
        snapshot: Dict[str, Any],
        held_block_id: Optional[str] = None,
        allow_micro_refine: bool = True,
    ) -> Dict[str, Any]:
        """
        Samples nominal + local candidate offsets around `target_xyz`, filters
        physically unstable poses, and ranks survivors with H-JEPA latent scoring.
        """
        tx, ty, tz = (float(v) for v in target_xyz)
        blocks = snapshot.get("blocks", [])

        offsets: List[Tuple[float, float]] = [(0.0, 0.0)]
        if allow_micro_refine:
            for mag in (0.010, 0.018):
                for dx, dz in ((mag, 0.0), (-mag, 0.0), (0.0, mag), (0.0, -mag)):
                    offsets.append((dx, dz))

        best_res: Optional[Dict[str, Any]] = None
        evaluated = 0
        stable_count = 0

        for idx, (dx, dz) in enumerate(offsets):
            cand = (tx + dx, ty, tz + dz)
            ok, geo_score, reason = self.evaluate_geometric_stability(cand, blocks, held_block_id=held_block_id)
            evaluated += 1
            if not ok:
                continue
            stable_count += 1

            # Combine physical support score with H-JEPA latent goal score if available
            jepa_bonus = 0.0
            if self.scorer is not None and getattr(self.scorer, "is_loaded", False):
                try:
                    hyp_snap = copy.deepcopy(snapshot)
                    for b in hyp_snap.get("blocks", []):
                        if b.get("id") == held_block_id:
                            b["position"] = [cand[0], cand[1], cand[2]]
                            b["is_grasped"] = False
                            break
                    raw_jepa = float(
                        self.scorer.score_candidate_action(
                            snapshot,
                            snapshot.get("joints", {}),
                            0.0,
                            hyp_snap,
                        )
                    )
                    jepa_bonus = 0.05 * max(-5.0, min(5.0, raw_jepa))
                except Exception:
                    jepa_bonus = 0.0

            # Prefer exact nominal target (idx == 0) unless it is unstable or another pose is strictly better
            nominal_bias = 0.12 if idx == 0 else -0.02 * math.hypot(dx, dz)
            total_score = geo_score + jepa_bonus + nominal_bias

            if best_res is None or total_score > best_res["score"]:
                best_res = {
                    "best_slot": cand,
                    "is_stable": True,
                    "score": round(total_score, 4),
                    "geo_score": geo_score,
                    "reason": reason,
                    "refined": idx != 0,
                }

            # Fast early exit if exact target is cleanly stable
            if idx == 0 and geo_score >= 1.0:
                break

        if best_res is not None:
            best_res["candidates_evaluated"] = evaluated
            best_res["stable_candidates"] = stable_count
            return best_res

        return {
            "best_slot": (tx, ty, tz),
            "is_stable": False,
            "score": -1.0,
            "geo_score": -1.0,
            "reason": "No stable candidate found near target",
            "refined": False,
            "candidates_evaluated": evaluated,
            "stable_candidates": 0,
        }

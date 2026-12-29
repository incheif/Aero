"""
Semantic Target Grounding for AERO Workcell.
Resolves natural-language references to tracked entities in the estimated scene map.
Replaces hard-coded coordinates with perception-grounded entities.
"""

import math
import re
from typing import Optional, List, Dict, Tuple, Any
from vla.semantic_mapper import SemanticSpatialMapper, SemanticEntity
from simulation.constants import STACK_ORIGIN, SAFE_CORRIDOR_STAGING_SLOT


class GroundingResult:
    def __init__(
        self,
        success: bool,
        entity: Optional[SemanticEntity] = None,
        position: Optional[Tuple[float, float, float]] = None,
        target_id: Optional[str] = None,
        status: str = "MATCHED", # "MATCHED", "AMBIGUOUS", "NOT_FOUND", "OCCLUDED"
        message: str = ""
    ):
        self.success = success
        self.entity = entity
        self.position = position
        self.target_id = target_id
        self.status = status
        self.message = message


class TargetGrounder:
    """
    Grounds high-level semantic descriptions to tracked entities in the semantic map.
    """
    def __init__(self, mapper: SemanticSpatialMapper):
        self.mapper = mapper

    def ground(self, description: str, tcp_pos: Optional[Tuple[float, float, float]] = None) -> GroundingResult:
        """
        Resolve natural language target description to a tracked entity or landmark coordinate.
        Supports semantic categories, color+shape disambiguation, identical-color objects,
        multiple instances of the same category, and container/tray placement targets.
        """
        desc = description.strip().lower()
        active_blocks = [e for e in self.mapper.entities.values() if e.category == "block" and e.visibility != "LOST"]

        # 1. Extract optional color and semantic shape/category tokens
        colors = ["red", "blue", "yellow", "green", "orange", "purple", "black", "white", "gray", "brown", "tan"]
        matched_color = next((c for c in colors if c in desc), None)

        categories = [
            "marker", "mug", "can", "box", "bowl", "apple", "tray", "bottle",
            "cube", "cuboid", "cylinder", "disk", "sphere", "pyramid", "container",
        ]
        matched_cat = next((cat for cat in categories if cat in desc), None)

        def _matches_cat(ent: SemanticEntity, cat: str) -> bool:
            lbl = (getattr(ent, "semantic_label", "") or "").lower()
            shp = (getattr(ent, "estimated_shape", "") or "").lower()
            if cat == "container":
                return lbl in ("bowl", "mug", "box", "tray") or shp == "cuboid"
            return cat == lbl or cat == shp or cat in ent.name.lower()

        candidates = list(active_blocks)
        if matched_color:
            candidates = [b for b in candidates if matched_color in b.name.lower()]
        if matched_cat:
            candidates = [b for b in candidates if _matches_cat(b, matched_cat)]

        if (matched_color or matched_cat) and len(candidates) == 1:
            b = candidates[0]
            return GroundingResult(
                success=True,
                entity=b,
                position=tuple(b.position),
                target_id=b.id,
                status="MATCHED",
                message=f"Grounded '{description}' to {b.name} at {b.position}"
            )
        elif (matched_color or matched_cat) and len(candidates) > 1:
            # Disambiguate multiple instances of the same category or identical color
            if "highest" in desc or "top" in desc:
                b = max(candidates, key=lambda x: x.position[1])
                return GroundingResult(True, b, tuple(b.position), b.id, "MATCHED", f"Resolved highest match: {b.name}")
            if "lowest" in desc or "bottom" in desc:
                b = min(candidates, key=lambda x: x.position[1])
                return GroundingResult(True, b, tuple(b.position), b.id, "MATCHED", f"Resolved lowest match: {b.name}")
            if "left" in desc:
                b = min(candidates, key=lambda x: x.position[2])
                return GroundingResult(True, b, tuple(b.position), b.id, "MATCHED", f"Resolved leftmost match: {b.name}")
            if "right" in desc:
                b = max(candidates, key=lambda x: x.position[2])
                return GroundingResult(True, b, tuple(b.position), b.id, "MATCHED", f"Resolved rightmost match: {b.name}")
            if "nearest" in desc or "closest" in desc or "clutter" in desc:
                ref_pos = tcp_pos or (0.0, 0.85, 0.0)
                b = min(candidates, key=lambda x: math.dist(x.position, ref_pos))
                return GroundingResult(True, b, tuple(b.position), b.id, "MATCHED", f"Resolved nearest match: {b.name}")
            if "small" in desc or "tiny" in desc:
                b = min(candidates, key=lambda x: x.bounding_box[0] * x.bounding_box[1] * x.bounding_box[2])
                return GroundingResult(True, b, tuple(b.position), b.id, "MATCHED", f"Resolved smallest match: {b.name}")
            if "large" in desc or "big" in desc:
                b = max(candidates, key=lambda x: x.bounding_box[0] * x.bounding_box[1] * x.bounding_box[2])
                return GroundingResult(True, b, tuple(b.position), b.id, "MATCHED", f"Resolved largest match: {b.name}")
            return GroundingResult(
                success=False,
                status="AMBIGUOUS",
                message=f"Multiple entities matched '{description}' ({len(candidates)} candidates)"
            )

        # 2. Geometric Relations / Spatial Properties
        if "highest" in desc or "top" in desc:
            if active_blocks:
                b = max(active_blocks, key=lambda x: x.position[1])
                return GroundingResult(True, b, tuple(b.position), b.id, "MATCHED", f"Resolved highest block: {b.name}")

        if "lowest" in desc or "bottom" in desc:
            if active_blocks:
                b = min(active_blocks, key=lambda x: x.position[1])
                return GroundingResult(True, b, tuple(b.position), b.id, "MATCHED", f"Resolved lowest block: {b.name}")

        if "nearest" in desc or "closest" in desc:
            ref_pos = tcp_pos or [0.0, 0.85, 0.0]
            if active_blocks:
                b = min(active_blocks, key=lambda x: math.dist(x.position, ref_pos))
                return GroundingResult(True, b, tuple(b.position), b.id, "MATCHED", f"Resolved nearest block to TCP: {b.name}")

        # 3. Static Workcell Landmarks
        if "pad" in desc or "target zone" in desc or "stacking area" in desc:
            pad = self.mapper.entities.get("target_pad")
            pos = tuple(pad.position) if pad else STACK_ORIGIN
            return GroundingResult(True, pad, pos, "target_pad", "MATCHED", "Grounded to Target Pad")

        if "staging" in desc or "safe corridor" in desc:
            return GroundingResult(True, None, SAFE_CORRIDOR_STAGING_SLOT, "staging_slot", "MATCHED", "Grounded to Staging Slot")

        return GroundingResult(
            success=False,
            status="NOT_FOUND",
            message=f"Could not ground target description '{description}' to any tracked entity or landmark"
        )

    def ground_instruction(
        self,
        instruction: str,
        tcp_pos: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[str, Any]:
        """
        Parse a full semantic manipulation instruction (e.g.
        'retrieve the marker from clutter', 'place the small container in the tray')
        into grounded source entity, optional destination entity/position, and action type.
        """
        text = instruction.strip().lower()
        # Split into source and destination clauses if ' inside ', ' into ', ' in ', ' onto ', ' on '
        src_clause = text
        dst_clause = ""
        for prep in (" inside ", " into ", " in ", " onto ", " on "):
            if prep in text:
                parts = text.split(prep, 1)
                src_clause = parts[0]
                dst_clause = parts[1]
                break

        # Strip common verbs, articles, and trailing qualifier clauses
        src_clause = re.sub(r"\bfrom\s+(?:the\s+)?cluttered\s+workspace\b", " ", src_clause)
        src_clause = re.sub(r"\band\s+(?:place|put|drop)\s+it\b", " ", src_clause)
        src_clause = re.sub(
            r"\b(retrieve|pick up|grab|grasp|place|put|move|take|the|a|an|from clutter|in clutter)\b",
            " ",
            src_clause,
        )
        src_res = self.ground(" ".join(src_clause.split()), tcp_pos=tcp_pos)

        dst_res = None
        if dst_clause:
            dst_clause = re.sub(r"\bwithout\s+disturbing\b.*$", " ", dst_clause)
            dst_clause = re.sub(r"\b(the|a|an)\b", " ", dst_clause)
            dst_res = self.ground(" ".join(dst_clause.split()), tcp_pos=tcp_pos)

        return {
            "instruction": instruction,
            "action": "PICK_AND_PLACE" if dst_clause else "PICK",
            "source": src_res,
            "destination": dst_res,
            "success": bool(src_res.success and (dst_res is None or dst_res.success)),
        }


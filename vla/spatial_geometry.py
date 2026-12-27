"""
vla/spatial_geometry.py

Open-Ended 3D Spatial Geometry Engine for AERO.
Synthesizes metric 3D tabletop placement coordinates [X, Y, Z] for novel,
unhurd-of complex tasks (letters, geometric shapes, spatial sorting, custom patterns)
using pretrained basic manipulation skills without hardcoded category restrictions.
"""

import math
import re
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from simulation.constants import (
    TABLE_TOP_Y,
    CUBE_SIZE,
    CUBE_HALF,
    STACK_ORIGIN,
    stack_slot_y,
)

# Metric parameters for tabletop spatial layouts
SLOT_SPACING = 0.060  # 60mm center-to-center: 55mm cube + 5mm inter-cube clearance for gripper jaws
DEFAULT_CENTER_X = 0.37  # Ideal 5-DOF SO-100 kinematic reach sweet spot
DEFAULT_CENTER_Z = 0.00
BASE_SURFACE_Y = TABLE_TOP_Y + CUBE_HALF  # ~0.7475m center of cube on tabletop


def is_within_reach(x: float, y: float, z: float) -> bool:
    """Verifies that a 3D coordinate is safely within the robot's reachable kinematic envelope."""
    planar_radius = math.sqrt(x ** 2 + z ** 2)
    return (
        0.26 <= planar_radius <= 0.52 and
        -0.35 <= z <= 0.35 and
        0.20 <= x <= 0.55 and
        TABLE_TOP_Y <= y <= 1.15
    )


def clamp_to_reach(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Clamps coordinates to the nearest valid point in the physical reachable workspace."""
    planar_radius = math.sqrt(x ** 2 + z ** 2)
    if planar_radius < 0.28:
        scale = 0.28 / max(1e-4, planar_radius)
        x *= scale
        z *= scale
    elif planar_radius > 0.49:
        scale = 0.49 / planar_radius
        x *= scale
        z *= scale
    x = max(0.24, min(0.50, x))
    z = max(-0.30, min(0.30, z))
    y = max(BASE_SURFACE_Y, min(1.10, y))
    return (float(x), float(y), float(z))


class SpatialGeometryEngine:
    """
    Synthesizes kinematically verified 3D target coordinates for arbitrary complex tasks:
    - Letter formations ('D', 'L', 'T', 'C', 'U', 'H', 'O', 'V', 'X', 'Z', etc.)
    - Geometric shapes (triangle, cross, square, circle, diamond, star, enclosure)
    - Spatial sorting & grouping (warm vs cool colors, left vs right, quadrants)
    - Multi-level and custom vertical topologies
    """

    @classmethod
    def get_letter_slots(
        cls,
        letter: str,
        num_blocks: int = 6,
        origin: Tuple[float, float, float] = (DEFAULT_CENTER_X, BASE_SURFACE_Y, DEFAULT_CENTER_Z),
        scale: float = SLOT_SPACING,
    ) -> List[Tuple[float, float, float]]:
        """
        Generates 3D metric coordinates forming a capital letter on the tabletop.
        Default orientation: readable from the front overhead perspective (+X towards user, +Z right).
        """
        ox, oy, oz = origin
        char = letter.upper().strip()
        slots: List[Tuple[float, float, float]] = []

        if char == "D":
            # 6 blocks forming letter D:
            # 3 vertical spine blocks along Z-axis (or X-axis)
            # 3 curved loop blocks to the right
            slots = [
                (ox - scale, oy, oz - scale * 0.7),  # Spine Top
                (ox, oy, oz - scale * 0.7),          # Spine Center
                (ox + scale, oy, oz - scale * 0.7),  # Spine Bottom
                (ox - scale, oy, oz + scale * 0.3),  # Loop Top Right
                (ox, oy, oz + scale * 0.9),          # Loop Apex Outer Right
                (ox + scale, oy, oz + scale * 0.3),  # Loop Bottom Right
            ]

        elif char == "L":
            # 5 or 6 blocks forming letter L
            slots = [
                (ox - scale * 1.5, oy, oz - scale),  # Vertical stem top
                (ox - scale * 0.5, oy, oz - scale),  # Vertical stem mid
                (ox + scale * 0.5, oy, oz - scale),  # Vertical stem lower
                (ox + scale * 1.5, oy, oz - scale),  # Corner base
                (ox + scale * 1.5, oy, oz),          # Base foot 1
                (ox + scale * 1.5, oy, oz + scale),  # Base foot 2
            ]

        elif char == "T":
            # 5 or 6 blocks forming letter T
            slots = [
                (ox - scale * 1.2, oy, oz - scale),    # Top bar left
                (ox - scale * 1.2, oy, oz),            # Top bar center
                (ox - scale * 1.2, oy, oz + scale),    # Top bar right
                (ox - scale * 0.2, oy, oz),            # Stem upper
                (ox + scale * 0.8, oy, oz),            # Stem mid
                (ox + scale * 1.8, oy, oz),            # Stem bottom
            ]

        elif char in ("C", "U"):
            # Open curved enclosure with >= 1.0*scale spacing
            if char == "C":
                slots = [
                    (ox - scale * 1.2, oy, oz + scale * 0.5),
                    (ox - scale * 1.2, oy, oz - scale * 0.5),
                    (ox - scale * 0.2, oy, oz - scale * 0.9),
                    (ox + scale * 0.8, oy, oz - scale * 0.9),
                    (ox + scale * 1.5, oy, oz - scale * 0.1),
                    (ox + scale * 1.5, oy, oz + scale * 0.9),
                ]
            else:  # U
                slots = [
                    (ox - scale * 1.2, oy, oz - scale * 0.8), # Left tip
                    (ox, oy, oz - scale * 0.8),               # Left spine
                    (ox + scale * 1.2, oy, oz - scale * 0.5), # Bottom left
                    (ox + scale * 1.2, oy, oz + scale * 0.5), # Bottom right
                    (ox, oy, oz + scale * 0.8),               # Right spine
                    (ox - scale * 1.2, oy, oz + scale * 0.8), # Right tip
                ]

        elif char == "H":
            # 2 vertical pillars spanned by horizontal crossbar
            slots = [
                (ox - scale, oy, oz - scale),        # Left pillar top
                (ox, oy, oz - scale),                # Left pillar mid
                (ox + scale, oy, oz - scale),        # Left pillar bottom
                (ox, oy, oz),                        # Crossbar center
                (ox - scale, oy, oz + scale),        # Right pillar top
                (ox + scale, oy, oz + scale),        # Right pillar bottom
            ]

        elif char in ("O", "0"):
            # Enclosed ring / loop
            slots = cls.get_shape_slots("circle", num_blocks=6, origin=origin, scale=scale)

        elif char == "V":
            # Diagonal converging lines with clean cube spacing
            slots = [
                (ox - scale * 1.4, oy, oz - scale * 1.1),
                (ox - scale * 0.3, oy, oz - scale * 0.6),
                (ox + scale * 0.8, oy, oz),
                (ox - scale * 0.3, oy, oz + scale * 0.6),
                (ox - scale * 1.4, oy, oz + scale * 1.1),
                (ox - scale * 1.4, oy, oz - scale * 2.2),
            ]

        elif char == "X":
            # Cross intersection
            slots = [
                (ox - scale, oy, oz - scale),
                (ox + scale, oy, oz + scale),
                (ox, oy, oz),
                (ox - scale, oy, oz + scale),
                (ox + scale, oy, oz - scale),
                (ox + scale * 1.6, oy, oz),
            ]

        else:
            # Fallback for any unmapped letter: clean linear line with character offset
            slots = cls.get_shape_slots("line", num_blocks=num_blocks, origin=origin, scale=scale)

        # Truncate or pad to num_blocks and clamp to reachable workspace
        valid_slots = [clamp_to_reach(s[0], s[1], s[2]) for s in slots[:num_blocks]]
        return valid_slots

    @classmethod
    def get_shape_slots(
        cls,
        shape: str,
        num_blocks: int = 6,
        origin: Tuple[float, float, float] = (DEFAULT_CENTER_X, BASE_SURFACE_Y, DEFAULT_CENTER_Z),
        scale: float = SLOT_SPACING,
    ) -> List[Tuple[float, float, float]]:
        """
        Generates 3D metric coordinates forming geometric 2D shapes on the tabletop.
        Supported: 'triangle', 'cross', 'plus', 'square', 'rectangle', 'circle', 'ring',
                   'diamond', 'enclosure', 'line', 'arc'.
        """
        ox, oy, oz = origin
        shape_lower = shape.lower().strip()
        slots: List[Tuple[float, float, float]] = []

        if any(w in shape_lower for w in ("triangle", "triangular")):
            if num_blocks == 3:
                # 3-block flat triangle
                r = scale * 1.1
                for i in range(3):
                    angle = i * (2.0 * math.pi / 3.0) - math.pi / 2.0
                    slots.append((ox + r * math.cos(angle), oy, oz + r * math.sin(angle)))
            else:
                # 6-block flat triangle (3 base, 2 mid, 1 apex on tabletop)
                slots = [
                    (ox + scale, oy, oz - scale),      # Base left
                    (ox + scale, oy, oz),              # Base center
                    (ox + scale, oy, oz + scale),      # Base right
                    (ox, oy, oz - scale * 0.5),        # Mid left
                    (ox, oy, oz + scale * 0.5),        # Mid right
                    (ox - scale, oy, oz),              # Apex
                ]

        elif any(w in shape_lower for w in ("cross", "plus")):
            # 5-block cross / plus sign with 6th block as extra support
            slots = [
                (ox, oy, oz),                        # Center
                (ox - scale, oy, oz),                # Top
                (ox + scale, oy, oz),                # Bottom
                (ox, oy, oz - scale),                # Left
                (ox, oy, oz + scale),                # Right
                (ox + scale * 2.0, oy, oz),          # Extended bottom stem
            ]

        elif any(w in shape_lower for w in ("circle", "ring", "round", "oval")):
            # Radial circular distribution
            radius = scale * 1.15
            for i in range(num_blocks):
                angle = i * (2.0 * math.pi / float(num_blocks))
                slots.append((
                    ox + radius * math.cos(angle),
                    oy,
                    oz + radius * math.sin(angle)
                ))

        elif any(w in shape_lower for w in ("square", "box", "rectangle")):
            # Non-overlapping corners & midpoints (>= 1.0*scale spacing)
            if num_blocks <= 4:
                slots = [
                    (ox - scale * 0.6, oy, oz - scale * 0.6),
                    (ox - scale * 0.6, oy, oz + scale * 0.6),
                    (ox + scale * 0.6, oy, oz + scale * 0.6),
                    (ox + scale * 0.6, oy, oz - scale * 0.6),
                ]
            else:
                slots = [
                    (ox - scale, oy, oz - scale),  # Top left
                    (ox - scale, oy, oz + scale),  # Top right
                    (ox + scale, oy, oz + scale),  # Bottom right
                    (ox + scale, oy, oz - scale),  # Bottom left
                    (ox - scale, oy, oz),          # Top mid
                    (ox + scale, oy, oz),          # Bottom mid
                ]

        elif any(w in shape_lower for w in ("diamond", "rhombus")):
            # Diamond layout
            slots = [
                (ox - scale * 1.3, oy, oz),                # Top vertex
                (ox, oy, oz - scale * 1.3),                # Left vertex
                (ox + scale * 1.3, oy, oz),                # Bottom vertex
                (ox, oy, oz + scale * 1.3),                # Right vertex
                (ox - scale * 0.65, oy, oz - scale * 0.65),# Upper left edge
                (ox + scale * 0.65, oy, oz + scale * 0.65),# Lower right edge
            ]

        elif any(w in shape_lower for w in ("enclosure", "corral", "boundary")):
            # Enclosure with a central clear area
            r = scale * 1.35
            for i in range(num_blocks):
                angle = i * (2.0 * math.pi / float(num_blocks))
                slots.append((
                    ox + r * math.cos(angle),
                    oy,
                    oz + r * math.sin(angle)
                ))

        elif any(w in shape_lower for w in ("spiral", "helix")):
            for i in range(num_blocks):
                angle = i * (math.pi * 0.55)
                r = scale * (0.65 + 0.28 * i)
                slots.append((ox + r * math.cos(angle), oy, oz + r * math.sin(angle)))

        elif any(w in shape_lower for w in ("zigzag", "zig-zag", "zig zag", "wave")):
            half = (num_blocks - 1) / 2.0
            for i in range(num_blocks):
                x_off = (scale * 0.65) if (i % 2 == 0) else (-scale * 0.65)
                slots.append((ox + x_off, oy, oz + (i - half) * scale * 0.92))

        elif "diagonal" in shape_lower:
            half = (num_blocks - 1) / 2.0
            for i in range(num_blocks):
                d = (i - half) * scale * 0.78
                slots.append((ox + d, oy, oz + d))

        elif "grid" in shape_lower or "matrix" in shape_lower:
            cols = 3 if num_blocks >= 5 else 2
            rows = max(1, (num_blocks + cols - 1) // cols)
            for idx in range(num_blocks):
                r_idx = idx // cols
                c_idx = idx % cols
                slots.append((
                    ox + (r_idx - (rows - 1) / 2.0) * scale * 1.05,
                    oy,
                    oz + (c_idx - (cols - 1) / 2.0) * scale * 1.05,
                ))

        else:
            # Default straight line
            half = (num_blocks - 1) / 2.0
            for i in range(num_blocks):
                slots.append((ox, oy, oz + (i - half) * scale))

        return [clamp_to_reach(s[0], s[1], s[2]) for s in slots[:num_blocks]]

    @classmethod
    def get_layered_structure_slots(
        cls,
        layer_counts: List[int],
        origin: Tuple[float, float, float] = (0.40, BASE_SURFACE_Y, DEFAULT_CENTER_Z),
        scale: float = SLOT_SPACING,
    ) -> List[Tuple[float, float, float]]:
        """
        Synthesizes 3D slot coordinates for a multi-layered structure with specified blocks per tier.
        Bottom tier (layer 0) is placed on tabletop, subsequent tiers are stacked directly above.
        """
        ox, oy, oz = origin
        slots: List[Tuple[float, float, float]] = []
        for l_idx, count in enumerate(layer_counts):
            y = oy + l_idx * CUBE_SIZE
            half = (count - 1) / 2.0
            for i in range(count):
                z_offset = (i - half) * scale
                slot = (ox, y, oz + z_offset)
                slots.append(clamp_to_reach(slot[0], slot[1], slot[2]))
        return slots

    @classmethod
    def get_sorting_slots(
        cls,
        sort_mode: str,
        current_blocks: List[Dict[str, Any]],
        origin: Tuple[float, float, float] = (DEFAULT_CENTER_X, BASE_SURFACE_Y, DEFAULT_CENTER_Z),
        scale: float = SLOT_SPACING,
    ) -> Tuple[List[Tuple[float, float, float]], List[str]]:
        """
        Synthesizes spatial partition slots for semantic sorting tasks:
        - "warm_cool": Warm colors (red, orange, yellow) to the right; cool colors (blue, green, purple) to the left.
        - "left_right": Even split into two opposing lateral columns.
        - "front_back": Split into near and far rows.
        - "center_perimeter": 1 central VIP block, 5 perimeter sentinels.
        Returns (target_slots, ordered_block_ids).
        """
        ox, oy, oz = origin
        avail_ids = [b["id"] for b in current_blocks if not b.get("is_grasped")]
        all_blocks = ["block_magenta", "block_orange", "block_yellow", "block_cyan", "block_emerald", "block_purple"]
        pool = [b for b in all_blocks if b in avail_ids] + [b for b in avail_ids if b not in all_blocks]

        slots: List[Tuple[float, float, float]] = []
        ordered_blocks: List[str] = []

        if "warm" in sort_mode or "cool" in sort_mode or "temperature" in sort_mode:
            # Warm colors on the right (Z > 0), Cool colors on the left (Z < 0)
            warm_blocks = [b for b in pool if b in ("block_magenta", "block_orange", "block_yellow")]
            cool_blocks = [b for b in pool if b in ("block_cyan", "block_emerald", "block_purple")]

            # Warm slots: Z = +0.08 to +0.18
            warm_x = ox
            for i, b_id in enumerate(warm_blocks):
                slot = (warm_x + (i - 1) * scale * 0.9, oy, oz + 0.12)
                slots.append(clamp_to_reach(slot[0], slot[1], slot[2]))
                ordered_blocks.append(b_id)

            # Cool slots: Z = -0.08 to -0.18
            cool_x = ox
            for i, b_id in enumerate(cool_blocks):
                slot = (cool_x + (i - 1) * scale * 0.9, oy, oz - 0.12)
                slots.append(clamp_to_reach(slot[0], slot[1], slot[2]))
                ordered_blocks.append(b_id)

        elif "left" in sort_mode or "right" in sort_mode or "sides" in sort_mode or "split" in sort_mode:
            # Split pool into two lateral columns
            half_len = len(pool) // 2
            col_a = pool[:half_len]
            col_b = pool[half_len:]

            for i, b_id in enumerate(col_a):
                slot = (ox + (i - 1) * scale, oy, oz - 0.13)
                slots.append(clamp_to_reach(slot[0], slot[1], slot[2]))
                ordered_blocks.append(b_id)

            for i, b_id in enumerate(col_b):
                slot = (ox + (i - 1) * scale, oy, oz + 0.13)
                slots.append(clamp_to_reach(slot[0], slot[1], slot[2]))
                ordered_blocks.append(b_id)

        else:
            # Front vs Back split
            half_len = len(pool) // 2
            row_front = pool[:half_len]
            row_back = pool[half_len:]

            for i, b_id in enumerate(row_front):
                slot = (ox + 0.08, oy, oz + (i - 1) * scale)
                slots.append(clamp_to_reach(slot[0], slot[1], slot[2]))
                ordered_blocks.append(b_id)

            for i, b_id in enumerate(row_back):
                slot = (ox - 0.08, oy, oz + (i - 1) * scale)
                slots.append(clamp_to_reach(slot[0], slot[1], slot[2]))
                ordered_blocks.append(b_id)

        return slots, ordered_blocks

    @classmethod
    def get_staircase_slots(
        cls,
        num_blocks: int = 6,
        origin: Tuple[float, float, float] = (DEFAULT_CENTER_X, BASE_SURFACE_Y, -0.06),
        scale: float = SLOT_SPACING,
    ) -> List[Tuple[float, float, float]]:
        """
        Synthesizes stepped staircase columns (bottom-up per step) with clean X/Z clearance.
        E.g. 6 blocks -> 3-column staircase (1, 2, 3 height), 3 blocks -> (1, 2).
        """
        ox, oy, oz = origin
        if num_blocks <= 1:
            return [clamp_to_reach(ox, oy, oz)]
        if num_blocks == 2:
            heights = [1, 1]
        elif num_blocks == 3:
            heights = [1, 2]
        elif num_blocks == 4:
            heights = [1, 2, 1]
        elif num_blocks == 5:
            heights = [1, 2, 2]
        else:
            heights = [1, 2, 3]

        slots: List[Tuple[float, float, float]] = []
        max_h = max(heights)
        # Synthesize layer-by-layer (bottom tier first so supports always precede upper steps)
        for layer in range(max_h):
            y = oy + layer * CUBE_SIZE
            for col_idx, col_h in enumerate(heights):
                if layer < col_h:
                    cz = oz + col_idx * (scale * 1.05)
                    slots.append(clamp_to_reach(ox, y, cz))
        return slots[:num_blocks]

    @classmethod
    def resolve_relative_placement(
        cls,
        instruction: str,
        current_blocks: List[Any],
    ) -> Optional[Dict[str, Any]]:
        """
        Resolves relative spatial instructions against live anchor block poses:
        - 'put red on top of green' / 'stack blue onto yellow'
        - 'place orange next to / beside / left of / right of / in front of / behind cyan'
        - 'place magenta between yellow and green'
        Returns dict with subject_id, anchor_ids, relation, target_slot, or None if not relative.
        """
        cmd = (instruction or "").lower().strip()
        if not cmd:
            return None
        if any(w in cmd for w in ("tower", "layer", "tier", "structure", "wall", "distinct", "target pad", "target zone", "landing pad")):
            return None
        if "pyramid" in cmd and any(w in cmd for w in ("build", "make", "assemble", "create", "block pyramid", "cube pyramid", "square pyramid", "stepped")):
            return None

        color_tokens = [
            ("yellow sphere", "block_yellow"), ("yellow ball", "block_yellow"),
            ("orange pyramid", "block_orange"),
            ("green disk", "block_emerald"), ("green disc", "block_emerald"),
            ("blue disk", "block_cyan"), ("blue disc", "block_cyan"),
            ("red cube", "block_magenta"), ("purple cube", "block_purple"),
            ("crimson", "block_magenta"), ("magenta", "block_magenta"), ("red", "block_magenta"),
            ("light blue", "block_cyan"), ("cobalt", "block_cyan"), ("cyan", "block_cyan"), ("blue", "block_cyan"),
            ("yellow", "block_yellow"), ("gold", "block_yellow"), ("sphere", "block_yellow"), ("ball", "block_yellow"),
            ("emerald", "block_emerald"), ("green", "block_emerald"), ("disk", "block_emerald"), ("disc", "block_emerald"),
            ("orange", "block_orange"), ("pyramid", "block_orange"),
            ("purple", "block_purple"), ("violet", "block_purple"),
        ]

        mentions: List[Tuple[int, int, str]] = []
        for alias, bid in color_tokens:
            if alias == "green" and any(p in cmd for p in ("green pad", "green target", "green zone")):
                continue
            for m in re.finditer(rf"\b{re.escape(alias)}\b", cmd):
                if not any(prev_start <= m.start() < prev_end for prev_start, prev_end, _ in mentions):
                    mentions.append((m.start(), m.end(), bid))
        mentions.sort(key=lambda x: x[0])

        ordered_ids: List[str] = []
        for _, _, bid in mentions:
            if bid not in ordered_ids:
                ordered_ids.append(bid)

        if len(ordered_ids) < 2:
            return None

        rel_pat = (
            r"\b(on\s+top\s+of|onto|on\s+to|above|atop|between|to\s+the\s+left\s+of|left\s+of|"
            r"to\s+the\s+right\s+of|right\s+of|in\s+front\s+of|behind|back\s+of|next\s+to|beside|adjacent\s+to|near|alongside|by)\b"
        )
        rel_match = re.search(rel_pat, cmd)
        if not rel_match:
            return None
        # Ensure at least one anchor block color appears AFTER the spatial relation preposition
        if not any(m_start > rel_match.start() for m_start, _, _ in mentions):
            return None

        rel_top = bool(re.search(r"\b(on\s+top\s+of|onto|on\s+to|above|atop)\b", cmd))
        rel_between = "between" in cmd and len(ordered_ids) >= 3
        rel_left = bool(re.search(r"\bto\s+the\s+left\s+of|\bleft\s+of\b", cmd))
        rel_right = bool(re.search(r"\bto\s+the\s+right\s+of|\bright\s+of\b", cmd))
        rel_front = bool(re.search(r"\bin\s+front\s+of|\bnearer\s+than|\bbefore\b", cmd))
        rel_behind = bool(re.search(r"\bbehind\b|\bback\s+of\b", cmd))
        rel_beside = bool(re.search(r"\b(next\s+to|beside|adjacent\s+to|near|alongside|by)\b", cmd))

        if not (rel_top or rel_between or rel_left or rel_right or rel_front or rel_behind or rel_beside):
            return None

        pos_map: Dict[str, Tuple[float, float, float]] = {}
        meta_map: Dict[str, Dict[str, Any]] = {}
        for b in current_blocks:
            bid = b.id if hasattr(b, "id") else b.get("id")
            pos = b.position if hasattr(b, "position") else b.get("position", (0.0, 0.0, 0.0))
            b_height = float(getattr(b, "height", b.get("height", CUBE_SIZE) if isinstance(b, dict) else CUBE_SIZE))
            b_shape = str(getattr(b, "shape", b.get("shape", "cube") if isinstance(b, dict) else "cube"))
            b_stackable = bool(getattr(b, "stackable_top", b.get("stackable_top", True) if isinstance(b, dict) else True))
            if bid:
                pos_map[bid] = (float(pos[0]), float(pos[1]), float(pos[2]))
                meta_map[bid] = {"height": b_height, "shape": b_shape, "stackable_top": b_stackable}

        subject_id = ordered_ids[0]
        anchor_id = ordered_ids[1]
        if subject_id not in pos_map or anchor_id not in pos_map:
            return None

        ax, ay, az = pos_map[anchor_id]
        subj_h = meta_map[subject_id]["height"]
        anch_meta = meta_map[anchor_id]
        y0 = TABLE_TOP_Y + (subj_h * 0.5)
        step_sep = CUBE_SIZE + 0.015  # 70mm safe side-by-side separation for jaws

        if rel_between:
            anchor2_id = ordered_ids[2]
            if anchor2_id in pos_map:
                bx, by, bz = pos_map[anchor2_id]
                raw_slot = ((ax + bx) * 0.5, y0, (az + bz) * 0.5)
                target_slot = clamp_to_reach(*raw_slot)
                return {
                    "subject_id": subject_id,
                    "anchor_ids": [anchor_id, anchor2_id],
                    "relation": "between",
                    "target_slot": target_slot,
                }

        if rel_top:
            if not anch_meta["stackable_top"] or anch_meta["shape"] in ("sphere", "pyramid"):
                return None
            target_y = ay + (anch_meta["height"] * 0.5) + (subj_h * 0.5)
            target_slot = (ax, target_y, az)
            return {
                "subject_id": subject_id,
                "anchor_ids": [anchor_id],
                "relation": "on_top",
                "target_slot": target_slot,
            }

        # Lateral directional offset around anchor
        cand_offsets: List[Tuple[float, float, str]] = []
        if rel_left:
            cand_offsets = [(0.0, -step_sep, "left_of"), (0.0, step_sep, "right_of")]
        elif rel_right:
            cand_offsets = [(0.0, step_sep, "right_of"), (0.0, -step_sep, "left_of")]
        elif rel_front:
            cand_offsets = [(step_sep, 0.0, "in_front_of"), (-step_sep, 0.0, "behind")]
        elif rel_behind:
            cand_offsets = [(-step_sep, 0.0, "behind"), (step_sep, 0.0, "in_front_of")]
        else:
            cand_offsets = [
                (0.0, step_sep, "next_to"),
                (0.0, -step_sep, "next_to"),
                (step_sep, 0.0, "next_to"),
                (-step_sep, 0.0, "next_to"),
            ]

        chosen_slot = None
        chosen_rel = cand_offsets[0][2]
        for dx, dz, rel_name in cand_offsets:
            cx, cy, cz = clamp_to_reach(ax + dx, y0, az + dz)
            if math.hypot(cx - ax, cz - az) < CUBE_SIZE + 0.004:
                continue
            blocked = any(
                bid not in (subject_id, anchor_id)
                and abs(p[1] - y0) < CUBE_SIZE
                and math.hypot(p[0] - cx, p[2] - cz) < CUBE_SIZE + 0.008
                for bid, p in pos_map.items()
            )
            if not blocked:
                chosen_slot = (cx, y0, cz)
                chosen_rel = rel_name
                break

        if chosen_slot is None:
            dx, dz, chosen_rel = cand_offsets[0]
            cx, cy, cz = clamp_to_reach(ax + dx, y0, az + dz)
            chosen_slot = (cx, y0, cz)

        return {
            "subject_id": subject_id,
            "anchor_ids": [anchor_id],
            "relation": chosen_rel,
            "target_slot": chosen_slot,
        }


def parse_multi_layer_spec(instruction: str) -> Optional[List[int]]:
    """
    Parses multi-layer structure commands like:
    - 'make a structure with 2 blocks in the first layer and 2 blocks on top of it'
    - 'make a structure using 4 blocks, 1st layer with 2 blocks and 2nd layer with 2 blocks'
    - 'build a structure with layer 1 having 2 blocks and layer 2 having 2 blocks'
    - 'first layer with 2 blocks and second layer with 2 blocks'
    - 'build 2 layers of 2 blocks each'
    - 'make a 2x2 wall of blocks'
    - 'structure with bottom layer of 2 blocks and top layer of 2 blocks'
    Returns a list of block counts per layer, e.g. [2, 2] (base to top).
    """
    cmd = (instruction or "").lower().strip()
    if not cmd:
        return None

    # Pattern 1: Explicit per-layer declarations
    layer_pat = r'(?:(?:(\d+(?:st|nd|rd|th)?|first|second|third|fourth|bottom|top|base|ground|upper|lower)\s+layer|layer\s*(\d+|one|two|three|four))[a-z\s]*?(\d+|one|two|three|four)\s+(?:blocks?|cubes?))'
    matches = re.findall(layer_pat, cmd)
    num_map = {
        '1': 1, '1st': 1, 'first': 1, 'bottom': 1, 'base': 1, 'ground': 1, 'lower': 1,
        '2': 2, '2nd': 2, 'second': 2, 'top': 2, 'upper': 2,
        '3': 3, '3rd': 3, 'third': 3,
        '4': 4, '4th': 4, 'fourth': 4,
        'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6
    }

    # Case 1: 'N blocks in/on [the] bottom/1st layer ... and M blocks on top [of it]'
    m_top = re.search(
        r'(\d+|one|two|three|four)\s+(?:blocks?|cubes?)\s+(?:in|on|at)\s+(?:the\s+)?'
        r'(?:first|1st|bottom|base|ground|lower)\s*(?:layer)?.*?'
        r'(\d+|one|two|three|four)\s+(?:blocks?|cubes?)\s+(?:on\s+top(?:\s+of\s+it)?|above(?:\s+it)?)',
        cmd
    )
    if m_top:
        c1 = int(m_top.group(1)) if m_top.group(1).isdigit() else num_map.get(m_top.group(1), 2)
        c2 = int(m_top.group(2)) if m_top.group(2).isdigit() else num_map.get(m_top.group(2), 2)
        return [c1, c2]

    # Case 2: Flexible per-layer declarations
    # Supports '1st layer with 2 blocks', 'layer 1 having 2 blocks', '2 blocks in layer 1'
    pat_flexible = (
        r'(?:'
        r'(?:(\d+(?:st|nd|rd|th)?|first|second|third|fourth|bottom|top|base|ground|upper|lower)\s+layer|layer\s*(\d+|one|two|three|four))[a-z\s]*?(\d+|one|two|three|four)\s+(?:blocks?|cubes?)'
        r'|'
        r'(\d+|one|two|three|four)\s+(?:blocks?|cubes?)\s+(?:in|on|at)\s+(?:the\s+)?(\d+(?:st|nd|rd|th)?|first|second|third|fourth|bottom|top|base|ground|upper|lower)\s*(?:layer)?'
        r')'
    )
    matches = re.findall(pat_flexible, cmd)
    if len(matches) >= 2:
        num_map = {
            '1': 1, '1st': 1, 'first': 1, 'bottom': 1, 'base': 1, 'ground': 1, 'lower': 1,
            '2': 2, '2nd': 2, 'second': 2, 'top': 2, 'upper': 2,
            '3': 3, '3rd': 3, 'third': 3,
            '4': 4, '4th': 4, 'fourth': 4,
            'one': 1, 'two': 2, 'three': 3, 'four': 4
        }
        layers = []
        for g1, g2, cnt_a, cnt_b, layer_b in matches:
            if g1 or g2:
                l_term = g1 or g2
                l_num = num_map.get(l_term, len(layers) + 1)
                cnt = int(cnt_a) if cnt_a.isdigit() else num_map.get(cnt_a, 2)
            else:
                l_term = layer_b
                l_num = num_map.get(l_term, len(layers) + 1)
                cnt = int(cnt_b) if cnt_b.isdigit() else num_map.get(cnt_b, 2)
            layers.append((l_num, cnt))
        layers.sort(key=lambda x: x[0])
        return [cnt for _, cnt in layers]

    # Pattern 2: '2 layers of 2 blocks' / '2 layers with 2 blocks each'
    # Case 3: '2 layers of 2 blocks' / '2 layers with 2 blocks each'
    m2 = re.search(r'(\d+|one|two|three)\s+layers?\s+(?:of|with)\s+(\d+|one|two|three)\s+(?:blocks?|cubes?)(?:\s+each)?', cmd)
    if m2:
        num_map = {'one': 1, 'two': 2, 'three': 3, '1': 1, '2': 2, '3': 3}
        nl = num_map.get(m2.group(1), 2)
        nc = num_map.get(m2.group(2), 2)
        return [nc] * nl

    # Pattern 3: '2x2 wall' / '2 by 2 structure' / '2x2 block structure'
    # Case 4: '2x2 wall' / '2 by 2 structure' / '2x2 block structure'
    m3 = re.search(r'(\d+)\s*(?:x|by)\s*(\d+)\s*(?:wall|structure|grid|formation|block)', cmd)
    if m3:
        w = int(m3.group(1))
        h = int(m3.group(2))
        return [w] * h

    return None



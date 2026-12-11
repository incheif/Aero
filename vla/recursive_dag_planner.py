"""
vla/recursive_dag_planner.py

Recursive Subgoal Directed Acyclic Graph (DAG) Task Decomposer for AERO.
Translates complex natural-language manipulation instructions and 3D scene graphs
into a multi-level dependency graph of atomic manipulation primitives.

Features:
- Formal Subgoal DAG schema with preconditions, desired effects, and explicit dependencies.
- Automatic topological dependency derivation (bottom-up structural support invariance).
- Spatial interference detection & prerequisite obstacle clearance generation.
- Dynamic graph repair: runtime splicing of recovery subgoals into the DAG.
- Acyclicity validation, in-degree dependency resolution, and ready node dispatch.
"""

import math
import copy
import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple, Optional, Any, Set
import numpy as np

from simulation.constants import (
    TABLE_TOP_Y,
    CUBE_SIZE,
    CUBE_HALF,
    SAFE_HOVER_Y,
    STACK_ORIGIN,
    STACK_ORIGIN_A,
    STACK_ORIGIN_B,
    SAFE_STAGING_SLOTS,
    get_distinct_tower_origins,
    get_pyramid_slots,
    get_train_slots,
    stack_slot_y,
)
from vla.instruction_interpreter import parse_tower_distribution
from vla.spatial_geometry import SpatialGeometryEngine, parse_multi_layer_spec
from vla.motion_clearance import (
    choose_collision_free_grasp,
    find_accessible_cluster_blocker,
    find_free_staging_slot,
)


@dataclass
class Subgoal:
    """
    Formal representation of a single executable operation in the Hierarchical Plan.
    """
    id: str
    parent_id: Optional[str]
    level: int                           # 0: Root Task, 1: Macro Stage, 2: Atomic Skill
    skill_type: str                      # "APPROACH_GRASP", "COMPLIANT_LIFT", "TRANSIT", "DEPOSIT", "SLIDE", "CLEAR_OBSTACLE"
    required_objects: List[str]          # Object IDs (e.g. ["block_cyan"])
    parameters: Dict[str, Any]           # Metric targets, approach vectors, tolerances
    preconditions: Dict[str, Any]        # Required physical conditions before execution
    desired_effects: Dict[str, Any]      # Post-condition invariants required for completion
    dependencies: List[str]              # IDs of prerequisite subgoals that must be COMPLETED
    status: str = "PENDING"              # PENDING, ACTIVE, COMPLETED, FAILED, RECOVERING, SKIPPED
    verification_criteria: Dict[str, Any] = field(default_factory=dict)
    recovery_strategy: str = "RETRY_PICK"
    retry_count: int = 0
    max_retries: int = 5
    description: str = ""

    @property
    def entity(self) -> Optional[str]:
        return self.required_objects[0] if self.required_objects else None

    @entity.setter
    def entity(self, value: Optional[str]):
        if value:
            self.required_objects = [value]
        else:
            self.required_objects = []

    @property
    def target_pose(self) -> Optional[Tuple[float, float, float]]:
        tgt = self.parameters.get("target_pose") or self.parameters.get("target_position")
        if tgt:
            return tuple(tgt)
        return None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RecursiveDAGPlanner:
    """
    Recursive Task Decomposer & Subgoal DAG Manager for AERO.
    Translates high-level natural language instructions and perceived 3D scene states
    into mathematically sound, non-circular DAGs of executable manipulation primitives.
    """

    def __init__(self):
        self.subgoals: Dict[str, Subgoal] = {}
        self.root_instruction: str = ""
        self.step_counter: int = 0

    def clear(self):
        self.subgoals.clear()
        self.root_instruction = ""
        self.step_counter = 0

    @staticmethod
    def get_blocks_above(block_id: str, current_blocks: List[Any]) -> List[str]:
        """
        Finds all blocks resting on top of or occluding the top-down pick access of block_id.
        Returns a list of occluding block IDs sorted in descending order of Y altitude (topmost first).
        """
        block_dict = {}
        for b in current_blocks:
            bid = b.id if hasattr(b, "id") else b.get("id")
            pos = b.position if hasattr(b, "position") else b.get("position", (0, 0, 0))
            grasped = b.is_grasped if hasattr(b, "is_grasped") else b.get("is_grasped", False)
            if bid and not grasped:
                block_dict[bid] = (pos[0], pos[1], pos[2])

        if block_id not in block_dict:
            return []

        target_x, target_y, target_z = block_dict[block_id]
        above_ids = []
        for other_id, (ox, oy, oz) in block_dict.items():
            if other_id == block_id:
                continue
            dist_xz = math.hypot(ox - target_x, oz - target_z)
            if dist_xz < 0.045 and oy > (target_y + 0.025):
                above_ids.append((oy, other_id))

        # Sort descending by altitude (highest block first)
        above_ids.sort(key=lambda item: -item[0])
        return [bid for _, bid in above_ids]

    def decompose(
        self,
        instruction: str,
        current_blocks: List[Dict[str, Any]],
        custom_slots: Optional[List[Tuple[float, float, float]]] = None,
        preferred_block_ids: Optional[List[str]] = None,
        interpretation: Optional[Dict[str, Any]] = None,
    ) -> List[Subgoal]:
        """
        Recursively compiles an instruction into a Subgoal DAG.
        Derives slots, assigns optimal available blocks, checks for occlusions,
        and builds explicit topological prerequisite dependencies.
        """
        self.clear()
        self.root_instruction = instruction
        inst_lower = instruction.lower()
        interp = interpretation or {}
        action_type = str(interp.get("action_type", "")).upper()

        slots: List[Tuple[float, float, float]] = []
        structure_type = "custom"
        explicit_color_order = bool(preferred_block_ids)

        if not preferred_block_ids and interp.get("target_blocks") and action_type in (
            "STACK_TOWER",
            "PICK_PLACE",
            "BUILD_PYRAMID",
            "BLOCK_TRAIN",
            "MULTI_LAYER_STRUCTURE",
            "RELATIVE_PLACE",
        ):
            preferred_block_ids = list(interp["target_blocks"])

        # Check for pure unstack / deconstruction request
        is_unstack_command = (
            action_type == "UNSTACK_ALL"
            or any(w in inst_lower for w in (
                "unstack", "dismantle", "deconstruct", "disassemble",
                "bring down", "take down", "tear down", "unpack", "un-stack",
                "bring the blocks down", "take the blocks down"
            ))
            or bool(re.search(r"\b(?:unstack|dismantle|deconstruct)\b", inst_lower))
        )

        if is_unstack_command:
            elevated = []
            for b in current_blocks:
                bid = b.id if hasattr(b, "id") else b.get("id")
                pos = b.position if hasattr(b, "position") else b.get("position", (0, 0, 0))
                grasped = b.is_grasped if hasattr(b, "is_grasped") else b.get("is_grasped", False)
                if bid and not grasped and pos[1] > (TABLE_TOP_Y + CUBE_HALF + 0.015):
                    elevated.append((pos[1], bid, pos))

            # Sort descending by Y (highest first)
            elevated.sort(key=lambda x: -x[0])

            reserved_unstack_slots: List[Tuple[float, float, float]] = []
            sim_unstack_blocks = [
                {
                    "id": b.id if hasattr(b, "id") else b.get("id"),
                    "position": list(b.position if hasattr(b, "position") else b.get("position", (0, 0, 0))),
                    "is_grasped": b.is_grasped if hasattr(b, "is_grasped") else b.get("is_grasped", False),
                }
                for b in current_blocks
            ]
            prev_sg_id = None
            for idx, (by, bid, bpos) in enumerate(elevated):
                staging_slot = find_free_staging_slot(
                    sim_unstack_blocks,
                    excluded_slots=reserved_unstack_slots,
                    avoid_xz=(bpos[0], bpos[2]),
                )
                reserved_unstack_slots.append(staging_slot)
                for sb in sim_unstack_blocks:
                    if sb["id"] == bid:
                        sb["position"] = list(staging_slot)
                sg_id = f"unstack_{idx}_{bid}"
                deps = [prev_sg_id] if prev_sg_id else []
                sg = Subgoal(
                    id=sg_id,
                    parent_id="root_task",
                    level=1,
                    skill_type="CLEAR_OBSTACLE",
                    required_objects=[bid],
                    parameters={
                        "block_id": bid,
                        "staging_slot": list(staging_slot),
                    },
                    preconditions={"block_present": True, "gripper_free": True},
                    desired_effects={"obstacle_cleared": True},
                    dependencies=deps,
                    description=f"Unstack {bid} from height Y={by:.3f}m to table staging slot",
                )
                self.subgoals[sg_id] = sg
                prev_sg_id = sg_id

            return list(self.subgoals.values())

        # 1. Structure Geometric Resolution
        letter_match = re.search(r"\b(?:letter|char|character)\s+([a-zA-Z])\b", inst_lower)
        if not letter_match:
            letter_match = re.search(r"\b([a-zA-Z])\s+(?:shape|pattern|letter)\b", inst_lower)
        if not letter_match:
            letter_match = re.search(r"\b(?:shape|make|build|form|assemble|create)\s+(?:a\s+|an\s+)?([a-zA-Z])\s*(?:with|using)?\s*(?:the\s+)?(?:blocks|cubes)?\b", inst_lower)
            if letter_match and letter_match.group(1).lower() in ("a", "i", "to", "in"):
                letter_match = None

        multi_layers = interp.get("layer_counts") if action_type == "MULTI_LAYER_STRUCTURE" else parse_multi_layer_spec(inst_lower)
        is_stairs = bool(interp.get("is_stairs")) or any(w in inst_lower for w in ("stairs", "staircase", "stairway", "stepped columns"))
        multi_tower_match = re.search(r"\b(2|two|3|three|4|four|5|five)\s+(?:distinct\s+|separate\s+|different\s+)?towers?\b", inst_lower)

        # Available ungrasped blocks snapshot for slot resolution & assignment
        avail_blocks: List[str] = []
        for b in current_blocks:
            is_grasped = b.is_grasped if hasattr(b, "is_grasped") else b.get("is_grasped", False)
            b_id = b.id if hasattr(b, "id") else b.get("id")
            if not is_grasped and b_id:
                avail_blocks.append(b_id)

        # Color token parsing from instruction (strictly ordered left-to-right)
        color_aliases = [
            ("crimson", "block_magenta"), ("ruby", "block_magenta"), ("magenta", "block_magenta"), ("red", "block_magenta"),
            ("light blue", "block_cyan"), ("cobalt", "block_cyan"), ("cyan", "block_cyan"), ("blue", "block_cyan"),
            ("yellow", "block_yellow"), ("gold", "block_yellow"),
            ("emerald", "block_emerald"), ("green", "block_emerald"),
            ("orange", "block_orange"),
            ("purple", "block_purple"), ("violet", "block_purple"),
            ("pink", "block_pink"),
        ]
        found_color_mentions: List[Tuple[int, int, str]] = []
        for token, b_id in color_aliases:
            if token == "green" and any(p in inst_lower for p in ("green pad", "green target", "green zone", "green circle")):
                continue
            for m_tok in re.finditer(rf"\b{re.escape(token)}\b", inst_lower):
                if not any(s0 <= m_tok.start() < e0 for s0, e0, _ in found_color_mentions):
                    found_color_mentions.append((m_tok.start(), m_tok.end(), b_id))
        found_color_mentions.sort(key=lambda item: item[0])
        explicit_instruction_colors: List[str] = []
        for _, _, b_id in found_color_mentions:
            if b_id in avail_blocks and b_id not in explicit_instruction_colors:
                explicit_instruction_colors.append(b_id)
        if explicit_instruction_colors:
            explicit_color_order = True

        # Detect relative placement command if not overridden by structural commands
        rel_res = None
        if not custom_slots and not multi_layers and not letter_match and (
            action_type == "RELATIVE_PLACE" or not action_type
        ):
            rel_res = SpatialGeometryEngine.resolve_relative_placement(instruction, current_blocks)

        if custom_slots:
            slots = list(custom_slots)
        elif action_type == "RELATIVE_PLACE" or rel_res is not None:
            structure_type = "relative_place"
            if rel_res and rel_res["subject_id"] in avail_blocks:
                slots = [tuple(rel_res["target_slot"])]
                preferred_block_ids = [rel_res["subject_id"]]
                explicit_color_order = True
            else:
                slots = [(STACK_ORIGIN[0], TABLE_TOP_Y + CUBE_HALF, STACK_ORIGIN[2])]
        elif action_type in ("STACK_DUAL_TOWERS", "STACK_MULTI_TOWERS", "STACK_DISTINCT_TOWERS") or is_stairs or multi_tower_match:
            if is_stairs:
                structure_type = "staircase"
                dist = interp.get("distribution") if interp else None
                stair_count = sum(dist) if dist else len(avail_blocks)
                slots = SpatialGeometryEngine.get_staircase_slots(num_blocks=min(stair_count, len(avail_blocks)))
                if interp.get("tower_blocks_list"):
                    preferred_block_ids = [b for tb in interp["tower_blocks_list"] for b in tb]
            else:
                structure_type = "multi_towers"
                towers_data = interp.get("tower_blocks_list")
                if not towers_data:
                    num_towers = int(multi_tower_match.group(1)) if (multi_tower_match and multi_tower_match.group(1).isdigit()) else {"two": 2, "three": 3, "four": 4, "five": 5}.get(multi_tower_match.group(1) if multi_tower_match else "two", 2)
                    dist = parse_tower_distribution(inst_lower, num_towers)
                    pool = list(explicit_instruction_colors)
                    for bid in avail_blocks:
                        if bid not in pool:
                            pool.append(bid)
                    towers_data = []
                    c_idx = 0
                    for cnt in dist:
                        towers_data.append(pool[c_idx:c_idx + cnt])
                        c_idx += cnt
                origins = get_distinct_tower_origins(len(towers_data))
                slots = []
                flat_blocks: List[str] = []
                for t_idx, tb in enumerate(towers_data):
                    origin = origins[t_idx] if t_idx < len(origins) else STACK_ORIGIN
                    for l_idx, b_id in enumerate(tb):
                        if b_id in avail_blocks and b_id not in flat_blocks:
                            slots.append((origin[0], stack_slot_y(l_idx), origin[2]))
                            flat_blocks.append(b_id)
                preferred_block_ids = flat_blocks
                explicit_color_order = True
        elif multi_layers:
            structure_type = "multi_layer_structure"
            slots = SpatialGeometryEngine.get_layered_structure_slots(multi_layers)
        elif action_type == "BUILD_LETTER" or letter_match:
            char = (interp.get("letter") or (letter_match.group(1) if letter_match else "D")).upper()
            structure_type = f"letter_{char}"
            slots = SpatialGeometryEngine.get_letter_slots(char, num_blocks=len(current_blocks))
        elif action_type == "BUILD_SHAPE" and interp.get("shape_name"):
            s_name = interp["shape_name"]
            structure_type = s_name
            slots = SpatialGeometryEngine.get_shape_slots(s_name, num_blocks=len(current_blocks))
        elif any(w in inst_lower for w in ("triangle", "triangular")):
            structure_type = "triangle"
            slots = SpatialGeometryEngine.get_shape_slots("triangle", num_blocks=len(current_blocks))
        elif any(w in inst_lower for w in ("cross", "plus")):
            structure_type = "cross"
            slots = SpatialGeometryEngine.get_shape_slots("cross", num_blocks=len(current_blocks))
        elif any(w in inst_lower for w in ("circle", "circular", "ring")):
            structure_type = "circle"
            slots = SpatialGeometryEngine.get_shape_slots("circle", num_blocks=len(current_blocks))
        elif any(w in inst_lower for w in ("diamond", "rhombus")):
            structure_type = "diamond"
            slots = SpatialGeometryEngine.get_shape_slots("diamond", num_blocks=len(current_blocks))
        elif any(w in inst_lower for w in ("square", "rectangle", "box pattern")):
            structure_type = "square"
            slots = SpatialGeometryEngine.get_shape_slots("square", num_blocks=len(current_blocks))
        elif any(w in inst_lower for w in ("enclosure", "corral")):
            structure_type = "enclosure"
            slots = SpatialGeometryEngine.get_shape_slots("enclosure", num_blocks=len(current_blocks))
        elif any(w in inst_lower for w in ("spiral", "swirl")):
            structure_type = "spiral"
            slots = SpatialGeometryEngine.get_shape_slots("spiral", num_blocks=len(current_blocks))
        elif any(w in inst_lower for w in ("zigzag", "zig-zag", "zig zag")):
            structure_type = "zigzag"
            slots = SpatialGeometryEngine.get_shape_slots("zigzag", num_blocks=len(current_blocks))
        elif "diagonal" in inst_lower:
            structure_type = "diagonal"
            slots = SpatialGeometryEngine.get_shape_slots("diagonal", num_blocks=len(current_blocks))
        elif any(w in inst_lower for w in ("grid", "matrix")):
            structure_type = "grid"
            slots = SpatialGeometryEngine.get_shape_slots("grid", num_blocks=len(current_blocks))
        elif action_type == "SPATIAL_SORT" or (
            any(w in inst_lower for w in ("sort", "separate", "segregate", "divide", "group", "partition"))
            and any(w in inst_lower for w in ("warm", "cool", "left", "right", "sides"))
        ):
            structure_type = "spatial_sort"
            sort_mode = interp.get("sort_mode") or ("warm_cool" if any(w in inst_lower for w in ("warm", "cool", "temperature")) else "left_right")
            slots, pref_blocks = SpatialGeometryEngine.get_sorting_slots(sort_mode, current_blocks)
            if not preferred_block_ids:
                preferred_block_ids = pref_blocks
            explicit_color_order = True
        elif "bridge" in inst_lower or "arch" in inst_lower:
            structure_type = "arch_bridge"
            # 2 base pillars separated by 58mm (3mm air gap) spanned by a top bridging block
            ox, oz = STACK_ORIGIN[0], STACK_ORIGIN[2]
            y0 = TABLE_TOP_Y + CUBE_HALF
            y1 = y0 + CUBE_SIZE
            spacing = 0.058  # 58mm between centers: pillars don't collide, 55mm top block spans with 26mm overlap
            slots = [
                (ox, y0, oz - spacing / 2.0),  # Pillar 1
                (ox, y0, oz + spacing / 2.0),  # Pillar 2
                (ox, y1, oz),                  # Spanning bridge block
            ]
        elif "cantilever" in inst_lower:
            structure_type = "cantilever"
            ox, oz = STACK_ORIGIN[0], STACK_ORIGIN[2]
            y0 = TABLE_TOP_Y + CUBE_HALF
            y1 = y0 + CUBE_SIZE
            slots = [
                (ox, y0, oz),                  # Foundation
                (ox + CUBE_SIZE * 0.40, y1, oz),# Overhanging cantilever
            ]
        elif action_type == "BUILD_PYRAMID" or "pyramid" in inst_lower:
            structure_type = "pyramid"
            pyr_type = interp.get("pyramid_type")
            if not pyr_type:
                if any(k in inst_lower for k in ("6", "six")):
                    pyr_type = "6_block_stepped"
                elif any(k in inst_lower for k in ("5", "five", "square")):
                    pyr_type = "5_block_square"
                else:
                    pyr_type = "3_block_stepped"
            p_slots = get_pyramid_slots(pyr_type)
            slots = [(float(s[0]), float(s[1]), float(s[2])) for s in p_slots]
        elif action_type == "BLOCK_TRAIN" or any(k in inst_lower for k in ("train", "line", "row")):
            structure_type = "train"
            count = len(interp["target_blocks"]) if (action_type == "BLOCK_TRAIN" and interp.get("target_blocks")) else 4
            if not (action_type == "BLOCK_TRAIN" and interp.get("target_blocks")):
                for num_word, num_val in [("one", 1), ("two", 2), ("three", 3), ("four", 4), ("five", 5), ("six", 6)]:
                    if num_word in inst_lower or str(num_val) in inst_lower:
                        count = num_val
                        break
            t_slots = get_train_slots(num_blocks=count, origin=(0.40, TABLE_TOP_Y, 0.12))
            slots = [(float(s[0]), float(s[1]), float(s[2])) for s in t_slots]
        elif action_type in ("STACK_TOWER", "PICK_PLACE") or "tower" in inst_lower or "stack" in inst_lower:
            structure_type = "tower"
            count = interp.get("layer_count") if interp.get("layer_count") else 3
            if not interp.get("layer_count"):
                for num_word, num_val in [("one", 1), ("two", 2), ("three", 3), ("four", 4), ("five", 5), ("six", 6)]:
                    if num_word in inst_lower or str(num_val) in inst_lower:
                        count = num_val
                        break
            ox, oz = STACK_ORIGIN[0], STACK_ORIGIN[2]
            slots = [(ox, stack_slot_y(i), oz) for i in range(count)]
        elif action_type == "OPEN_ENDED_ARRANGEMENT" or any(w in inst_lower for w in ("arrange", "pattern", "layout", "formation", "organize")) or (
            any(w in inst_lower for w in ("place", "put"))
            and not any(w in inst_lower for w in ("pick", "pad", "target", "zone"))
            and any(w in inst_lower for w in ("all", "blocks", "cubes", "them"))
        ):
            structure_type = "open_ended_layout"
            slots = SpatialGeometryEngine.interpret_open_ended_slots(instruction, len(current_blocks))
        else:
            # Default single pick-place target
            structure_type = "single_pick_place"
            slots = [(STACK_ORIGIN[0], TABLE_TOP_Y + CUBE_HALF, STACK_ORIGIN[2])]

        # 2. Block Assignment (color-aware and reachability checked)
        assigned_blocks: List[str] = []

        if preferred_block_ids:
            for pid in preferred_block_ids:
                if pid in avail_blocks and pid not in assigned_blocks:
                    assigned_blocks.append(pid)

        # Ordered color tokens from instruction
        for b_id in explicit_instruction_colors:
            if b_id in avail_blocks and b_id not in assigned_blocks:
                assigned_blocks.append(b_id)

        # Fill remaining slots with available blocks
        for b_id in avail_blocks:
            if b_id not in assigned_blocks and len(assigned_blocks) < len(slots):
                assigned_blocks.append(b_id)

        # Truncate slots if fewer blocks available
        req_count = min(len(slots), len(assigned_blocks))
        slots = slots[:req_count]
        assigned_blocks = assigned_blocks[:req_count]

        # 3. Sort & Optimize Slot/Block Ordering
        # For non-color-locked 2D planar structures, vacate blocks sitting inside the target
        # footprint FIRST and pair them greedily with their nearest unclaimed target slot.
        # This eliminates self-blocking and lateral trapping (e.g. 'cross' around center).
        is_planar_layout = (
            req_count > 1
            and not custom_slots
            and not explicit_color_order
            and structure_type not in ("tower", "pyramid", "train", "multi_layer_structure", "staircase", "multi_towers", "spatial_sort", "relative_place")
            and all(s[1] <= TABLE_TOP_Y + CUBE_HALF + 0.015 for s in slots)
        )
        if is_planar_layout:
            pos_lookup = {}
            for b in current_blocks:
                bid = b.id if hasattr(b, "id") else b.get("id")
                bpos = b.position if hasattr(b, "position") else b.get("position", (0.0, 0.0, 0.0))
                if bid:
                    pos_lookup[bid] = (float(bpos[0]), float(bpos[1]), float(bpos[2]))

            def _min_slot_dist(bid: str) -> float:
                bx, _, bz = pos_lookup.get(bid, (0.0, 0.0, 0.0))
                return min(math.hypot(bx - s[0], bz - s[2]) for s in slots)

            # Blocks overlapping or near target slots move first (smallest dist to nearest slot)
            blocks_sorted = sorted(assigned_blocks, key=_min_slot_dist)
            unclaimed_slots = list(slots)
            paired_slots: List[Tuple[float, float, float]] = []
            paired_blocks: List[str] = []
            for bid in blocks_sorted:
                bx, _, bz = pos_lookup.get(bid, (0.0, 0.0, 0.0))
                best_s = min(unclaimed_slots, key=lambda s: math.hypot(bx - s[0], bz - s[2]))
                unclaimed_slots.remove(best_s)
                paired_slots.append(best_s)
                paired_blocks.append(bid)
            slots = paired_slots
            assigned_blocks = paired_blocks

        # Sort slots bottom-up by Y coordinate for structural stability while pairing assigned_blocks
        indexed_pairs = sorted(
            enumerate(zip(slots, assigned_blocks)),
            key=lambda item: item[1][0][1],
        )
        indexed_slots = [(orig_idx, pair[0]) for orig_idx, pair in indexed_pairs]
        assigned_blocks = [pair[1] for _, pair in indexed_pairs]

        # 4. Synthesize Subgoals and Calculate Prerequisite Dependencies
        created_subgoals: List[Subgoal] = []
        created_subgoal_ids: List[str] = []
        reserved_staging_slots: List[Tuple[float, float, float]] = [tuple(s) for s in slots]
        sim_blocks: Dict[str, Dict[str, Any]] = {}
        moved_by_subgoal: Dict[str, str] = {}
        for b in current_blocks:
            b_id = b.id if hasattr(b, "id") else b.get("id")
            b_pos = b.position if hasattr(b, "position") else b.get("position", (0, 0, 0))
            b_gr = b.is_grasped if hasattr(b, "is_grasped") else b.get("is_grasped", False)
            if b_id:
                sim_blocks[b_id] = {"id": b_id, "position": list(b_pos), "is_grasped": b_gr}

        for order_idx, (orig_idx, target_slot) in enumerate(indexed_slots):
            block_id = assigned_blocks[order_idx]
            sg_id = f"subgoal_{order_idx}_{block_id}"

            rel_y = target_slot[1] - (TABLE_TOP_Y + CUBE_HALF)
            layer_idx = max(0, int(round(rel_y / CUBE_SIZE)))

            # Dependencies: any block physically underneath this target slot
            deps: List[str] = []
            for prev_idx in range(len(created_subgoals)):
                prev_sg = created_subgoals[prev_idx]
                if "target_slot" not in prev_sg.parameters:
                    continue
                prev_slot = prev_sg.parameters["target_slot"]
                # If prev_slot is at a lower altitude and horizontally close (supports current slot)
                dx = abs(prev_slot[0] - target_slot[0])
                dz = abs(prev_slot[2] - target_slot[2])
                dy = target_slot[1] - prev_slot[1]
                if dy > (CUBE_SIZE * 0.6) and dx < (CUBE_SIZE * 1.1) and dz < (CUBE_SIZE * 1.1):
                    deps.append(prev_sg.id)

            # Prerequisite Check 1: Are there any blocks resting ON TOP of block_id?
            # Must unstack them in top-down sequence before block_id can be picked!
            blocks_above = self.get_blocks_above(block_id, current_blocks)
            prev_above_sg_id = None
            for a_idx, above_id in enumerate(blocks_above):
                clear_above_id = f"unstack_occlusion_{above_id}_for_{block_id}"
                if clear_above_id not in self.subgoals:
                    above_pos = sim_blocks.get(above_id, {}).get("position", (0.0, 0.0, 0.0))
                    staging_slot = find_free_staging_slot(
                        list(sim_blocks.values()),
                        excluded_slots=reserved_staging_slots,
                        avoid_xz=(above_pos[0], above_pos[2]),
                    )
                    reserved_staging_slots.append(staging_slot)
                    if above_id in sim_blocks:
                        sim_blocks[above_id]["position"] = list(staging_slot)
                    above_deps = [prev_above_sg_id] if prev_above_sg_id else []
                    above_sg = Subgoal(
                        id=clear_above_id,
                        parent_id="root_task",
                        level=1,
                        skill_type="CLEAR_OBSTACLE",
                        required_objects=[above_id],
                        parameters={
                            "block_id": above_id,
                            "staging_slot": list(staging_slot),
                        },
                        preconditions={"block_present": True, "gripper_free": True},
                        desired_effects={"obstacle_cleared": True},
                        dependencies=above_deps,
                        description=f"Unstack occluding {above_id} sitting above {block_id} to safe staging",
                    )
                    self.subgoals[clear_above_id] = above_sg
                    created_subgoals.insert(0, above_sg)
                    prev_above_sg_id = clear_above_id
                if clear_above_id not in deps:
                    deps.append(clear_above_id)

            # Prerequisite Check 2: Check simulated live workspace if target slot is currently occupied
            for curr_b_id, sb in list(sim_blocks.items()):
                b_is_grasped = sb.get("is_grasped", False)
                bx, by, bz = sb["position"]
                if curr_b_id != block_id and not b_is_grasped:
                    if (
                        abs(bx - target_slot[0]) < (CUBE_SIZE * 0.75)
                        and abs(bz - target_slot[2]) < (CUBE_SIZE * 0.75)
                        and by >= (target_slot[1] - CUBE_SIZE * 0.5)
                    ):
                        if curr_b_id in moved_by_subgoal:
                            prev_sg = moved_by_subgoal[curr_b_id]
                            if prev_sg not in deps:
                                deps.append(prev_sg)
                            continue
                        # Generate Prerequisite Clearance Subgoal
                        clear_id = f"clear_obstacle_{curr_b_id}"
                        if clear_id not in self.subgoals:
                            staging_slot = find_free_staging_slot(
                                list(sim_blocks.values()),
                                excluded_slots=reserved_staging_slots,
                                avoid_xz=(target_slot[0], target_slot[2]),
                            )
                            reserved_staging_slots.append(staging_slot)
                            if curr_b_id in sim_blocks:
                                sim_blocks[curr_b_id]["position"] = list(staging_slot)
                            clear_sg = Subgoal(
                                id=clear_id,
                                parent_id="root_task",
                                level=1,
                                skill_type="CLEAR_OBSTACLE",
                                required_objects=[curr_b_id],
                                parameters={
                                    "block_id": curr_b_id,
                                    "staging_slot": list(staging_slot),
                                },
                                preconditions={"block_present": True, "gripper_free": True},
                                desired_effects={"obstacle_cleared": True},
                                dependencies=[],
                                description=f"Clear obstructing {curr_b_id} from slot to safe staging",
                            )
                            self.subgoals[clear_id] = clear_sg
                            created_subgoals.insert(0, clear_sg)
                        if clear_id not in deps:
                            deps.append(clear_id)

            # Prerequisite Check 3: Lateral confinement check (only when a neighbor is within 13.5cm)
            if block_id in sim_blocks and not sim_blocks[block_id].get("is_grasped", False):
                b_pos_cur = tuple(sim_blocks[block_id]["position"])
                has_close_neighbor = any(
                    bid != block_id
                    and not bd.get("is_grasped", False)
                    and math.hypot(bd["position"][0] - b_pos_cur[0], bd["position"][2] - b_pos_cur[2]) < 0.135
                    for bid, bd in sim_blocks.items()
                )
                grasp_check = (
                    choose_collision_free_grasp(
                        b_pos_cur,
                        list(sim_blocks.values()),
                        block_id,
                        allow_bias=True,
                    )
                    if has_close_neighbor
                    else {"ok": True}
                )
                if not grasp_check["ok"]:
                    # Check if a raw initial blocker already gets cleared by an earlier planned subgoal
                    raw_pos = next(
                        (
                            tuple(b.position if hasattr(b, "position") else b.get("position", (0, 0, 0)))
                            for b in current_blocks
                            if (b.id if hasattr(b, "id") else b.get("id")) == block_id
                        ),
                        b_pos_cur,
                    )
                    for moved_bid, moved_sg_id in moved_by_subgoal.items():
                        if moved_bid != block_id and moved_sg_id in self.subgoals and moved_sg_id not in deps:
                            orig_b = next(
                                (b for b in current_blocks if (b.id if hasattr(b, "id") else b.get("id")) == moved_bid),
                                None,
                            )
                            if orig_b is not None:
                                ox, _, oz = orig_b.position if hasattr(orig_b, "position") else orig_b.get("position", (0, 0, 0))
                                if math.hypot(ox - raw_pos[0], oz - raw_pos[2]) < 0.14:
                                    deps.append(moved_sg_id)
                    attempted_blockers: Set[str] = {block_id}
                    prev_clear_dep: Optional[str] = None
                    for peel_idx in range(2):
                        grasp_check = choose_collision_free_grasp(
                            tuple(sim_blocks[block_id]["position"]),
                            list(sim_blocks.values()),
                            block_id,
                            allow_bias=True,
                        )
                        if grasp_check["ok"]:
                            break
                        blocker_info = find_accessible_cluster_blocker(
                            block_id,
                            list(sim_blocks.values()),
                            attempted_blockers=attempted_blockers,
                            excluded_slots=reserved_staging_slots,
                        )
                        if blocker_info is None:
                            break
                        blocker_id, staging_slot = blocker_info
                        attempted_blockers.add(blocker_id)
                        if blocker_id in moved_by_subgoal:
                            continue
                        clear_lat_id = f"clear_lateral_{blocker_id}_for_{order_idx}_{peel_idx}"
                        if clear_lat_id not in self.subgoals:
                            reserved_staging_slots.append(staging_slot)
                            sim_blocks[blocker_id]["position"] = list(staging_slot)
                            lat_deps = [prev_clear_dep] if prev_clear_dep else []
                            lat_sg = Subgoal(
                                id=clear_lat_id,
                                parent_id="root_task",
                                level=1,
                                skill_type="CLEAR_OBSTACLE",
                                required_objects=[blocker_id],
                                parameters={
                                    "block_id": blocker_id,
                                    "staging_slot": list(staging_slot),
                                },
                                preconditions={"block_present": True, "gripper_free": True},
                                desired_effects={"obstacle_cleared": True},
                                dependencies=lat_deps,
                                description=f"Clear lateral neighbor {blocker_id} obstructing grasp of {block_id}",
                            )
                            self.subgoals[clear_lat_id] = lat_sg
                            created_subgoals.insert(0, lat_sg)
                            prev_clear_dep = clear_lat_id
                        if clear_lat_id not in deps:
                            deps.append(clear_lat_id)

            if block_id in sim_blocks:
                sim_blocks[block_id]["position"] = list(target_slot)
            moved_by_subgoal[block_id] = sg_id

            subgoal = Subgoal(
                id=sg_id,
                parent_id="root_task",
                level=layer_idx + 1,
                skill_type="DEPOSIT",
                required_objects=[block_id],
                parameters={
                    "block_id": block_id,
                    "target_slot": list(target_slot),
                    "layer": layer_idx,
                    "approach_vector": [0.0, 1.0, 0.0],
                },
                preconditions={
                    "dependencies_satisfied": True,
                    "target_slot_clear": True,
                    "block_available": True,
                },
                desired_effects={
                    "object_at_slot": True,
                    "physically_supported": True,
                    "stably_placed": True,
                },
                dependencies=deps,
                status="PENDING",
                verification_criteria={
                    "max_dist_xz": 0.045,
                    "max_dist_y": 0.030,
                    "max_settle_vel": 0.035,
                    "min_hold_steps": 10,
                },
                description=f"Manipulate {block_id} onto Tier {layer_idx} slot ({target_slot[0]:.3f}, {target_slot[1]:.3f}, {target_slot[2]:.3f})",
            )
            created_subgoals.append(subgoal)
            self.subgoals[sg_id] = subgoal

        # 5. Acyclicity Validation
        if not self.is_acyclic():
            raise ValueError("Synthesized Subgoal DAG contains circular dependencies!")

        return list(self.subgoals.values())

    def is_acyclic(self) -> bool:
        """Kahn's algorithm to verify Directed Acyclic Graph properties."""
        in_degrees = {sg_id: len(sg.dependencies) for sg_id, sg in self.subgoals.items()}
        queue = [sg_id for sg_id, deg in in_degrees.items() if deg == 0]
        visited_count = 0

        # Adjacency: who depends on me
        dependents: Dict[str, List[str]] = {sg_id: [] for sg_id in self.subgoals}
        for sg_id, sg in self.subgoals.items():
            for dep in sg.dependencies:
                if dep in dependents:
                    dependents[dep].append(sg_id)

        while queue:
            curr = queue.pop(0)
            visited_count += 1
            for nxt in dependents.get(curr, []):
                in_degrees[nxt] -= 1
                if in_degrees[nxt] == 0:
                    queue.append(nxt)

        return visited_count == len(self.subgoals)

    def get_ready_subgoals(self) -> List[Subgoal]:
        """Returns all subgoals whose dependencies are 100% COMPLETED and status is PENDING."""
        completed_ids = {sg_id for sg_id, sg in self.subgoals.items() if sg.status == "COMPLETED"}
        ready: List[Subgoal] = []
        for sg in self.subgoals.values():
            if sg.status == "PENDING":
                if all(dep in completed_ids for dep in sg.dependencies):
                    ready.append(sg)
        return ready

    def mark_active(self, subgoal_id: str):
        if subgoal_id in self.subgoals:
            self.subgoals[subgoal_id].status = "ACTIVE"

    def mark_completed(self, subgoal_id: str):
        if subgoal_id in self.subgoals:
            self.subgoals[subgoal_id].status = "COMPLETED"

    def mark_failed(self, subgoal_id: str, reason: str = ""):
        if subgoal_id in self.subgoals:
            sg = self.subgoals[subgoal_id]
            sg.retry_count += 1
            if sg.retry_count < sg.max_retries:
                sg.status = "RECOVERING"
            else:
                sg.status = "FAILED"

    def splice_recovery_subgoal(self, failed_subgoal_id: str, recovery_subgoal: Subgoal):
        """
        Dynamically inserts a recovery subgoal into the active DAG:
        The failed subgoal is updated to depend on the recovery subgoal.
        """
        self.subgoals[recovery_subgoal.id] = recovery_subgoal
        if failed_subgoal_id in self.subgoals:
            failed_sg = self.subgoals[failed_subgoal_id]
            if recovery_subgoal.id not in failed_sg.dependencies:
                failed_sg.dependencies.append(recovery_subgoal.id)
            failed_sg.status = "PENDING"

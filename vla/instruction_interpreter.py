"""
vla/instruction_interpreter.py

Cognitive Instruction Interpreter & Feasibility Validator for Robot Arm VLA.
Pre-processes natural-language commands prior to robotic trajectory planning:
  1. Validates physical feasibility against workcell constraints (block count, rigid body dynamics, non-destructive gripper).
  2. Rejects impossible commands (e.g. tower >5 blocks, break/crush blocks, throw objects, fly).
  3. Recognizes communicative gestures (e.g. wave high, nod, celebrate, point).
  4. Disambiguates tower layer counts (1 to 5) and maps informal colors (e.g. blue->cyan, red->magenta, green->emerald).
  5. Supports optional LLM (Google Gemini) pre-call with robust deterministic offline fallback.
"""

import os
import re
import json
from typing import Dict, List, Any, Optional, Tuple

# Physical constants for validation
MAX_PHYSICAL_BLOCKS = 6
MAX_LAYER_HEIGHT = 6
MAX_DISTINCT_TOWERS = 6

AVAILABLE_BLOCKS = {
    "block_magenta": {"name": "Red Cube", "color": "#FF1E27", "aliases": ["red", "crimson", "ruby", "scarlet", "magenta"]},
    "block_cyan": {"name": "Blue Cube", "color": "#1E60FF", "aliases": ["blue", "cyan", "sky blue", "cobalt", "navy", "teal"]},
    "block_yellow": {"name": "Yellow Cube", "color": "#FFC300", "aliases": ["yellow", "gold", "amber", "lemon"]},
    "block_emerald": {"name": "Green Cube", "color": "#00B341", "aliases": ["green", "emerald", "lime", "mint"]},
    "block_orange": {"name": "Orange Cube", "color": "#FF5500", "aliases": ["orange", "amber", "tangerine"]},
    "block_purple": {"name": "Purple Cube", "color": "#9333EA", "aliases": ["purple", "violet", "indigo", "lavender", "grape"]},
}

COLOR_ALIAS_MAP = {}
for b_id, info in AVAILABLE_BLOCKS.items():
    for alias in info["aliases"]:
        COLOR_ALIAS_MAP[alias] = b_id

from vla.spatial_geometry import parse_multi_layer_spec
from vla.cost_tracker import DEFAULT_MODEL, redact_api_key, sanitize_api_key

# Word-to-number dictionary for parsing natural language numbers
WORD_TO_NUM = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "hundred": 100,
    "single": 1, "double": 2, "triple": 3, "quad": 4, "pair": 2, "dual": 2,
}

def parse_num_token(val: Any) -> Optional[int]:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s.isdigit():
        return int(s)
    if s in WORD_TO_NUM:
        return WORD_TO_NUM[s]
    return None

def parse_tower_distribution(cmd: str, num_towers: int = 2) -> List[int]:
    """
    Parses tower block counts for multi-tower instructions (e.g. '2 of 2 blocks each and one of 1 block').
    Returns a list of integer layer counts for each tower.
    """
    cmd = cmd.lower()
    # Check for composite 'X of Y' patterns (e.g. '2 of 2 blocks each and one of 1 block')
    comp = re.findall(r"(\d+|one|two|three|four|five)\s+of\s+(\d+|one|two|three|four|five)\s*(?:blocks?|cubes?|layers?)?", cmd)
    if comp:
        dist = []
        for count_t, size_t in comp:
            c = parse_num_token(count_t) or 1
            s = parse_num_token(size_t) or 1
            dist.extend([s] * c)
        if dist:
            return dist

    # Check for 'N blocks each'
    m_each = re.search(r"(\d+|one|two|three|four|five)\s*(?:blocks?|layers?|cubes?)?\s*(?:each|per tower)", cmd)
    if m_each:
        per = parse_num_token(m_each.group(1)) or 2
        return [per] * num_towers

    # Default distributions for N towers across 6 blocks
    if num_towers == 2:
        return [3, 3]
    elif num_towers == 3:
        return [2, 2, 2]
    elif num_towers == 4:
        return [2, 2, 1, 1]
    elif num_towers == 5:
        return [2, 1, 1, 1, 1]
    elif num_towers == 6:
        return [1, 1, 1, 1, 1, 1]
    return [6]

# Common words for non-existent items
NON_EXISTENT_OBJECTS = [
    "cup", "coffee", "mug", "apple", "banana", "fruit", "glass", "bottle",
    "pen", "pencil", "knife", "fork", "spoon", "plate", "bowl", "book",
    "laptop", "phone", "sponge", "box", "can", "chair", "wrench", "tool",
    "hammer", "scissors", "paper", "cardboard",
    "coin", "shoe", "cloth", "car", "keys", "wallet", "mirror"
]

class InstructionInterpreter:
    """Pre-processes, validates, and disambiguates natural-language instructions."""

    def __init__(self, api_key: Optional[str] = None, model_name: str = DEFAULT_MODEL):
        raw_key = api_key if api_key is not None else (
            os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
        )
        self.api_key = sanitize_api_key(raw_key)
        self.model_name = (model_name or DEFAULT_MODEL).strip() or DEFAULT_MODEL

    def set_api_key(self, api_key: Optional[str]):
        self.api_key = sanitize_api_key(api_key)

    def set_model(self, model_name: Optional[str]):
        cleaned = (model_name or "").strip()
        if cleaned:
            self.model_name = cleaned

    def interpret(
        self,
        instruction: str,
        observed_inventory: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Interprets the user instruction with cognitive physical feasibility validation.
        Uses `observed_inventory` (from perception) when provided instead of assuming
        the hardcoded 6-cube tabletop.
        """
        raw_cmd = instruction.strip()

        # Step 1: Pre-validation of physical feasibility and workcell affordances
        feasibility_rejection = self._check_physical_feasibility(raw_cmd, observed_inventory=observed_inventory)
        if feasibility_rejection is not None:
            return feasibility_rejection

        # Check if command targets observed YCB / household semantic objects
        if observed_inventory:
            sem_labels = {
                str(o.get("semantic_label") or o.get("category") or o.get("shape") or "").lower()
                for o in observed_inventory
            }
            ycb_cats = {"marker", "can", "box", "mug", "bowl", "apple", "sponge", "tray", "container"}
            cmd_l = raw_cmd.lower()
            if (sem_labels & ycb_cats) or any(re.search(rf"\b{c}\b", cmd_l) for c in ycb_cats if c in sem_labels or c in ("container",)):
                return {
                    "is_possible": True,
                    "status": "OK",
                    "action_type": "SEMANTIC_MANIPULATION",
                    "target_blocks": [],
                    "steps": [{"action": "PERCEIVED_PICK_AND_PLACE", "instruction": raw_cmd}],
                    "reason": "Grounded against current perceived object inventory.",
                    "thought": f"Executing semantic manipulation over observed inventory: {sorted(sem_labels - {''})}",
                }

        # Step 2: LLM Classification if configured
        if self.api_key and getattr(self, "execution_mode", "auto") != "deterministic":
            try:
                llm_result = self._call_llm_interpreter(raw_cmd)
                if llm_result:
                    # Enforce feasibility guardrails on LLM output
                    if llm_result.get("is_possible", True):
                        override = self._check_physical_feasibility(raw_cmd, observed_inventory=observed_inventory)
                        if override is not None:
                            return override
                    return llm_result
            except Exception as e:
                print(f"[InstructionInterpreter] LLM pre-call error: {redact_api_key(e, self.api_key)}. Falling back to rule engine.")

        # Step 3: Deterministic Rule Engine for valid manipulation tasks
        return self._rule_based_interpretation(raw_cmd)

    def _check_physical_feasibility(
        self,
        raw_cmd: str,
        observed_inventory: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Comprehensive cognitive affordance and physical feasibility validator.
        Evaluates the requested command against rigid-body workcell constraints:
          1. Multi-tower landing zone capacity (maximum 2 distinct towers).
          2. Tower height / layer count limits (1 to 5 layers, vertical reach Y <= 1.12m).
          3. Total block inventory capacity (maximum 5 blocks).
          4. Per-color uniqueness inventory (maximum 1 cube per color).
          5. Pyramid geometry constraints (3-block stepped or 5-block square only).
          6. Non-existent colors and objects.
          7. Destructive, ballistic, fluid, chemical, and locomotion actions.
          8. Out-of-workspace boundary violations.
        Returns a rejection dict if infeasible, or None if physically plausible.
        """
        cmd = raw_cmd.lower().strip()

        # -------------------------------------------------------------
        # A. MULTI-TOWER FEASIBILITY: Up to 5 Distinct Towers (Total Blocks <= 5)
        # -------------------------------------------------------------
        tower_qty_matches = re.findall(
            r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|twenty|hundred)\s+"
            r"(?:distinct\s+|separate\s+|different\s+|independent\s+|individual\s+)?towers?\b",
            cmd
        )
        tower_qty_matches += re.findall(
            r"\b(?:build|make|create|assemble|stack|erect)\s+"
            r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
            r"(?:distinct\s+|separate\s+|different\s+|independent\s+|individual\s+)?towers?\b",
            cmd
        )
        tower_qty_matches += re.findall(
            r"\btowers?:\s*(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
            cmd
        )

        for match_val in tower_qty_matches:
            tower_count = parse_num_token(match_val)
            if tower_count is not None:
                if tower_count > MAX_DISTINCT_TOWERS:
                    return {
                        "is_possible": False,
                        "status": "IMPOSSIBLE",
                        "action_type": "REJECTED",
                        "reason": (
                            f"❌ Not Possible: Requested {tower_count} distinct towers, but the workcell only contains "
                            f"{MAX_PHYSICAL_BLOCKS} physical cubes in total. The robot arm can assemble at most {MAX_DISTINCT_TOWERS} distinct towers "
                            f"(each tower requiring at least 1 cube)."
                        ),
                        "thought": f"Command rejected: Requested {tower_count} distinct towers exceeds total physical block inventory ({MAX_PHYSICAL_BLOCKS})."
                    }
                elif tower_count <= 0:
                    return {
                        "is_possible": False,
                        "status": "IMPOSSIBLE",
                        "action_type": "REJECTED",
                        "reason": "❌ Not Possible: Tower count must be a positive number.",
                        "thought": "Command rejected: Non-positive tower count requested."
                    }
                else:
                    distribution = parse_tower_distribution(cmd, tower_count)
                    total_req_blocks = sum(distribution)
                    if total_req_blocks > MAX_PHYSICAL_BLOCKS:
                        return {
                            "is_possible": False,
                            "status": "IMPOSSIBLE",
                            "action_type": "REJECTED",
                            "reason": (
                                f"❌ Not Possible: Building {tower_count} distinct towers with requested breakdown ({' + '.join(str(d) for d in distribution)}) "
                                f"requires {total_req_blocks} blocks, but only {MAX_PHYSICAL_BLOCKS} physical blocks are available in the workcell."
                            ),
                            "thought": f"Command rejected: Multi-tower request requires {total_req_blocks} blocks, exceeding inventory ({MAX_PHYSICAL_BLOCKS})."
                        }

        # -------------------------------------------------------------
        # B. TOWER HEIGHT / LAYER COUNT FEASIBILITY: Maximum 5 Layers
        # -------------------------------------------------------------
        if not any(w in cmd for w in ("pyramid", "pyramind", "stair", "stairs", "staircase", "step", "steps", "distinct tower", "distinct towers", "separate tower", "separate towers", "different tower", "different towers")):
            layer_matches = re.findall(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|hundred)\s*(?:blocks?|layers?|cubes?|tiers?|levels?)\s*(?:high|tall)?\b", cmd)
            layer_matches += re.findall(r"\b(?:tower|stack)\s*(?:of\s*)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", cmd)
            layer_matches += re.findall(r"\b(?:height|tall|high)\s*(?:of\s*)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", cmd)
            layer_matches += re.findall(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)[-\s](?:layer|tier|block|cube)\b", cmd)

            for lm in layer_matches:
                val = parse_num_token(lm)
                if val is not None:
                    if "tower" in lm and "layer" not in lm and "block" not in lm and "cube" not in lm and "tier" not in lm:
                        continue
                    if val > MAX_PHYSICAL_BLOCKS:
                        return {
                            "is_possible": False,
                            "status": "IMPOSSIBLE",
                            "action_type": "REJECTED",
                            "reason": (
                                f"❌ Not Possible: Requested a {val}-layer tower, but the workcell only contains "
                                f"{MAX_PHYSICAL_BLOCKS} physical blocks (Red, Blue, Yellow, Green, Orange, Purple). "
                                f"A tower of {val} layers also exceeds the robot's vertical reach limit (Y ≤ 1.12m)."
                            ),
                            "thought": f"Command rejected: Requested {val}-layer tower exceeds inventory ({MAX_PHYSICAL_BLOCKS}) and vertical kinematic limit."
                        }
                    elif val <= 0:
                        return {
                            "is_possible": False,
                            "status": "IMPOSSIBLE",
                            "action_type": "REJECTED",
                            "reason": "❌ Not Possible: Tower must consist of at least 1 layer.",
                            "thought": "Command rejected: Non-positive layer count requested."
                        }

        # -------------------------------------------------------------
        # C. TOTAL BLOCKS INVENTORY: Maximum 6 Blocks
        # -------------------------------------------------------------
        total_block_matches = re.findall(r"\b(?:use|stack|pick|place|move|with)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s*(?:cubes?|blocks?)\b", cmd)
        for tbm in total_block_matches:
            val = parse_num_token(tbm)
            if val is not None and val > MAX_PHYSICAL_BLOCKS:
                return {
                    "is_possible": False,
                    "status": "IMPOSSIBLE",
                    "action_type": "REJECTED",
                    "reason": (
                        f"❌ Not Possible: Requested {val} blocks, but the workcell only contains "
                        f"{MAX_PHYSICAL_BLOCKS} physical blocks in total (Red, Blue, Yellow, Green, Orange, Purple)."
                    ),
                    "thought": f"Command rejected: Requested {val} blocks exceeds workcell inventory ({MAX_PHYSICAL_BLOCKS})."
                }

        # -------------------------------------------------------------
        # D. DUPLICATE COLOR INVENTORY: Exactly 1 Cube per Color
        # -------------------------------------------------------------
        color_qty_pattern = r"\b(\d+|two|three|four|five|six|seven)\s+(red|crimson|ruby|magenta|blue|cyan|yellow|green|emerald|orange|purple|violet)s?\s*(?:cubes?|blocks?)?\b"
        for match in re.finditer(color_qty_pattern, cmd):
            qty_str, color_str = match.groups()
            qty = parse_num_token(qty_str)
            if qty is not None and qty > 1:
                color_name = AVAILABLE_BLOCKS.get(COLOR_ALIAS_MAP.get(color_str, ""), {}).get("name", color_str.capitalize())
                return {
                    "is_possible": False,
                    "status": "IMPOSSIBLE",
                    "action_type": "REJECTED",
                    "reason": (
                        f"❌ Not Possible: Requested {qty} {color_name}s, but there is only ONE {color_name} "
                        f"in the workcell (1 Red, 1 Blue, 1 Yellow, 1 Green, 1 Orange, 1 Purple)."
                    ),
                    "thought": f"Command rejected: Requested {qty} {color_name}s exceeds single-instance inventory."
                }

        # -------------------------------------------------------------
        # E. NON-EXISTENT COLORS
        # -------------------------------------------------------------
        invalid_colors = ["black", "white", "brown", "gray", "grey", "silver", "beige", "transparent", "clear", "pink", "rose"]
        for ic in invalid_colors:
            if re.search(rf"\b{ic}\b", cmd) and any(k in cmd for k in ("block", "cube", "tower", "stack", "pick", "place", "move", "grab")):
                return {
                    "is_possible": False,
                    "status": "IMPOSSIBLE",
                    "action_type": "REJECTED",
                    "reason": (
                        f"❌ Not Possible: Color '{ic}' does not exist in the workcell. "
                        f"The table contains only 6 cubes: Red (#FF1E27), Blue (#1E60FF), Yellow (#FFC300), Green (#00B341), Orange (#FF5500), and Purple (#9333EA)."
                    ),
                    "thought": f"Command rejected: Color '{ic}' not found in tabletop perception."
                }

        # -------------------------------------------------------------
        # F. PYRAMID FEASIBILITY: 3-Block Stepped, 5-Block Square, or 6-Block Stepped
        # -------------------------------------------------------------
        if any(w in cmd for w in ("pyramid", "pyramind")):
            pyr_num_match = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)[-\s]*(?:blocks?|cubes?|base|layers?)", cmd)
            if pyr_num_match:
                pyr_val = parse_num_token(pyr_num_match.group(1))
                if pyr_val is not None and pyr_val not in (3, 5, 6):
                    return {
                        "is_possible": False,
                        "status": "IMPOSSIBLE",
                        "action_type": "REJECTED",
                        "reason": (
                            f"❌ Not Possible: A pyramid can only be constructed as either a 3-block stepped pyramid "
                            f"(2 base cubes + 1 apex), a 5-block square pyramid (4 base cubes in 2x2 + 1 apex), "
                            f"or a 6-block stepped pyramid (3 base cubes in a row + 2 mid cubes + 1 apex). "
                            f"A {pyr_val}-block pyramid is not geometrically feasible with the available 6 cubes."
                        ),
                        "thought": f"Command rejected: {pyr_val}-block pyramid is geometrically infeasible."
                    }

        # -------------------------------------------------------------
        # G. INFEASIBLE VERBS (Destructive, Ballistic, Locomotion, Fluid, Tools, Surface)
        # -------------------------------------------------------------
        destructive_words = [
            "break", "smash", "crush", "destroy", "cut", "slice", "melt",
            "burn", "tear", "shred", "split", "fracture", "dent", "squash",
            "flatten", "explode", "vaporize", "damage", "bend", "twist", "deform", "compress"
        ]
        for w in destructive_words:
            if re.search(rf"\b{w}\b", cmd):
                if w == "tear" and ("tear down" in cmd or "teardown" in cmd):
                    continue
                return {
                    "is_possible": False,
                    "status": "IMPOSSIBLE",
                    "action_type": "REJECTED",
                    "reason": (
                        f"❌ Not Possible: The user requested to '{w}' an object. "
                        "All tabletop blocks are rigid physical bodies. The robot arm is equipped with "
                        "a parallel-jaw positioning gripper intended for non-destructive pick-and-place manipulation, "
                        "and cannot break, crush, cut, or deform materials."
                    ),
                    "thought": f"Command rejected: Destructive action '{w}' is physically infeasible in this workcell."
                }

        throw_words = ["throw", "toss", "fling", "yeet", "launch", "catapult", "kick", "shoot", "hurl", "lob"]
        for w in throw_words:
            if re.search(rf"\b{w}\b", cmd):
                return {
                    "is_possible": False,
                    "status": "IMPOSSIBLE",
                    "action_type": "REJECTED",
                    "reason": (
                        f"❌ Not Possible: Dynamic throwing ('{w}') is disabled for safety and kinematic stability. "
                        "The robot arm executes controlled, collision-free pick-and-place trajectories."
                    ),
                    "thought": f"Command rejected: Dynamic throwing ('{w}') violates workcell safety limits."
                }

        locomotion_words = [
            "fly", "fly away", "airplane", "drive", "walk", "roll", "leave table",
            "leave room", "take off", "swim", "run", "relocate", "move base", "move table"
        ]
        for w in locomotion_words:
            if re.search(rf"\b{w}\b", cmd):
                return {
                    "is_possible": False,
                    "status": "IMPOSSIBLE",
                    "action_type": "REJECTED",
                    "reason": (
                        f"❌ Not Possible: The robot arm is rigidly mounted to the workcell table pedestal. "
                        "It is an articulated stationary manipulator and cannot fly, drive, walk, or leave the table."
                    ),
                    "thought": f"Command rejected: Robot is stationary and cannot perform '{w}'."
                }

        fluid_words = ["pour", "spill", "fill", "drink", "eat", "cook", "bake", "boil", "freeze", "microwave", "feed", "sip"]
        for w in fluid_words:
            if re.search(rf"\b{w}\b", cmd):
                return {
                    "is_possible": False,
                    "status": "IMPOSSIBLE",
                    "action_type": "REJECTED",
                    "reason": (
                        f"❌ Not Possible: The action '{w}' involves fluids, chemistry, or consumption. "
                        "The robot arm is designed strictly for solid tabletop cube pick-and-place manipulation."
                    ),
                    "thought": f"Command rejected: Action '{w}' is outside physical workcell capabilities."
                }

        adhesion_words = ["glue", "weld", "tape", "paste", "stick together", "screw", "nail", "solder", "fasten"]
        for w in adhesion_words:
            if re.search(rf"\b{w}\b", cmd):
                return {
                    "is_possible": False,
                    "status": "IMPOSSIBLE",
                    "action_type": "REJECTED",
                    "reason": (
                        f"❌ Not Possible: The action '{w}' requires bonding agents or assembly tools. "
                        "Manipulated objects are passive rigid cubes held by gravitational friction."
                    ),
                    "thought": f"Command rejected: Adhesion / bonding action '{w}' is unsupported."
                }

        surface_words = ["paint", "draw", "write", "color", "sketch", "erase", "scrape", "carve"]
        for w in surface_words:
            if re.search(rf"\b{w}\b", cmd) and not any(k in cmd for k in ("colorseek", "color seek")):
                return {
                    "is_possible": False,
                    "status": "IMPOSSIBLE",
                    "action_type": "REJECTED",
                    "reason": (
                        f"❌ Not Possible: Surface alteration ('{w}') requires marking implements. "
                        "The robot arm is equipped only with a parallel-jaw positioning gripper."
                    ),
                    "thought": f"Command rejected: Surface alteration action '{w}' is unsupported."
                }

        # -------------------------------------------------------------
        # H. NON-EXISTENT OBJECTS (checked against observed_inventory when available)
        # -------------------------------------------------------------
        observed_tokens = set()
        if observed_inventory:
            for item in observed_inventory:
                for k in ("semantic_label", "category", "shape", "color", "color_name", "name"):
                    v = str(item.get(k) or "").strip().lower()
                    if v:
                        observed_tokens.update(v.split())
            if "tray" in observed_tokens or "bowl" in observed_tokens:
                observed_tokens.update(("container", "bin"))

        for bad_obj in NON_EXISTENT_OBJECTS:
            if bad_obj in observed_tokens:
                continue
            if re.search(rf"\b{bad_obj}\b", cmd) and not any(k in cmd for k in ("block", "cube", "pad", "table", "arm")):
                inv_desc = ", ".join(sorted(observed_tokens)) if observed_tokens else "Red Cube, Blue Cube, Yellow Cube, Green Cube, Orange Cube"
                return {
                    "is_possible": False,
                    "status": "IMPOSSIBLE",
                    "action_type": "REJECTED",
                    "reason": (
                        f"❌ Not Possible: '{bad_obj}' is not present in the observed workcell. "
                        f"Observed inventory: {inv_desc}."
                    ),
                    "thought": f"Command rejected: Entity '{bad_obj}' not found in 3D perception memory."
                }

        # -------------------------------------------------------------
        # I. OUT-OF-WORKSPACE BOUNDARIES
        # -------------------------------------------------------------
        oob_words = ["floor", "drop on floor", "throw off", "outside table", "off table", "off the table", "ceiling", "wall"]
        for w in oob_words:
            if re.search(rf"\b{w}\b", cmd):
                return {
                    "is_possible": False,
                    "status": "IMPOSSIBLE",
                    "action_type": "REJECTED",
                    "reason": (
                        f"❌ Not Possible: Target placement '{w}' is outside the reachable tabletop manipulation envelope. "
                        "All manipulations must remain within the table boundary [X: -0.55m..0.75m, Z: -0.50m..0.50m]."
                    ),
                    "thought": f"Command rejected: Target '{w}' is outside physical workspace boundary."
                }

        # Feasibility checks passed
        return None

    def _rule_based_interpretation(self, raw_cmd: str) -> Dict[str, Any]:
        """High-precision deterministic parser for validated feasible instructions."""
        cmd = raw_cmd.lower().strip()

        # -------------------------------------------------------------
        # 1. GESTURES: Wave High, Wave, Nod, Point, Celebrate
        # -------------------------------------------------------------
        if any(p in cmd for p in ("wave high", "wave high up", "high wave", "reach up and wave")):
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "GESTURE",
                "gesture_name": "wave_high",
                "thought": "Executing 'Wave High' gesture: Raising end-effector to elevated altitude (Y=1.02m) and sweeping base yaw with synchronized gripper wiggles.",
            }

        if any(p in cmd for p in ("wave", "say hi", "greet", "hello", "hi there")):
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "GESTURE",
                "gesture_name": "wave_high",
                "thought": "Executing 'Wave Hello' gesture: Raising arm into view and oscillating yaw to greet the user.",
            }

        if any(p in cmd for p in ("nod", "agree", "say yes", "annuis")):
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "GESTURE",
                "gesture_name": "nod",
                "thought": "Executing 'Nod' gesture: Articulating wrist pitch up and down rhythmically.",
            }

        if any(p in cmd for p in ("snap", "pinch", "clap", "click gripper", "open and close", "apri e chiudi")):
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "GESTURE",
                "gesture_name": "snap",
                "thought": "Executing 'Snap' gesture: Rapid rhythmic gripper snapping and pinching.",
            }

        if any(p in cmd for p in ("celebrate", "victory", "dance", "cheer")):
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "GESTURE",
                "gesture_name": "celebrate",
                "thought": "Executing 'Victory Celebration' gesture: Elevating arm and cycling gripper grasping.",
            }

        # Dynamic pointing gesture
        point_match = re.search(r"(?:point|aim|punta)\s+(?:at|to|towards|il|al)?\s+(?:the\s+)?(cyan|orange|magenta|yellow|emerald|blue|red|green|pad|target)\b", cmd)
        if point_match:
            target_term = point_match.group(1).lower()
            if target_term in ("pad", "target"):
                return {
                    "is_possible": True,
                    "status": "OK",
                    "action_type": "GESTURE",
                    "gesture_name": "point_pad",
                    "thought": "Executing 'Point at Pad' gesture: Aiming wrist and TCP directly at green landing pad.",
                }
            mapped_color = COLOR_ALIAS_MAP.get(target_term, target_term)
            clean_name = AVAILABLE_BLOCKS.get(mapped_color, {}).get("name", target_term.capitalize())
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "GESTURE",
                "gesture_name": "point",
                "target_name": target_term,
                "thought": f"Executing dynamic pointing gesture targeting {clean_name}.",
            }

        if any(p in cmd for p in ("point at pad", "point to pad", "point target", "point to green pad")):
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "GESTURE",
                "gesture_name": "point_pad",
                "thought": "Executing 'Point at Pad' gesture: Aiming wrist and TCP directly at target landing zone [0.48, 0.72, 0.22].",
            }

        if any(p in cmd for p in ("shake head", "say no", "disagree")):
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "GESTURE",
                "gesture_name": "shake_head",
                "thought": "Executing 'Shake Head' gesture: Articulating base yaw side to side.",
            }

        # -------------------------------------------------------------
        # 6B. COLORSEEK: In-Tab Closed-Loop Visual Servoing
        # -------------------------------------------------------------
        if any(w in cmd for w in ("colorseek", "color seek", "visual servo", "visual servoing", "vision policy", "pixel policy", "blob tracker")):
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "COLORSEEK",
                "thought": "Executing ColorSeek closed-loop visual servoing policy (RGB pixel centroid tracking at 5 Hz).",
            }

        # -------------------------------------------------------------
        # 7. EXPLORATION
        # -------------------------------------------------------------
        if any(w in cmd for w in ("explore", "scan table", "survey", "search", "map table", "frontier")):
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "EXPLORE",
                "thought": "High-level workspace exploration requested. Initiating active multi-quadrant frontier scanning.",
            }

        # -------------------------------------------------------------
        # 7B. CARTESIAN SPATIAL MOTIONS & SWEEPS: Left to Right, Top to Bottom
        # -------------------------------------------------------------
        is_sweep = any(p in cmd for p in (
            "left to right", "right to left", "top to bottom", "bottom to top",
            "sweep", "sweep across", "zigzag", "raster",
            "move left", "move right", "horizontal sweep", "vertical sweep"
        ))
        if is_sweep and not any(w in cmd for w in ("tower", "stack", "cube", "block", "pyramid")):
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "SWEEP_TRAJECTORY",
                "thought": (
                    "Executing continuous Cartesian spatial motion: Sweeping end-effector left to right "
                    "across the table Z-axis and top to bottom along the vertical Y-axis."
                ),
            }

        # -------------------------------------------------------------
        # 8. CLEAR / RESET / REST
        # -------------------------------------------------------------
        is_clear = (
            any(w in cmd for w in ("empty pad", "clear pad", "displace pad", "clear the pad", "clear the table", "reset table", "clear workspace"))
            or (re.search(r"\bclear\b", cmd) and not any(w in cmd for w in ("path clearance", "clearance", "train", "pyramid", "tower", "stack", "letter", "line")))
        )
        if is_clear:
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "CLEAR",
                "thought": "Clearing target pad. Transferring resting blocks back to table perimeter.",
            }

        if any(w in cmd for w in ("rest", "standby", "home pose", "park arm")):
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "REST",
                "thought": "Returning robot arm to home standby configuration.",
            }

        # -------------------------------------------------------------
        # 8A. UNSTACK / DECONSTRUCT EXISTING STRUCTURE
        # -------------------------------------------------------------
        is_unstack = (
            any(p in cmd for p in (
                "unstack", "dismantle", "deconstruct", "disassemble",
                "take down", "bring down", "tear down", "unpack", "un-stack",
                "remove blocks from tower", "remove blocks from the tower",
                "bring the blocks down", "bring blocks down", "take the blocks down",
                "bring down blocks", "take down blocks", "take off the tower",
                "unstack tower", "unstack the tower", "unstack pyramid", "unstack the pyramid"
            ))
            or bool(re.search(r"\b(?:unstack|dismantle|deconstruct|disassemble)\b", cmd))
            or bool(re.search(r"\b(?:bring|take|move)\s+(?:the\s+)?blocks?\s+down\b", cmd))
            or bool(re.search(r"\b(?:bring|take)\s+down\s+(?:the\s+)?(?:tower|pyramid|stack|structure|blocks?)\b", cmd))
        )
        if is_unstack:
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "UNSTACK_ALL",
                "thought": (
                    "Interpreted instruction to deconstruct and unstack existing structure. "
                    "Extracting elevated blocks in top-down sequence (highest altitude first) "
                    "and staging to safe tabletop perimeter buffer slots."
                ),
            }

        # -------------------------------------------------------------
        # 8B. MULTI-TOWERS & STAIRCASE ASSEMBLY (2 to 5 Distinct Towers / Stepped Stairs)
        # -------------------------------------------------------------
        is_stairs = any(w in cmd for w in ("stairs", "staircase", "stairway", "stair", "steps", "stepped columns"))
        is_multi_towers = (
            is_stairs
            or any(p in cmd for p in (
                "2 towers", "two towers", "dual towers", "dual tower",
                "two distinct towers", "2 distinct towers",
                "two separate towers", "2 separate towers",
                "two different towers", "2 different towers",
                "pair of towers",
                "3 towers", "three towers", "triple towers",
                "three distinct towers", "3 distinct towers",
                "three separate towers", "3 separate towers",
                "4 towers", "four towers", "4 distinct towers",
                "5 towers", "five towers", "5 distinct towers",
            ))
            or bool(re.search(r"\b(2|two|3|three|4|four|5|five)\s+(?:distinct\s+|separate\s+|different\s+)?towers?\b", cmd))
        )
        if is_multi_towers:
            if is_stairs:
                # Parse explicit stairs distribution or block count, defaulting to [1, 2, 3] (6 blocks)
                stair_nums = []
                for m in re.findall(r"\b(\d+|one|two|three|four|five|six)\s*(?:blocks?|cubes?|layers?|tiers?|steps?)?\b", cmd):
                    v = parse_num_token(m)
                    if v is not None and v > 0:
                        stair_nums.append(v)
                explicit_block_total = None
                m_blk = re.search(r"\b(\d+|one|two|three|four|five|six)[-\s]+(?:blocks?|cubes?)\b", cmd)
                if m_blk:
                    explicit_block_total = parse_num_token(m_blk.group(1))
                if len(stair_nums) >= 2 and sum(stair_nums) <= MAX_PHYSICAL_BLOCKS:
                    distribution = stair_nums
                elif explicit_block_total == 3:
                    distribution = [1, 2]
                elif explicit_block_total == 4:
                    distribution = [1, 2, 1]
                elif explicit_block_total == 5:
                    distribution = [1, 2, 2]
                else:
                    distribution = [1, 2, 3]
                num_towers = len(distribution)
            else:
                m_towers = re.search(r"\b(2|two|3|three|4|four|5|five)\s+(?:distinct\s+|separate\s+|different\s+)?towers?\b", cmd)
                num_towers = parse_num_token(m_towers.group(1)) if m_towers else 2
                distribution = parse_tower_distribution(cmd, num_towers)

            known_colors = [
                ("red", "block_magenta", "Red Cube"),
                ("blue", "block_cyan", "Blue Cube"),
                ("yellow", "block_yellow", "Yellow Cube"),
                ("green", "block_emerald", "Green Cube"),
                ("orange", "block_orange", "Orange Cube"),
                ("purple", "block_purple", "Purple Cube"),
                ("violet", "block_purple", "Purple Cube"),
                ("cyan", "block_cyan", "Blue Cube"),
                ("magenta", "block_magenta", "Red Cube"),
                ("emerald", "block_emerald", "Green Cube"),
            ]
            found_colors = []
            for alias, b_id, label in known_colors:
                for match in re.finditer(rf"\b{re.escape(alias)}\b", cmd):
                    found_colors.append((match.start(), b_id, label))
            found_colors.sort(key=lambda x: x[0])

            mentioned_b_ids = []
            for _, b_id, _ in found_colors:
                if b_id not in mentioned_b_ids:
                    mentioned_b_ids.append(b_id)

            all_blocks = ["block_cyan", "block_yellow", "block_magenta", "block_emerald", "block_orange", "block_purple"]
            pool = list(mentioned_b_ids)
            for b in all_blocks:
                if b not in pool:
                    pool.append(b)

            tower_blocks_list = []
            curr_idx = 0
            for count in distribution:
                t_blocks = pool[curr_idx:curr_idx + count]
                tower_blocks_list.append(t_blocks)
                curr_idx += count

            desc_parts = []
            for i, tb in enumerate(tower_blocks_list):
                names = [AVAILABLE_BLOCKS.get(b, {}).get("name", b) for b in tb]
                desc_parts.append(f"Step {i+1} ({len(tb)} block{'s' if len(tb) > 1 else ''}: [{', '.join(names)}])" if is_stairs else f"Tower {i+1} ({len(tb)} blocks: [{', '.join(names)}])")

            action = "STACK_DUAL_TOWERS" if len(tower_blocks_list) == 2 else "STACK_MULTI_TOWERS"
            thought = (
                f"Interpreted request for a {len(tower_blocks_list)}-step staircase structure ({' + '.join(str(d) for d in distribution)} blocks total). "
                f"Spatial layout: {'; '.join(desc_parts)}. "
                f"Assembling ascending stepped columns with elevated collision clearance."
                if is_stairs else
                f"Interpreted request for {len(tower_blocks_list)} distinct towers ({' + '.join(str(d) for d in distribution)} blocks). "
                f"Spatial layout: {'; '.join(desc_parts)}. "
                f"Kinematic paths will maintain elevated collision clearance over previously assembled towers."
            )
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": action,
                "is_stairs": is_stairs,
                "num_towers": len(tower_blocks_list),
                "distribution": distribution,
                "tower_blocks_list": tower_blocks_list,
                "tower_a_blocks": tower_blocks_list[0] if len(tower_blocks_list) > 0 else [],
                "tower_b_blocks": tower_blocks_list[1] if len(tower_blocks_list) > 1 else [],
                "thought": thought,
            }

        # -------------------------------------------------------------
        # 8C. PYRAMID ASSEMBLY (Multi-Contact Stepped / Square / 6-Block Pyramid)
        # -------------------------------------------------------------
        _has_rel_prep = bool(re.search(
            r"\b(on\s+top\s+of|onto|on\s+to|above|atop|between|to\s+the\s+left\s+of|left\s+of|"
            r"to\s+the\s+right\s+of|right\s+of|in\s+front\s+of|behind|next\s+to|beside|adjacent\s+to|alongside)\b",
            cmd,
        ))
        if any(w in cmd for w in ("pyramid", "pyramind", "stepped tower", "triangle tower", "triangular tower", "pyramidal")) and (
            not _has_rel_prep or any(w in cmd for w in ("build", "make", "assemble", "create", "block pyramid", "cube pyramid", "square pyramid", "stepped"))
        ):
            is_6_block = any(w in cmd for w in ("6 block", "6-block", "6 cube", "6-cube", "six block", "six cube", "6 blocks", "six blocks", "3 tier", "3-tier", "three tier", "3 layer", "3-layer"))
            is_5_block = any(w in cmd for w in ("5 block", "5-block", "5 cube", "5-cube", "five block", "five cube", "all 5", "square pyramid", "4 base"))
            if is_6_block:
                pyramid_type = "6_block_stepped"
                needed_count = 6
            elif is_5_block:
                pyramid_type = "5_block_square"
                needed_count = 5
            else:
                pyramid_type = "3_block_stepped"
                needed_count = 3

            known_colors = [
                ("red", "block_magenta", "Red Cube"),
                ("blue", "block_cyan", "Blue Cube"),
                ("yellow", "block_yellow", "Yellow Cube"),
                ("green", "block_emerald", "Green Cube"),
                ("orange", "block_orange", "Orange Cube"),
                ("purple", "block_purple", "Purple Cube"),
                ("violet", "block_purple", "Purple Cube"),
                ("cyan", "block_cyan", "Blue Cube"),
                ("magenta", "block_magenta", "Red Cube"),
                ("emerald", "block_emerald", "Green Cube"),
            ]
            found_colors = []
            for alias, b_id, label in known_colors:
                for match in re.finditer(rf"\b{re.escape(alias)}\b", cmd):
                    found_colors.append((match.start(), b_id, label))
            found_colors.sort(key=lambda x: x[0])

            mentioned_b_ids = []
            for _, b_id, _ in found_colors:
                if b_id not in mentioned_b_ids:
                    mentioned_b_ids.append(b_id)

            all_blocks = ["block_cyan", "block_yellow", "block_magenta", "block_emerald", "block_orange", "block_purple"]
            pool = list(mentioned_b_ids)
            for b in all_blocks:
                if b not in pool:
                    pool.append(b)

            pyramid_blocks = pool[:needed_count]
            block_names = [AVAILABLE_BLOCKS.get(b, {}).get("name", b) for b in pyramid_blocks]

            if pyramid_type == "6_block_stepped":
                unused_names = [AVAILABLE_BLOCKS.get(b, {}).get("name", b) for b in pool[6:]]
                leave_msg = f" Remaining block ({', '.join(unused_names)}) remains resting on table." if unused_names else ""
                thought = (
                    f"Interpreted request for a 6-block stepped pyramid. "
                    f"Base layer (3 cubes in a row): [{', '.join(block_names[:3])}]. "
                    f"Middle tier (2 cubes bridging base seams): [{', '.join(block_names[3:5])}]. "
                    f"Apex cap: [{block_names[5]}].{leave_msg} "
                    "Applying zero-impulse vertical descent to preserve multi-contact equilibrium."
                )
            elif pyramid_type == "5_block_square":
                thought = (
                    f"Interpreted request for a 5-block 3D square pyramid. "
                    f"Base layer (2x2 grid): [{', '.join(block_names[:4])}]. "
                    f"Apex cap: [{block_names[4]}]. "
                    "Applying zero-impulse vertical descent to preserve base contact stability."
                )
            else:
                unused_names = [AVAILABLE_BLOCKS.get(b, {}).get("name", b) for b in pool[3:]]
                thought = (
                    f"Interpreted request for a 3-block stepped pyramid. "
                    f"Base layer (touching pair): [{block_names[0]}, {block_names[1]}]. "
                    f"Apex cap: [{block_names[2]}]. "
                    f"Remaining blocks ({', '.join(unused_names)}) remain resting on table."
                )

            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "BUILD_PYRAMID",
                "pyramid_type": pyramid_type,
                "target_blocks": pyramid_blocks,
                "thought": thought,
            }

        # -------------------------------------------------------------
        # 8D. BLOCK TRAIN ASSEMBLY (All Boxes In One Line)
        # -------------------------------------------------------------
        is_train_request = (
            any(w in cmd for w in ("train", "block train", "block-train", "train of blocks", "train formation"))
            or any(w in cmd for w in ("in one line", "in a line", "in a single line", "in a row", "straight line", "single line", "linear formation"))
            or any(w in cmd for w in ("line up all blocks", "line up the blocks", "line up all boxes", "line up all cubes", "arrange blocks in a line", "align all blocks in a line", "line up blocks", "line of blocks", "line of cubes"))
        )
        if is_train_request:
            known_colors = [
                ("red", "block_magenta", "Red Cube"),
                ("blue", "block_cyan", "Blue Cube"),
                ("yellow", "block_yellow", "Yellow Cube"),
                ("green", "block_emerald", "Green Cube"),
                ("orange", "block_orange", "Orange Cube"),
                ("purple", "block_purple", "Purple Cube"),
                ("violet", "block_purple", "Purple Cube"),
                ("cyan", "block_cyan", "Blue Cube"),
                ("magenta", "block_magenta", "Red Cube"),
                ("emerald", "block_emerald", "Green Cube"),
            ]
            found_colors = []
            for alias, b_id, label in known_colors:
                for match in re.finditer(rf"\b{re.escape(alias)}\b", cmd):
                    found_colors.append((match.start(), b_id, label))
            found_colors.sort(key=lambda x: x[0])

            mentioned_b_ids = []
            for _, b_id, _ in found_colors:
                if b_id not in mentioned_b_ids:
                    mentioned_b_ids.append(b_id)

            has_all_blocks = any(w in cmd for w in ("all boxes", "all blocks", "all cubes", "all 6", "all six"))
            if has_all_blocks:
                pool = ["block_cyan", "block_yellow", "block_magenta", "block_emerald", "block_orange", "block_purple"]
                needed_count = 6
            else:
                all_blocks = ["block_cyan", "block_yellow", "block_magenta", "block_emerald", "block_orange", "block_purple"]
                # Filter out color mentions that are purely part of obstruction/clearance explanations
                filtered_b_ids = []
                for _, b_id, _ in found_colors:
                    alias = [a for a, i, _ in known_colors if i == b_id][0]
                    if not re.search(rf"\b{alias}\s+(?:obstructs?|blocks?|clear|remov)", cmd):
                        if b_id not in filtered_b_ids:
                            filtered_b_ids.append(b_id)

                pool = list(filtered_b_ids)
                for b in all_blocks:
                    if b not in pool:
                        pool.append(b)

                train_cnt_match = re.search(r"\b(\d+|one|two|three|four|five|six|seven)[-\s]*(?:blocks?|cubes?|boxes?)", cmd)
                if train_cnt_match:
                    t_cnt = parse_num_token(train_cnt_match.group(1))
                    if t_cnt and 1 <= t_cnt <= MAX_PHYSICAL_BLOCKS:
                        needed_count = t_cnt
                    else:
                        needed_count = len(pool)
                else:
                    needed_count = len(pool)

            train_blocks = pool[:needed_count]
            block_names = [AVAILABLE_BLOCKS.get(b, {}).get("name", b) for b in train_blocks]

            thought = (
                f"Interpreted request for block train assembly ({needed_count} boxes in one line). "
                f"Ordering blocks into a straight line along the tabletop Z-axis: [{', '.join(block_names)}]. "
                f"Applying safe hover transits and precise lateral alignment to form a continuous train."
            )

            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "BLOCK_TRAIN",
                "target_blocks": train_blocks,
                "thought": thought,
            }

        # -------------------------------------------------------------
        # 8E. MULTI-LAYER STRUCTURE (Per-Layer Block Counts, e.g. 2 on bottom, 2 on top)
        # -------------------------------------------------------------
        multi_layers = parse_multi_layer_spec(cmd)
        if multi_layers:
            total_blocks_needed = sum(multi_layers)
            if total_blocks_needed > MAX_PHYSICAL_BLOCKS:
                return {
                    "is_possible": False,
                    "status": "IMPOSSIBLE",
                    "reason": f"Requested {total_blocks_needed} blocks across {len(multi_layers)} tiers, but workcell only has {MAX_PHYSICAL_BLOCKS} blocks.",
                }

            known_colors = [
                ("red", "block_magenta", "Red Cube"),
                ("blue", "block_cyan", "Blue Cube"),
                ("yellow", "block_yellow", "Yellow Cube"),
                ("green", "block_emerald", "Green Cube"),
                ("orange", "block_orange", "Orange Cube"),
                ("purple", "block_purple", "Purple Cube"),
                ("cyan", "block_cyan", "Blue Cube"),
                ("magenta", "block_magenta", "Red Cube"),
                ("emerald", "block_emerald", "Green Cube"),
            ]
            found_colors = []
            for alias, b_id, label in known_colors:
                for match in re.finditer(rf"\b{re.escape(alias)}\b", cmd):
                    found_colors.append((match.start(), b_id, label))
            found_colors.sort(key=lambda x: x[0])

            mentioned_b_ids = []
            for _, b_id, _ in found_colors:
                if b_id not in mentioned_b_ids:
                    mentioned_b_ids.append(b_id)

            all_blocks = ["block_cyan", "block_yellow", "block_magenta", "block_emerald", "block_orange", "block_purple"]
            pool = list(mentioned_b_ids)
            for b in all_blocks:
                if b not in pool:
                    pool.append(b)

            target_blocks = pool[:total_blocks_needed]
            block_names = [AVAILABLE_BLOCKS.get(b, {}).get("name", b) for b in target_blocks]

            thought = (
                f"Interpreted request for a {len(multi_layers)}-layer structure ({total_blocks_needed} blocks total: {multi_layers} per tier). "
                f"Assigned cubes: [{', '.join(block_names)}]. "
                "Establishing base foundation before stacking upper tiers to preserve multi-contact equilibrium."
            )

            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "MULTI_LAYER_STRUCTURE",
                "layer_counts": multi_layers,
                "total_blocks": total_blocks_needed,
                "target_blocks": target_blocks,
                "thought": thought,
            }

        # -------------------------------------------------------------
        # 8F. RELATIVE PLACEMENT (on top of, next to, beside, left/right/between)
        # -------------------------------------------------------------
        _is_structure_cmd = any(w in cmd for w in ("tower", "layer", "tier", "structure", "wall", "distinct", "stair", "target pad", "target zone", "landing pad")) or (
            "pyramid" in cmd and any(w in cmd for w in ("build", "make", "assemble", "create", "block pyramid", "cube pyramid", "square pyramid", "stepped"))
        )
        if not _is_structure_cmd:
            rel_tokens = [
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
            rel_mentions = []
            for alias, b_id in rel_tokens:
                if alias == "green" and any(p in cmd for p in ("green pad", "green target", "green zone", "green circle")):
                    continue
                for match in re.finditer(rf"\b{re.escape(alias)}\b", cmd):
                    if not any(s0 <= match.start() < e0 for s0, e0, _ in rel_mentions):
                        rel_mentions.append((match.start(), match.end(), b_id))
            rel_mentions.sort(key=lambda x: x[0])
            rel_ids = []
            for _, _, b_id in rel_mentions:
                if b_id not in rel_ids:
                    rel_ids.append(b_id)

            rel_match = re.search(
                r"\b(on\s+top\s+of|onto|on\s+to|above|atop|between|to\s+the\s+left\s+of|left\s+of|"
                r"to\s+the\s+right\s+of|right\s+of|in\s+front\s+of|behind|back\s+of|next\s+to|beside|adjacent\s+to|alongside)\b",
                cmd,
            )
            if len(rel_ids) >= 2 and rel_match and any(ms > rel_match.start() for ms, _, _ in rel_mentions):
                subj_id = rel_ids[0]
                anchor_ids = rel_ids[1:3] if "between" in cmd and len(rel_ids) >= 3 else [rel_ids[1]]
                subj_name = AVAILABLE_BLOCKS.get(subj_id, {}).get("name", subj_id)
                anchor_names = [AVAILABLE_BLOCKS.get(a, {}).get("name", a) for a in anchor_ids]
                rel_label = rel_match.group(1)
                if re.search(r"\b(on\s+top\s+of|onto|on\s+to|above|atop)\b", rel_label):
                    after_rel = cmd[rel_match.end():]
                    if re.search(r"\b(sphere|ball|pyramid)\b", after_rel):
                        return {
                            "is_possible": False,
                            "status": "IMPOSSIBLE",
                            "action_type": "REJECTED",
                            "reason": (
                                f"❌ Not Possible: Cannot stack an object on top of {anchor_names[0]} — "
                                "a sphere or pointed pyramid has no flat top support surface."
                            ),
                            "thought": f"Command rejected: {anchor_names[0]} has non-stackable geometry.",
                        }
                return {
                    "is_possible": True,
                    "status": "OK",
                    "action_type": "RELATIVE_PLACE",
                    "target_blocks": [subj_id],
                    "anchor_blocks": anchor_ids,
                    "relation": rel_label,
                    "thought": (
                        f"Interpreted relative spatial placement: positioning {subj_name} "
                        f"{rel_label} {' and '.join(anchor_names)} using live tabletop anchor coordinates."
                    ),
                }

        # -------------------------------------------------------------
        # 10. OPEN-ENDED LETTER FORMATIONS (e.g. 'Letter D', 'make a letter D', 'L shape', 'T shape')
        # -------------------------------------------------------------
        letter_match = re.search(r"\b(?:letter|char|character)\s+([a-zA-Z])\b", cmd)
        if not letter_match:
            letter_match = re.search(r"\b([a-zA-Z])\s+(?:shape|pattern|letter)\b", cmd)
        if not letter_match:
            letter_match = re.search(r"\b(?:shape|make|build|form|assemble|create)\s+(?:a\s+|an\s+)?([a-zA-Z])\s*(?:with|using)?\s*(?:the\s+)?(?:blocks|cubes)?\b", cmd)
            if letter_match and letter_match.group(1).lower() in ("a", "i", "to", "in"):
                letter_match = None

        if letter_match:
            target_char = letter_match.group(1).upper()
            all_blocks = ["block_magenta", "block_cyan", "block_yellow", "block_emerald", "block_orange", "block_purple"]
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "BUILD_LETTER",
                "letter": target_char,
                "target_blocks": all_blocks,
                "thought": (
                    f"Interpreted open-ended instruction for letter formation: Letter '{target_char}'. "
                    f"Synthesizing 3D metric coordinate layout for '{target_char}' on tabletop workspace. "
                    f"Compiling atomic manipulation DAG: Approach -> Compliant Lift -> High Clearance Transit -> Precision Deposit."
                ),
            }

        # -------------------------------------------------------------
        # 11. OPEN-ENDED GEOMETRIC SHAPES (e.g. 'triangle', 'cross', 'spiral', 'zigzag', 'diagonal', 'grid')
        # -------------------------------------------------------------
        shape_keywords = [
            ("triangle", "triangle"),
            ("triangular", "triangle"),
            ("cross", "cross"),
            ("plus sign", "plus"),
            ("plus", "plus"),
            ("circle", "circle"),
            ("circular", "circle"),
            ("ring", "circle"),
            ("diamond", "diamond"),
            ("rhombus", "diamond"),
            ("square", "square"),
            ("rectangle", "square"),
            ("box pattern", "square"),
            ("enclosure", "enclosure"),
            ("corral", "enclosure"),
            ("spiral", "spiral"),
            ("swirl", "spiral"),
            ("zigzag", "zigzag"),
            ("zig-zag", "zigzag"),
            ("zig zag", "zigzag"),
            ("diagonal", "diagonal"),
            ("grid", "grid"),
            ("matrix", "grid"),
        ]
        matched_shape = None
        for kw, s_name in shape_keywords:
            if re.search(rf"\b{re.escape(kw)}\b", cmd):
                matched_shape = s_name
                break

        if matched_shape and not any(w in cmd for w in ("pyramid", "tower", "distinct tower")):
            all_blocks = ["block_cyan", "block_yellow", "block_magenta", "block_emerald", "block_orange", "block_purple"]
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "BUILD_SHAPE",
                "shape_name": matched_shape,
                "target_blocks": all_blocks,
                "thought": (
                    f"Interpreted open-ended geometric shape instruction: '{matched_shape.capitalize()}'. "
                    f"Synthesizing tabletop coordinate slots for '{matched_shape}' within the robot's reachable workspace. "
                    f"Dispatching to Recursive DAG Planner for collision-free trajectory execution."
                ),
            }

        # -------------------------------------------------------------
        # 12. SPATIAL SORTING & PARTITIONING (e.g. 'warm vs cool', 'sort left and right')
        # -------------------------------------------------------------
        is_spatial_sort = (
            any(w in cmd for w in ("sort", "separate", "segregate", "divide", "group", "partition"))
            and any(w in cmd for w in ("warm", "cool", "color", "colors", "left", "right", "sides", "opposite"))
        )
        if is_spatial_sort:
            sort_mode = "warm_cool" if any(w in cmd for w in ("warm", "cool", "temperature")) else "left_right"
            all_blocks = ["block_magenta", "block_orange", "block_yellow", "block_cyan", "block_emerald", "block_purple"]
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "SPATIAL_SORT",
                "sort_mode": sort_mode,
                "target_blocks": all_blocks,
                "thought": (
                    f"Interpreted spatial sorting instruction ({sort_mode}). "
                    f"Synthesizing partitioned landing slots across tabletop quadrants. "
                    f"Sequencing transfer operations to avoid inter-block spatial collisions."
                ),
            }

        # -------------------------------------------------------------
        # 9. TOWER STACKING (Normalized Layer Count & Color Mapping)
        # -------------------------------------------------------------
        # Typo tolerance: "twer", "towr", "stack", "build", "layer"
        is_tower_request = any(w in cmd for w in ("tower", "twer", "towr", "stack", "build", "layer", "tier", "pad"))
        if is_tower_request or any(c in cmd for c in ("cyan", "orange", "magenta", "yellow", "emerald", "blue", "red", "green", "purple", "violet")):
            # Parse requested layer count (1 to 6)
            layer_count = 6
            for lm in re.findall(r"\b(\d+|one|two|three|four|five|six)[-\s]*(?:blocks?|layers?|cubes?|tiers?|levels?)?\b", cmd):
                parsed_val = parse_num_token(lm)
                if parsed_val is not None and 1 <= parsed_val <= MAX_PHYSICAL_BLOCKS:
                    layer_count = parsed_val
                    break

            # Word regex checks for 1 to 6
            if re.search(r"\b(1|one|single)\s*(layer|block|tier|level|cube)\b", cmd) or "1 layer" in cmd or "1-layer" in cmd or "one layer" in cmd:
                layer_count = 1
            elif re.search(r"\b(2|two|double)\s*(layer|block|tier|level|cube)\b", cmd) or "2 layer" in cmd or "2-layer" in cmd or "two layer" in cmd or "stack 2" in cmd:
                layer_count = 2
            elif re.search(r"\b(3|three|triple)\s*(layer|block|tier|level|cube)\b", cmd) or "3 layer" in cmd or "3-layer" in cmd or "three layer" in cmd or "stack 3" in cmd:
                layer_count = 3
            elif re.search(r"\b(4|four|quad)\s*(layer|block|tier|level|cube)\b", cmd) or "4 layer" in cmd or "4-layer" in cmd or "four layer" in cmd or "stack 4" in cmd:
                layer_count = 4
            elif re.search(r"\b(5|five)\s*(layer|block|tier|level|cube)\b", cmd) or "5 layer" in cmd or "5-layer" in cmd or "five layer" in cmd or "stack 5" in cmd:
                layer_count = 5
            elif re.search(r"\b(6|six|all)\s*(layer|block|tier|level|cube)\b", cmd) or "6 layer" in cmd or "6-layer" in cmd or "all 6" in cmd or "all blocks" in cmd or "all cubes" in cmd:
                layer_count = 6

            # If user explicitly asked for single pick without stacking words
            if layer_count == 6 and not any(w in cmd for w in ("tower", "twer", "towr", "stack", "build", "all", "6")) and any(c in cmd for c in ("pick", "move", "place", "grab", "transfer")):
                layer_count = 1

            # Extract color sequence mentioned by user
            color_mentions = []
            notes = []

            known_colors = [
                ("red", "block_magenta", "Red Cube"),
                ("crimson", "block_magenta", "Red Cube"),
                ("ruby", "block_magenta", "Red Cube"),
                ("magenta", "block_magenta", "Red Cube"),
                ("blue", "block_cyan", "Blue Cube"),
                ("cyan", "block_cyan", "Blue Cube"),
                ("cobalt", "block_cyan", "Blue Cube"),
                ("light blue", "block_cyan", "Blue Cube"),
                ("yellow", "block_yellow", "Yellow Cube"),
                ("gold", "block_yellow", "Yellow Cube"),
                ("green", "block_emerald", "Green Cube"),
                ("emerald", "block_emerald", "Green Cube"),
                ("orange", "block_orange", "Orange Cube"),
                ("purple", "block_purple", "Purple Cube"),
                ("violet", "block_purple", "Purple Cube"),
            ]

            found_items = []
            for alias, b_id, label in known_colors:
                # Avoid matching "green pad" as the green block
                if alias == "green" and any(p in cmd for p in ("green pad", "green target", "green zone", "green circle")):
                    continue
                # Find all occurrences of this alias as a whole word
                pattern = rf"\b{re.escape(alias)}\b"
                for match in re.finditer(pattern, cmd):
                    found_items.append((match.start(), b_id, alias, label))

            # Sort by order of appearance in instruction
            found_items.sort(key=lambda x: x[0])

            target_blocks = []
            for _, b_id, alias, label in found_items:
                if b_id not in target_blocks:
                    target_blocks.append(b_id)
                    if "mapped from" in label:
                        notes.append(label)

            # Fill in remaining blocks up to layer_count
            default_priority = ["block_cyan", "block_orange", "block_magenta", "block_yellow", "block_emerald", "block_purple"]
            for def_id in default_priority:
                if len(target_blocks) >= layer_count:
                    break
                if def_id not in target_blocks:
                    target_blocks.append(def_id)

            # Strict truncate to requested layer_count!
            target_blocks = target_blocks[:layer_count]

            notes_str = f" [Notes: {'; '.join(notes)}]" if notes else ""
            block_names = [AVAILABLE_BLOCKS[b]["name"] for b in target_blocks]
            thought = (
                f"Interpreted request for a {layer_count}-layer tower assembly on the target pad. "
                f"Sequence (base to top): {' -> '.join(block_names)}.{notes_str} "
                f"Remaining {MAX_PHYSICAL_BLOCKS - layer_count} block(s) will remain resting on the tabletop."
            )

            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "STACK_TOWER" if layer_count > 1 else "PICK_PLACE",
                "layer_count": layer_count,
                "target_blocks": target_blocks,
                "clarification_notes": notes,
                "thought": thought,
            }

        # -------------------------------------------------------------
        # 13. GENERAL OPEN-ENDED SPATIAL ARRANGEMENT (Novel Unseen Complex Tasks)
        # -------------------------------------------------------------
        is_general_arrangement = (
            any(w in cmd for w in ("arrange", "pattern", "layout", "formation", "place the blocks", "put the blocks", "organize", "position the cubes", "construct a"))
            and any(w in cmd for w in ("blocks", "cubes", "boxes", "table", "layout", "pattern"))
        )
        if is_general_arrangement:
            all_blocks = ["block_cyan", "block_yellow", "block_magenta", "block_emerald", "block_orange", "block_purple"]
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "OPEN_ENDED_ARRANGEMENT",
                "instruction": raw_cmd,
                "target_blocks": all_blocks,
                "thought": (
                    f"Interpreted novel spatial arrangement task: '{raw_cmd}'. "
                    f"Generating optimal non-overlapping 3D coordinates on the tabletop. "
                    f"Compiling atomic manipulation DAG with H-JEPA energy validation."
                ),
            }

        # Check if user explicitly requested full 6-block assembly
        is_explicit_full_stack = any(w in cmd for w in (
            "stack all", "build all", "assemble all", "stack everything", "all blocks",
            "all 6", "6 blocks", "6-block", "6 layer", "6-layer", "6 cubes", "six blocks"
        ))
        if is_explicit_full_stack:
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "STACK_TOWER",
                "layer_count": 6,
                "target_blocks": ["block_cyan", "block_orange", "block_magenta", "block_yellow", "block_emerald", "block_purple"],
                "thought": f"Interpreted full assembly instruction: '{raw_cmd}'. Planning full 6-block assembly on target pad.",
            }

        # Otherwise reject unrecognized / ambiguous commands cleanly
        return {
            "is_possible": False,
            "status": "IMPOSSIBLE",
            "action_type": "REJECTED",
            "reason": (
                f"❌ Unrecognized Command: Could not extract an actionable manipulation task, gesture, or spatial trajectory from '{raw_cmd}'. "
                "Supported commands include stacking towers (e.g. 'Make a 3-layer tower', '3 distinct towers: 2, 2, and 1 blocks'), "
                "pyramids, spatial motions ('move left to right and top to bottom'), visual servoing ('ColorSeek'), exploration, or gestures ('wave high', 'nod')."
            ),
            "thought": f"Command rejected: Instruction '{raw_cmd}' does not match supported manipulation or motion primitives."
        }

    def _call_llm_interpreter(self, raw_cmd: str) -> Optional[Dict[str, Any]]:
        """Invokes Google Gemini with structured JSON prompt for cognitive classification."""
        # Use per-request google-genai Client so API keys never leak into module-global SDK config
        try:
            import google.genai as genai
            client = genai.Client(api_key=self.api_key)
        except Exception as e:
            print(f"[InstructionInterpreter] GenAI client init error: {redact_api_key(e, self.api_key)}")
            return None

        prompt = f"""You are the cognitive natural-language instruction pre-processor for an autonomous 5-DOF table-mounted robot arm workcell.
Workcell Constraints:
- Available Blocks: Exactly 6 rigid cubes (1 of each color):
  1. Red Cube (#FF1E27; aliases: red, crimson, ruby, magenta)
  2. Blue Cube (#1E60FF; aliases: blue, cyan, cobalt)
  3. Yellow Cube (#FFC300; aliases: yellow, gold)
  4. Green Cube (#00B341; aliases: green, emerald)
  5. Orange Cube (#FF5500; aliases: orange)
  6. Purple Cube (#9333EA; aliases: purple, violet)
- Available Landing Zones:
  - 1 Central Target Pad (for 1 single tower or pyramid)
  - Dedicated Isolated Landing Zones for distinct multi-towers
- Robot Physical Limits:
  - Stationary, rigidly table-mounted (CANNOT fly, drive, roll, leave the table)
  - Non-destructive parallel-jaw gripper (CANNOT break, crush, cut, melt, destroy blocks)
  - Controlled speed (CANNOT throw or launch objects)
  - Maximum 6 blocks total (towers > 6 layers, or requests for > 6 blocks, are physically IMPOSSIBLE)
  - Maximum 1 cube per color (requests for 2 red cubes, etc. are physically IMPOSSIBLE)
- Structural primitives supported:
  - "MULTI_LAYER_STRUCTURE": multi-tiered structures with specified blocks per layer (e.g. 2 blocks in layer 1 and 2 blocks on top -> layer_counts: [2, 2]).
  - "UNSTACK_ALL": unstacking/dismantling an existing tower or structure down to the tabletop.
  - "BUILD_PYRAMID": 3-block stepped, 5-block square, or 6-block stepped pyramid.
  - "BLOCK_TRAIN": aligns all boxes in one line.
  - "BUILD_LETTER": creates 2D tabletop letter formation (e.g. 'D', 'L', 'T', 'H', 'C', 'U', etc.).
  - "BUILD_SHAPE": creates 2D geometric patterns (triangle, cross, circle, square, diamond, enclosure, spiral, zigzag, diagonal, grid).
  - "RELATIVE_PLACE": places one block relative to anchor block(s) (on top of, next to, beside, left of, right of, in front of, behind, between).
  - "SPATIAL_SORT": sorts and partitions blocks (e.g. warm vs cool colors, left vs right).
  - "OPEN_ENDED_ARRANGEMENT": novel unseen spatial manipulation layout.
- Gestures supported: "wave_high", "wave_hello", "nod", "celebrate", "point_pad", "shake_head".

User Instruction: "{raw_cmd}"

Determine:
1. Is this command physically possible and safe?
   - If user asks for tower > 6 layers, duplicate colors, break/destroy blocks, throw objects, fly, or items not on table -> "is_possible": false with a clear explanation in "reason".
   - If user asks for multi-layer structure (e.g. 2 blocks on first layer and 2 blocks on top) -> "is_possible": true, "action_type": "MULTI_LAYER_STRUCTURE", "layer_counts": [2, 2].
   - If user asks to unstack or bring blocks down from tower -> "is_possible": true, "action_type": "UNSTACK_ALL".
   - If user asks for gestures ("wave high", "nod", "say hi", etc.) -> "is_possible": true, "action_type": "GESTURE", "gesture_name": "wave_high" (or appropriate gesture).
   - If user asks for pyramid -> "is_possible": true, "action_type": "BUILD_PYRAMID".
   - If user asks for block train or line of boxes -> "is_possible": true, "action_type": "BLOCK_TRAIN".
   - If user asks for letter -> "is_possible": true, "action_type": "BUILD_LETTER", "letter": "D" (or specified letter).
   - If user asks for geometric shape -> "is_possible": true, "action_type": "BUILD_SHAPE", "shape_name": "triangle" (or shape).
   - If user asks for spatial sorting -> "is_possible": true, "action_type": "SPATIAL_SORT", "sort_mode": "warm_cool" (or mode).
   - If user asks to build a tower with N layers -> "is_possible": true, "action_type": "STACK_TOWER", "layer_count": N.

Respond with ONLY a JSON object with this format:
{{
  "is_possible": true or false,
  "status": "OK" or "IMPOSSIBLE",
  "reason": "Clear explanation if impossible",
  "action_type": "MULTI_LAYER_STRUCTURE" or "UNSTACK_ALL" or "RELATIVE_PLACE" or "STACK_TOWER" or "BUILD_LETTER" or "BUILD_SHAPE" or "SPATIAL_SORT" or "OPEN_ENDED_ARRANGEMENT" or "STACK_DUAL_TOWERS" or "STACK_MULTI_TOWERS" or "BUILD_PYRAMID" or "BLOCK_TRAIN" or "GESTURE" or "EXPLORE" or "CLEAR" or "REST" or "REJECTED",
  "layer_counts": [2, 2] or null,
  "gesture_name": "wave_high" or null,
  "layer_count": 3 or null,
  "letter": "D" or null,
  "shape_name": "triangle" or null,
  "sort_mode": "warm_cool" or null,
  "target_blocks": ["block_magenta", "block_cyan", "block_yellow"] or [],
  "thought": "Your cognitive reasoning explanation"
}}
"""
        response_text = ""
        try:
            resp = client.models.generate_content(model=self.model_name, contents=prompt)
            response_text = resp.text or ""
        except Exception as e:
            print(f"[InstructionInterpreter] Gemini API error: {redact_api_key(e, self.api_key)}")
            return None

        json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                if "is_possible" in parsed:
                    # Run deterministic physical feasibility validation as hard guardrail override
                    override = self._check_physical_feasibility(raw_cmd)
                    if override is not None:
                        return override
                    return parsed
            except Exception:
                pass
        return None

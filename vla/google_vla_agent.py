"""
Google Vision-Language-Action (VLA) Agent for Robot Arm Manipulation.
Replaces local LLM (Gemma) with Google's multimodal VLA paradigm (Gemini 2.5 Flash / Gemini 2.0 / RT-style VLA).
Ingests visual camera frames + high-level natural language instructions + 3D spatial memory,
and outputs cognitive reasoning, visual grounding, and robotic action primitives.
"""

import os
import json
import re
import math
from typing import Dict, List, Any, Optional, Tuple
from PIL import Image

from simulation.constants import (
    ARM_MOUNT,
    STACK_ORIGIN,
    STACK_ORIGIN_A,
    STACK_ORIGIN_B,
    SAFE_HOVER_Y,
    SAFE_CORRIDOR_STAGING_SLOT,
    SAFE_STAGING_SLOTS,
    PICK_Y,
    TABLE_TOP_Y,
    CUBE_SIZE,
    CUBE_HALF,
    stack_slot_y,
    get_pyramid_slots,
    get_train_slots,
    get_distinct_tower_origins,
    BLOCK_TARGETS,
)
from simulation.camera import render_camera_frame, encode_image_base64, world_to_pixel
from .cost_tracker import DEFAULT_MODEL, VLACostTracker, redact_api_key, sanitize_api_key
from .instruction_interpreter import InstructionInterpreter

# Require google-genai SDK (per-client key isolation; never uses process-global legacy configure)
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

HAS_NEW_GENAI = False
HAS_LEGACY_GENAI = False

try:
    from google import genai
    HAS_NEW_GENAI = True
except ImportError:
    pass

GOOGLE_GENAI_AVAILABLE = HAS_NEW_GENAI

class GoogleVLAAgent:
    """
    Google Vision-Language-Action (VLA) Robotic Agent.
    Interprets natural language instructions via visual reasoning and translates
    them into metric-space 6-DOF / joint action trajectories.
    Dual-mode:
      1. Live Google Gemini Multimodal Cloud VLA (when API key is provided)
      2. Embedded Deterministic VLA Runtime (zero-cost offline fallback)
    """
    def __init__(self, api_key: Optional[str] = None, model_name: str = DEFAULT_MODEL):
        raw_key = api_key if api_key is not None else (
            os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
        )
        self.api_key = sanitize_api_key(raw_key)
        self._model_name = (model_name or DEFAULT_MODEL).strip() or DEFAULT_MODEL
        self.interpreter = InstructionInterpreter(api_key=self.api_key, model_name=self._model_name)
        self.active_plan: List[Dict[str, Any]] = []
        self.current_step_idx: int = 0
        self.latest_thought: str = "System ready. Awaiting natural-language command."
        self.latest_grounding: List[Dict[str, Any]] = []
        self.execution_status: str = "IDLE"  # IDLE, REASONING, EXECUTING, VERIFYING, COMPLETED, FAILED, REJECTED
        self.active_mode: str = "embedded"  # 'live_cloud' or 'embedded'
        self.last_api_error: Optional[str] = None
        self.cost_tracker = VLACostTracker()
        self._execution_mode: str = "auto"

    @property
    def model_name(self) -> str:
        return self._model_name

    @model_name.setter
    def model_name(self, value: Optional[str]):
        cleaned = (value or "").strip() or DEFAULT_MODEL
        self._model_name = cleaned
        if hasattr(self, "interpreter") and self.interpreter is not None:
            self.interpreter.set_model(cleaned)

    def set_model(self, model_name: Optional[str]):
        self.model_name = model_name

    @property
    def execution_mode(self) -> str:
        return getattr(self, "_execution_mode", "auto")

    @execution_mode.setter
    def execution_mode(self, mode: str):
        self._execution_mode = mode
        if hasattr(self, "interpreter") and self.interpreter is not None:
            self.interpreter.execution_mode = mode

    def set_api_key(self, api_key: Optional[str]):
        self.api_key = sanitize_api_key(api_key)
        self.last_api_error = None
        self.interpreter.set_api_key(self.api_key)
        if self.api_key:
            print("[Google VLA] Session API key updated. Live Gemini calls enabled.")
        else:
            self.active_mode = "embedded"
            print("[Google VLA] Session API key cleared. Deterministic offline mode active.")

    def test_api_key(self, test_key: Optional[str] = None, model_name: Optional[str] = None) -> Tuple[bool, str]:
        """Tests whether the API key and model are valid via a session-isolated ping to Gemini."""
        key_to_test = sanitize_api_key(test_key if test_key is not None else self.api_key)
        target_model = (model_name or self.model_name or DEFAULT_MODEL).strip()
        if not key_to_test:
            return False, "API key is empty."

        try:
            if HAS_NEW_GENAI:
                client = genai.Client(api_key=key_to_test)
                resp = client.models.generate_content(
                    model=target_model,
                    contents="ping",
                )
                if resp and getattr(resp, "text", None):
                    return True, f"Successfully connected to Google Gemini ({target_model})!"
            else:
                return False, "Isolated google-genai SDK is not installed in Python environment."
        except Exception as e:
            return False, f"Google Gemini API error: {redact_api_key(e, key_to_test)}"

        return False, "No response received from Google Gemini API."

    def _generate_gesture_plan(
        self,
        gesture_name: str,
        target_name: Optional[str] = None,
        snapshot: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Generates trajectory waypoints for expressive robotic arm gestures."""
        if gesture_name in ("wave_high", "wave", "wave_hello"):
            return [
                {"action": "LIFT_HIGH", "target": (0.22, 1.02, 0.0), "gripper": 0.0, "dwell_ticks": 16, "desc": "Lift arm high into view"},
                {"action": "WAVE_LEFT", "target": (0.22, 1.02, -0.16), "gripper": 0.5, "dwell_ticks": 14, "desc": "Wave left & open fingers"},
                {"action": "WAVE_RIGHT", "target": (0.22, 1.02, 0.16), "gripper": 0.0, "dwell_ticks": 14, "desc": "Wave right & close fingers"},
                {"action": "WAVE_LEFT", "target": (0.22, 1.02, -0.16), "gripper": 0.5, "dwell_ticks": 14, "desc": "Wave left & open fingers"},
                {"action": "WAVE_RIGHT", "target": (0.22, 1.02, 0.16), "gripper": 0.0, "dwell_ticks": 14, "desc": "Wave right & close fingers"},
                {"action": "CENTER_HIGH", "target": (0.22, 1.02, 0.0), "gripper": 0.0, "dwell_ticks": 12, "desc": "Center arm"},
                {"action": "HOME", "target": (0.20, SAFE_HOVER_Y, 0.0), "gripper": 0.0, "dwell_ticks": 16, "desc": "Return to standby hover"},
            ]
        elif gesture_name == "nod":
            return [
                {"action": "NOD_UP", "target": (0.25, 0.90, 0.0), "gripper": 0.0, "dwell_ticks": 12, "desc": "Tilt up"},
                {"action": "NOD_DOWN", "target": (0.25, 0.80, 0.0), "gripper": 0.0, "dwell_ticks": 14, "desc": "Nod down"},
                {"action": "NOD_UP", "target": (0.25, 0.90, 0.0), "gripper": 0.0, "dwell_ticks": 12, "desc": "Tilt up"},
                {"action": "NOD_DOWN", "target": (0.25, 0.80, 0.0), "gripper": 0.0, "dwell_ticks": 14, "desc": "Nod down"},
                {"action": "HOME", "target": (0.20, SAFE_HOVER_Y, 0.0), "gripper": 0.0, "dwell_ticks": 14, "desc": "Return to standby"},
            ]
        elif gesture_name == "celebrate":
            return [
                {"action": "VICTORY_HIGH", "target": (0.20, 1.05, 0.0), "gripper": 1.0, "dwell_ticks": 16, "desc": "Raise arm high & grip"},
                {"action": "VICTORY_OPEN", "target": (0.20, 1.05, 0.0), "gripper": 0.0, "dwell_ticks": 12, "desc": "Release jaws"},
                {"action": "VICTORY_LEFT", "target": (0.20, 1.02, -0.15), "gripper": 1.0, "dwell_ticks": 14, "desc": "Swing left"},
                {"action": "VICTORY_RIGHT", "target": (0.20, 1.02, 0.15), "gripper": 0.0, "dwell_ticks": 14, "desc": "Swing right"},
                {"action": "HOME", "target": (0.20, SAFE_HOVER_Y, 0.0), "gripper": 0.0, "dwell_ticks": 16, "desc": "Return to standby"},
            ]
        elif gesture_name == "snap":
            return [
                {"action": "LIFT", "target": (0.20, 1.02, 0.0), "gripper": 0.0, "dwell_ticks": 16, "desc": "Lift arm"},
                {"action": "SNAP_CLOSE_1", "target": (0.20, 1.02, 0.0), "gripper": 1.0, "dwell_ticks": 10, "desc": "Snap pinch 1"},
                {"action": "SNAP_OPEN_1", "target": (0.20, 1.02, 0.0), "gripper": 0.0, "dwell_ticks": 10, "desc": "Release pinch 1"},
                {"action": "SNAP_CLOSE_2", "target": (0.20, 1.02, 0.0), "gripper": 1.0, "dwell_ticks": 10, "desc": "Snap pinch 2"},
                {"action": "SNAP_OPEN_2", "target": (0.20, 1.02, 0.0), "gripper": 0.0, "dwell_ticks": 10, "desc": "Release pinch 2"},
                {"action": "HOME", "target": (0.20, SAFE_HOVER_Y, 0.0), "gripper": 0.0, "dwell_ticks": 16, "desc": "Return to standby"},
            ]
        elif gesture_name == "point":
            target_pos = (0.26, 0.98, -0.16)
            label = target_name or "target cube"
            if snapshot and target_name:
                for b in snapshot.get("blocks", []):
                    b_name = (b.get("name") or b.get("id") or "").lower()
                    b_color = (b.get("color") or "").lower()
                    if target_name in b_name or target_name in b_color or target_name in b.get("id", "").lower():
                        pos = b["position"]
                        target_pos = (pos[0], max(pos[1] + 0.22, 0.98), pos[2])
                        label = b.get("name", target_name.capitalize())
                        break
            return [
                {"action": "LIFT", "target": (0.20, 1.02, 0.0), "gripper": 0.0, "dwell_ticks": 14, "desc": "Lift arm"},
                {"action": "POINT_AIM", "target": target_pos, "gripper": 1.0, "dwell_ticks": 45, "desc": f"Aim TCP directly at {label}"},
                {"action": "HOME", "target": (0.20, SAFE_HOVER_Y, 0.0), "gripper": 0.0, "dwell_ticks": 16, "desc": "Return to standby"},
            ]
        elif gesture_name == "point_pad":
            return [
                {"action": "POINT_PAD", "target": (0.42, 0.82, 0.18), "gripper": 1.0, "dwell_ticks": 35, "desc": "Aim TCP directly at green target pad"},
                {"action": "HOME", "target": (0.20, SAFE_HOVER_Y, 0.0), "gripper": 0.0, "dwell_ticks": 16, "desc": "Return to standby"},
            ]
        elif gesture_name == "shake_head":
            return [
                {"action": "SHAKE_LEFT", "target": (0.22, SAFE_HOVER_Y, -0.18), "gripper": 0.0, "dwell_ticks": 14, "desc": "Turn left"},
                {"action": "SHAKE_RIGHT", "target": (0.22, SAFE_HOVER_Y, 0.18), "gripper": 0.0, "dwell_ticks": 14, "desc": "Turn right"},
                {"action": "SHAKE_LEFT", "target": (0.22, SAFE_HOVER_Y, -0.18), "gripper": 0.0, "dwell_ticks": 14, "desc": "Turn left"},
                {"action": "HOME", "target": (0.20, SAFE_HOVER_Y, 0.0), "gripper": 0.0, "dwell_ticks": 14, "desc": "Return to center"},
            ]
        return []

    def parse_instruction(
        self,
        instruction: str,
        image: Optional[Image.Image] = None,
        snapshot: Optional[Dict[str, Any]] = None,
        semantic_summary: str = "",
        semantic_mapper: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Processes natural-language command using Google VLA with cognitive pre-processing:
        1. Validates physical feasibility against workcell constraints (block count, rigid body, kinematics).
        2. Rejects impossible commands (tower >5 blocks, break/crush blocks, throw objects, fly).
        3. Supports communicative gestures (wave high, nod, snap, celebrate, point).
        4. Disambiguates tower layer counts (e.g. 3 layers strictly stacks 3 blocks) and maps colors.
        5. Supports ColorSeek closed-loop visual servoing mode.
        6. Derives block positions from perception-driven semantic_mapper when provided.
        """
        if image is None:
            image = Image.new("RGB", (128, 128), (30, 30, 30))
        if snapshot is None:
            snapshot = {}
        self.execution_status = "REASONING"
        self.latest_thought = f"Google VLA analyzing visual frame for instruction: '{instruction}'..."

        # 1. Cognitive Pre-Processing & Feasibility Validation using current observed inventory
        observed_inventory = None
        if semantic_mapper is not None and hasattr(semantic_mapper, "entities"):
            observed_inventory = [
                {
                    "id": e.id,
                    "name": e.name,
                    "semantic_label": getattr(e, "semantic_label", "") or getattr(e, "category", ""),
                    "category": getattr(e, "category", ""),
                    "shape": getattr(e, "estimated_shape", ""),
                    "color": getattr(e, "color", ""),
                }
                for e in semantic_mapper.entities.values()
                if e.id != "target_pad" and getattr(e, "status", "ACTIVE") != "LOST"
            ]
        interpretation = self.interpreter.interpret(instruction, observed_inventory=observed_inventory)

        # Handle semantic YCB / household manipulation
        if interpretation.get("action_type") == "SEMANTIC_MANIPULATION":
            self.execution_status = "EXECUTING"
            self.latest_thought = interpretation.get("thought", "Executing perception-driven semantic manipulation.")
            self.active_plan = interpretation.get("steps", [])
            self.latest_grounding = []
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "SEMANTIC_MANIPULATION",
                "source": "Perception-Grounded Semantic Planner",
                "thought": self.latest_thought,
                "interpretation": interpretation,
                "plan": self.active_plan,
                "grounding": [],
                "cost_summary": self.cost_tracker.to_dict(),
            }

        # Handle physically impossible or out-of-scope instructions
        if not interpretation.get("is_possible", True) or interpretation.get("status") == "IMPOSSIBLE":
            self.execution_status = "REJECTED"
            self.latest_thought = interpretation.get("reason", "Instruction is physically infeasible in this workcell.")
            self.active_plan = []
            self.latest_grounding = []
            return {
                "is_possible": False,
                "status": "IMPOSSIBLE",
                "source": "Google VLA Cognitive Reasoner",
                "thought": self.latest_thought,
                "reason": interpretation.get("reason"),
                "interpretation": interpretation,
                "plan": [],
                "grounding": [],
                "cost_summary": self.cost_tracker.to_dict(),
            }

        # Handle ColorSeek closed-loop visual servoing
        if interpretation.get("action_type") == "COLORSEEK":
            self.execution_status = "EXECUTING"
            self.latest_thought = interpretation.get("thought", "ColorSeek: Closed-loop visual servoing active.")
            self.active_plan = []
            self.latest_grounding = []
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "COLORSEEK",
                "source": "ColorSeek Visual Servoing",
                "thought": self.latest_thought,
                "interpretation": interpretation,
                "plan": [],
                "grounding": [],
                "cost_summary": self.cost_tracker.to_dict(),
            }

        # Handle communicative gestures (wave high, wave hello, nod, celebrate, point, snap, etc.)
        if interpretation.get("action_type") == "GESTURE":
            gesture_name = interpretation.get("gesture_name", "wave_high")
            target_name = interpretation.get("target_name")
            self.active_plan = self._generate_gesture_plan(gesture_name, target_name=target_name, snapshot=snapshot)
            self.latest_thought = interpretation.get("thought", f"Google VLA: Executing gesture '{gesture_name}'.")
            self.latest_grounding = []
            self.current_step_idx = 0
            self.execution_status = "EXECUTING" if self.active_plan else "COMPLETED"
            return {
                "is_possible": True,
                "status": "OK",
                "action_type": "GESTURE",
                "source": "Google VLA Gesture Controller",
                "thought": self.latest_thought,
                "interpretation": interpretation,
                "plan": self.active_plan,
                "grounding": [],
                "cost_summary": self.cost_tracker.to_dict(),
            }

        # 2. Try live Google Gemini VLA API if configured
        if self.api_key and GOOGLE_GENAI_AVAILABLE and self.execution_mode != "deterministic":
            try:
                live_result = self._call_gemini_vla(instruction, image, snapshot, semantic_summary, interpretation, semantic_mapper=semantic_mapper)
                if live_result:
                    return live_result
            except Exception as e:
                safe_err = redact_api_key(e, self.api_key)
                self.last_api_error = safe_err
                print(f"[Google VLA] Live Gemini API error: {safe_err}. Falling back to embedded VLA policy.")
        else:
            if not self.api_key:
                self.last_api_error = "No API key configured. Enter your Gemini API key in Settings to connect to Google Cloud VLA."

        # 3. Embedded Google VLA Runtime (High-Performance Deterministic Policy)
        result = self._embedded_vla_policy(instruction, snapshot, interpretation, semantic_mapper=semantic_mapper)
        if self.last_api_error:
            result["api_warning"] = self.last_api_error
        return result

    def _call_gemini_vla(
        self,
        instruction: str,
        image: Image.Image,
        snapshot: Dict[str, Any],
        semantic_summary: str,
        interpretation: Optional[Dict[str, Any]] = None,
        semantic_mapper: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Calls Google Gemini Vision API with structured multimodal robotics prompt."""
        if not self.api_key:
            return None

        prompt = f"""You are Google VLA (Vision-Language-Action) robotic manipulation reasoning engine for a 5-DOF table-mounted robot arm.
Your end-effector is a parallel-jaw gripper.
Table coordinates are metric (meters) with Y-up:
- Tabletop surface is Y = 0.72m
- Pick altitude is Y = 0.7575m
- Base safe transit hover altitude is Y = 0.9200m.
  When carrying blocks over existing stack layers, transit altitude must clear the stack (transit_y = max(0.9200, target_y + 0.080)).
- Target Pad is located at [{STACK_ORIGIN[0]}, {STACK_ORIGIN[1]}, {STACK_ORIGIN[2]}]
- Stack layer altitudes: Layer 0 = {stack_slot_y(0):.4f}m, Layer 1 = {stack_slot_y(1):.4f}m, Layer 2 = {stack_slot_y(2):.4f}m, Layer 3 = {stack_slot_y(3):.4f}m, Layer 4 = {stack_slot_y(4):.4f}m

Current 3D Perception:
{semantic_summary}

User Command: "{instruction}"

Output a JSON object ONLY with the following schema:
{{
  "thought": "Your step-by-step cognitive and spatial affordance reasoning. Explain which blocks you are stacking in order from base layer (Layer 0) upward, and which blocks remain untouched.",
  "stack_sequence": ["block_cyan", "block_orange", "block_magenta"],
  "visual_grounding": [
    {{"entity": "block_cyan", "color": "cyan", "target_layer": 0, "target_coords": [{STACK_ORIGIN[0]}, {stack_slot_y(0):.4f}, {STACK_ORIGIN[2]}]}},
    {{"entity": "block_orange", "color": "orange", "target_layer": 1, "target_coords": [{STACK_ORIGIN[0]}, {stack_slot_y(1):.4f}, {STACK_ORIGIN[2]}]}},
    {{"entity": "block_magenta", "color": "magenta", "target_layer": 2, "target_coords": [{STACK_ORIGIN[0]}, {stack_slot_y(2):.4f}, {STACK_ORIGIN[2]}]}}
  ],
  "action_plan": [
    {{"action": "HOVER_ACQUIRE", "target": [x, 0.920, z], "gripper": 0.0, "dwell_ticks": 10, "desc": "Hover over block"}},
    {{"action": "DESCEND_PICK", "target": [x, 0.7575, z], "gripper": 0.0, "dwell_ticks": 12, "desc": "Descend to grip"}},
    {{"action": "GRIP", "target": [x, 0.7575, z], "gripper": 1.0, "dwell_ticks": 18, "desc": "Close parallel jaws"}},
    {{"action": "LIFT", "target": [x, 0.920, z], "gripper": 1.0, "dwell_ticks": 12, "desc": "Clean vertical lift"}},
    {{"action": "TRANSIT", "target": [{STACK_ORIGIN[0]}, 0.920, {STACK_ORIGIN[2]}], "gripper": 1.0, "dwell_ticks": 15, "desc": "Transit to target pad"}},
    {{"action": "DESCEND_PLACE", "target": [{STACK_ORIGIN[0]}, 0.7575, {STACK_ORIGIN[2]}], "gripper": 1.0, "dwell_ticks": 15, "desc": "Soft descent to placement slot"}},
    {{"action": "SOFT_RELEASE", "target": [{STACK_ORIGIN[0]}, 0.7575, {STACK_ORIGIN[2]}], "gripper": 0.0, "dwell_ticks": 20, "desc": "Zero-impulse jaw release"}},
    {{"action": "ASCEND_CLEAR", "target": [{STACK_ORIGIN[0]}, 0.920, {STACK_ORIGIN[2]}], "gripper": 0.0, "dwell_ticks": 12, "desc": "Ascend cleanly above stack"}}
  ]
}}
"""
        text = ""
        p_tokens = None
        c_tokens = None

        if HAS_NEW_GENAI:
            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.model_name,
                contents=[prompt, image],
            )
            text = response.text or ""
            usage = getattr(response, "usage_metadata", None)
            if usage:
                p_tokens = getattr(usage, "prompt_token_count", None)
                c_tokens = getattr(usage, "candidates_token_count", None)
        else:
            raise RuntimeError("Isolated google.genai SDK is not available.")

        self.last_api_error = None
        cost_entry = self.cost_tracker.record_call(
            model_name=self.model_name,
            prompt_text=prompt,
            completion_text=text,
            has_image=True,
            actual_input_tokens=p_tokens,
            actual_output_tokens=c_tokens,
            is_live_api=True,
        )

        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
            self.latest_thought = data.get("thought", f"Google Gemini Live Cloud plan synthesized successfully.")
            self.latest_grounding = data.get("visual_grounding", [])
            raw_plan = data.get("action_plan", [])

            # Extract sequence of grounded blocks
            blocks_by_id = {b["id"]: b for b in snapshot.get("blocks", [])}
            color_to_id = {
                "red": "block_magenta",
                "magenta": "block_magenta",
                "blue": "block_cyan",
                "cyan": "block_cyan",
                "orange": "block_orange",
                "yellow": "block_yellow",
                "green": "block_emerald",
                "emerald": "block_emerald",
                "purple": "block_purple",
                "violet": "block_purple",
            }

            grounded_seq = []
            if "stack_sequence" in data and isinstance(data["stack_sequence"], list):
                for item in data["stack_sequence"]:
                    clean_item = str(item).lower().strip()
                    if clean_item in blocks_by_id and clean_item not in grounded_seq:
                        grounded_seq.append(clean_item)
                    elif clean_item in color_to_id and color_to_id[clean_item] not in grounded_seq:
                        grounded_seq.append(color_to_id[clean_item])

            if not grounded_seq and self.latest_grounding:
                for item in self.latest_grounding:
                    ent = item.get("entity", "").lower().strip()
                    clr = item.get("color", "").lower().strip()
                    if ent in blocks_by_id and ent not in grounded_seq:
                        grounded_seq.append(ent)
                    elif clr in color_to_id and color_to_id[clr] not in grounded_seq:
                        grounded_seq.append(color_to_id[clr])

            if interpretation and interpretation.get("action_type") in (
                "STACK_DUAL_TOWERS",
                "STACK_MULTI_TOWERS",
                "STACK_DISTINCT_TOWERS",
                "BUILD_PYRAMID",
                "BLOCK_TRAIN",
                "SWEEP_TRAJECTORY",
                "BUILD_LETTER",
                "BUILD_SHAPE",
                "SPATIAL_SORT",
                "RELATIVE_PLACE",
                "MULTI_LAYER_STRUCTURE",
                "OPEN_ENDED_ARRANGEMENT",
            ):
                embedded_res = self._embedded_vla_policy(instruction, snapshot, interpretation, semantic_mapper=semantic_mapper)
                self.active_plan = embedded_res.get("plan", [])
                self.latest_thought = embedded_res.get("thought", "")
                self.latest_grounding = embedded_res.get("grounding", [])
            else:
                is_stack_cmd = any(w in instruction.lower() for w in ("stack", "tower", "layer", "tier", "pad", "build", "twer", "towr"))
                target_layers = interpretation.get("layer_count", len(grounded_seq) or 6) if interpretation else 6

                # If interpretation provided target blocks (handles color mapping like red->magenta, blue->cyan), prioritize them
                if interpretation and interpretation.get("target_blocks"):
                    interp_blocks = [b for b in interpretation["target_blocks"] if b in blocks_by_id]
                    if interp_blocks and (len(grounded_seq) != target_layers or not grounded_seq):
                        grounded_seq = interp_blocks[:target_layers]

                if is_stack_cmd and grounded_seq:
                    grounded_seq = grounded_seq[:target_layers]
                    sim_blocks = {
                        bid: {**b, "position": list(b["position"])}
                        for bid, b in blocks_by_id.items()
                    }
                    synthesized_plan: List[Dict[str, Any]] = []
                    cloud_grounding: List[Dict[str, Any]] = []
                    placed_ids: set = set()
                    cleared_log: List[str] = []
                    for layer_idx, b_id in enumerate(grounded_seq):
                        target_y = stack_slot_y(layer_idx)
                        self._append_pick_and_place_with_clearance(
                            synthesized_plan,
                            cloud_grounding,
                            sim_blocks,
                            b_id,
                            (STACK_ORIGIN[0], target_y, STACK_ORIGIN[2]),
                            f"Layer {layer_idx}",
                            placed_ids,
                            [STACK_ORIGIN],
                            cleared_log,
                            grounding_extra={"target_layer": layer_idx},
                        )
                    self.active_plan = synthesized_plan
                    if cleared_log:
                        self.latest_grounding = cloud_grounding
                elif raw_plan:
                    self.active_plan = self._sanitize_raw_plan(raw_plan)
                else:
                    self.active_plan = self._embedded_vla_policy(instruction, snapshot, interpretation, semantic_mapper=semantic_mapper).get("plan", [])

            self.current_step_idx = 0
            self.execution_status = "EXECUTING" if self.active_plan else "COMPLETED"
            self.active_mode = "live_cloud"
            return {
                "is_possible": True,
                "status": "OK",
                "source": f"Google Gemini Live Cloud ({self.model_name})",
                "mode": "live_cloud",
                "thought": self.latest_thought,
                "interpretation": interpretation,
                "grounding": self.latest_grounding,
                "plan": self.active_plan,
                "cost": cost_entry,
                "cost_summary": self.cost_tracker.to_dict(),
            }
        return None

    def _sanitize_raw_plan(self, raw_plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Ensures every step has safe transit altitudes and verified dwell ticks."""
        sanitized = []
        for step in raw_plan:
            action = str(step.get("action", "")).upper()
            target = list(step.get("target", [0.2, SAFE_HOVER_Y, 0.0]))
            gripper = float(step.get("gripper", 0.0))
            desc = step.get("desc", action)

            if gripper >= 0.5 or "GRIP" in action or "GRASP" in action:
                dwell = max(18, step.get("dwell_ticks", 18))
            elif "RELEASE" in action:
                dwell = max(20, step.get("dwell_ticks", 20))
            elif "DESCEND" in action or "PLACE" in action:
                dwell = max(14, step.get("dwell_ticks", 14))
            elif "HOVER" in action or "TRANSIT" in action or "LIFT" in action:
                dwell = max(12, step.get("dwell_ticks", 12))
            else:
                dwell = max(10, step.get("dwell_ticks", 10))

            sanitized.append({
                "action": action,
                "target": tuple(target),
                "gripper": gripper,
                "desc": desc,
                "dwell_ticks": dwell,
            })
        return sanitized

    def _embedded_vla_policy(
        self,
        instruction: str,
        snapshot: Dict[str, Any],
        interpretation: Optional[Dict[str, Any]] = None,
        semantic_mapper: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Embedded Google VLA Runtime.
        Implements metric-locked stacking, exploration, and pick-and-place algorithms for blocks.
        Derives block positions strictly from estimated semantic_mapper when provided.
        """
        if interpretation is None:
            interpretation = self.interpreter.interpret(instruction)

        # 1. Resolve blocks from Estimated Semantic Memory (Perception) if available
        if semantic_mapper is not None and getattr(semantic_mapper, "entities", None):
            blocks = {}
            for ent_id, ent in semantic_mapper.entities.items():
                if ent.category == "block" and getattr(ent, "visibility", "") != "LOST":
                    c_low = ent.name.lower()
                    if "red" in c_low or "magenta" in c_low:
                        bid = "block_magenta"
                    elif "blue" in c_low or "cyan" in c_low:
                        bid = "block_cyan"
                    elif "yellow" in c_low:
                        bid = "block_yellow"
                    elif "green" in c_low or "emerald" in c_low:
                        bid = "block_emerald"
                    elif "orange" in c_low:
                        bid = "block_orange"
                    elif "purple" in c_low or "violet" in c_low:
                        bid = "block_purple"
                    else:
                        bid = ent.id
                    blocks[bid] = {
                        "id": bid,
                        "name": ent.name,
                        "color": ent.color,
                        "position": list(ent.position), # Estimated perceptual coordinates
                    }
        else:
            raw_blocks = snapshot.get("blocks", []) if snapshot else []
            if isinstance(raw_blocks, dict):
                blocks = raw_blocks
            elif raw_blocks:
                blocks = {b["id"]: b for b in raw_blocks if isinstance(b, dict) and "id" in b}
            else:
                from simulation.constants import BLOCK_SPAWNS
                blocks = {b["id"]: b for b in BLOCK_SPAWNS}
        sim_blocks: Dict[str, Dict[str, Any]] = {
            bid: {**b, "position": list(b["position"])}
            for bid, b in blocks.items()
        }
        plan: List[Dict[str, Any]] = []
        thought: str = ""
        grounding: List[Dict[str, Any]] = []
        placed_ids: set = set()
        cleared_log: List[str] = []

        all_block_ids = ["block_cyan", "block_yellow", "block_magenta", "block_emerald", "block_orange", "block_purple"]
        action_type = interpretation.get("action_type", "STACK_TOWER")

        # 1. Autonomous Exploration Command
        if action_type == "EXPLORE":
            thought = (
                "Google VLA Perception: High-level exploration command detected. "
                "Synthesizing multi-quadrant sweeping trajectory at safe hover altitude (0.920m) "
                "to inspect unmapped regions, resolve occlusions, and construct 3D spatial memory for all 6 blocks."
            )
            plan = [
                {"action": "EXPLORE_SCAN", "target": (0.25, SAFE_HOVER_Y, 0.0), "gripper": 0.0, "desc": "Center overview survey"},
                {"action": "EXPLORE_SCAN", "target": (0.15, SAFE_HOVER_Y, -0.22), "gripper": 0.0, "desc": "Scanning left table region"},
                {"action": "EXPLORE_SCAN", "target": (0.38, SAFE_HOVER_Y, -0.15), "gripper": 0.0, "desc": "Inspecting table boundary"},
                {"action": "EXPLORE_SCAN", "target": (0.35, SAFE_HOVER_Y, 0.12), "gripper": 0.0, "desc": "Scanning center-right quadrant"},
                {"action": "EXPLORE_SCAN", "target": (STACK_ORIGIN[0], SAFE_HOVER_Y, STACK_ORIGIN[2]), "gripper": 0.0, "desc": "Verifying target pad"},
                {"action": "HOME", "target": (0.20, SAFE_HOVER_Y, 0.0), "gripper": 0.0, "desc": "Returning to home pose"},
            ]

        # 2. Reset or Clear Target Zone
        elif action_type == "CLEAR":
            pad_block = min(
                sim_blocks.values(),
                key=lambda b: math.hypot(b["position"][0] - STACK_ORIGIN[0], b["position"][2] - STACK_ORIGIN[2])
            )
            bx, by, bz = pad_block["position"]
            sx, sy, sz = self._find_free_staging_slot(
                sim_blocks,
                exclude_ids={pad_block["id"]},
                forbidden_slots=[STACK_ORIGIN],
            )
            thought = (
                "Google VLA Cognitive Reasoner: Clearing target zone. "
                f"Identifying {pad_block['name']} closest to target pad [{STACK_ORIGIN[0]:.2f}, {STACK_ORIGIN[2]:.2f}] "
                f"and moving it to clear perimeter slot [{sx:.2f}, {sz:.2f}]."
            )
            plan = self._generate_pick_and_place(bx, bz, sx, sz, sy, pad_block["name"], src_y=by)

        # 3. Rest or Standby Pose
        elif action_type == "REST":
            thought = "Google VLA: Returning robot arm to home standby configuration."
            plan = [
                {"action": "HOME", "target": (0.20, SAFE_HOVER_Y, 0.0), "gripper": 0.0, "desc": "Return to rest pose"}
            ]

        # 3B. Deconstruct / Unstack Existing Structure
        elif action_type == "UNSTACK_ALL":
            # Find all elevated blocks (Y > TABLE_TOP_Y + CUBE_HALF + 0.015m)
            elevated_blocks = []
            for b_id, b_info in sim_blocks.items():
                bx, by, bz = b_info["position"]
                if by > (TABLE_TOP_Y + CUBE_HALF + 0.015):
                    elevated_blocks.append((by, b_id, b_info))

            # Sort descending by altitude (highest topmost cube first)
            elevated_blocks.sort(key=lambda x: -x[0])

            unstacked_names = []
            for by, b_id, b_info in elevated_blocks:
                bx, by_curr, bz = b_info["position"]
                sx, sy, sz = self._find_free_staging_slot(
                    sim_blocks,
                    exclude_ids={b_id},
                    forbidden_slots=[(bx, by_curr, bz)],
                )
                grounding.append({
                    "entity": b_id,
                    "color": b_info["color"],
                    "source_coords": [bx, by_curr, bz],
                    "role": "Deconstruction Unstack",
                    "target_coords": [sx, sy, sz],
                })
                plan.extend(self._generate_pick_and_place(
                    bx, bz, sx, sz, sy,
                    f"{b_info['name']} (Unstack)",
                    src_y=by_curr,
                    min_transit_y=SAFE_HOVER_Y,
                ))
                sim_blocks[b_id]["position"] = [sx, sy, sz]
                unstacked_names.append(b_info["name"])

            plan.append({
                "action": "HOME",
                "target": (0.20, SAFE_HOVER_Y, 0.0),
                "gripper": 0.0,
                "desc": "Deconstruction complete: Arm retracting to standby pose",
                "dwell_ticks": 10,
            })

            if unstacked_names:
                thought = (
                    f"Google VLA Autonomous Deconstruction: Detected {len(unstacked_names)} elevated blocks in existing structure. "
                    f"Safely unstacked in top-down sequence: {' -> '.join(unstacked_names)} onto tabletop buffer slots. "
                    "Kinematics maintained safe vertical extraction to eliminate collision risks."
                )
            else:
                thought = (
                    "Google VLA Autonomous Deconstruction: All blocks are already resting on the tabletop plane. "
                    "No elevated blocks require unstacking."
                )

        # 4. Multi-Tower Distinct Assembly (2 to 5 Distinct Towers or Adjacent Staircase)
        elif action_type in ("STACK_DUAL_TOWERS", "STACK_MULTI_TOWERS", "STACK_DISTINCT_TOWERS"):
            from vla.spatial_geometry import SpatialGeometryEngine
            towers_data = interpretation.get("tower_blocks_list")
            if not towers_data:
                towers_data = []
                if interpretation.get("tower_a_blocks"):
                    towers_data.append(interpretation.get("tower_a_blocks"))
                if interpretation.get("tower_b_blocks"):
                    towers_data.append(interpretation.get("tower_b_blocks"))

            if interpretation.get("is_stairs"):
                flat_blocks = [b_id for tb in towers_data for b_id in tb if b_id in sim_blocks]
                stair_slots = SpatialGeometryEngine.get_staircase_slots(num_blocks=len(flat_blocks))
                for idx, (b_id, slot_pos) in enumerate(zip(flat_blocks, stair_slots)):
                    layer_idx = max(0, int(round((slot_pos[1] - (TABLE_TOP_Y + CUBE_HALF)) / CUBE_SIZE)))
                    self._append_pick_and_place_with_clearance(
                        plan,
                        grounding,
                        sim_blocks,
                        b_id,
                        slot_pos,
                        f"Stair {idx + 1} L{layer_idx}",
                        placed_ids,
                        stair_slots[:idx + 1],
                        cleared_log,
                        grounding_extra={"target_zone": f"Stair Step {idx + 1}", "target_layer": layer_idx, "target_coords": list(slot_pos)},
                        min_transit_y=max(SAFE_HOVER_Y, slot_pos[1] + 0.10),
                    )
                max_constructed_y = max((s[1] for s in stair_slots), default=TABLE_TOP_Y)
                tower_summaries = [f"Staircase ({len(flat_blocks)} blocks)"]
                num_towers = len(towers_data)
            else:
                num_towers = len(towers_data)
                origins = get_distinct_tower_origins(num_towers)

                max_constructed_y = TABLE_TOP_Y
                tower_summaries = []
                reserved_tower_slots = list(origins)

                for t_idx, tower_blocks in enumerate(towers_data):
                    t_origin = origins[t_idx] if t_idx < len(origins) else STACK_ORIGIN
                    clearance_y = max(SAFE_HOVER_Y, max_constructed_y + 0.10)
                    tower_strs = []

                    for layer_idx, b_id in enumerate(tower_blocks):
                        if b_id not in sim_blocks:
                            continue
                        target_y = stack_slot_y(layer_idx)
                        self._append_pick_and_place_with_clearance(
                            plan,
                            grounding,
                            sim_blocks,
                            b_id,
                            (t_origin[0], target_y, t_origin[2]),
                            f"Tower {t_idx+1} L{layer_idx}",
                            placed_ids,
                            reserved_tower_slots,
                            cleared_log,
                            grounding_extra={
                                "target_zone": f"Tower {t_idx+1} [Z={t_origin[2]:.2f}]",
                                "target_layer": layer_idx,
                                "target_coords": [t_origin[0], target_y, t_origin[2]],
                            },
                            min_transit_y=clearance_y,
                        )
                        tower_strs.append(f"L{layer_idx}:{sim_blocks[b_id]['name']}")
                        max_constructed_y = max(max_constructed_y, target_y)

                    tower_summaries.append(f"Tower {t_idx+1} [{t_origin[0]:.2f}, {t_origin[2]:.2f}]: {' -> '.join(tower_strs)}")

            final_clearance = max(SAFE_HOVER_Y, max_constructed_y + 0.10)
            plan.append({
                "action": "HOME",
                "target": (0.20, final_clearance, 0.0),
                "gripper": 0.0,
                "desc": f"Multi-tower assembly ({num_towers} distinct towers) complete: Arm retracting to standby",
                "dwell_ticks": 10,
            })

            thought = interpretation.get("thought", "")
            if cleared_log or not thought:
                clr_note = (
                    f"Per-step clearance staged obstructing {', '.join(dict.fromkeys(cleared_log))} out of tower pads. "
                    if cleared_log else ""
                )
                thought = (
                    f"Google VLA Multi-Tower Reasoning: Assembling {num_towers} distinct towers. "
                    f"{clr_note}{'; '.join(tower_summaries)}. "
                    f"Transit clearance dynamically maintained at Y>={final_clearance:.3f}m to eliminate inter-tower collision."
                )

        # 5. Pyramid Tower Assembly (Multi-Contact Stepped / Square / 6-Block Pyramid)
        elif action_type == "BUILD_PYRAMID":
            pyramid_type = interpretation.get("pyramid_type", "3_block_stepped")
            pyramid_targets = interpretation.get("target_blocks", [])
            slots = get_pyramid_slots(pyramid_type, STACK_ORIGIN)

            pyr_tasks: List[Tuple[str, Tuple[float, float, float], str, int]] = []
            for idx, (b_id, slot_target) in enumerate(zip(pyramid_targets, slots)):
                if b_id not in sim_blocks:
                    continue
                is_apex = (idx == len(slots) - 1)
                if pyramid_type == "6_block_stepped":
                    if idx < 3:
                        slot_role = f"Base Tier {idx + 1}"
                    elif idx < 5:
                        slot_role = f"Mid Tier {idx - 2}"
                    else:
                        slot_role = "Apex Cap"
                else:
                    slot_role = "Apex Cap" if is_apex else f"Base {idx + 1}"
                extra_dwell = 10 if is_apex else 0
                pyr_tasks.append((b_id, slot_target, slot_role, extra_dwell))

            # Smart same-tier vacate optimization for base tier blocks already sitting inside target footprint
            base_cutoff_y = TABLE_TOP_Y + CUBE_HALF + 0.015
            base_tasks = [t for t in pyr_tasks if t[1][1] <= base_cutoff_y]
            upper_tasks = [t for t in pyr_tasks if t[1][1] > base_cutoff_y]
            base_tasks = self._reorder_same_tier_vacate_first(base_tasks, sim_blocks, placed_ids)

            pyr_strs = []
            for b_id, slot_target, slot_role, extra_dwell in base_tasks + upper_tasks:
                self._append_pick_and_place_with_clearance(
                    plan,
                    grounding,
                    sim_blocks,
                    b_id,
                    slot_target,
                    slot_role,
                    placed_ids,
                    slots,
                    cleared_log,
                    grounding_extra={"role": slot_role},
                    extra_dwell=extra_dwell,
                )
                pyr_strs.append(f"{slot_role}:{sim_blocks[b_id]['name']}")

            plan.append({
                "action": "HOME",
                "target": (0.20, SAFE_HOVER_Y, 0.0),
                "gripper": 0.0,
                "desc": "Pyramid structure complete: Arm retracting to standby",
                "dwell_ticks": 10,
            })

            thought = interpretation.get("thought", "")
            if cleared_log or not thought:
                if pyramid_type == "6_block_stepped":
                    pyr_label = "6-block stepped"
                elif pyramid_type == "5_block_square":
                    pyr_label = "5-block 3D square"
                else:
                    pyr_label = "3-block stepped"
                clr_note = (
                    f"Per-step clearance staged obstructing {', '.join(dict.fromkeys(cleared_log))} before placement. "
                    if cleared_log else ""
                )
                thought = (
                    f"Google VLA Pyramid Stacking: Synthesizing {pyr_label} pyramid assembly. "
                    f"{clr_note}Sequence: {' | '.join(pyr_strs)}. Applying zero-impulse vertical descent holding to maintain contact stability."
                )

        # 5B. Block Train Assembly (All Boxes In One Line) with Path Clearance Staging
        elif action_type == "BLOCK_TRAIN":
            train_targets = interpretation.get("target_blocks", all_block_ids)
            train_targets = [b for b in train_targets if b in sim_blocks]
            if not train_targets:
                train_targets = [b for b in all_block_ids if b in sim_blocks]

            slots = get_train_slots(len(train_targets), origin=(0.40, TABLE_TOP_Y, 0.0), spacing=0.076)

            min_slot_x = min(s[0] for s in slots)
            max_slot_x = max(s[0] for s in slots)
            min_slot_z = min(s[2] for s in slots)
            max_slot_z = max(s[2] for s in slots)

            staged_blocks: List[str] = []
            for b_id, b_info in sim_blocks.items():
                if train_targets and b_id == train_targets[0]:
                    continue  # Lead block vacates immediately
                bx, by, bz = b_info["position"]
                in_corridor = (
                    (min_slot_x - 0.09 <= bx <= max_slot_x + 0.09)
                    and (min_slot_z - 0.05 <= bz <= max_slot_z + 0.05)
                )
                conflicts_with_slots = any(math.hypot(bx - s[0], bz - s[2]) < 0.085 for s in slots)
                if in_corridor or conflicts_with_slots:
                    staged_blocks.append(b_id)

            # Sort staged blocks descending by altitude (highest topmost cube first)
            staged_blocks.sort(key=lambda bid: -sim_blocks[bid]["position"][1])

            for b_id in staged_blocks:
                b_info = sim_blocks[b_id]
                bx, by, bz = b_info["position"]
                sx, sy, sz = self._find_free_staging_slot(
                    sim_blocks,
                    exclude_ids={b_id},
                    forbidden_slots=slots,
                    min_slot_clearance=0.095,
                )
                grounding.append({
                    "entity": b_id,
                    "color": b_info["color"],
                    "source_coords": [bx, by, bz],
                    "role": "Path Clearance Staging",
                    "target_coords": [sx, sy, sz],
                })
                stage_steps = self._generate_pick_and_place(
                    bx, bz, sx, sz, sy,
                    f"{b_info['name']} (Path Clearance Staging)",
                    src_y=by,
                    min_transit_y=SAFE_HOVER_Y,
                )
                plan.extend(stage_steps)
                sim_blocks[b_id]["position"] = [sx, sy, sz]
                cleared_log.append(b_info["name"])

            train_strs = []
            for idx, (b_id, slot_target) in enumerate(zip(train_targets, slots)):
                if b_id not in sim_blocks:
                    continue
                car_label = "Engine (Lead)" if idx == 0 else f"Carriage {idx}"
                self._append_pick_and_place_with_clearance(
                    plan,
                    grounding,
                    sim_blocks,
                    b_id,
                    slot_target,
                    car_label,
                    placed_ids,
                    slots,
                    cleared_log,
                    grounding_extra={"role": car_label},
                )
                train_strs.append(f"{car_label}:{sim_blocks[b_id]['name']}")

            plan.append({
                "action": "HOME",
                "target": (0.20, SAFE_HOVER_Y, 0.0),
                "gripper": 0.0,
                "desc": f"Block train ({len(train_targets)} boxes in line) complete: Arm retracting to standby",
                "dwell_ticks": 10,
            })

            thought = interpretation.get("thought", "")
            if staged_blocks or cleared_log or not thought:
                all_cleared = list(dict.fromkeys(cleared_log))
                clearance_str = (
                    f"Path clearance active: Safely staged obstructing {', '.join(all_cleared)} out of train corridor before carriage assembly. "
                    if all_cleared else ""
                )
                thought = (
                    f"Google VLA Block Train Assembly: Arranging {len(train_targets)} boxes in a single line. "
                    f"{clearance_str}"
                    f"Sequence: {' | '.join(train_strs)}. "
                    "Aligning linearly along tabletop Z-axis with collision-safe pick-and-place trajectories."
                )

        # 6. Cartesian Spatial Trajectories (Left-to-Right & Top-to-Bottom Sweeps)
        elif action_type == "SWEEP_TRAJECTORY":
            thought = (
                "Google VLA Spatial Trajectory: Executing continuous Cartesian end-effector motion. "
                "1. Sweeping left-to-right across table Z-envelope [-0.28m -> +0.28m]. "
                "2. Sweeping top-to-bottom along vertical Y-axis [1.02m -> 0.76m]. "
                "3. Retracting cleanly to standby pose."
            )
            plan = [
                {"action": "SWEEP", "target": (0.38, SAFE_HOVER_Y, -0.28), "gripper": 0.0, "dwell_ticks": 10, "desc": "Position at Left Envelope (Z=-0.28m)"},
                {"action": "SWEEP", "target": (0.38, SAFE_HOVER_Y, 0.28), "gripper": 0.0, "dwell_ticks": 15, "desc": "Sweep Left to Right across table (Z=+0.28m)"},
                {"action": "SWEEP", "target": (0.35, 1.020, 0.00), "gripper": 0.0, "dwell_ticks": 10, "desc": "Elevate to Top Pose (Y=1.02m)"},
                {"action": "SWEEP", "target": (0.35, 0.760, 0.00), "gripper": 0.0, "dwell_ticks": 15, "desc": "Sweep Top to Bottom towards table (Y=0.76m)"},
                {"action": "HOME", "target": (0.20, SAFE_HOVER_Y, 0.00), "gripper": 0.0, "dwell_ticks": 10, "desc": "Return to Standby Pose"},
            ]

        # 6B. Multi-Layer Structure Assembly (e.g. 2 layers of 2 blocks each)
        elif action_type == "MULTI_LAYER_STRUCTURE":
            from vla.spatial_geometry import SpatialGeometryEngine
            layer_counts = interpretation.get("layer_counts", [2, 2])
            slots = SpatialGeometryEngine.get_layered_structure_slots(layer_counts)
            interp_targets = interpretation.get("target_blocks", [])
            blocks_to_use = [b for b in interp_targets if b in blocks][:len(slots)]
            for b_id in all_block_ids:
                if len(blocks_to_use) >= len(slots):
                    break
                if b_id not in blocks_to_use:
                    blocks_to_use.append(b_id)
            blocks_to_use = blocks_to_use[:len(slots)]

            step_strs = []
            slot_idx = 0
            for l_idx, count in enumerate(layer_counts):
                for c_idx in range(count):
                    if slot_idx >= len(blocks_to_use):
                        break
                    b_id = blocks_to_use[slot_idx]
                    slot_pos = slots[slot_idx]
                    self._append_pick_and_place_with_clearance(
                        plan,
                        grounding,
                        sim_blocks,
                        b_id,
                        slot_pos,
                        f"Tier {l_idx} Block {c_idx+1}",
                        placed_ids,
                        [s for s in slots[:slot_idx]],
                        cleared_log,
                        grounding_extra={"target_layer": l_idx, "target_coords": list(slot_pos)},
                    )
                    b_name = sim_blocks[b_id]["name"] if b_id in sim_blocks else b_id
                    step_strs.append(f"Tier {l_idx}: {b_name} at [{slot_pos[0]:.2f}, {slot_pos[2]:.2f}]")
                    slot_idx += 1

            thought = (
                f"Google VLA Multi-Tier Assembly: Constructing a {len(layer_counts)}-layer structure ({len(blocks_to_use)} blocks total: {layer_counts} per tier). "
                f"Sequence: {' | '.join(step_strs)}. "
                "Base tier anchored to tabletop plane before placing upper tiers to guarantee physical equilibrium."
            )

        # 6C. Relative Spatial Placement ('put red on top of green', 'orange next to yellow', 'between')
        elif action_type == "RELATIVE_PLACE":
            from vla.spatial_geometry import SpatialGeometryEngine
            rel_res = SpatialGeometryEngine.resolve_relative_placement(instruction, list(sim_blocks.values()))
            if rel_res and rel_res["subject_id"] in sim_blocks:
                b_id = rel_res["subject_id"]
                slot_pos = rel_res["target_slot"]
                anchor_ids = rel_res.get("anchor_ids", [])
                placed_ids.update(anchor_ids)
                self._append_pick_and_place_with_clearance(
                    plan,
                    grounding,
                    sim_blocks,
                    b_id,
                    slot_pos,
                    f"Relative ({rel_res['relation']})",
                    placed_ids,
                    [slot_pos],
                    cleared_log,
                    grounding_extra={"relation": rel_res["relation"], "target_coords": list(slot_pos)},
                )
                plan.append({
                    "action": "HOME",
                    "target": (0.20, SAFE_HOVER_Y, 0.0),
                    "gripper": 0.0,
                    "desc": "Relative placement complete: Arm retracting to standby",
                    "dwell_ticks": 10,
                })
            thought = interpretation.get("thought", "") or (
                f"Google VLA Relative Placement: Positioning {rel_res['subject_id'] if rel_res else 'target'} on tabletop anchor coordinates."
            )

        # 6D. Open-Ended Letters, Geometric Shapes, Spatial Sorting & Novel Arrangements
        elif action_type in ("BUILD_LETTER", "BUILD_SHAPE", "SPATIAL_SORT", "OPEN_ENDED_ARRANGEMENT"):
            from vla.spatial_geometry import SpatialGeometryEngine
            avail_ids = [b for b in all_block_ids if b in sim_blocks]
            interp_targets = [b for b in interpretation.get("target_blocks", avail_ids) if b in sim_blocks]
            blocks_to_use = interp_targets or avail_ids

            if action_type == "BUILD_LETTER":
                letter = interpretation.get("letter", "D")
                slots = SpatialGeometryEngine.get_letter_slots(letter)
                label_prefix = f"Letter {letter}"
            elif action_type == "BUILD_SHAPE":
                shape_name = interpretation.get("shape_name", "triangle")
                slots = SpatialGeometryEngine.get_shape_slots(shape_name, num_blocks=len(blocks_to_use))
                label_prefix = f"Shape {shape_name.capitalize()}"
            elif action_type == "SPATIAL_SORT":
                sort_mode = interpretation.get("sort_mode", "warm_cool")
                warm_ids = ["block_magenta", "block_orange", "block_yellow"]
                if sort_mode == "warm_cool":
                    warm_grp = [b for b in avail_ids if b in warm_ids]
                    cool_grp = [b for b in avail_ids if b not in warm_ids]
                else:
                    half = len(avail_ids) // 2
                    warm_grp = avail_ids[:half]
                    cool_grp = avail_ids[half:]
                ordered_blocks = warm_grp + cool_grp
                base_y = TABLE_TOP_Y + CUBE_HALF
                left_slots = [(0.31 + (i // 2) * 0.085, base_y, -0.15 + (i % 2) * 0.08) for i in range(len(warm_grp))]
                right_slots = [(0.31 + (i // 2) * 0.085, base_y, 0.11 + (i % 2) * 0.08) for i in range(len(cool_grp))]
                blocks_to_use = ordered_blocks
                slots = left_slots + right_slots
                label_prefix = f"Sort ({sort_mode})"
            else:
                slots = SpatialGeometryEngine.interpret_open_ended_slots(instruction, len(blocks_to_use))
                label_prefix = "Spatial Arrangement"

            step_count = min(len(blocks_to_use), len(slots))
            for idx in range(step_count):
                b_id = blocks_to_use[idx]
                slot_pos = slots[idx]
                self._append_pick_and_place_with_clearance(
                    plan,
                    grounding,
                    sim_blocks,
                    b_id,
                    slot_pos,
                    f"{label_prefix} #{idx + 1}",
                    placed_ids,
                    slots[:step_count],
                    cleared_log,
                    grounding_extra={"role": f"{label_prefix} #{idx + 1}", "target_coords": list(slot_pos)},
                )
            plan.append({
                "action": "HOME",
                "target": (0.20, SAFE_HOVER_Y, 0.0),
                "gripper": 0.0,
                "desc": f"{label_prefix} complete: Arm retracting to standby",
                "dwell_ticks": 10,
            })
            thought = interpretation.get("thought", "") or (
                f"Google VLA Spatial Planner: Synthesized {step_count}-slot {label_prefix} geometry on tabletop."
            )

        # 7. Single Tower Stacking & Specific Pick-and-Place (Strict Layer Count and Color Mapping)
        else:
            target_layers = interpretation.get("layer_count") or 6
            interp_targets = interpretation.get("target_blocks", [])
            blocks_to_use = [b for b in interp_targets if b in blocks][:target_layers]

            # If not enough blocks specified, fill with remaining default blocks up to target_layers
            for b_id in all_block_ids:
                if len(blocks_to_use) >= target_layers:
                    break
                if b_id not in blocks_to_use:
                    blocks_to_use.append(b_id)

            blocks_to_use = blocks_to_use[:target_layers]
            unused_blocks = [b_id for b_id in all_block_ids if b_id not in blocks_to_use]

            layer_strs = []
            for layer_idx, b_id in enumerate(blocks_to_use):
                if b_id not in sim_blocks:
                    continue
                target_y = stack_slot_y(layer_idx)
                self._append_pick_and_place_with_clearance(
                    plan,
                    grounding,
                    sim_blocks,
                    b_id,
                    (STACK_ORIGIN[0], target_y, STACK_ORIGIN[2]),
                    f"Layer {layer_idx}",
                    placed_ids,
                    [STACK_ORIGIN],
                    cleared_log,
                    grounding_extra={"target_layer": layer_idx},
                )
                layer_strs.append(f"Layer {layer_idx}: {sim_blocks[b_id]['name']} (Y={target_y:.4f}m)")

            thought = interpretation.get("thought", "")
            if cleared_log or not thought:
                unused_names = [sim_blocks[uid]["name"] for uid in unused_blocks if uid in sim_blocks]
                leave_str = f"Remaining block(s) ({', '.join(unused_names)}) remain resting on table." if unused_names else "All 6 blocks stacked."
                clr_note = (
                    f"Per-step clearance staged obstructing {', '.join(dict.fromkeys(cleared_log))} away from pad first. "
                    if cleared_log else ""
                )
                thought = (
                    f"Google VLA Cognitive Reasoner: User requested {target_layers}-layer tower assembly on designated target pad. "
                    f"{clr_note}Synthesizing {target_layers}-layer sequence: " + " | ".join(layer_strs) + f". {leave_str} "
                    "Applying metric coordinate locking, kinematic altitude clamping (<=1.12m), and zero-impulse jaw release holding to avoid toppling."
                )

        self.latest_thought = thought
        self.latest_grounding = grounding
        self.active_plan = plan
        self.current_step_idx = 0
        self.execution_status = "EXECUTING" if plan else "COMPLETED"
        self.active_mode = "embedded"

        # Record call in cost tracker
        cost_entry = self.cost_tracker.record_call(
            model_name=self.model_name,
            prompt_text=instruction,
            completion_text=thought,
            has_image=True,
            is_live_api=False,
        )

        return {
            "is_possible": True,
            "status": "OK",
            "source": "Google VLA Embedded Deterministic Engine",
            "mode": "embedded",
            "thought": self.latest_thought,
            "interpretation": interpretation,
            "grounding": self.latest_grounding,
            "plan": self.active_plan,
            "cost": cost_entry,
            "cost_summary": self.cost_tracker.to_dict(),
        }

    def get_cost_summary(self) -> Dict[str, Any]:
        """Returns structured cost and token analytics."""
        return self.cost_tracker.to_dict()

    def reset_cost(self):
        """Resets all session cost metrics."""
        self.cost_tracker.reset()

    def _find_free_staging_slot(
        self,
        sim_blocks: Dict[str, Dict[str, Any]],
        exclude_ids: set,
        forbidden_slots: List[Tuple[float, float, float]],
        min_block_clearance: float = 0.082,
        min_slot_clearance: float = 0.095,
    ) -> Tuple[float, float, float]:
        """Select a reachable, collision-free perimeter staging coordinate for temporary block removal."""
        base_y = TABLE_TOP_Y + CUBE_HALF
        candidates: List[Tuple[float, float, float]] = list(SAFE_STAGING_SLOTS)
        for gx in (0.14, 0.21, 0.28, 0.35, 0.40):
            for gz in (-0.30, -0.22, -0.14, 0.0, 0.14, 0.22, 0.30, 0.34):
                arm_d = math.hypot(gx - ARM_MOUNT[0], gz - ARM_MOUNT[2])
                if 0.44 <= arm_d <= 0.68:
                    candidates.append((gx, base_y, gz))

        best_fallback = SAFE_CORRIDOR_STAGING_SLOT
        best_score = -1.0

        for cx, cy, cz in candidates:
            block_dists = [
                math.hypot(cx - b["position"][0], cz - b["position"][2])
                for bid, b in sim_blocks.items()
                if bid not in exclude_ids
            ]
            slot_dists = [
                math.hypot(cx - s[0], cz - s[2])
                for s in forbidden_slots
            ]
            min_b = min(block_dists) if block_dists else 1.0
            min_s = min(slot_dists) if slot_dists else 1.0

            if min_b >= min_block_clearance and min_s >= min_slot_clearance:
                return (cx, base_y, cz)

            score = min(min_b, min_s)
            if score > best_score:
                best_score = score
                best_fallback = (cx, base_y, cz)

        return best_fallback

    def _find_obstructing_blocks(
        self,
        sim_blocks: Dict[str, Dict[str, Any]],
        placing_block_id: str,
        target_xyz: Tuple[float, float, float],
        placed_ids: set,
        clearance_radius: float = 0.076,
    ) -> List[str]:
        """Return unplaced block IDs stacked atop the source block or obstructing the target slot."""
        tx, ty, tz = target_xyz
        bx, by, bz = sim_blocks[placing_block_id]["position"]
        blockers: List[Tuple[float, float, str]] = []

        for other_id, other in sim_blocks.items():
            if other_id == placing_block_id or other_id in placed_ids:
                continue
            ox, oy, oz = other["position"]
            blocks_pickup = math.hypot(ox - bx, oz - bz) < 0.045 and oy > (by + 0.030)
            blocks_target = (
                math.hypot(ox - tx, oz - tz) < clearance_radius
                and oy >= (ty - CUBE_SIZE * 0.5)
            )
            if blocks_pickup or blocks_target:
                blockers.append((-oy, math.hypot(ox - tx, oz - tz), other_id))

        blockers.sort()
        return [bid for _, _, bid in blockers]

    def _reorder_same_tier_vacate_first(
        self,
        tasks: List[Tuple[str, Tuple[float, float, float], str, int]],
        sim_blocks: Dict[str, Dict[str, Any]],
        placed_ids: set,
        clearance_radius: float = 0.076,
    ) -> List[Tuple[str, Tuple[float, float, float], str, int]]:
        """When an assigned block occupies another same-tier slot whose own target is clear, schedule it first."""
        if len(tasks) <= 1:
            return tasks
        ordered = list(tasks)
        for i in range(len(ordered)):
            b_i, s_i, _, _ = ordered[i]
            blockers_i = self._find_obstructing_blocks(sim_blocks, b_i, s_i, placed_ids, clearance_radius)
            if not blockers_i:
                continue
            for j in range(i + 1, len(ordered)):
                b_j, s_j, _, _ = ordered[j]
                if b_j in blockers_i and not self._find_obstructing_blocks(
                    sim_blocks, b_j, s_j, placed_ids, clearance_radius
                ):
                    task_j = ordered.pop(j)
                    ordered.insert(i, task_j)
                    break
        return ordered

    def _append_pick_and_place_with_clearance(
        self,
        plan: List[Dict[str, Any]],
        grounding: List[Dict[str, Any]],
        sim_blocks: Dict[str, Dict[str, Any]],
        block_id: str,
        target_xyz: Tuple[float, float, float],
        role_label: str,
        placed_ids: set,
        forbidden_slots: List[Tuple[float, float, float]],
        cleared_log: List[str],
        grounding_extra: Optional[Dict[str, Any]] = None,
        min_transit_y: Optional[float] = None,
        extra_dwell: int = 0,
    ):
        """Clear any per-step obstructions around source/target slots before generating pick-and-place steps."""
        for _ in range(len(sim_blocks)):
            blockers = self._find_obstructing_blocks(sim_blocks, block_id, target_xyz, placed_ids)
            if not blockers:
                break
            obs_id = blockers[0]
            obs = sim_blocks[obs_id]
            ox, oy, oz = obs["position"]
            src_pos = tuple(sim_blocks[block_id]["position"])
            sx, sy, sz = self._find_free_staging_slot(
                sim_blocks,
                exclude_ids={obs_id},
                forbidden_slots=list(forbidden_slots) + [src_pos, target_xyz],
            )
            grounding.append({
                "entity": obs_id,
                "color": obs["color"],
                "source_coords": [ox, oy, oz],
                "role": "Step Clearance Staging",
                "target_coords": [sx, sy, sz],
            })
            plan.extend(self._generate_pick_and_place(
                ox, oz, sx, sz, sy,
                f"{obs['name']} (Step Clearance Staging)",
                src_y=oy,
                min_transit_y=min_transit_y,
            ))
            sim_blocks[obs_id]["position"] = [sx, sy, sz]
            cleared_log.append(obs["name"])

        b = sim_blocks[block_id]
        bx, by, bz = b["position"]
        tx, ty, tz = target_xyz
        entry: Dict[str, Any] = {
            "entity": block_id,
            "color": b["color"],
            "source_coords": [bx, by, bz],
            "target_coords": [tx, ty, tz],
        }
        if grounding_extra:
            entry.update(grounding_extra)
        grounding.append(entry)

        plan.extend(self._generate_pick_and_place(
            bx, bz, tx, tz, ty,
            b["name"],
            src_y=by,
            min_transit_y=min_transit_y,
            extra_dwell=extra_dwell,
        ))
        sim_blocks[block_id]["position"] = [tx, ty, tz]
        placed_ids.add(block_id)

    def _generate_pick_and_place(
        self,
        src_x: float,
        src_z: float,
        dst_x: float,
        dst_z: float,
        dst_y: float,
        obj_name: str,
        min_transit_y: Optional[float] = None,
        extra_dwell: int = 0,
        src_y: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generates robust closed-loop pick-and-place waypoint sub-plan
        with metric-locked coordinates, soft approach, and zero-impulse drop.
        Dynamically adjusts transit and approach altitudes to safely clear lower layers of tower.
        """
        src_elev = max(0.0, src_y - (TABLE_TOP_Y + CUBE_HALF)) if src_y is not None else 0.0
        effective_pick_y = PICK_Y + (src_elev if src_elev > 0.015 else 0.0)
        # Calculate safe transit hover altitude above any existing stack layers or clearance planes
        transit_y = min(1.080, max(SAFE_HOVER_Y, dst_y + 0.055, (src_y + 0.055 if src_y else 0.0), min_transit_y or 0.0))

        # Place altitude corresponds to PICK_Y plus vertical layer offset above table.
        # For stacked layers (layer_offset > 0), add a 4mm lift buffer so parallel jaw tips
        # cleanly clear the top surface of the underlying base cube (+5.8mm margin),
        # completely eliminating jaw wedging and block deflection.
        layer_offset = max(0.0, dst_y - (TABLE_TOP_Y + CUBE_HALF))
        stack_clearance_pad = 0.008 if layer_offset > 0.01 else 0.000
        place_y = PICK_Y + layer_offset + stack_clearance_pad
        return [
            # 1. Safe Hover over source object
            {
                "action": "HOVER_ACQUIRE",
                "target": (src_x, transit_y, src_z),
                "gripper": 0.60,
                "desc": f"Hover over {obj_name} at [{src_x:.3f}, {src_z:.3f}]",
                "dwell_ticks": 10,
                "candidate_pitches": [-1.25, -1.0, -0.80, -1.45],
            },
            # 2. Descend to pick height (clearing table surface or underlying cube)
            {
                "action": "DESCEND_PICK",
                "target": (src_x, effective_pick_y, src_z),
                "gripper": 0.60,
                "desc": f"Descend to grip {obj_name}",
                "dwell_ticks": 12,
                "candidate_pitches": [-1.25, -1.0, -0.80, -1.45],
            },
            # 3. Grip closure
            {
                "action": "GRIP",
                "target": (src_x, effective_pick_y, src_z),
                "gripper": 1.0,
                "desc": f"Close parallel jaws around {obj_name}",
                "dwell_ticks": 18,
                "candidate_pitches": [-1.25, -1.0, -0.80, -1.45],
            },
            # 4. Clean vertical lift to safe transit altitude
            {
                "action": "LIFT",
                "target": (src_x, transit_y, src_z),
                "gripper": 1.0,
                "desc": f"Vertical lift of {obj_name} to transit height {transit_y:.3f}m",
                "dwell_ticks": 14,
                "candidate_pitches": [-0.60, -0.35, -0.12, -1.0, -1.25],
            },
            # 5. Horizontal transit to destination
            {
                "action": "TRANSIT",
                "target": (dst_x, transit_y, dst_z),
                "gripper": 1.0,
                "desc": f"Transit {obj_name} to [{dst_x:.3f}, {dst_z:.3f}]",
                "dwell_ticks": 15,
                "candidate_pitches": [-0.60, -0.35, -0.12, -1.0, -1.25],
            },
            # 6. Gentle descent to destination layer slot
            {
                "action": "DESCEND_PLACE",
                "target": (dst_x, place_y, dst_z),
                "gripper": 1.0,
                "desc": f"Soft descent to placement altitude {dst_y:.3f}m",
                "dwell_ticks": 15 + extra_dwell,
                "candidate_pitches": [-1.35, -1.25, -1.45, -1.0, -0.60, -0.12],
            },
            # 7. Zero-impulse release: hold stationary while opening jaws
            {
                "action": "SOFT_RELEASE",
                "target": (dst_x, place_y, dst_z),
                "gripper": 0.60,
                "desc": "Zero-impulse jaw release (prevent tower topple)",
                "dwell_ticks": 20 + extra_dwell,
                "candidate_pitches": [-1.35, -1.25, -1.45, -1.0, -0.60, -0.12],
            },
            # 8. Vertical ascend to safe hover
            {
                "action": "ASCEND_CLEAR",
                "target": (dst_x, transit_y, dst_z),
                "gripper": 0.60,
                "desc": "Ascend cleanly above placed cube",
                "dwell_ticks": 12,
                "candidate_pitches": [-1.25, -1.0, -0.60, -0.12],
            },
        ]

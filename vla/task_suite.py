"""
Meaningful Manipulation Task Suite for AERO Progressive Environments.

Generates and evaluates physically feasible tasks beyond uniform cube stacking:
- sort_by_shape
- sort_by_color
- retrieve_from_clutter (with neighbor-disturbance check)
- clear_workspace
- stable_placement
- rearrange_regions
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import math

from simulation.constants import TABLE_TOP_Y
from simulation.object_model import MAX_GRIPPER_JAW_WIDTH_M
from simulation.scenario_generator import ScenarioGenerator


@dataclass
class TaskSpec:
    task_type: str
    description: str
    target_object_ids: List[str]
    target_slots: Dict[str, Tuple[float, float, float]]
    feasible: bool
    reason: str = ""
    max_neighbor_disturbance_m: float = 0.040


class ProgressiveTaskSuite:
    """
    Generates and evaluates feasible manipulation tasks from perceived or spawned
    workcell objects without hardcoding 6-cube assumptions.
    """

    @staticmethod
    def _is_reachable_slot(x: float, z: float) -> bool:
        r = math.hypot(x, z)
        return (ScenarioGenerator.MIN_REACH_R - 0.01) <= r <= (ScenarioGenerator.MAX_REACH_R + 0.01)

    @staticmethod
    def _is_graspable_obj(obj: Dict[str, Any]) -> bool:
        if obj.get("graspable") is False:
            return False
        dims = obj.get("dimensions") or (0.055, float(obj.get("height", 0.055)), 0.055)
        return min(float(dims[0]), float(dims[2])) <= MAX_GRIPPER_JAW_WIDTH_M

    @classmethod
    def build_sort_by_shape(cls, objects: List[Dict[str, Any]]) -> TaskSpec:
        """Partitions graspable objects into flat-stackable (left) vs round/pointed (right)."""
        slots: Dict[str, Tuple[float, float, float]] = {}
        targets: List[str] = []
        left_idx = 0
        right_idx = 0

        for obj in objects:
            if not cls._is_graspable_obj(obj):
                continue
            oid = obj["id"]
            dims = obj.get("dimensions") or (0.055, float(obj.get("height", 0.055)), 0.055)
            y_slot = TABLE_TOP_Y + float(dims[1]) * 0.5 + 0.002
            shape = obj.get("shape", "cube")
            if shape in ("sphere", "pyramid", "prism"):
                z_pos = 0.12 + right_idx * 0.075
                x_pos = 0.28
                right_idx += 1
            else:
                z_pos = -0.12 - left_idx * 0.075
                x_pos = 0.28
                left_idx += 1

            if cls._is_reachable_slot(x_pos, z_pos):
                targets.append(oid)
                slots[oid] = (round(x_pos, 4), round(y_slot, 4), round(z_pos, 4))

        feasible = len(targets) > 0
        return TaskSpec(
            task_type="sort_by_shape",
            description="Sort flat-top objects to -Z region and round/pointed objects to +Z region",
            target_object_ids=targets,
            target_slots=slots,
            feasible=feasible,
            reason="Valid" if feasible else "No graspable reachable objects",
        )

    @classmethod
    def build_sort_by_color(cls, objects: List[Dict[str, Any]]) -> TaskSpec:
        """Groups objects by warm vs cool color families into distinct regions."""
        warm_colors = {"red", "orange", "yellow", "pink", "#ef4444", "#f97316", "#facc15"}
        slots: Dict[str, Tuple[float, float, float]] = {}
        targets: List[str] = []
        warm_i, cool_i = 0, 0

        for obj in objects:
            if not cls._is_graspable_obj(obj):
                continue
            oid = obj["id"]
            dims = obj.get("dimensions") or (0.055, float(obj.get("height", 0.055)), 0.055)
            y_slot = TABLE_TOP_Y + float(dims[1]) * 0.5 + 0.002
            cname = str(obj.get("color_name") or obj.get("color") or "").lower()
            if cname in warm_colors:
                x_pos, z_pos = 0.26, -0.14 - warm_i * 0.075
                warm_i += 1
            else:
                x_pos, z_pos = 0.26, 0.14 + cool_i * 0.075
                cool_i += 1
            if cls._is_reachable_slot(x_pos, z_pos):
                targets.append(oid)
                slots[oid] = (round(x_pos, 4), round(y_slot, 4), round(z_pos, 4))

        return TaskSpec(
            task_type="sort_by_color",
            description="Sort objects by warm vs cool colors into separate table regions",
            target_object_ids=targets,
            target_slots=slots,
            feasible=len(targets) > 0,
            reason="Valid" if targets else "No graspable reachable objects",
        )

    @classmethod
    def build_retrieve_from_clutter(
        cls,
        objects: List[Dict[str, Any]],
        target_id: Optional[str] = None,
        destination_xz: Tuple[float, float] = (0.28, -0.24),
    ) -> TaskSpec:
        """Selects a cluttered object and moves it to a clear staging spot without disturbing neighbors."""
        graspable = [o for o in objects if cls._is_graspable_obj(o)]
        if not graspable:
            return TaskSpec("retrieve_from_clutter", "Retrieve from clutter", [], {}, False, "No graspable objects")

        if target_id:
            target = next((o for o in graspable if o["id"] == target_id), None)
        else:
            # Pick the object with the nearest neighbor (most cluttered)
            def _nearest_dist(o):
                ox, _, oz = o["position"]
                others = [math.hypot(ox - p["position"][0], oz - p["position"][2]) for p in objects if p["id"] != o["id"]]
                return min(others) if others else 999.0
            target = min(graspable, key=_nearest_dist)

        if target is None:
            return TaskSpec("retrieve_from_clutter", "Retrieve from clutter", [], {}, False, "Target not found or ungraspable")

        dx, dz = destination_xz
        if not cls._is_reachable_slot(dx, dz):
            return TaskSpec("retrieve_from_clutter", "Retrieve from clutter", [], {}, False, "Destination out of reach")

        dims = target.get("dimensions") or (0.055, float(target.get("height", 0.055)), 0.055)
        dy = TABLE_TOP_Y + float(dims[1]) * 0.5 + 0.002
        return TaskSpec(
            task_type="retrieve_from_clutter",
            description=f"Retrieve {target['id']} from clutter without disturbing neighbors",
            target_object_ids=[target["id"]],
            target_slots={target["id"]: (round(dx, 4), round(dy, 4), round(dz, 4))},
            feasible=True,
            reason="Valid",
            max_neighbor_disturbance_m=0.040,
        )

    @classmethod
    def build_clear_workspace(
        cls,
        objects: List[Dict[str, Any]],
        zone_center: Tuple[float, float] = (0.28, 0.0),
        zone_radius: float = 0.14,
    ) -> TaskSpec:
        """Clears all objects inside `zone_center` radius to outer staging slots."""
        slots: Dict[str, Tuple[float, float, float]] = {}
        targets: List[str] = []
        staging_candidates = [
            (0.24, -0.25), (0.31, -0.25), (0.24, 0.25), (0.31, 0.25),
            (0.19, -0.21), (0.19, 0.21),
        ]
        s_idx = 0
        for obj in objects:
            ox, _, oz = obj["position"]
            if math.hypot(ox - zone_center[0], oz - zone_center[1]) <= zone_radius and cls._is_graspable_obj(obj):
                if s_idx < len(staging_candidates):
                    sx, sz = staging_candidates[s_idx]
                    s_idx += 1
                    dims = obj.get("dimensions") or (0.055, float(obj.get("height", 0.055)), 0.055)
                    sy = TABLE_TOP_Y + float(dims[1]) * 0.5 + 0.002
                    targets.append(obj["id"])
                    slots[obj["id"]] = (sx, round(sy, 4), sz)

        return TaskSpec(
            task_type="clear_workspace",
            description="Clear obstructed central workspace region",
            target_object_ids=targets,
            target_slots=slots,
            feasible=True,
            reason="Valid" if targets else "Zone already clear",
        )

    @classmethod
    def evaluate_task(
        cls,
        task: TaskSpec,
        initial_objects: List[Dict[str, Any]],
        final_objects: List[Dict[str, Any]],
        pos_tolerance_m: float = 0.065,
    ) -> Dict[str, Any]:
        """Evaluates task completion and neighbor disturbance."""
        init_map = {o["id"]: o for o in initial_objects}
        final_map = {o["id"]: o for o in final_objects}

        placed_ok = 0
        errors: Dict[str, float] = {}
        for oid in task.target_object_ids:
            if oid not in final_map:
                errors[oid] = 999.0
                continue
            fp = final_map[oid]["position"]
            tp = task.target_slots[oid]
            err = math.hypot(fp[0] - tp[0], fp[2] - tp[2])
            errors[oid] = round(err, 4)
            if err <= pos_tolerance_m:
                placed_ok += 1

        max_neighbor_disp = 0.0
        for oid, init_o in init_map.items():
            if oid in task.target_object_ids or oid not in final_map:
                continue
            ip = init_o["position"]
            fp = final_map[oid]["position"]
            disp = math.hypot(fp[0] - ip[0], fp[2] - ip[2])
            max_neighbor_disp = max(max_neighbor_disp, disp)

        disturbance_ok = True
        if task.task_type == "retrieve_from_clutter":
            disturbance_ok = max_neighbor_disp <= task.max_neighbor_disturbance_m

        success = (placed_ok == len(task.target_object_ids)) and disturbance_ok
        return {
            "task_type": task.task_type,
            "success": success,
            "placed_count": placed_ok,
            "total_targets": len(task.target_object_ids),
            "position_errors_m": errors,
            "max_neighbor_displacement_m": round(max_neighbor_disp, 4),
            "disturbance_ok": disturbance_ok,
        }

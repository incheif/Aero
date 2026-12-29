"""
Geometry-Driven Grasp & Placement Planner for AERO.

Generates grasp candidates, feasibility checks, obstacle collision checks,
and placement stability assessments strictly from estimated perceptual geometry
(never from simulator ground-truth IDs, labels, or positions).
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

from simulation.constants import TABLE_TOP_Y, MAX_ALTITUDE_CLAMP, ARM_MOUNT, PICK_Y
from simulation.object_model import (
    ObjectGeometry,
    GraspCandidate,
    PlacementConstraints,
    MAX_GRIPPER_JAW_WIDTH_M,
    compute_grasp_candidates,
    compute_placement_constraints,
)


@dataclass
class PlannedGrasp:
    """Feasible, collision-checked grasp pose in robot_base_frame."""
    target_pos: Tuple[float, float, float]
    hover_pos: Tuple[float, float, float]
    wrist_roll: float
    pitch: float
    jaw_span: float
    approach_axis: str
    quality: float
    collision_free: bool = True
    reason: str = "feasible"


@dataclass
class PlacementEvaluation:
    """Placement stability and container-fit evaluation."""
    stable: bool
    place_pos: Tuple[float, float, float]
    reason: str
    constraints: PlacementConstraints


class PerceivedGraspPlanner:
    """
    Plans grasps and placements from estimated object geometry & scene occupancy.
    """

    def __init__(self, max_jaw_width: float = MAX_GRIPPER_JAW_WIDTH_M):
        self.max_jaw_width = float(max_jaw_width)

    @staticmethod
    def geometry_from_entity(entity: Any) -> ObjectGeometry:
        """Extract ObjectGeometry from a SemanticEntity, TrackedObject, or ObjectDetection."""
        dims = getattr(entity, "bounding_box", None) or getattr(entity, "dimensions", None) or (0.055, 0.055, 0.055)
        dims_t = (float(dims[0]), float(dims[1]), float(dims[2]))
        shape = getattr(entity, "estimated_shape", None) or getattr(entity, "category", "cube")
        if shape not in ("cube", "cuboid", "cylinder", "disk", "sphere", "prism", "pyramid"):
            if shape in ("can", "mug", "bowl"):
                shape = "cylinder"
            elif shape in ("box", "marker", "tray"):
                shape = "cuboid"
            elif shape == "apple":
                shape = "sphere"
            else:
                shape = "cube"
        radius = 0.5 * max(dims_t[0], dims_t[2]) if shape in ("cylinder", "disk", "sphere") else None
        return ObjectGeometry(shape=shape, dimensions=dims_t, radius=radius)

    def generate_candidates(self, entity: Any) -> List[PlannedGrasp]:
        """
        Generate ranked grasp candidates from estimated object geometry and
        observable graspable surfaces.
        """
        pos = getattr(entity, "position", None) or getattr(entity, "position_base", None)
        if pos is None:
            return []
        cx, cy, cz = float(pos[0]), float(pos[1]), float(pos[2])
        yaw_rad = float(getattr(entity, "yaw_rad", 0.0))
        sem_label = str(getattr(entity, "semantic_label", "") or getattr(entity, "category", "")).lower()
        geom = self.geometry_from_entity(entity)

        # Trays are placement containers, not graspable targets
        if sem_label == "tray" or geom.min_horizontal_span > self.max_jaw_width * 1.45:
            return []

        candidates: List[PlannedGrasp] = []

        # Hollow rim grasp for wide bowls (outer diameter > max_jaw_width)
        if sem_label == "bowl" and geom.min_horizontal_span > self.max_jaw_width:
            r_rim = max(0.035, 0.5 * geom.min_horizontal_span - 0.008)
            for angle_offset in (0.0, math.pi * 0.5, math.pi, -math.pi * 0.5):
                ang = yaw_rad + angle_offset
                gx = cx + r_rim * math.cos(ang)
                gz = cz + r_rim * math.sin(ang)
                gy = min(MAX_ALTITUDE_CLAMP, cy + min(0.014, geom.dy * 0.35))
                candidates.append(
                    PlannedGrasp(
                        target_pos=(gx, gy, gz),
                        hover_pos=(gx, min(MAX_ALTITUDE_CLAMP, gy + 0.14), gz),
                        wrist_roll=ang,
                        pitch=-1.15,
                        jaw_span=0.012,
                        approach_axis="rim_top",
                        quality=0.82,
                        reason="rim_grasp",
                    )
                )
            return candidates

        base_cands = compute_grasp_candidates(geom)
        base_yaw = math.atan2(-cz, cx - ARM_MOUNT[0])
        for c in base_cands:
            # At world_yaw = 0, jaws open along +Z (perpendicular to +X).
            # In RGBDObjectDetector, yaw_rad is the angle of geom.dx from +X toward +Z.
            # When dx >= dz, jaws should open perpendicular to yaw_rad -> world_yaw = -yaw_rad.
            # When dz > dx, jaws should open along yaw_rad -> world_yaw = -yaw_rad + pi/2.
            narrow_yaw = -yaw_rad if geom.dx >= geom.dz else (-yaw_rad + math.pi * 0.5)
            aligned_roll = ((base_yaw - narrow_yaw + math.pi) % (2.0 * math.pi)) - math.pi
            gy = min(MAX_ALTITUDE_CLAMP, max(PICK_Y, cy + c.offset_y + 0.022))
            candidates.append(
                PlannedGrasp(
                    target_pos=(cx, gy, cz),
                    hover_pos=(cx, min(MAX_ALTITUDE_CLAMP, gy + 0.14), cz),
                    wrist_roll=aligned_roll,
                    pitch=-1.50 if c.pitch < -1.0 else c.pitch,
                    jaw_span=c.jaw_span,
                    approach_axis=c.approach_axis,
                    quality=c.quality,
                    reason="surface_grasp",
                )
            )

        candidates.sort(key=lambda g: g.quality, reverse=True)
        return candidates

    def check_grasp_collision(
        self,
        grasp: PlannedGrasp,
        target_id: str,
        obstacles: List[Dict[str, Any]],
        gripper_clearance_m: float = 0.032,
    ) -> bool:
        """
        Check whether approaching/closing at `grasp.target_pos` collides with
        neighboring estimated obstacles in clutter.
        Returns True if collision-free.
        """
        gx, gy, gz = grasp.target_pos
        # Jaw finger footprint extends ~0.045m along jaw axis
        jaw_half = 0.5 * grasp.jaw_span + 0.014
        for obs in obstacles:
            if obs.get("id") == target_id:
                continue
            ox, oy, oz = obs["position"]
            obs_r = float(obs.get("radius", 0.035))
            # Only check obstacles at overlapping height
            if abs(oy - gy) > 0.085:
                continue
            dist_xz = math.hypot(gx - ox, gz - oz)
            if dist_xz < (obs_r + gripper_clearance_m):
                # Check if jaw orientation avoids the neighbor
                dx = ox - gx
                dz = oz - gz
                # Jaw opening axis is perpendicular to finger axis
                open_x = -math.sin(grasp.wrist_roll)
                open_z = math.cos(grasp.wrist_roll)
                proj_open = abs(dx * open_x + dz * open_z)
                if proj_open < (obs_r + jaw_half):
                    return False
        return True

    def select_best_grasp(
        self,
        entity: Any,
        obstacles: List[Dict[str, Any]],
    ) -> Optional[PlannedGrasp]:
        """Select highest-quality collision-free grasp candidate for an estimated entity."""
        target_id = getattr(entity, "id", None) or getattr(entity, "track_id", "")
        cands = self.generate_candidates(entity)
        if not cands:
            return None

        for c in cands:
            if self.check_grasp_collision(c, target_id, obstacles):
                c.collision_free = True
                return c

        # Fallback: return highest-quality candidate flagged with collision_free=False
        cands[0].collision_free = False
        cands[0].reason = "clutter_constrained"
        return cands[0]

    def evaluate_placement(
        self,
        held_entity: Any,
        target_pos: Tuple[float, float, float],
        support_entity: Optional[Any] = None,
        obstacles: Optional[List[Dict[str, Any]]] = None,
    ) -> PlacementEvaluation:
        """
        Evaluate placement stability and collision clearance for placing `held_entity`
        at `target_pos` (optionally inside a `support_entity` such as a tray or bowl).
        """
        geom = self.geometry_from_entity(held_entity)
        constraints = compute_placement_constraints(geom)
        tx, ty, tz = float(target_pos[0]), float(target_pos[1]), float(target_pos[2])

        # Adjust placement altitude based on support surface or table
        if support_entity is not None:
            s_dims = getattr(support_entity, "bounding_box", None) or (0.20, 0.022, 0.16)
            s_pos = getattr(support_entity, "position", (tx, TABLE_TOP_Y + 0.011, tz))
            # Support interior floor is slightly above table
            support_floor_y = float(s_pos[1]) - float(s_dims[1]) * 0.5 + 0.008
            place_y = support_floor_y + geom.dy * 0.5
            # Check if object fits inside container footprint
            inner_w = max(0.02, float(s_dims[0]) - 0.020)
            inner_d = max(0.02, float(s_dims[2]) - 0.020)
            fits = (geom.dx <= inner_w and geom.dz <= inner_d) or (geom.dz <= inner_w and geom.dx <= inner_d)
            if not fits:
                return PlacementEvaluation(
                    stable=False,
                    place_pos=(tx, place_y, tz),
                    reason="object_exceeds_container_bounds",
                    constraints=constraints,
                )
        else:
            place_y = max(TABLE_TOP_Y + geom.dy * 0.5, ty)

        # Check roll-prone objects placed on open table without containment
        if constraints.roll_prone and support_entity is None:
            return PlacementEvaluation(
                stable=True,
                place_pos=(tx, place_y, tz),
                reason="roll_prone_on_flat_surface",
                constraints=constraints,
            )

        # Check collision with other obstacles at destination
        if obstacles:
            held_id = getattr(held_entity, "id", "")
            supp_id = getattr(support_entity, "id", "") if support_entity else ""
            for obs in obstacles:
                oid = obs.get("id", "")
                if oid in (held_id, supp_id):
                    continue
                ox, oy, oz = obs["position"]
                if abs(oy - place_y) > 0.08:
                    continue
                if math.hypot(tx - ox, tz - oz) < (geom.max_horizontal_radius + float(obs.get("radius", 0.035)) - 0.005):
                    return PlacementEvaluation(
                        stable=False,
                        place_pos=(tx, place_y, tz),
                        reason="destination_occupied",
                        constraints=constraints,
                    )

        return PlacementEvaluation(
            stable=not constraints.tip_prone or support_entity is not None,
            place_pos=(tx, place_y, tz),
            reason="stable_placement",
            constraints=constraints,
        )

    def check_transport_clearance(
        self,
        start_xz: Tuple[float, float],
        end_xz: Tuple[float, float],
        held_entity: Any,
        obstacles: List[Dict[str, Any]],
        ignore_ids: Tuple[str, ...] = (),
        transport_y: float = TABLE_TOP_Y + 0.16,
    ) -> Tuple[bool, List[str]]:
        """
        Evaluate collision clearance for both the carried object and the gripper
        along the elevated transport corridor from start_xz to end_xz.
        """
        geom = self.geometry_from_entity(held_entity)
        carried_r = geom.max_horizontal_radius + 0.015
        sx, sz = float(start_xz[0]), float(start_xz[1])
        ex, ez = float(end_xz[0]), float(end_xz[1])
        dx, dz = ex - sx, ez - sz
        seg_len_sq = dx * dx + dz * dz
        blocking: List[str] = []

        for obs in obstacles:
            oid = str(obs.get("id", ""))
            if oid in ignore_ids:
                continue
            ox, oy, oz = obs["position"]
            oh = float(obs.get("dimensions", [0.05, 0.05, 0.05])[1]) if obs.get("dimensions") else 0.05
            # Check if obstacle top could reach carried object bottom during transport
            obs_top = oy + oh * 0.5
            carried_bottom = transport_y - geom.dy * 0.5 - 0.02
            if obs_top < carried_bottom:
                continue
            if seg_len_sq < 1e-8:
                dist = math.hypot(ox - sx, oz - sz)
            else:
                t = max(0.0, min(1.0, ((ox - sx) * dx + (oz - sz) * dz) / seg_len_sq))
                px, pz = sx + t * dx, sz + t * dz
                dist = math.hypot(ox - px, oz - pz)
            obs_r = float(obs.get("radius", 0.035))
            if dist < (carried_r + obs_r):
                blocking.append(oid)

        return (len(blocking) == 0), blocking

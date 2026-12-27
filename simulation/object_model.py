"""
Unified Object Representation for AERO Progressive Environments.

Separates privileged simulator ground-truth state (`SimObjectState`) from
robot-facing perceptual state (`PerceivedObject`), while supporting diverse
rigid-body geometries, physical properties, grasp candidates, and placement
constraints without hardcoding per-object manipulation logic.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import math


SUPPORTED_SHAPES = ("cube", "cuboid", "cylinder", "disk", "sphere", "prism", "pyramid")
MAX_GRIPPER_JAW_WIDTH_M = 0.085  # SO-101 / SO-100 maximum effective jaw span (m)


@dataclass
class ObjectGeometry:
    """Metric geometry and grasp-affordance bounds of a rigid object."""

    shape: str = "cube"  # cube | cuboid | cylinder | disk | sphere | prism | pyramid
    dimensions: Tuple[float, float, float] = (0.055, 0.055, 0.055)  # (dx, dy, dz) meters
    radius: Optional[float] = None  # For cylinder / disk / sphere

    @property
    def dx(self) -> float:
        return float(self.dimensions[0])

    @property
    def dy(self) -> float:
        return float(self.dimensions[1])

    @property
    def dz(self) -> float:
        return float(self.dimensions[2])

    @property
    def height(self) -> float:
        return float(self.dimensions[1])

    @property
    def min_horizontal_span(self) -> float:
        """Minimum width in XZ plane (determines whether gripper jaws can span it)."""
        if self.shape in ("cylinder", "disk", "sphere") and self.radius is not None:
            return float(self.radius * 2.0)
        return float(min(self.dimensions[0], self.dimensions[2]))

    @property
    def max_horizontal_radius(self) -> float:
        if self.shape in ("cylinder", "disk", "sphere") and self.radius is not None:
            return float(self.radius)
        return 0.5 * math.hypot(self.dimensions[0], self.dimensions[2])

    def is_graspable(self, max_jaw_width: float = MAX_GRIPPER_JAW_WIDTH_M) -> bool:
        return self.min_horizontal_span <= max_jaw_width

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shape": self.shape,
            "dimensions": [round(float(v), 5) for v in self.dimensions],
            "radius": round(float(self.radius), 5) if self.radius is not None else None,
            "height": round(self.height, 5),
            "min_horizontal_span": round(self.min_horizontal_span, 5),
            "graspable": self.is_graspable(),
        }


@dataclass
class PhysicalProperties:
    """Rigid-body physical parameters."""

    mass: float = 0.35
    friction: float = 1.6
    restitution: float = 0.05

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mass": round(float(self.mass), 4),
            "friction": round(float(self.friction), 4),
            "restitution": round(float(self.restitution), 4),
        }


@dataclass
class VisualAppearance:
    """Visual color metadata."""

    color_name: str = "red"
    color_rgb: Tuple[int, int, int] = (239, 68, 68)
    rgba: Tuple[float, float, float, float] = (0.937, 0.267, 0.267, 1.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "color_name": self.color_name,
            "color_rgb": list(self.color_rgb),
            "rgba": [round(float(v), 4) for v in self.rgba],
        }


@dataclass
class GraspCandidate:
    """Geometry-derived candidate grasp pose relative to object center."""

    offset_y: float
    wrist_roll: float = 0.0
    pitch: float = -1.10
    jaw_span: float = 0.055
    approach_axis: str = "top"
    quality: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "offset_y": round(float(self.offset_y), 5),
            "wrist_roll": round(float(self.wrist_roll), 4),
            "pitch": round(float(self.pitch), 4),
            "jaw_span": round(float(self.jaw_span), 5),
            "approach_axis": self.approach_axis,
            "quality": round(float(self.quality), 3),
        }


@dataclass
class PlacementConstraints:
    """Physical placement and stacking rules derived from object geometry."""

    stackable_top: bool = True
    requires_flat_support: bool = True
    roll_prone: bool = False
    tip_prone: bool = False
    min_support_radius: float = 0.020

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stackable_top": self.stackable_top,
            "requires_flat_support": self.requires_flat_support,
            "roll_prone": self.roll_prone,
            "tip_prone": self.tip_prone,
            "min_support_radius": round(float(self.min_support_radius), 4),
        }


def compute_grasp_candidates(geom: ObjectGeometry) -> List[GraspCandidate]:
    """Derives valid grasp candidates purely from object geometry."""
    if not geom.is_graspable():
        return []

    dx, dy, dz = geom.dimensions
    candidates: List[GraspCandidate] = []

    if geom.shape == "disk":
        candidates.append(GraspCandidate(offset_y=min(0.012, dy * 0.52), wrist_roll=0.0, pitch=-1.15, jaw_span=geom.min_horizontal_span, quality=0.90))
        candidates.append(GraspCandidate(offset_y=min(0.012, dy * 0.52), wrist_roll=1.5708, pitch=-1.15, jaw_span=geom.min_horizontal_span, quality=0.90))
    elif geom.shape == "sphere":
        r = geom.radius if geom.radius is not None else (0.5 * dy)
        candidates.append(GraspCandidate(offset_y=min(0.022, r * 0.85), wrist_roll=0.0, pitch=-1.12, jaw_span=2.0 * r, quality=0.80))
        candidates.append(GraspCandidate(offset_y=min(0.022, r * 0.85), wrist_roll=1.5708, pitch=-1.12, jaw_span=2.0 * r, quality=0.80))
    elif geom.shape in ("cuboid", "prism"):
        # Prefer grasping across the narrower horizontal axis
        if dx <= dz:
            candidates.append(GraspCandidate(offset_y=min(0.0245, dy * 0.44), wrist_roll=0.0, pitch=-1.10, jaw_span=dx, quality=1.0))
            if dz <= MAX_GRIPPER_JAW_WIDTH_M:
                candidates.append(GraspCandidate(offset_y=min(0.0245, dy * 0.44), wrist_roll=1.5708, pitch=-1.10, jaw_span=dz, quality=0.85))
        else:
            candidates.append(GraspCandidate(offset_y=min(0.0245, dy * 0.44), wrist_roll=1.5708, pitch=-1.10, jaw_span=dz, quality=1.0))
            if dx <= MAX_GRIPPER_JAW_WIDTH_M:
                candidates.append(GraspCandidate(offset_y=min(0.0245, dy * 0.44), wrist_roll=0.0, pitch=-1.10, jaw_span=dx, quality=0.85))
    else:
        # Cube, upright cylinder, pyramid
        offset_y = min(0.0245, dy * 0.445)
        candidates.append(GraspCandidate(offset_y=offset_y, wrist_roll=0.0, pitch=-1.10, jaw_span=geom.min_horizontal_span, quality=1.0))
        candidates.append(GraspCandidate(offset_y=offset_y, wrist_roll=1.5708, pitch=-1.10, jaw_span=geom.min_horizontal_span, quality=0.95))

    return candidates


def compute_placement_constraints(geom: ObjectGeometry) -> PlacementConstraints:
    """Derives placement stability constraints from geometry."""
    is_round = geom.shape == "sphere"
    is_pointed = geom.shape in ("pyramid",)
    is_tall_narrow = (geom.dy > max(geom.dx, geom.dz) * 1.45) and geom.shape in ("cuboid", "cylinder", "prism")
    return PlacementConstraints(
        stackable_top=not (is_round or is_pointed),
        requires_flat_support=True,
        roll_prone=is_round,
        tip_prone=is_tall_narrow,
        min_support_radius=0.35 * geom.min_horizontal_span,
    )


@dataclass
class SimObjectState:
    """
    Privileged simulator object state. Never pass privileged fields directly
    to observation-based planners or future world models.
    """

    object_id: str
    geometry: ObjectGeometry
    position: List[float]
    rotation: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0])
    velocity: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    physics: PhysicalProperties = field(default_factory=PhysicalProperties)
    appearance: VisualAppearance = field(default_factory=VisualAppearance)
    grasp_candidates: List[GraspCandidate] = field(default_factory=list)
    placement_constraints: PlacementConstraints = field(default_factory=PlacementConstraints)
    is_grasped: bool = False
    supported_by: str = "table"
    stacked_layer: int = 0

    def __post_init__(self):
        if not self.grasp_candidates:
            self.grasp_candidates = compute_grasp_candidates(self.geometry)
        if self.placement_constraints is None:
            self.placement_constraints = compute_placement_constraints(self.geometry)

    def to_privileged_dict(self) -> Dict[str, Any]:
        return {
            "id": self.object_id,
            "geometry": self.geometry.to_dict(),
            "position": [round(float(v), 5) for v in self.position],
            "rotation": [round(float(v), 5) for v in self.rotation],
            "velocity": [round(float(v), 5) for v in self.velocity],
            "physics": self.physics.to_dict(),
            "appearance": self.appearance.to_dict(),
            "grasp_candidates": [g.to_dict() for g in self.grasp_candidates],
            "placement_constraints": self.placement_constraints.to_dict(),
            "is_grasped": bool(self.is_grasped),
            "supported_by": self.supported_by,
            "stacked_layer": int(self.stacked_layer),
        }


@dataclass
class PerceivedObject:
    """
    Strictly non-privileged object representation built from camera/depth/tracker
    observations. Safe for robot planning and world-model observation streams.
    """

    track_id: str
    shape: str
    estimated_pose: List[float]          # [x, y, z]
    estimated_dimensions: Tuple[float, float, float]
    confidence: float
    color_name: Optional[str] = None
    grasp_candidates: List[GraspCandidate] = field(default_factory=list)
    placement_constraints: PlacementConstraints = field(default_factory=PlacementConstraints)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "shape": self.shape,
            "estimated_pose": [round(float(v), 4) for v in self.estimated_pose],
            "estimated_dimensions": [round(float(v), 4) for v in self.estimated_dimensions],
            "confidence": round(float(self.confidence), 3),
            "color_name": self.color_name,
            "grasp_candidates": [g.to_dict() for g in self.grasp_candidates],
            "placement_constraints": self.placement_constraints.to_dict(),
        }

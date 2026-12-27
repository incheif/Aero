"""
Deterministic Seeded Scenario Generator for AERO Progressive Environments.

Supports:
- Level 1: Structured cube baseline (reproducible initial layout).
- Level 2: Object diversity (cuboids, cylinders, spheres, prisms, varied orientations,
           varied mass, friction, and restitution).
- Level 3: Clutter & uncertainty (dense clutter, narrow grasp corridors, partial
           occlusion, unstable arrangements, perception noise, and external disturbances).

Level 4 (articulated and deformable objects) is intentionally outside current scope.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any
import math
import random

from .constants import (
    BLOCK_SPAWNS,
    CUBE_SIZE,
    CUBE_HALF,
    TABLE_TOP_Y,
    BLOCK_MASS,
)
from .object_model import MAX_GRIPPER_JAW_WIDTH_M


COLOR_PALETTE: List[Tuple[str, str, Tuple[int, int, int]]] = [
    ("red", "#EF4444", (239, 68, 68)),
    ("blue", "#3B82F6", (59, 130, 246)),
    ("yellow", "#FACC15", (250, 204, 21)),
    ("green", "#22C55E", (34, 197, 94)),
    ("orange", "#F97316", (249, 115, 22)),
    ("purple", "#A855F7", (168, 85, 247)),
    ("cyan", "#06B6D4", (6, 182, 212)),
    ("pink", "#EC4899", (236, 72, 153)),
]


@dataclass
class ScenarioConfig:
    """Configuration for deterministic progressive environment generation."""

    level: int = 1  # 1=Structured, 2=Diverse Objects, 3=Clutter & Uncertainty
    seed: int = 42
    num_objects: int = 6
    object_types: Tuple[str, ...] = ("cube",)
    spatial_density: float = 0.35          # 0.0 (sparse) .. 1.0 (tight)
    dimension_scale_range: Tuple[float, float] = (0.75, 1.25)
    mass_range: Tuple[float, float] = (0.20, 0.55)
    friction_range: Tuple[float, float] = (1.1, 2.2)
    restitution_range: Tuple[float, float] = (0.02, 0.25)
    clutter_level: float = 0.0             # 0.0 .. 1.0
    perception_noise: float = 0.0          # 0.0 .. 1.0
    disturbance_prob: float = 0.0          # per-step/window disturbance probability
    randomize_orientations: bool = False

    def __post_init__(self):
        if self.level == 1 and self.object_types == ("cube",):
            pass
        elif self.level == 2 and self.object_types == ("cube",):
            self.object_types = ("cuboid", "cylinder", "sphere", "prism", "cube")
            self.randomize_orientations = True
        elif self.level >= 3:
            if self.object_types == ("cube",):
                self.object_types = ("cuboid", "cylinder", "sphere", "prism", "cube")
            self.randomize_orientations = True
            self.clutter_level = max(self.clutter_level, 0.65)
            self.perception_noise = max(self.perception_noise, 0.25)
            self.disturbance_prob = max(self.disturbance_prob, 0.05)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["object_types"] = list(self.object_types)
        return d


class ScenarioGenerator:
    """
    Generates validated, reproducible tabletop scenes from (seed, ScenarioConfig).
    """

    MIN_REACH_R = 0.17
    MAX_REACH_R = 0.39
    TABLE_X_BOUNDS = (0.14, 0.40)
    TABLE_Z_BOUNDS = (-0.30, 0.30)

    def __init__(self, config: Optional[ScenarioConfig] = None):
        self.config = config or ScenarioConfig()

    def _sample_dimensions(self, shape: str, rng: random.Random) -> Tuple[Tuple[float, float, float], Optional[float], bool]:
        lo, hi = self.config.dimension_scale_range
        s = rng.uniform(lo, hi)
        if shape == "cube":
            side = round(max(0.036, min(0.072, CUBE_SIZE * s)), 4)
            return (side, side, side), None, True
        elif shape == "cuboid":
            # Rectangular prism: one narrow graspable axis <= 0.068m, one longer axis
            narrow = round(rng.uniform(0.036, 0.062), 4)
            wide = round(rng.uniform(0.060, 0.095), 4)
            height = round(rng.uniform(0.035, 0.072), 4)
            if rng.random() < 0.5:
                return (narrow, height, wide), None, True
            return (wide, height, narrow), None, True
        elif shape in ("cylinder", "disk"):
            rad = round(rng.uniform(0.022, 0.036), 4)
            height = round(rng.uniform(0.020, 0.065), 4)
            return (rad * 2.0, height, rad * 2.0), rad, True
        elif shape == "sphere":
            rad = round(rng.uniform(0.020, 0.032), 4)
            return (rad * 2.0, rad * 2.0, rad * 2.0), rad, False
        elif shape in ("prism", "pyramid"):
            dx = round(rng.uniform(0.044, 0.066), 4)
            dz = round(rng.uniform(0.044, 0.066), 4)
            dy = round(rng.uniform(0.042, 0.065), 4)
            return (dx, dy, dz), None, False
        return (CUBE_SIZE, CUBE_SIZE, CUBE_SIZE), None, True

    @staticmethod
    def _yaw_to_quat(yaw_rad: float) -> List[float]:
        half = yaw_rad * 0.5
        return [0.0, round(math.sin(half), 5), 0.0, round(math.cos(half), 5)]

    @classmethod
    def validate_scene(cls, spawns: List[Dict[str, Any]]) -> Tuple[bool, str]:
        """Validates workspace reachability, non-intersection, and graspability."""
        for i, s in enumerate(spawns):
            px, py, pz = s["position"]
            r = math.hypot(px, pz)
            if r < cls.MIN_REACH_R - 0.02 or r > cls.MAX_REACH_R + 0.02:
                return False, f"Object {s['id']} out of 5-DOF reach (r={r:.3f}m)"
            dims = s.get("dimensions", (CUBE_SIZE, CUBE_SIZE, CUBE_SIZE))
            if min(dims[0], dims[2]) > MAX_GRIPPER_JAW_WIDTH_M:
                return False, f"Object {s['id']} exceeds gripper span ({min(dims[0], dims[2]):.3f}m)"
            r_i = 0.5 * math.hypot(dims[0], dims[2])
            for j in range(i + 1, len(spawns)):
                s2 = spawns[j]
                q = s2["position"]
                # Skip vertical stacking check if one sits above the other
                if abs(py - q[1]) > 0.03:
                    continue
                dims2 = s2.get("dimensions", (CUBE_SIZE, CUBE_SIZE, CUBE_SIZE))
                r_j = 0.5 * math.hypot(dims2[0], dims2[2])
                dist = math.hypot(px - q[0], pz - q[2])
                if dist < (r_i + r_j + 0.004):
                    return False, f"Initial intersection between {s['id']} and {s2['id']} (dist={dist:.3f}m)"
        return True, "Valid"

    def generate(self) -> Dict[str, Any]:
        """Generates a deterministic validated scenario dictionary."""
        cfg = self.config
        rng = random.Random(cfg.seed)

        # Level 1 reproducible baseline
        if cfg.level == 1 and cfg.num_objects == 6 and cfg.object_types == ("cube",) and cfg.spatial_density <= 0.4:
            spawns = []
            for base in BLOCK_SPAWNS:
                entry = dict(base)
                entry["dimensions"] = (CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)
                entry["mass"] = BLOCK_MASS
                entry["friction"] = 1.6
                entry["restitution"] = 0.05
                entry["rotation"] = [0.0, 0.0, 0.0, 1.0]
                spawns.append(entry)
            return {
                "config": cfg.to_dict(),
                "spawns": spawns,
                "valid": True,
                "validation_msg": "Baseline Level 1 layout",
            }

        spawns: List[Dict[str, Any]] = []
        # Tighter spacing as spatial_density / clutter_level increases
        density = max(cfg.spatial_density, cfg.clutter_level)
        min_gap = max(0.012, 0.048 - 0.034 * density)

        # Optional cluster anchor for Level 3 narrow-corridor clutter
        cluster_center = (
            rng.uniform(0.24, 0.31),
            rng.uniform(-0.08, 0.08),
        )

        for idx in range(cfg.num_objects):
            shape = cfg.object_types[idx % len(cfg.object_types)] if cfg.level <= 2 else rng.choice(cfg.object_types)
            dims, radius, stackable = self._sample_dimensions(shape, rng)
            color_name, color_hex, color_rgb = COLOR_PALETTE[idx % len(COLOR_PALETTE)]

            mass = round(rng.uniform(*cfg.mass_range), 3)
            friction = round(rng.uniform(*cfg.friction_range), 3)
            restitution = round(rng.uniform(*cfg.restitution_range), 3)
            yaw = rng.uniform(-math.pi, math.pi) if cfg.randomize_orientations else 0.0
            rot = self._yaw_to_quat(yaw)

            r_self = 0.5 * math.hypot(dims[0], dims[2])
            placed = False
            for attempt in range(200):
                if cfg.level >= 3 and idx < max(3, cfg.num_objects // 2):
                    # Dense clutter cluster around cluster_center
                    spread = 0.11 + 0.06 * (1.0 - density)
                    px = cluster_center[0] + rng.uniform(-spread, spread)
                    pz = cluster_center[1] + rng.uniform(-spread, spread)
                else:
                    px = rng.uniform(*self.TABLE_X_BOUNDS)
                    pz = rng.uniform(*self.TABLE_Z_BOUNDS)

                rad_reach = math.hypot(px, pz)
                if rad_reach < self.MIN_REACH_R or rad_reach > self.MAX_REACH_R:
                    continue

                overlap = False
                for prev in spawns:
                    pdims = prev["dimensions"]
                    r_prev = 0.5 * math.hypot(pdims[0], pdims[2])
                    if math.hypot(px - prev["position"][0], pz - prev["position"][2]) < (r_self + r_prev + min_gap):
                        overlap = True
                        break
                if not overlap:
                    py = round(TABLE_TOP_Y + dims[1] * 0.5 + 0.003, 4)
                    spawns.append({
                        "id": f"obj_{idx}_{color_name}_{shape}",
                        "name": f"{color_name.capitalize()} {shape.capitalize()}",
                        "color": color_hex,
                        "color_name": color_name,
                        "color_rgb": color_rgb,
                        "shape": shape,
                        "height": dims[1],
                        "dimensions": dims,
                        "radius": radius,
                        "stackable_top": stackable,
                        "mass": mass,
                        "friction": friction,
                        "restitution": restitution,
                        "position": [round(px, 4), py, round(pz, 4)],
                        "rotation": rot,
                    })
                    placed = True
                    break

            if not placed:
                raise RuntimeError(f"ScenarioGenerator failed to place object {idx} without intersection under seed={cfg.seed}")

        ok, msg = self.validate_scene(spawns)
        return {
            "config": cfg.to_dict(),
            "spawns": spawns,
            "valid": ok,
            "validation_msg": msg,
        }

    def apply_to_sim(self, sim: Any) -> Dict[str, Any]:
        """Generates the scenario and loads it into `sim`."""
        scene = self.generate()
        if hasattr(sim, "load_custom_spawns"):
            sim.load_custom_spawns(scene["spawns"], scenario=f"level_{self.config.level}")
        return scene


class DisturbanceInjector:
    """
    Deterministic seeded external disturbance injector for Level 3 uncertainty tests.
    Applies bounded physical perturbations to tabletop objects during execution.
    """

    def __init__(self, seed: int = 42, probability: float = 0.05, max_impulse: float = 0.025):
        self.rng = random.Random(seed + 997)
        self.probability = float(probability)
        self.max_impulse = float(max_impulse)
        self.events: List[Dict[str, Any]] = []

    def maybe_disturb(self, sim: Any, tick: int) -> Optional[Dict[str, Any]]:
        if self.probability <= 0.0 or self.rng.random() >= self.probability:
            return None
        candidates = [b for b in sim.blocks.values() if not b.is_grasped]
        if not candidates:
            return None
        target = self.rng.choice(candidates)
        old_pos = list(target.position)
        if hasattr(sim, "apply_external_wrench") and getattr(sim, "grasp_mode", "kinematic") == "physical":
            fx = self.rng.uniform(-6.0, 6.0) * (self.max_impulse / 0.025)
            fz = self.rng.uniform(-6.0, 6.0) * (self.max_impulse / 0.025)
            ty = self.rng.uniform(-0.15, 0.15)
            sim.apply_external_wrench(target.id, force=(fx, 0.0, fz), torque=(0.0, ty, 0.0), ticks=5)
            evt = {
                "tick": tick,
                "object_id": target.id,
                "type": "external_wrench",
                "force": [round(fx, 3), 0.0, round(fz, 3)],
                "torque": [0.0, round(ty, 3), 0.0],
                "old_position": [round(v, 4) for v in old_pos],
                "new_position": [round(v, 4) for v in old_pos],
            }
            self.events.append(evt)
            return evt

        dx = self.rng.uniform(-self.max_impulse, self.max_impulse)
        dz = self.rng.uniform(-self.max_impulse, self.max_impulse)
        new_pos = [old_pos[0] + dx, old_pos[1], old_pos[2] + dz]
        if hasattr(sim, "set_block_pose"):
            sim.set_block_pose(target.id, new_pos, target.rotation)
        else:
            target.position = new_pos
        evt = {
            "tick": tick,
            "object_id": target.id,
            "old_position": [round(v, 4) for v in old_pos],
            "new_position": [round(v, 4) for v in new_pos],
        }
        self.events.append(evt)
        return evt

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


REALISTIC_SCENARIO_TYPES = (
    "workspace_organisation",
    "household_sorting",
    "cluttered_retrieval",
    "packing",
)


class RealisticWorkcellGenerator:
    """
    Seeded generator for realistic YCB manipulation workcells with fixtures (trays,
    bowls/containers), randomized object arrangements, orientations, lighting,
    friction, mass, and perception noise within physically plausible bounds.
    """

    DIFFICULTY_PRESETS: Dict[str, Dict[str, Any]] = {
        "easy": {
            "clearance_m": 0.032,
            "friction_range": (0.90, 1.10),
            "mass_range": (0.92, 1.08),
            "rgb_noise_std": 0.0,
            "depth_noise_std": 0.0,
            "yaw_range": (-0.35, 0.35),
        },
        "medium": {
            "clearance_m": 0.018,
            "friction_range": (0.80, 1.20),
            "mass_range": (0.88, 1.12),
            "rgb_noise_std": 2.5,
            "depth_noise_std": 0.0008,
            "yaw_range": (-math.pi * 0.5, math.pi * 0.5),
        },
        "hard": {
            "clearance_m": 0.010,
            "friction_range": (0.72, 1.28),
            "mass_range": (0.82, 1.18),
            "rgb_noise_std": 5.0,
            "depth_noise_std": 0.0018,
            "yaw_range": (-math.pi, math.pi),
        },
    }

    def __init__(self, scenario_type: str = "workspace_organisation", difficulty: str = "medium", seed: int = 42):
        self.scenario_type = scenario_type if scenario_type in REALISTIC_SCENARIO_TYPES else "workspace_organisation"
        self.difficulty = difficulty if difficulty in self.DIFFICULTY_PRESETS else "medium"
        self.seed = int(seed)

    def generate(self) -> Dict[str, Any]:
        from .ycb_objects import make_ycb_spawn, YCB_OBJECT_CATALOG

        rng = random.Random(self.seed)
        preset = self.DIFFICULTY_PRESETS[self.difficulty]
        clearance = float(preset["clearance_m"])
        yaw_lo, yaw_hi = preset["yaw_range"]

        spawns: List[Dict[str, Any]] = []
        placed_circles: List[Tuple[float, float, float]] = []

        def _add_item(obj_id: str, ycb_key: str, pos_xz: Tuple[float, float], name: str, yaw: float):
            s = make_ycb_spawn(obj_id, ycb_key, pos_xz, name=name, yaw_rad=yaw)
            f_scale = rng.uniform(*preset["friction_range"])
            m_scale = rng.uniform(*preset["mass_range"])
            s["friction"] = round(float(s["friction"]) * f_scale, 3)
            s["mass"] = round(float(s["mass"]) * m_scale, 4)
            dims = s["dimensions"]
            r = 0.5 * math.hypot(dims[0], dims[2])
            spawns.append(s)
            placed_circles.append((pos_xz[0], pos_xz[1], r))

        def _place_non_overlapping(obj_id: str, ycb_key: str, name: str, x_rng: Tuple[float, float], z_rng: Tuple[float, float], fixed_yaw: Optional[float] = None):
            dims = YCB_OBJECT_CATALOG[ycb_key]["dimensions"]
            r = 0.5 * math.hypot(dims[0], dims[2])
            for _ in range(160):
                px = round(rng.uniform(*x_rng), 4)
                pz = round(rng.uniform(*z_rng), 4)
                reach = math.hypot(px, pz)
                if reach < 0.16 or reach > 0.39:
                    continue
                if all(math.hypot(px - ox, pz - oz) >= (r + orad + clearance) for ox, oz, orad in placed_circles):
                    yaw = fixed_yaw if fixed_yaw is not None else rng.uniform(yaw_lo, yaw_hi)
                    _add_item(obj_id, ycb_key, (px, pz), name, yaw)
                    return True
            return False

        if self.scenario_type == "workspace_organisation":
            tray_xz = (round(rng.uniform(0.24, 0.28), 3), round(rng.uniform(0.17, 0.21), 3))
            _add_item("ycb_tray_1", "ycb_tray", tray_xz, "Organizer Tray", 0.0)
            _place_non_overlapping("ycb_marker_1", "040_large_marker", "Marker", (0.18, 0.31), (-0.18, 0.02))
            _place_non_overlapping("ycb_gelatin_1", "009_gelatin_box", "Gelatin Box", (0.17, 0.32), (-0.22, 0.02))
            _place_non_overlapping("ycb_pudding_1", "008_pudding_box", "Pudding Box", (0.18, 0.34), (-0.22, 0.02))
            _place_non_overlapping("ycb_sponge_1", "026_sponge", "Sponge", (0.18, 0.34), (-0.22, 0.04))

        elif self.scenario_type == "household_sorting":
            _add_item("ycb_tray_1", "ycb_tray", (0.25, 0.21), "Food Tray", 0.0)
            _add_item("ycb_bowl_1", "024_bowl", (0.25, -0.21), "Utility Bowl", 0.0)
            _place_non_overlapping("ycb_can_1", "005_tomato_soup_can", "Tomato Soup Can", (0.17, 0.36), (-0.09, 0.09))
            _place_non_overlapping("ycb_apple_1", "013_apple", "Apple", (0.17, 0.36), (-0.09, 0.09))
            _place_non_overlapping("ycb_sponge_1", "026_sponge", "Sponge", (0.17, 0.36), (-0.09, 0.09))
            _place_non_overlapping("ycb_mug_1", "025_mug", "Mug", (0.17, 0.36), (-0.09, 0.09))

        elif self.scenario_type == "cluttered_retrieval":
            _add_item("ycb_tray_1", "ycb_tray", (0.26, 0.19), "Organizer Tray", 0.0)
            # Place target marker in central workspace, surrounded by taller/adjacent clutter
            mx = round(rng.uniform(0.21, 0.27), 4)
            mz = round(rng.uniform(-0.05, 0.02), 4)
            _add_item("ycb_marker_1", "040_large_marker", (mx, mz), "Marker", rng.uniform(-0.4, 0.4))
            _place_non_overlapping("ycb_can_1", "005_tomato_soup_can", "Soup Can", (mx - 0.10, mx + 0.11), (mz - 0.14, mz - 0.06))
            _place_non_overlapping("ycb_gelatin_1", "009_gelatin_box", "Gelatin Box", (0.16, 0.24), (-0.20, -0.09))
            _place_non_overlapping("ycb_sponge_1", "026_sponge", "Sponge", (0.28, 0.36), (-0.02, 0.08))
            _place_non_overlapping("ycb_apple_1", "013_apple", "Apple", (0.16, 0.24), (-0.24, -0.14))

        elif self.scenario_type == "packing":
            _add_item("ycb_tray_1", "ycb_tray", (0.26, 0.18), "Packing Container", 0.0)
            _place_non_overlapping("ycb_marker_1", "040_large_marker", "Marker", (0.18, 0.34), (-0.22, 0.02))
            _place_non_overlapping("ycb_gelatin_1", "009_gelatin_box", "Gelatin Box", (0.18, 0.34), (-0.22, 0.02))
            _place_non_overlapping("ycb_sponge_1", "026_sponge", "Sponge", (0.18, 0.34), (-0.22, 0.02))
            _place_non_overlapping("ycb_apple_1", "013_apple", "Apple", (0.18, 0.34), (-0.22, 0.02))

        lighting = {
            "diffuse": (round(rng.uniform(0.60, 1.02), 3), round(rng.uniform(0.60, 1.00), 3), round(rng.uniform(0.58, 0.98), 3)),
            "ambient": (round(rng.uniform(0.22, 0.42), 3), round(rng.uniform(0.22, 0.42), 3), round(rng.uniform(0.24, 0.44), 3)),
        }

        return {
            "scenario_type": self.scenario_type,
            "difficulty": self.difficulty,
            "seed": self.seed,
            "spawns": spawns,
            "lighting": lighting,
            "rgb_noise_std": preset["rgb_noise_std"],
            "depth_noise_std": preset["depth_noise_std"],
        }

    def apply_to_sim(self, sim: Any, camera: Optional[Any] = None) -> Dict[str, Any]:
        """Generates the realistic workcell and applies spawns, lighting, and noise."""
        scene = self.generate()
        if hasattr(sim, "load_custom_spawns"):
            sim.load_custom_spawns(scene["spawns"], scenario=scene["scenario_type"])
        if hasattr(sim, "set_lighting"):
            sim.set_lighting(diffuse=scene["lighting"]["diffuse"], ambient=scene["lighting"]["ambient"])
        if camera is not None:
            camera.rgb_noise_std = float(scene["rgb_noise_std"])
            camera.depth_noise_std = float(scene["depth_noise_std"])
        return scene

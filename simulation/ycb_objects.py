"""
Curated YCB-style Rigid Tabletop Objects for AERO SO-101 Workcell.

Provides 7+ rigid objects + tabletop tray with:
- Realistic metric dimensions (no arbitrary resizing), compatible with SO-101's
  0.085m gripper jaw span and payload.
- Watertight binary STL visual meshes stored under simulation/assets/ycb/.
- Separated simplified physics collision primitives/decompositions (contype/conaffinity=1,
  group=3) vs visual meshes (contype/conaffinity=0, group=0).
- Documented realistic mass, inertia (computed by MuJoCo from collision geoms), and friction.
"""

import math
import os
import struct
from typing import Dict, List, Tuple, Any
import numpy as np

from .constants import TABLE_TOP_Y


YCB_ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets", "ycb")


def _write_binary_stl(path: str, triangles: np.ndarray) -> None:
    """Write (N, 3, 3) float32 triangles to a binary STL file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tris = np.asarray(triangles, dtype=np.float32)
    n_tris = len(tris)
    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(norms > 1e-9, normals / np.maximum(norms, 1e-9), 0.0).astype(np.float32)

    with open(path, "wb") as f:
        f.write(b"AERO YCB Visual Mesh".ljust(80, b"\x00"))
        f.write(struct.pack("<I", n_tris))
        for i in range(n_tris):
            f.write(struct.pack("<3f", *normals[i]))
            f.write(struct.pack("<3f", *v0[i]))
            f.write(struct.pack("<3f", *v1[i]))
            f.write(struct.pack("<3f", *v2[i]))
            f.write(struct.pack("<H", 0))


def _box_triangles(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> List[List[List[float]]]:
    """Generate 12 triangles for an axis-aligned box centered at (cx, cy, cz) with half-extents (sx, sy, sz)."""
    x0, x1 = cx - sx, cx + sx
    y0, y1 = cy - sy, cy + sy
    z0, z1 = cz - sz, cz + sz
    verts = [
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ]
    faces = [
        (0, 2, 1), (0, 3, 2),  # -Z
        (4, 5, 6), (4, 6, 7),  # +Z
        (0, 1, 5), (0, 5, 4),  # -Y
        (2, 3, 7), (2, 7, 6),  # +Y
        (0, 4, 7), (0, 7, 3),  # -X
        (1, 2, 6), (1, 6, 5),  # +X
    ]
    return [[verts[a], verts[b], verts[c]] for a, b, c in faces]


def _lathe_triangles(profile_ry: List[Tuple[float, float]], n_seg: int = 32, axis: str = "y") -> np.ndarray:
    """Revolve a 2D (radius, height) profile around Y (or X) axis into triangles."""
    tris: List[List[List[float]]] = []
    angles = [2.0 * math.pi * i / n_seg for i in range(n_seg + 1)]

    def _pt(r: float, y: float, ang: float) -> List[float]:
        if axis == "x":
            return [y, r * math.sin(ang), r * math.cos(ang)]
        return [r * math.cos(ang), y, r * math.sin(ang)]

    for j in range(len(profile_ry) - 1):
        r0, y0 = profile_ry[j]
        r1, y1 = profile_ry[j + 1]
        for i in range(n_seg):
            a0, a1 = angles[i], angles[i + 1]
            p00 = _pt(r0, y0, a0)
            p10 = _pt(r0, y0, a1)
            p11 = _pt(r1, y1, a1)
            p01 = _pt(r1, y1, a0)
            if r0 > 1e-6:
                tris.append([p00, p11, p10])
            if r1 > 1e-6:
                tris.append([p00, p01, p11])
    return np.asarray(tris, dtype=np.float32)


def ensure_ycb_visual_meshes() -> Dict[str, str]:
    """Generate and cache all curated YCB visual STL meshes on disk. Returns {mesh_key: abs_path}."""
    os.makedirs(YCB_ASSETS_DIR, exist_ok=True)
    paths: Dict[str, str] = {}

    # 1. 005_tomato_soup_can: r=0.033m, h=0.101m (with raised top/bottom rims)
    can_path = os.path.join(YCB_ASSETS_DIR, "005_tomato_soup_can.stl")
    if not os.path.exists(can_path):
        hh = 0.0505
        prof = [
            (0.0, -hh), (0.033, -hh), (0.034, -hh + 0.004), (0.033, -hh + 0.006),
            (0.033, hh - 0.006), (0.034, hh - 0.004), (0.033, hh), (0.030, hh), (0.030, hh - 0.002), (0.0, hh - 0.002)
        ]
        _write_binary_stl(can_path, _lathe_triangles(prof, n_seg=36))
    paths["005_tomato_soup_can"] = can_path

    # 2. 008_pudding_box: 0.035 x 0.086 x 0.110 m
    pud_path = os.path.join(YCB_ASSETS_DIR, "008_pudding_box.stl")
    if not os.path.exists(pud_path):
        tris = _box_triangles(0.0, 0.0, 0.0, 0.0175, 0.043, 0.055)
        _write_binary_stl(pud_path, np.asarray(tris, dtype=np.float32))
    paths["008_pudding_box"] = pud_path

    # 3. 009_gelatin_box: 0.028 x 0.073 x 0.085 m
    gel_path = os.path.join(YCB_ASSETS_DIR, "009_gelatin_box.stl")
    if not os.path.exists(gel_path):
        tris = _box_triangles(0.0, 0.0, 0.0, 0.014, 0.0365, 0.0425)
        _write_binary_stl(gel_path, np.asarray(tris, dtype=np.float32))
    paths["009_gelatin_box"] = gel_path

    # 4. 025_mug: r_outer=0.040m, h=0.092m, wall=0.005m, side handle
    mug_path = os.path.join(YCB_ASSETS_DIR, "025_mug.stl")
    if not os.path.exists(mug_path):
        hh = 0.046
        prof = [
            (0.0, -hh), (0.038, -hh), (0.040, -hh + 0.006), (0.040, hh - 0.002),
            (0.039, hh), (0.035, hh), (0.035, -hh + 0.008), (0.0, -hh + 0.008)
        ]
        mug_tris = list(_lathe_triangles(prof, n_seg=36))
        # D-handle on +X side
        mug_tris.extend(_box_triangles(0.048, 0.020, 0.0, 0.010, 0.004, 0.005))
        mug_tris.extend(_box_triangles(0.048, -0.020, 0.0, 0.010, 0.004, 0.005))
        mug_tris.extend(_box_triangles(0.056, 0.0, 0.0, 0.004, 0.024, 0.005))
        _write_binary_stl(mug_path, np.asarray(mug_tris, dtype=np.float32))
    paths["025_mug"] = mug_path

    # 5. 040_large_marker: r=0.011m, length=0.142m along X axis
    marker_path = os.path.join(YCB_ASSETS_DIR, "040_large_marker.stl")
    if not os.path.exists(marker_path):
        prof = [
            (0.0, -0.071), (0.011, -0.071), (0.011, 0.025),
            (0.012, 0.027), (0.011, 0.064), (0.005, 0.071), (0.0, 0.071)
        ]
        _write_binary_stl(marker_path, _lathe_triangles(prof, n_seg=24, axis="x"))
    paths["040_large_marker"] = marker_path

    # 6. 013_apple: r=0.037m, h=0.072m
    apple_path = os.path.join(YCB_ASSETS_DIR, "013_apple.stl")
    if not os.path.exists(apple_path):
        prof = []
        steps = 18
        for i in range(steps + 1):
            t = math.pi * i / steps
            r = 0.037 * math.sin(t)
            y = -0.036 * math.cos(t)
            # Subtle top/bottom apple dimple
            if i in (0, steps):
                y *= 0.82
            prof.append((max(0.0, r), y))
        _write_binary_stl(apple_path, _lathe_triangles(prof, n_seg=28))
    paths["013_apple"] = apple_path

    # 7. 024_bowl: r_top=0.062m, r_base=0.042m, h=0.048m
    bowl_path = os.path.join(YCB_ASSETS_DIR, "024_bowl.stl")
    if not os.path.exists(bowl_path):
        hh = 0.024
        prof = [
            (0.0, -hh), (0.042, -hh), (0.056, 0.0), (0.062, hh),
            (0.057, hh), (0.051, 0.0), (0.037, -hh + 0.006), (0.0, -hh + 0.006)
        ]
        _write_binary_stl(bowl_path, _lathe_triangles(prof, n_seg=36))
    paths["024_bowl"] = bowl_path

    # 8. ycb_tray: 0.200 x 0.022 x 0.160 m with 4 raised walls
    tray_path = os.path.join(YCB_ASSETS_DIR, "ycb_tray.stl")
    if not os.path.exists(tray_path):
        tris: List[List[List[float]]] = []
        tris.extend(_box_triangles(0.0, -0.008, 0.0, 0.100, 0.003, 0.080))   # floor
        tris.extend(_box_triangles(0.0, 0.002, 0.076, 0.100, 0.009, 0.004))  # +Z wall
        tris.extend(_box_triangles(0.0, 0.002, -0.076, 0.100, 0.009, 0.004)) # -Z wall
        tris.extend(_box_triangles(0.096, 0.002, 0.0, 0.004, 0.009, 0.072))  # +X wall
        tris.extend(_box_triangles(-0.096, 0.002, 0.0, 0.004, 0.009, 0.072)) # -X wall
        _write_binary_stl(tray_path, np.asarray(tris, dtype=np.float32))
    paths["ycb_tray"] = tray_path

    return paths


# Documented physical properties of curated YCB objects (realistic SI units)
YCB_OBJECT_CATALOG: Dict[str, Dict[str, Any]] = {
    "005_tomato_soup_can": {
        "ycb_id": "005_tomato_soup_can",
        "semantic_label": "can",
        "shape": "cylinder",
        "dimensions": (0.066, 0.101, 0.066),
        "radius": 0.033,
        "mass": 0.349,
        "friction": 1.6,
        "restitution": 0.05,
        "color": "#DC2626",
        "color_rgb": (220, 38, 38),
        "notes": "Standard 305g tin soup can; 66mm diameter fits SO-101 85mm jaw span.",
    },
    "008_pudding_box": {
        "ycb_id": "008_pudding_box",
        "semantic_label": "box",
        "shape": "cuboid",
        "dimensions": (0.035, 0.086, 0.110),
        "mass": 0.187,
        "friction": 1.7,
        "restitution": 0.04,
        "color": "#78350F",
        "color_rgb": (120, 53, 15),
        "notes": "Cardboard pudding box; narrow 35mm thickness is graspable by SO-101.",
    },
    "009_gelatin_box": {
        "ycb_id": "009_gelatin_box",
        "semantic_label": "box",
        "shape": "cuboid",
        "dimensions": (0.028, 0.073, 0.085),
        "mass": 0.097,
        "friction": 1.7,
        "restitution": 0.04,
        "color": "#EF4444",
        "color_rgb": (239, 68, 68),
        "notes": "Small cardboard gelatin box; 28mm thickness.",
    },
    "025_mug": {
        "ycb_id": "025_mug",
        "semantic_label": "mug",
        "shape": "cylinder",
        "dimensions": (0.080, 0.092, 0.080),
        "radius": 0.040,
        "mass": 0.118,
        "friction": 1.5,
        "restitution": 0.05,
        "color": "#2563EB",
        "color_rgb": (37, 99, 235),
        "notes": "Hollow mug; 80mm outer diameter fits SO-101 jaws, rim-graspable.",
    },
    "040_large_marker": {
        "ycb_id": "040_large_marker",
        "semantic_label": "marker",
        "shape": "cuboid",
        "dimensions": (0.142, 0.022, 0.022),
        "radius": 0.011,
        "mass": 0.028,
        "friction": 1.5,
        "restitution": 0.05,
        "color": "#1F2937",
        "color_rgb": (31, 41, 55),
        "notes": "Dry-erase marker lying horizontally; 22mm shaft diameter.",
    },
    "013_apple": {
        "ycb_id": "013_apple",
        "semantic_label": "apple",
        "shape": "sphere",
        "dimensions": (0.074, 0.072, 0.074),
        "radius": 0.037,
        "mass": 0.068,
        "friction": 1.4,
        "restitution": 0.08,
        "color": "#16A34A",
        "color_rgb": (22, 163, 74),
        "notes": "Spherical fruit model; 74mm diameter.",
    },
    "024_bowl": {
        "ycb_id": "024_bowl",
        "semantic_label": "bowl",
        "shape": "cylinder",
        "dimensions": (0.124, 0.048, 0.124),
        "radius": 0.062,
        "mass": 0.147,
        "friction": 1.6,
        "restitution": 0.05,
        "color": "#F59E0B",
        "color_rgb": (245, 158, 11),
        "notes": "Small container bowl; rim-graspable at edge or placeable into tray.",
    },
    "ycb_tray": {
        "ycb_id": "ycb_tray",
        "semantic_label": "tray",
        "shape": "cuboid",
        "dimensions": (0.200, 0.022, 0.160),
        "mass": 0.320,
        "friction": 1.8,
        "restitution": 0.02,
        "color": "#64748B",
        "color_rgb": (100, 116, 139),
        "notes": "Tabletop organizer tray with 18mm walls for container placement.",
    },
}


def make_ycb_spawn(
    obj_id: str,
    ycb_key: str,
    position_xz: Tuple[float, float],
    name: str = "",
    color_override: Tuple[str, Tuple[int, int, int]] = None,
    yaw_rad: float = 0.0,
) -> Dict[str, Any]:
    """Build a spawn dictionary for MujocoSimulation from a curated YCB object entry."""
    spec = YCB_OBJECT_CATALOG[ycb_key]
    dims = spec["dimensions"]
    half_y = dims[1] * 0.5
    half_yaw = yaw_rad * 0.5
    quat = [0.0, math.sin(half_yaw), 0.0, math.cos(half_yaw)]
    col_hex, col_rgb = color_override if color_override else (spec["color"], spec["color_rgb"])
    return {
        "id": obj_id,
        "name": name or ycb_key,
        "ycb_id": ycb_key,
        "semantic_label": spec["semantic_label"],
        "shape": spec["shape"],
        "dimensions": dims,
        "height": dims[1],
        "radius": spec.get("radius"),
        "mass": spec["mass"],
        "friction": spec["friction"],
        "restitution": spec["restitution"],
        "color": col_hex,
        "color_rgb": col_rgb,
        "position": [float(position_xz[0]), TABLE_TOP_Y + half_y + 0.002, float(position_xz[1])],
        "rotation": quat,
        "mesh_key": ycb_key,
    }


def get_ycb_scenario_spawns(scenario: str = "ycb_tabletop") -> List[Dict[str, Any]]:
    """Return curated YCB tabletop scenarios for manipulation & validation."""
    if scenario == "ycb_clutter":
        return [
            make_ycb_spawn("ycb_marker_1", "040_large_marker", (0.23, 0.04), name="Marker", yaw_rad=0.25),
            make_ycb_spawn("ycb_can_1", "005_tomato_soup_can", (0.28, -0.11), name="Red Soup Can"),
            make_ycb_spawn("ycb_gelatin_1", "009_gelatin_box", (0.18, -0.09), name="Red Gelatin Box"),
            make_ycb_spawn("ycb_mug_1", "025_mug", (0.24, 0.17), name="Blue Mug"),
            make_ycb_spawn("ycb_pudding_1", "008_pudding_box", (0.33, 0.12), name="Pudding Box"),
            make_ycb_spawn("ycb_apple_1", "013_apple", (0.16, 0.21), name="Green Apple"),
        ]
    if scenario == "ycb_tray_task":
        return [
            make_ycb_spawn("ycb_tray_1", "ycb_tray", (0.26, 0.18), name="Gray Tray"),
            make_ycb_spawn("ycb_gelatin_1", "009_gelatin_box", (0.22, -0.12), name="Red Gelatin Box"),
            make_ycb_spawn("ycb_mug_1", "025_mug", (0.31, -0.08), name="Blue Mug"),
            make_ycb_spawn("ycb_marker_1", "040_large_marker", (0.19, 0.02), name="Marker"),
            make_ycb_spawn("ycb_can_1", "005_tomato_soup_can", (0.34, 0.03), name="Soup Can"),
        ]
    # Default: "ycb_tabletop" (6 curated YCB objects)
    return [
        make_ycb_spawn("ycb_can_1", "005_tomato_soup_can", (0.26, 0.14), name="Soup Can"),
        make_ycb_spawn("ycb_pudding_1", "008_pudding_box", (0.24, -0.16), name="Pudding Box"),
        make_ycb_spawn("ycb_gelatin_1", "009_gelatin_box", (0.19, -0.04), name="Gelatin Box"),
        make_ycb_spawn("ycb_mug_1", "025_mug", (0.31, -0.02), name="Mug"),
        make_ycb_spawn("ycb_marker_1", "040_large_marker", (0.21, 0.22), name="Large Marker", yaw_rad=0.15),
        make_ycb_spawn("ycb_apple_1", "013_apple", (0.33, 0.20), name="Apple"),
    ]

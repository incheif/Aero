"""
Authentic Scanned YCB Rigid Tabletop Objects for AERO SO-101 Workcell.

Uses authentic RGB-D scanned textured meshes (`google_16k`) from the YCB Object
and Model Set (Calli et al., 2015, CC BY 4.0) stored under:
  simulation/assets/ycb/scanned/<ycb_id>/

Provides:
- Original metric dimensions preserved verbatim (zero artificial resizing).
- Y-up coordinate alignment (`aligned.obj` + `texture_map.png`) for MuJoCo.
- Separated simplified physics collision primitives/decompositions (contype/conaffinity=1,
  group=3) vs textured visual meshes (contype/conaffinity=0, group=0).
- Documented realistic mass, inertia (computed by MuJoCo from collision geoms), and friction.
"""

import math
import os
import struct
from typing import Dict, List, Tuple, Any
import numpy as np

from .constants import TABLE_TOP_Y


YCB_ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets", "ycb")
YCB_SCANNED_DIR = os.path.join(YCB_ASSETS_DIR, "scanned")


def _write_binary_stl(path: str, triangles: np.ndarray) -> None:
    """Write (N, 3, 3) float32 triangles to a binary STL file (for tray fixture)."""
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
        f.write(b"AERO YCB Fixture Mesh".ljust(80, b"\x00"))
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
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3),
        (1, 2, 6), (1, 6, 5),
    ]
    return [[verts[a], verts[b], verts[c]] for a, b, c in faces]


def _align_scanned_obj(src_obj: str, dst_obj: str, axis_mode: str = "z_up_to_y_up") -> Tuple[float, float, float]:
    """
    Center a scanned YCB OBJ mesh at (0, 0, 0) and rotate from YCB Z-up to
    AERO MuJoCo Y-up without any scaling. Preserves UVs and faces.
    Returns exact aligned bounding-box dimensions (dx, dy, dz) in meters.
    """
    raw_verts: List[List[float]] = []
    other_lines: List[Tuple[int, str]] = []
    with open(src_obj, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    for idx, line in enumerate(lines):
        if line.startswith("v "):
            parts = line.split()
            raw_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif not line.startswith("vn "):
            other_lines.append((idx, line))

    arr = np.asarray(raw_verts, dtype=np.float64)
    center = 0.5 * (arr.min(axis=0) + arr.max(axis=0))
    c = arr - center

    if axis_mode == "marker_x":
        # Rotate so long Y-axis -> X-axis, Z-up -> Y-up: (y, z, x)
        aligned = np.column_stack([c[:, 1], c[:, 2], c[:, 0]])
    elif axis_mode == "stand_narrow_x":
        # Stand flat-scanned box upright with thin Z-axis -> X-axis: (z, y, -x)
        aligned = np.column_stack([c[:, 2], c[:, 1], -c[:, 0]])
    else:
        # Standard Z-up -> Y-up: (x, z, -y)
        aligned = np.column_stack([c[:, 0], c[:, 2], -c[:, 1]])

    dims = tuple(float(v) for v in (aligned.max(axis=0) - aligned.min(axis=0)))

    with open(dst_obj, "w", encoding="utf-8") as out:
        out.write("# AERO Y-up aligned YCB scanned mesh (1:1 metric scale)\n")
        for vx, vy, vz in aligned:
            out.write(f"v {vx:.6f} {vy:.6f} {vz:.6f}\n")
        for _, line in other_lines:
            if line.startswith("mtllib "):
                continue
            if line.startswith("f "):
                # Strip normal indices (v/vt/vn -> v/vt) since we rotated vertices
                toks = line.split()[1:]
                cleaned = []
                for t in toks:
                    parts = t.split("/")
                    if len(parts) >= 2 and parts[1]:
                        cleaned.append(f"{parts[0]}/{parts[1]}")
                    else:
                        cleaned.append(parts[0])
                out.write("f " + " ".join(cleaned) + "\n")
            else:
                out.write(line)
    return dims


_AXIS_MODES: Dict[str, str] = {
    "040_large_marker": "marker_x",
    "008_pudding_box": "stand_narrow_x",
}


def ensure_ycb_visual_meshes() -> Dict[str, str]:
    """
    Ensure aligned authentic YCB visual OBJ meshes and fixture STLs exist on disk.
    Returns {mesh_key: abs_path}.
    """
    os.makedirs(YCB_ASSETS_DIR, exist_ok=True)
    paths: Dict[str, str] = {}

    for key in (
        "005_tomato_soup_can",
        "008_pudding_box",
        "009_gelatin_box",
        "013_apple",
        "024_bowl",
        "025_mug",
        "026_sponge",
        "040_large_marker",
    ):
        obj_dir = os.path.join(YCB_SCANNED_DIR, key)
        src_obj = os.path.join(obj_dir, "textured.obj")
        aligned_obj = os.path.join(obj_dir, "aligned.obj")
        if os.path.exists(src_obj):
            if not os.path.exists(aligned_obj):
                _align_scanned_obj(src_obj, aligned_obj, axis_mode=_AXIS_MODES.get(key, "z_up_to_y_up"))
            paths[key] = aligned_obj
        else:
            fallback = os.path.join(YCB_ASSETS_DIR, f"{key}.stl")
            if os.path.exists(fallback):
                paths[key] = fallback

    # Workcell organizer tray fixture (STL)
    tray_path = os.path.join(YCB_ASSETS_DIR, "ycb_tray.stl")
    if not os.path.exists(tray_path):
        tris: List[List[List[float]]] = []
        tris.extend(_box_triangles(0.0, -0.008, 0.0, 0.100, 0.003, 0.080))
        tris.extend(_box_triangles(0.0, 0.002, 0.076, 0.100, 0.009, 0.004))
        tris.extend(_box_triangles(0.0, 0.002, -0.076, 0.100, 0.009, 0.004))
        tris.extend(_box_triangles(0.096, 0.002, 0.0, 0.004, 0.009, 0.072))
        tris.extend(_box_triangles(-0.096, 0.002, 0.0, 0.004, 0.009, 0.072))
        _write_binary_stl(tray_path, np.asarray(tris, dtype=np.float32))
    paths["ycb_tray"] = tray_path

    return paths


def get_ycb_texture_paths() -> Dict[str, str]:
    """Return {mesh_key: abs_texture_png_path} for scanned YCB objects."""
    texs: Dict[str, str] = {}
    if not os.path.isdir(YCB_SCANNED_DIR):
        return texs
    for key in os.listdir(YCB_SCANNED_DIR):
        tex_path = os.path.join(YCB_SCANNED_DIR, key, "texture_map.png")
        if os.path.isfile(tex_path):
            texs[key] = tex_path
    return texs


# Documented physical properties of authentic scanned YCB objects (SI units)
YCB_OBJECT_CATALOG: Dict[str, Dict[str, Any]] = {
    "005_tomato_soup_can": {
        "ycb_id": "005_tomato_soup_can",
        "semantic_label": "can",
        "shape": "cylinder",
        "dimensions": (0.0679, 0.1019, 0.0677),
        "radius": 0.0339,
        "mass": 0.349,
        "friction": 1.6,
        "restitution": 0.05,
        "color": "#DC2626",
        "color_rgb": (220, 38, 38),
        "source": "YCB Object and Model Set (google_16k)",
        "license": "CC BY 4.0",
        "notes": "Authentic scanned tin soup can; 67.9mm diameter fits SO-101 92mm jaw span.",
    },
    "008_pudding_box": {
        "ycb_id": "008_pudding_box",
        "semantic_label": "box",
        "shape": "cuboid",
        "dimensions": (0.0389, 0.1288, 0.1379),
        "mass": 0.187,
        "friction": 1.7,
        "restitution": 0.04,
        "color": "#78350F",
        "color_rgb": (120, 53, 15),
        "source": "YCB Object and Model Set (google_16k)",
        "license": "CC BY 4.0",
        "notes": "Authentic scanned Jell-O pudding box; 38.9mm narrow thickness.",
    },
    "009_gelatin_box": {
        "ycb_id": "009_gelatin_box",
        "semantic_label": "box",
        "shape": "cuboid",
        "dimensions": (0.0894, 0.0301, 0.1011),
        "mass": 0.097,
        "friction": 1.7,
        "restitution": 0.04,
        "color": "#EF4444",
        "color_rgb": (239, 68, 68),
        "source": "YCB Object and Model Set (google_16k)",
        "license": "CC BY 4.0",
        "notes": "Authentic scanned Jell-O gelatin box lying flat (89.4mm x 30.1mm x 101.1mm).",
    },
    "025_mug": {
        "ycb_id": "025_mug",
        "semantic_label": "mug",
        "shape": "cylinder",
        "dimensions": (0.1170, 0.0813, 0.0931),
        "radius": 0.0465,
        "mass": 0.118,
        "friction": 1.5,
        "restitution": 0.05,
        "color": "#DC2626",
        "color_rgb": (220, 38, 38),
        "source": "YCB Object and Model Set (google_16k)",
        "license": "CC BY 4.0",
        "notes": "Authentic scanned red mug with side handle.",
    },
    "026_sponge": {
        "ycb_id": "026_sponge",
        "semantic_label": "sponge",
        "shape": "cuboid",
        "dimensions": (0.0791, 0.0190, 0.1121),
        "mass": 0.022,
        "friction": 1.9,
        "restitution": 0.02,
        "color": "#FACC15",
        "color_rgb": (250, 204, 21),
        "source": "YCB Object and Model Set (google_16k)",
        "license": "CC BY 4.0",
        "notes": "Authentic scanned Scotch-Brite sponge; lightweight 22g, high-friction.",
    },
    "040_large_marker": {
        "ycb_id": "040_large_marker",
        "semantic_label": "marker",
        "shape": "cuboid",
        "dimensions": (0.1210, 0.0189, 0.0210),
        "radius": 0.0105,
        "mass": 0.028,
        "friction": 1.5,
        "restitution": 0.05,
        "color": "#1F2937",
        "color_rgb": (31, 41, 55),
        "source": "YCB Object and Model Set (google_16k)",
        "license": "CC BY 4.0",
        "notes": "Authentic scanned dry-erase marker; 21mm shaft diameter.",
    },
    "013_apple": {
        "ycb_id": "013_apple",
        "semantic_label": "apple",
        "shape": "sphere",
        "dimensions": (0.0754, 0.0719, 0.0749),
        "radius": 0.0365,
        "mass": 0.068,
        "friction": 1.4,
        "restitution": 0.08,
        "color": "#DC2626",
        "color_rgb": (220, 38, 38),
        "source": "YCB Object and Model Set (google_16k)",
        "license": "CC BY 4.0",
        "notes": "Authentic scanned apple; 75mm diameter.",
    },
    "024_bowl": {
        "ycb_id": "024_bowl",
        "semantic_label": "bowl",
        "shape": "cylinder",
        "dimensions": (0.1615, 0.0550, 0.1612),
        "radius": 0.0807,
        "mass": 0.147,
        "friction": 1.6,
        "restitution": 0.05,
        "color": "#DC2626",
        "color_rgb": (220, 38, 38),
        "source": "YCB Object and Model Set (google_16k)",
        "license": "CC BY 4.0",
        "notes": "Authentic scanned red bowl; 161mm diameter, rim-graspable or container.",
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
        "source": "AERO Workcell Fixture",
        "license": "Apache-2.0",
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
            make_ycb_spawn("ycb_can_1", "005_tomato_soup_can", (0.28, -0.11), name="Tomato Soup Can"),
            make_ycb_spawn("ycb_gelatin_1", "009_gelatin_box", (0.18, -0.09), name="Gelatin Box"),
            make_ycb_spawn("ycb_sponge_1", "026_sponge", (0.24, 0.17), name="Yellow Sponge"),
            make_ycb_spawn("ycb_pudding_1", "008_pudding_box", (0.33, 0.12), name="Pudding Box"),
            make_ycb_spawn("ycb_apple_1", "013_apple", (0.16, 0.21), name="Apple"),
        ]
    if scenario == "ycb_tray_task":
        return [
            make_ycb_spawn("ycb_tray_1", "ycb_tray", (0.26, 0.18), name="Organizer Tray"),
            make_ycb_spawn("ycb_gelatin_1", "009_gelatin_box", (0.22, -0.12), name="Gelatin Box"),
            make_ycb_spawn("ycb_sponge_1", "026_sponge", (0.31, -0.08), name="Yellow Sponge"),
            make_ycb_spawn("ycb_marker_1", "040_large_marker", (0.19, 0.02), name="Marker"),
            make_ycb_spawn("ycb_can_1", "005_tomato_soup_can", (0.34, 0.03), name="Soup Can"),
        ]
    # Default: "ycb_tabletop"
    return [
        make_ycb_spawn("ycb_can_1", "005_tomato_soup_can", (0.26, 0.14), name="Soup Can"),
        make_ycb_spawn("ycb_pudding_1", "008_pudding_box", (0.24, -0.16), name="Pudding Box"),
        make_ycb_spawn("ycb_gelatin_1", "009_gelatin_box", (0.19, -0.04), name="Gelatin Box"),
        make_ycb_spawn("ycb_mug_1", "025_mug", (0.31, -0.02), name="Mug"),
        make_ycb_spawn("ycb_marker_1", "040_large_marker", (0.21, 0.22), name="Large Marker", yaw_rad=0.15),
        make_ycb_spawn("ycb_sponge_1", "026_sponge", (0.33, 0.20), name="Sponge"),
    ]

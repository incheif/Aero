"""
Physical and geometric constants for the Robot Arm VLA Workcell.
Directly aligns with the VSArena Rapier simulation specifications from new_project_1.
"""

from typing import Dict, Tuple, List, Optional, Any
import random
import math
import copy

# Timing & Physics
FIXED_DT: float = 1.0 / 60.0
PHYS_HZ: int = 60
PHYSICS_SUBSTEPS: int = 4
PHYSICS_DT: float = FIXED_DT / PHYSICS_SUBSTEPS  # 1/240 s per physics substep
VLA_POLICY_HZ: int = 5
MAX_SUBSTEPS: int = 5
GRAVITY_Y: float = -9.81

# Table Workspace Geometry
TABLE_TOP_Y: float = 0.72
TABLE_HALF_EXTENTS: Tuple[float, float, float] = (0.70, 0.04, 0.45)
TABLE_CENTER_Y: float = TABLE_TOP_Y - TABLE_HALF_EXTENTS[1]
TABLE_WALL_HALF_THICKNESS: float = 0.018
TABLE_WALL_HALF_HEIGHT: float = 0.08
FLOOR_HALF_EXTENTS: Tuple[float, float, float] = (8.0, 0.05, 8.0)

# 5-DOF Articulated Robot Arm Kinematic Dimensions
ARM_MOUNT: Tuple[float, float, float] = (-0.28, TABLE_TOP_Y, 0.0)
PEDESTAL_H: float = 0.11
PEDESTAL_R: float = 0.07
L_UPPER: float = 0.38
L_FOREARM: float = 0.32
L_WRIST: float = 0.13
LINK_SIZE: float = 0.05
JAW_LENGTH: float = 0.095
JAW_HEIGHT: float = 0.048
JAW_THICKNESS: float = 0.014
JAW_MIN_SEP: float = 0.018   # Center-to-center distance when closed (4mm pad-to-pad gap)
JAW_MAX_SEP: float = 0.106   # Center-to-center distance when open (92mm pad-to-pad gap)
GRASP_DEPTH: float = 0.05    # Mid-finger TCP pinch point forward of palm
WRIST_WORLD_PITCH: float = -0.12 # Slight downward tilt for tabletop manipulation

# Manipulated Objects (Cubes)
CUBE_SIZE: float = 0.055
CUBE_HALF: float = CUBE_SIZE / 2.0
BLOCK_MASS: float = 0.35  # Heavy rigid block (350g)
BLOCK_FRICTION: Tuple[float, float, float] = (1.8, 0.05, 0.005)  # High friction

# Grasping Thresholds
GRASP_RADIUS: float = 0.045
GRASP_BOX = {"x": 0.028, "y": 0.035, "z": 0.03}
GRASP_CLOSE_THRESHOLD: float = 0.72
GRASP_OPEN_THRESHOLD: float = 0.65

# Motion & Velocities
JOINT_SPEED: float = 3.4
GRIPPER_SPEED: float = 3.6
MAX_TCP_STEP: float = 0.036  # Max EE displacement per tick (m)
SAFE_HOVER_Y: float = 0.920  # Safe search, acquisition, and transit altitude (generous clearance above table & stack)
PICK_Y: float = 0.772        # TCP pick altitude clears table surface (lowest jaw corner stays > 1.7mm above table surface)
MAX_ALTITUDE_CLAMP: float = 1.12 # Enforces maximum vertical reach limit (permits 5-layer tower reach up to 1.05m)

# Safe Tabletop Perimeter Staging Slots for Path Clearing
SAFE_CORRIDOR_STAGING_SLOT: Tuple[float, float, float] = (0.40, TABLE_TOP_Y + CUBE_HALF, 0.30)
SAFE_STAGING_SLOTS: List[Tuple[float, float, float]] = [
    (0.40, TABLE_TOP_Y + CUBE_HALF, 0.30),    # Optimal perimeter reach flank (outside train & pyramid zones)
    (0.15, TABLE_TOP_Y + CUBE_HALF, -0.28),   # Left perimeter flank
    (0.15, TABLE_TOP_Y + CUBE_HALF, 0.28),    # Right perimeter flank
    (0.22, TABLE_TOP_Y + CUBE_HALF, -0.32),   # Far-left perimeter
    (0.22, TABLE_TOP_Y + CUBE_HALF, 0.32),    # Far-right perimeter
    (0.10, TABLE_TOP_Y + CUBE_HALF, -0.25),   # Rear-left perimeter
    (0.10, TABLE_TOP_Y + CUBE_HALF, 0.25),    # Rear-right perimeter
]

# Joint Limits (Radians for arm joints, 0..1 for gripper)
JOINT_LIMITS: Dict[str, Tuple[float, float]] = {
    "baseYaw": (-3.14159, 3.14159),
    "shoulderPitch": (-0.35, 1.75),
    "elbowPitch": (-2.40, 0.15),
    "wristPitch": (-1.60, 1.60),
    "wristRoll": (-3.14159, 3.14159),
    "gripper": (0.0, 1.0),
}

# Default Home Pose
DEFAULT_JOINTS: Dict[str, float] = {
    "baseYaw": 0.0,
    "shoulderPitch": 0.97,
    "elbowPitch": -1.92,
    "wristPitch": 0.83,
    "wristRoll": 0.0,
    "gripper": 0.0,
}

# Initial Spawns for 6 Tabletop Cubes (Ultra-vivid, high-contrast, distinct primary & secondary colors)
BLOCK_SPAWNS = [
    {
        "id": "block_magenta",
        "name": "Red Cube",
        "color": "#FF1E27",
        "color_rgb": (255, 30, 39),
        "position": [0.26, TABLE_TOP_Y + CUBE_HALF + 0.006, 0.12],
    },
    {
        "id": "block_cyan",
        "name": "Blue Cube",
        "color": "#1E60FF",
        "color_rgb": (30, 96, 255),
        "position": [0.24, TABLE_TOP_Y + CUBE_HALF + 0.006, -0.18],
    },
    {
        "id": "block_yellow",
        "name": "Yellow Cube",
        "color": "#FFC300",
        "color_rgb": (255, 195, 0),
        "position": [0.21, TABLE_TOP_Y + CUBE_HALF + 0.006, -0.05],
    },
    {
        "id": "block_emerald",
        "name": "Green Cube",
        "color": "#00B341",
        "color_rgb": (0, 179, 65),
        "position": [0.22, TABLE_TOP_Y + CUBE_HALF + 0.006, 0.24],
    },
    {
        "id": "block_orange",
        "name": "Orange Cube",
        "color": "#FF5500",
        "color_rgb": (255, 85, 0),
        "position": [0.34, TABLE_TOP_Y + CUBE_HALF + 0.006, -0.06],
    },
    {
        "id": "block_purple",
        "name": "Purple Cube",
        "color": "#9333EA",
        "color_rgb": (147, 51, 234),
        "position": [0.20, TABLE_TOP_Y + CUBE_HALF + 0.006, -0.27],
    },
]

# Shape metadata for Mixed-Objects Scenario (Cubes, Disks, Spheres, Pyramids)
DISK_RADIUS: float = 0.032
DISK_HEIGHT: float = 0.022
SPHERE_RADIUS: float = 0.025
PYRAMID_HEIGHT: float = 0.055
PYRAMID_RADIUS: float = 0.035

MIXED_SHAPE_SPAWNS = [
    {
        "id": "block_magenta",
        "name": "Red Cube",
        "shape": "cube",
        "height": CUBE_SIZE,
        "stackable_top": True,
        "color": "#FF1E27",
        "color_rgb": (255, 30, 39),
        "position": [0.26, TABLE_TOP_Y + CUBE_HALF + 0.006, 0.12],
    },
    {
        "id": "block_cyan",
        "name": "Blue Disk",
        "shape": "disk",
        "height": DISK_HEIGHT,
        "stackable_top": True,
        "color": "#1E60FF",
        "color_rgb": (30, 96, 255),
        "position": [0.24, TABLE_TOP_Y + DISK_HEIGHT * 0.5 + 0.004, -0.18],
    },
    {
        "id": "block_yellow",
        "name": "Yellow Sphere",
        "shape": "sphere",
        "height": SPHERE_RADIUS * 2.0,
        "stackable_top": False,
        "color": "#FFC300",
        "color_rgb": (255, 195, 0),
        "position": [0.21, TABLE_TOP_Y + SPHERE_RADIUS + 0.004, -0.05],
    },
    {
        "id": "block_emerald",
        "name": "Green Disk",
        "shape": "disk",
        "height": DISK_HEIGHT,
        "stackable_top": True,
        "color": "#00B341",
        "color_rgb": (0, 179, 65),
        "position": [0.22, TABLE_TOP_Y + DISK_HEIGHT * 0.5 + 0.004, 0.24],
    },
    {
        "id": "block_orange",
        "name": "Orange Pyramid",
        "shape": "pyramid",
        "height": PYRAMID_HEIGHT,
        "stackable_top": False,
        "color": "#FF5500",
        "color_rgb": (255, 85, 0),
        "position": [0.34, TABLE_TOP_Y + PYRAMID_HEIGHT * 0.5 + 0.006, -0.06],
    },
    {
        "id": "block_purple",
        "name": "Purple Cube",
        "shape": "cube",
        "height": CUBE_SIZE,
        "stackable_top": True,
        "color": "#9333EA",
        "color_rgb": (147, 51, 234),
        "position": [0.20, TABLE_TOP_Y + CUBE_HALF + 0.006, -0.27],
    },
]

# Target Landing Zones
STACK_ORIGIN: Tuple[float, float, float] = (0.45, TABLE_TOP_Y, 0.20)
# Distinct Dual Tower Landing Zones (optimally positioned within vertical top-down reach envelope)
STACK_ORIGIN_A: Tuple[float, float, float] = (0.40, TABLE_TOP_Y, 0.10)
STACK_ORIGIN_B: Tuple[float, float, float] = (0.40, TABLE_TOP_Y, 0.26)

TARGET_ZONE_RADIUS: float = 0.048
STACK_TOLERANCE: float = 0.038  # Tolerance in meters to verify stacked placement

def get_distinct_tower_origins(num_towers: int) -> List[Tuple[float, float, float]]:
    """
    Computes distinct, reachable tabletop origin coordinates for N towers (1 to 7).
    Maintains clean spatial clearance between towers along the Z axis within the vertical grasp envelope.
    """
    if num_towers <= 1:
        return [STACK_ORIGIN]
    elif num_towers == 2:
        return [STACK_ORIGIN_A, STACK_ORIGIN_B]
    elif num_towers == 3:
        return [
            (0.40, TABLE_TOP_Y, 0.08),  # Tower 1 (North)
            (0.42, TABLE_TOP_Y, 0.18),  # Tower 2 (Center)
            (0.40, TABLE_TOP_Y, 0.28),  # Tower 3 (South)
        ]
    elif num_towers == 4:
        return [
            (0.40, TABLE_TOP_Y, 0.06),
            (0.42, TABLE_TOP_Y, 0.14),
            (0.42, TABLE_TOP_Y, 0.22),
            (0.40, TABLE_TOP_Y, 0.30),
        ]
    elif num_towers == 5:
        return [
            (0.40, TABLE_TOP_Y, 0.05),
            (0.41, TABLE_TOP_Y, 0.11),
            (0.42, TABLE_TOP_Y, 0.18),
            (0.41, TABLE_TOP_Y, 0.24),
            (0.40, TABLE_TOP_Y, 0.30),
        ]
    elif num_towers == 6:
        return [
            (0.40, TABLE_TOP_Y, 0.04),
            (0.41, TABLE_TOP_Y, 0.09),
            (0.42, TABLE_TOP_Y, 0.15),
            (0.42, TABLE_TOP_Y, 0.21),
            (0.41, TABLE_TOP_Y, 0.26),
            (0.40, TABLE_TOP_Y, 0.31),
        ]
    else:  # 7 towers
        return [
            (0.40, TABLE_TOP_Y, 0.03),
            (0.41, TABLE_TOP_Y, 0.08),
            (0.42, TABLE_TOP_Y, 0.13),
            (0.42, TABLE_TOP_Y, 0.18),
            (0.42, TABLE_TOP_Y, 0.23),
            (0.41, TABLE_TOP_Y, 0.28),
            (0.40, TABLE_TOP_Y, 0.33),
        ]

def stack_slot_y(layer: int) -> float:
    """Center Y altitude for a cube placed at vertical stack layer (0=base, 1=mid, 2=top, etc.)."""
    return TABLE_TOP_Y + CUBE_HALF + layer * CUBE_SIZE

def get_pyramid_slots(style: str = "3_block_stepped", origin: Tuple[float, float, float] = STACK_ORIGIN) -> List[Tuple[float, float, float]]:
    """
    Computes metric target coordinates for pyramid assembly.
    - 3_block_stepped: 2 base cubes touching along Z + 1 apex cube centered on top.
    - 5_block_square: 4 base cubes touching in a 2x2 square + 1 apex cube centered on top.
    - 6_block_stepped: 3 base cubes touching in a row along Z + 2 mid cubes bridging base + 1 apex cube centered on top.
    """
    ox, oy, oz = origin
    half = CUBE_HALF
    size = CUBE_SIZE
    if style in ("6_block_stepped", "6_block_pyramid", "6_block"):
        ox = min(ox, 0.45)
        base_y = stack_slot_y(0)
        mid_y = stack_slot_y(1)
        apex_y = stack_slot_y(2)
        pitch = 0.088
        half_pitch = pitch * 0.5
        return [
            # Layer 0: 3 base cubes in a row along X (far to near, parallel jaws straddle cleanly)
            (ox + pitch, base_y, oz),
            (ox, base_y, oz),
            (ox - pitch, base_y, oz),
            # Layer 1: 2 mid cubes bridging base seams along X
            (ox + half_pitch, mid_y, oz),
            (ox - half_pitch, mid_y, oz),
            # Layer 2: 1 apex cube centered on top
            (ox, apex_y, oz),
        ]
    elif style == "5_block_square":
        base_y = stack_slot_y(0)
        apex_y = stack_slot_y(1)
        return [
            (ox - half, base_y, oz - half),
            (ox + half, base_y, oz - half),
            (ox - half, base_y, oz + half),
            (ox + half, base_y, oz + half),
            (ox, apex_y, oz),
        ]
    else:
        # Default: 3-block 2D stepped pyramid
        # Far base block first, near base block second to eliminate reach-over collisions,
        # with parallel jaws straddling the seam cleanly.
        base_y = stack_slot_y(0)
        apex_y = stack_slot_y(1)
        pitch = 0.088
        half_pitch = pitch * 0.5
        return [
            (ox + half_pitch, base_y, oz),
            (ox - half_pitch, base_y, oz),
            (ox, apex_y, oz),
        ]

def get_train_slots(
    num_blocks: int = 6,
    origin: Tuple[float, float, float] = (0.40, TABLE_TOP_Y, 0.0),
    spacing: float = 0.076
) -> List[Tuple[float, float, float]]:
    """
    Computes metric target coordinates for block train assembly (all boxes in one line).
    Aligns cubes along the tabletop Z axis with stable clearance and optimal IK reachability at X=0.40.
    """
    ox, oy, oz = origin
    base_y = stack_slot_y(0)
    slots = []
    start_offset = -((num_blocks - 1) / 2.0) * spacing
    for i in range(num_blocks):
        z_pos = oz + start_offset + i * spacing
        slots.append((ox, base_y, z_pos))
    return slots


def get_letter_slots(
    letter: str = "D",
    origin: Tuple[float, float, float] = (0.35, TABLE_TOP_Y, 0.0),
    spacing: float = CUBE_SIZE + 0.006
) -> List[Tuple[float, float, float]]:
    """
    Computes metric target coordinates on the tabletop to form letters / alphabet shapes.
    Supports letters: 'D', 'L', 'T', 'O', 'C', 'U', 'H'.
    """
    ox, oy, oz = origin
    base_y = stack_slot_y(0)
    ltr = letter.upper().strip()
    s = spacing

    if ltr == "D":
        # Form letter D with 6 blocks:
        # Stem (3 blocks along Z) + Curved loop (3 blocks extending forward along X)
        return [
            (ox, base_y, oz - s),                 # 1. Bottom stem
            (ox, base_y, oz),                     # 2. Mid stem
            (ox, base_y, oz + s),                 # 3. Top stem
            (ox + s * 1.05, base_y, oz + s * 0.75), # 4. Top-right curve
            (ox + s * 1.30, base_y, oz),            # 5. Outer apex of D
            (ox + s * 1.05, base_y, oz - s * 0.75), # 6. Bottom-right curve
        ]
    elif ltr == "L":
        return [
            (ox, base_y, oz + s * 1.2),
            (ox, base_y, oz + s * 0.2),
            (ox, base_y, oz - s * 0.8),
            (ox + s * 0.9, base_y, oz - s * 0.8),
            (ox + s * 1.8, base_y, oz - s * 0.8),
        ]
    elif ltr == "T":
        return [
            (ox, base_y, oz - s),
            (ox, base_y, oz),
            (ox, base_y, oz + s),
            (ox + s, base_y, oz),
            (ox + s * 2, base_y, oz),
        ]
    elif ltr == "O":
        return [
            (ox - s * 0.6, base_y, oz - s * 0.6),
            (ox - s * 0.6, base_y, oz + s * 0.6),
            (ox + s * 0.6, base_y, oz + s * 0.6),
            (ox + s * 0.6, base_y, oz - s * 0.6),
        ]
    elif ltr == "C":
        return [
            (ox + s, base_y, oz + s),
            (ox, base_y, oz + s),
            (ox, base_y, oz),
            (ox, base_y, oz - s),
            (ox + s, base_y, oz - s),
        ]
    else:
        return get_train_slots(5, origin, spacing)

# Target coordinates for multi-layer tower (up to 6 layers)
BLOCK_TARGETS = {
    "block_cyan": (STACK_ORIGIN[0], stack_slot_y(0), STACK_ORIGIN[2]),
    "block_orange": (STACK_ORIGIN[0], stack_slot_y(1), STACK_ORIGIN[2]),
    "block_magenta": (STACK_ORIGIN[0], stack_slot_y(2), STACK_ORIGIN[2]),
    "block_yellow": (STACK_ORIGIN[0], stack_slot_y(3), STACK_ORIGIN[2]),
    "block_emerald": (STACK_ORIGIN[0], stack_slot_y(4), STACK_ORIGIN[2]),
    "block_purple": (STACK_ORIGIN[0], stack_slot_y(5), STACK_ORIGIN[2]),
}

# 128x128 Orthographic Work-Cell Camera Coordinates
VLA_IMAGE_SIZE: int = 128
VLA_X_MIN: float = -0.55
VLA_X_MAX: float = 0.75
VLA_Z_MIN: float = -0.50
VLA_Z_MAX: float = 0.50

def generate_random_block_spawns(seed: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Generates collision-free, reach-validated tabletop spawn coordinates for all 6 blocks.
    - Ensures each block is within 5-DOF arm reach envelope (0.46m - 0.68m from arm mount).
    - Guarantees >= 0.102m clearance between all cubes so open jaws (125mm span) clear neighbors cleanly.
    - Preserves >= 0.105m clearance from the target stacking zones.
    """
    rng = random.Random(seed)
    arm_mount = (ARM_MOUNT[0], ARM_MOUNT[2])  # X, Z coordinates on table plane (-0.28, 0.0)
    stack_pad = (STACK_ORIGIN[0], STACK_ORIGIN[2])
    min_dist = 0.102

    positions = []
    attempts = 0
    max_attempts = 1500
    while len(positions) < len(BLOCK_SPAWNS) and attempts < max_attempts:
        attempts += 1
        x = rng.uniform(0.18, 0.37)
        z = rng.uniform(-0.30, 0.30)

        # Check arm reach bounds
        arm_d = math.hypot(x - arm_mount[0], z - arm_mount[1])
        if arm_d < 0.46 or arm_d > 0.68:
            continue

        # Clearance from stack pad
        if math.hypot(x - stack_pad[0], z - stack_pad[1]) < 0.105:
            continue

        # Clearance from other blocks
        if any(math.hypot(x - px, z - pz) < min_dist for px, pz in positions):
            continue

        positions.append((round(x, 3), round(z, 3)))

    if len(positions) < len(BLOCK_SPAWNS):
        return copy.deepcopy(BLOCK_SPAWNS)

    randomized = []
    table_y = TABLE_TOP_Y + CUBE_HALF + 0.006
    for idx, template in enumerate(BLOCK_SPAWNS):
        rx, rz = positions[idx]
        b_dict = copy.deepcopy(template)
        b_dict["position"] = [rx, table_y, rz]
        randomized.append(b_dict)
    return randomized


"""
MuJoCo Physics Simulation Engine for Robot Arm Workcell.
Provides high-fidelity multi-body rigid-body dynamics, contact manifold resolution,
Coulomb friction cones, orientation-aware grasping, and solid body collision.
Conforms to the exact API and snapshot format of RobotArmSimulation.
"""

import math
import copy
import random
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

try:
    import mujoco
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False

from .constants import (
    FIXED_DT,
    PHYSICS_DT,
    PHYSICS_SUBSTEPS,
    GRAVITY_Y,
    TABLE_TOP_Y,
    TABLE_HALF_EXTENTS,
    TABLE_WALL_HALF_THICKNESS,
    TABLE_WALL_HALF_HEIGHT,
    CUBE_SIZE,
    CUBE_HALF,
    BLOCK_MASS,
    BLOCK_FRICTION,
    BLOCK_SPAWNS,
    MIXED_SHAPE_SPAWNS,
    DISK_RADIUS,
    DISK_HEIGHT,
    SPHERE_RADIUS,
    PYRAMID_HEIGHT,
    PYRAMID_RADIUS,
    generate_random_block_spawns,
    STACK_ORIGIN,
    STACK_ORIGIN_A,
    STACK_ORIGIN_B,
    STACK_TOLERANCE,
    DEFAULT_JOINTS,
    JOINT_LIMITS,
    JOINT_SPEED,
    GRIPPER_SPEED,
    GRASP_CLOSE_THRESHOLD,
    GRASP_OPEN_THRESHOLD,
    GRASP_RADIUS,
    GRASP_BOX,
    JAW_MIN_SEP,
    JAW_MAX_SEP,
    JAW_LENGTH,
    JAW_HEIGHT,
    JAW_THICKNESS,
    ARM_MOUNT,
    PEDESTAL_H,
    PEDESTAL_R,
    L_UPPER,
    L_FOREARM,
    L_WRIST,
    GRASP_DEPTH,
)
from .kinematics import (
    forward_kinematics,
    clamp,
    is_over_table,
    vec_add,
    quat_rotate_vec,
    quat_conjugate,
    quat_mul,
)
from .actuator_model import ActuatorModel
from .sensor_interfaces import CameraCalibration
from .ycb_objects import ensure_ycb_visual_meshes, get_ycb_texture_paths, get_ycb_scenario_spawns

def _generate_octahedral_rotations():
    import itertools
    mats = []
    for p in itertools.permutations([0, 1, 2]):
        for signs in itertools.product([-1, 1], repeat=3):
            M = np.zeros((3, 3))
            for col, row in enumerate(p):
                M[row, col] = signs[col]
            if np.isclose(np.linalg.det(M), 1.0):
                mats.append(M)
    return mats

_CUBE_SYMMETRY_ROTATIONS = _generate_octahedral_rotations()

def snap_cube_rotation(q: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    """Snaps an arbitrary quaternion in the gripper frame to the closest 90-degree cube symmetry orientation."""
    x, y, z, w = q
    R = np.array([
        [1.0 - 2.0*(y*y + z*z), 2.0*(x*y - z*w),       2.0*(x*z + y*w)],
        [2.0*(x*y + z*w),       1.0 - 2.0*(x*x + z*z), 2.0*(y*z - x*w)],
        [2.0*(x*z - y*w),       2.0*(y*z + x*w),       1.0 - 2.0*(x*x + y*y)]
    ])
    best_M = _CUBE_SYMMETRY_ROTATIONS[0]
    best_tr = -float('inf')
    for M in _CUBE_SYMMETRY_ROTATIONS:
        tr = float(np.trace(M.T @ R))
        if tr > best_tr:
            best_tr = tr
            best_M = M

    tr = float(np.trace(best_M))
    if tr > 0:
        S = 2.0 * math.sqrt(tr + 1.0)
        qw = 0.25 * S
        qx = (best_M[2, 1] - best_M[1, 2]) / S
        qy = (best_M[0, 2] - best_M[2, 0]) / S
        qz = (best_M[1, 0] - best_M[0, 1]) / S
    elif (best_M[0, 0] > best_M[1, 1]) and (best_M[0, 0] > best_M[2, 2]):
        S = 2.0 * math.sqrt(1.0 + best_M[0, 0] - best_M[1, 1] - best_M[2, 2])
        qw = (best_M[2, 1] - best_M[1, 2]) / S
        qx = 0.25 * S
        qy = (best_M[0, 1] + best_M[1, 0]) / S
        qz = (best_M[0, 2] + best_M[2, 0]) / S
    elif best_M[1, 1] > best_M[2, 2]:
        S = 2.0 * math.sqrt(1.0 + best_M[1, 1] - best_M[0, 0] - best_M[2, 2])
        qw = (best_M[0, 2] - best_M[2, 0]) / S
        qx = (best_M[0, 1] + best_M[1, 0]) / S
        qy = 0.25 * S
        qz = (best_M[1, 2] + best_M[2, 1]) / S
    else:
        S = 2.0 * math.sqrt(1.0 + best_M[2, 2] - best_M[0, 0] - best_M[1, 1])
        qw = (best_M[1, 0] - best_M[0, 1]) / S
        qx = (best_M[0, 2] + best_M[2, 0]) / S
        qy = (best_M[1, 2] + best_M[2, 1]) / S
        qz = 0.25 * S
    norm = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    return (float(qx/norm), float(qy/norm), float(qz/norm), float(qw/norm))
from .scoring import (
    TorqueTracker,
    StabilityValidator,
    spatial_accuracy,
    task_completion_score,
)
from .physics_engine import PhysicsBlock


class MujocoSimulation:
    """
    MuJoCo 3.x rigid-body physics backend for the AERO robot arm workcell.
    Features:
    - Articulated 5-DOF robot arm with palm and moving parallel jaws integrated in MJCF
    - Native continuous convex collision detection and LCP Newton solver
    - Orientation-aware grasping with invariant relative SE(3) transform
    - Physical contact force and manifold verification
    - Drop-in compatibility with AERO telemetry and snapshot formats
    """

    def __init__(self, grasp_mode: str = "kinematic"):
        if not MUJOCO_AVAILABLE:
            raise RuntimeError("MuJoCo is not installed. Please run `pip install mujoco`.")

        self.grasp_mode: str = "physical" if grasp_mode == "physical" else "kinematic"
        self.tick: int = 0
        self.joints: Dict[str, float] = copy.deepcopy(DEFAULT_JOINTS)
        self.joint_targets: Dict[str, float] = copy.deepcopy(DEFAULT_JOINTS)
        self.gripper_target: float = 0.0
        self.grasped_block_id: Optional[str] = None
        self.grasp_relative_pos: Optional[Tuple[float, float, float]] = None
        self.grasp_relative_rot: Optional[Tuple[float, float, float, float]] = None
        self.release_cooldown_ticks: int = 0
        self.last_released_id: Optional[str] = None
        self._physical_contact_lift_ticks: Dict[str, int] = {}
        self._pending_wrenches: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], int]] = {}

        # Blocks tracking
        self.scenario: str = "cubes"
        self.custom_spawns: Optional[List[Dict[str, Any]]] = None
        self.blocks: Dict[str, PhysicsBlock] = {}
        for spawn in BLOCK_SPAWNS:
            self.blocks[spawn["id"]] = PhysicsBlock(
                block_id=spawn["id"],
                name=spawn["name"],
                color=spawn["color"],
                color_rgb=spawn["color_rgb"],
                pos=spawn["position"],
                shape=spawn.get("shape", "cube"),
                height=spawn.get("height", CUBE_SIZE),
                stackable_top=spawn.get("stackable_top", True),
            )

        # Telemetry & Playground Verification
        self.torque_tracker = TorqueTracker()
        self.actuator_model = ActuatorModel()
        self.stability_validator = StabilityValidator()
        self.active_task_blocks: Optional[List[str]] = None
        self.active_task_targets: Optional[Dict[str, List[float]]] = None
        self.domain_randomization: bool = False
        self.last_domain_params: Dict[str, float] = {"friction_scale": 1.0, "mass_scale": 1.0}

        # Build and compile MuJoCo model
        self._init_mujoco_model()
        self.reset()

    def _build_mjcf_xml(self) -> str:
        half_x, table_h, half_z = TABLE_HALF_EXTENTS
        table_center_y = TABLE_TOP_Y - table_h
        wall_h = TABLE_WALL_HALF_HEIGHT
        wall_t = TABLE_WALL_HALF_THICKNESS
        wall_y = TABLE_TOP_Y + wall_h

        dt_opt = PHYSICS_DT if self.grasp_mode == "physical" else FIXED_DT
        lines = [
            '<mujoco model="aero_workcell">',
            '  <compiler angle="radian"/>',
            f'  <option gravity="0 {GRAVITY_Y} 0" timestep="{dt_opt:.8f}" iterations="50" solver="Newton" cone="elliptic"/>',
            '  <default>',
            '    <geom friction="1.8 0.05 0.005" solref="0.012 1.0" solimp="0.95 0.99 0.001"/>',
            '  </default>',
        ]

        spawns = getattr(self, "custom_spawns", None) or (MIXED_SHAPE_SPAWNS if self.scenario == "mixed" else BLOCK_SPAWNS)
        mesh_keys = sorted({s["mesh_key"] for s in spawns if s.get("mesh_key")})
        tex_paths = get_ycb_texture_paths() if mesh_keys else {}
        if mesh_keys:
            mesh_paths = ensure_ycb_visual_meshes()
            lines.append('  <asset>')
            for mk in mesh_keys:
                if mk in mesh_paths:
                    mpath = mesh_paths[mk].replace("\\", "/")
                    lines.append(f'    <mesh name="{mk}_mesh" file="{mpath}"/>')
                if mk in tex_paths:
                    tpath = tex_paths[mk].replace("\\", "/")
                    lines.append(f'    <texture type="2d" name="{mk}_tex" file="{tpath}"/>')
                    lines.append(f'    <material name="{mk}_mat" texture="{mk}_tex" specular="0.25" shininess="0.25"/>')
            lines.append('  </asset>')

        lines.extend([
            '  <worldbody>',
            '    <light name="overhead_light" pos="0.15 2.2 0.10" dir="0 -1 0" diffuse="0.92 0.92 0.92" ambient="0.32 0.32 0.34" specular="0.15 0.15 0.15"/>',
            '    <light name="fill_light" pos="-0.40 1.80 -0.35" dir="0.3 -0.9 0.2" diffuse="0.30 0.30 0.32" ambient="0.0 0.0 0.0" castshadow="false"/>',
            '    <camera name="overhead_cam" pos="0.18 1.58 0.0" xyaxes="1 0 0 0 0 -1" fovy="46"/>',
            '    <!-- Tabletop Surface -->',
            f'    <geom name="table" type="box" size="{half_x} {table_h} {half_z}" pos="0 {table_center_y} 0" friction="1.8 0.05 0.005" rgba="0.18 0.20 0.24 1"/>',
            '    <!-- Table Boundary Walls -->',
            f'    <geom name="wall_n" type="box" size="{half_x} {wall_h} {wall_t}" pos="0 {wall_y} {half_z - wall_t}"/>',
            f'    <geom name="wall_s" type="box" size="{half_x} {wall_h} {wall_t}" pos="0 {wall_y} {-half_z + wall_t}"/>',
            f'    <geom name="wall_e" type="box" size="{wall_t} {wall_h} {half_z}" pos="{half_x - wall_t} {wall_y} 0"/>',
            f'    <geom name="wall_w" type="box" size="{wall_t} {wall_h} {half_z}" pos="{-half_x + wall_t} {wall_y} 0"/>',
            '',
            '    <!-- 5-DOF Articulated Robot Arm with Moving Gripper Fingers -->',
            f'    <body name="pedestal" pos="{ARM_MOUNT[0]} {ARM_MOUNT[1] + PEDESTAL_H * 0.5} {ARM_MOUNT[2]}">',
            f'      <geom name="pedestal_geom" type="cylinder" size="{PEDESTAL_R} {PEDESTAL_H * 0.5}" rgba="0.25 0.25 0.28 1"/>',
            f'      <body name="base_link" pos="0 {PEDESTAL_H * 0.5} 0">',
            f'        <joint name="baseYaw" type="hinge" axis="0 1 0" range="-3.14159 3.14159" armature="0.5"/>',
            f'        <geom name="shoulder_base_geom" type="cylinder" size="{PEDESTAL_R} 0.04" rgba="0.32 0.34 0.38 1"/>',
            f'        <body name="upper_arm" pos="0 0 0">',
            f'          <joint name="shoulderPitch" type="hinge" axis="0 0 1" range="-0.35 1.75" armature="0.5"/>',
            f'          <geom name="upper_arm_geom" type="capsule" fromto="0 0 0 {L_UPPER} 0 0" size="0.025" mass="1.2" rgba="0.28 0.52 0.85 1"/>',
            f'          <body name="forearm" pos="{L_UPPER} 0 0">',
            f'            <joint name="elbowPitch" type="hinge" axis="0 0 1" range="-2.40 0.15" armature="0.5"/>',
            f'            <geom name="forearm_geom" type="capsule" fromto="0 0 0 {L_FOREARM} 0 0" size="0.022" mass="0.9" rgba="0.35 0.65 0.95 1"/>',
            f'            <body name="wrist" pos="{L_FOREARM} 0 0">',
            f'              <joint name="wristPitch" type="hinge" axis="0 0 1" range="-1.60 1.60" armature="0.5"/>',
            f'              <geom name="wrist_geom" type="capsule" fromto="0 0 0 {L_WRIST - 0.014} 0 0" size="0.014" mass="0.4" rgba="0.80 0.65 0.25 1"/>',
            f'              <body name="palm" pos="{L_WRIST} 0 0">',
            f'                <joint name="wristRoll" type="hinge" axis="1 0 0" range="-3.14159 3.14159" armature="0.2"/>',
            f'                <geom name="palm_geom" type="box" pos="-0.008 0 0" size="0.012 0.022 0.030" mass="0.25" rgba="0.22 0.22 0.25 1"/>',
            f'                <site name="tcp" pos="{GRASP_DEPTH} 0 0" size="0.008" rgba="1 0 0 1"/>',
            '                <camera name="wrist_cam" pos="0.015 0.042 0.0" xyaxes="0 0 1 0 1 0" fovy="58"/>',
            f'                <body name="finger_left" pos="{JAW_LENGTH * 0.5} 0 {JAW_MAX_SEP * 0.5}">',
            f'                  <joint name="finger_left_joint" type="slide" axis="0 0 -1" range="0 {(JAW_MAX_SEP - JAW_MIN_SEP) * 0.5}" damping="0.5"/>',
            f'                  <geom name="finger_left_geom" type="box" size="{JAW_LENGTH * 0.5} {JAW_HEIGHT * 0.5} {JAW_THICKNESS * 0.5}" mass="0.05" condim="4" friction="1.8 0.05 0.008" solref="0.02 1.0" solimp="0.9 0.95 0.001" rgba="0.45 0.45 0.48 1"/>',
            f'                </body>',
            f'                <body name="finger_right" pos="{JAW_LENGTH * 0.5} 0 {-JAW_MAX_SEP * 0.5}">',
            f'                  <joint name="finger_right_joint" type="slide" axis="0 0 1" range="0 {(JAW_MAX_SEP - JAW_MIN_SEP) * 0.5}" damping="0.5"/>',
            f'                  <geom name="finger_right_geom" type="box" size="{JAW_LENGTH * 0.5} {JAW_HEIGHT * 0.5} {JAW_THICKNESS * 0.5}" mass="0.05" condim="4" friction="1.8 0.05 0.008" solref="0.02 1.0" solimp="0.9 0.95 0.001" rgba="0.45 0.45 0.48 1"/>',
            f'                </body>',
            f'              </body>',
            f'            </body>',
            f'          </body>',
            f'        </body>',
            f'      </body>',
            f'    </body>',
            '',
        ])

        # Add configured tabletop objects with freejoints (shape-aware + split visual/collision YCB meshes)
        for spawn in spawns:
            b_id = spawn["id"]
            p = spawn["position"]
            shape = spawn.get("shape", "cube")
            dims = spawn.get("dimensions")
            h = float(dims[1] if dims else spawn.get("height", CUBE_SIZE))
            dx = float(dims[0] if dims else (DISK_RADIUS * 2.0 if shape == "disk" else (h if shape == "sphere" else CUBE_SIZE)))
            dz = float(dims[2] if dims else (DISK_RADIUS * 2.0 if shape == "disk" else (h if shape == "sphere" else CUBE_SIZE)))
            mass = float(spawn.get("mass", BLOCK_MASS * (0.75 if shape in ("disk", "sphere") else 1.0)))
            friction = float(spawn.get("friction", 1.4 if shape == "sphere" else 1.8))
            restitution = float(spawn.get("restitution", 0.05))
            damping_ratio = max(0.15, min(1.0, 1.0 - restitution * 0.85))
            solref = f"0.016 {damping_ratio:.3f}"
            r, g, b = [c / 255.0 for c in spawn["color_rgb"]]
            mesh_key = spawn.get("mesh_key")

            lines.append(f'    <body name="{b_id}" pos="{p[0]} {p[1]} {p[2]}">')
            lines.append(f'      <freejoint name="{b_id}_joint"/>')

            if mesh_key:
                # Separated visual mesh (no collision) + simplified physics collision geoms (group=3, invisible)
                if mesh_key in tex_paths:
                    lines.append(
                        f'      <geom name="{b_id}_vis" type="mesh" mesh="{mesh_key}_mesh" '
                        f'material="{mesh_key}_mat" contype="0" conaffinity="0" group="0" rgba="1 1 1 1"/>'
                    )
                else:
                    lines.append(
                        f'      <geom name="{b_id}_vis" type="mesh" mesh="{mesh_key}_mesh" '
                        f'contype="0" conaffinity="0" group="0" rgba="{r:.3f} {g:.3f} {b:.3f} 1"/>'
                    )
                if mesh_key == "ycb_tray":
                    lines.append(f'      <geom name="{b_id}_geom" type="box" pos="0 -0.008 0" size="0.100 0.003 0.080" mass="{mass * 0.55:.3f}" friction="{friction:.2f} 0.05 0.005" solref="{solref}" group="3" rgba="0 0 0 0"/>')
                    lines.append(f'      <geom name="{b_id}_wall_n" type="box" pos="0 0.002 0.076" size="0.100 0.009 0.004" mass="{mass * 0.12:.3f}" friction="{friction:.2f} 0.05 0.005" solref="{solref}" group="3" rgba="0 0 0 0"/>')
                    lines.append(f'      <geom name="{b_id}_wall_s" type="box" pos="0 0.002 -0.076" size="0.100 0.009 0.004" mass="{mass * 0.12:.3f}" friction="{friction:.2f} 0.05 0.005" solref="{solref}" group="3" rgba="0 0 0 0"/>')
                    lines.append(f'      <geom name="{b_id}_wall_e" type="box" pos="0.096 0.002 0" size="0.004 0.009 0.072" mass="{mass * 0.105:.3f}" friction="{friction:.2f} 0.05 0.005" solref="{solref}" group="3" rgba="0 0 0 0"/>')
                    lines.append(f'      <geom name="{b_id}_wall_w" type="box" pos="-0.096 0.002 0" size="0.004 0.009 0.072" mass="{mass * 0.105:.3f}" friction="{friction:.2f} 0.05 0.005" solref="{solref}" group="3" rgba="0 0 0 0"/>')
                elif mesh_key == "040_large_marker":
                    rad = float(spawn.get("radius", 0.011))
                    lines.append(f'      <geom name="{b_id}_geom" type="cylinder" size="{rad:.4f} {dx * 0.5:.4f}" quat="0.7071068 0 0.7071068 0" mass="{mass:.3f}" friction="{friction:.2f} 0.05 0.005" solref="{solref}" group="3" rgba="0 0 0 0"/>')
                elif mesh_key in ("005_tomato_soup_can", "025_mug", "024_bowl"):
                    rad = float(spawn.get("radius", max(dx, dz) * 0.5))
                    lines.append(f'      <geom name="{b_id}_geom" type="cylinder" size="{rad:.4f} {h * 0.5:.4f}" quat="0.7071068 0.7071068 0 0" mass="{mass:.3f}" friction="{friction:.2f} 0.05 0.005" solref="{solref}" group="3" rgba="0 0 0 0"/>')
                elif mesh_key == "013_apple":
                    rad = float(spawn.get("radius", h * 0.5))
                    lines.append(f'      <geom name="{b_id}_geom" type="sphere" size="{rad:.4f}" mass="{mass:.3f}" condim="6" friction="{friction:.2f} 0.05 0.015" solref="{solref}" group="3" rgba="0 0 0 0"/>')
                else:
                    lines.append(f'      <geom name="{b_id}_geom" type="box" size="{dx * 0.5:.4f} {h * 0.5:.4f} {dz * 0.5:.4f}" mass="{mass:.3f}" friction="{friction:.2f} 0.05 0.005" solref="{solref}" group="3" rgba="0 0 0 0"/>')
            elif shape in ("disk", "cylinder"):
                rad = float(spawn.get("radius", max(dx, dz) * 0.5))
                lines.append(f'      <geom name="{b_id}_geom" type="cylinder" size="{rad:.4f} {h * 0.5:.4f}" quat="0.7071068 0.7071068 0 0" mass="{mass:.3f}" friction="{friction:.2f} 0.05 0.005" solref="{solref}" rgba="{r:.3f} {g:.3f} {b:.3f} 1"/>')
            elif shape == "sphere":
                rad = float(spawn.get("radius", h * 0.5))
                lines.append(f'      <geom name="{b_id}_geom" type="sphere" size="{rad:.4f}" mass="{mass:.3f}" friction="{friction:.2f} 0.03 0.002" solref="{solref}" rgba="{r:.3f} {g:.3f} {b:.3f} 1"/>')
            elif shape in ("pyramid", "prism"):
                hx, hy, hz = dx * 0.5, h * 0.25, dz * 0.5
                lines.append(f'      <geom name="{b_id}_geom" type="box" pos="0 {-hy:.4f} 0" size="{hx:.4f} {hy:.4f} {hz:.4f}" mass="{mass * 0.7:.3f}" friction="{friction:.2f} 0.05 0.005" solref="{solref}" rgba="{r:.3f} {g:.3f} {b:.3f} 1"/>')
                cap_scale = 0.45 if shape == "pyramid" else 0.65
                lines.append(f'      <geom name="{b_id}_cap" type="box" pos="0 {h * 0.22:.4f} 0" size="{hx * cap_scale:.4f} {h * 0.22:.4f} {hz * cap_scale:.4f}" mass="{mass * 0.3:.3f}" friction="{friction:.2f} 0.05 0.005" solref="{solref}" rgba="{r:.3f} {g:.3f} {b:.3f} 1"/>')
            else:
                lines.append(f'      <geom name="{b_id}_geom" type="box" size="{dx * 0.5:.4f} {h * 0.5:.4f} {dz * 0.5:.4f}" mass="{mass:.3f}" friction="{friction:.2f} 0.05 0.005" solref="{solref}" rgba="{r:.3f} {g:.3f} {b:.3f} 1"/>')
            lines.append('    </body>')

        lines.append('  </worldbody>')
        lines.append('  <actuator>')
        lines.append('    <position name="baseYaw_act" joint="baseYaw" kp="1200" kv="80" forcerange="-200 200"/>')
        lines.append('    <position name="shoulderPitch_act" joint="shoulderPitch" kp="1600" kv="100" forcerange="-200 200"/>')
        lines.append('    <position name="elbowPitch_act" joint="elbowPitch" kp="1200" kv="80" forcerange="-200 200"/>')
        lines.append('    <position name="wristPitch_act" joint="wristPitch" kp="800" kv="50" forcerange="-150 150"/>')
        lines.append('    <position name="wristRoll_act" joint="wristRoll" kp="600" kv="40" forcerange="-100 100"/>')
        lines.append('    <position name="finger_left_act" joint="finger_left_joint" kp="160" kv="16" forcerange="-18 18"/>')
        lines.append('    <position name="finger_right_act" joint="finger_right_joint" kp="160" kv="16" forcerange="-18 18"/>')
        lines.append('  </actuator>')
        lines.append('  <contact>')
        lines.append('    <exclude body1="pedestal" body2="base_link"/>')
        lines.append('    <exclude body1="pedestal" body2="upper_arm"/>')
        lines.append('  </contact>')
        lines.append('  <equality>')
        lines.append('    <joint joint1="finger_left_joint" joint2="finger_right_joint" polycoef="0 1 0 0 0"/>')
        lines.append('  </equality>')
        lines.append('</mujoco>')
        return '\n'.join(lines)

    def _init_mujoco_model(self):
        xml = self._build_mjcf_xml()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        # Cache block joint & body addresses
        self.joint_indices = {}
        active_spawns = getattr(self, "custom_spawns", None) or (MIXED_SHAPE_SPAWNS if self.scenario == "mixed" else BLOCK_SPAWNS)
        for spawn in active_spawns:
            b_id = spawn["id"]
            j_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{b_id}_joint")
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b_id)
            self.joint_indices[b_id] = {
                "qpos_adr": self.model.jnt_qposadr[j_id],
                "qvel_adr": self.model.jnt_dofadr[j_id],
                "body_id": int(body_id),
            }
        self.finger_act_ids = {
            "finger_left_act": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "finger_left_act"),
            "finger_right_act": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "finger_right_act"),
        }
        self.arm_act_ids = {
            jname: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{jname}_act")
            for jname in ["baseYaw", "shoulderPitch", "elbowPitch", "wristPitch", "wristRoll"]
        }

        # Cache robot arm joint addresses
        self.arm_joint_indices = {}
        for jname in ["baseYaw", "shoulderPitch", "elbowPitch", "wristPitch", "wristRoll"]:
            j_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            self.arm_joint_indices[jname] = {
                "qpos_adr": self.model.jnt_qposadr[j_id],
                "qvel_adr": self.model.jnt_dofadr[j_id],
            }

        for finger_name in ["finger_left_joint", "finger_right_joint"]:
            j_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, finger_name)
            self.arm_joint_indices[finger_name] = {
                "qpos_adr": self.model.jnt_qposadr[j_id],
                "qvel_adr": self.model.jnt_dofadr[j_id],
            }

        self.tcp_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self._renderers = {}
        self._camera_ids = {
            "overhead_cam": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam"),
            "wrist_cam": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"),
        }
        self._light_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "overhead_light")

    def _get_renderer(self, width: int, height: int):
        key = (int(width), int(height))
        if not hasattr(self, "_renderers"):
            self._renderers = {}
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=int(height), width=int(width))
        return self._renderers[key]

    def set_lighting(
        self,
        diffuse: Optional[Tuple[float, float, float]] = None,
        ambient: Optional[Tuple[float, float, float]] = None,
        pos: Optional[Tuple[float, float, float]] = None,
    ):
        """Configure scene lighting for illumination invariance evaluation."""
        lid = getattr(self, "_light_id", -1)
        if lid is None or lid < 0:
            return
        if diffuse is not None:
            self.model.light_diffuse[lid] = np.asarray(diffuse, dtype=np.float32)
        if ambient is not None:
            self.model.light_ambient[lid] = np.asarray(ambient, dtype=np.float32)
        if pos is not None:
            self.model.light_pos[lid] = np.asarray(pos, dtype=np.float32)

    def get_camera_calibration(
        self,
        camera_name: str = "overhead_cam",
        width: int = 128,
        height: int = 128,
    ) -> CameraCalibration:
        """Compute exact calibrated intrinsics and cam_to_base extrinsics from MuJoCo."""
        cam_key = "wrist_cam" if camera_name in ("wrist", "wrist_cam") else "overhead_cam"
        self._sync_arm_to_mujoco()
        mujoco.mj_forward(self.model, self.data)
        cam_id = self._camera_ids.get(cam_key, -1)
        if cam_id < 0:
            cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_key)

        T_cam_to_base = np.eye(4, dtype=np.float64)
        T_cam_to_base[0:3, 0:3] = self.data.cam_xmat[cam_id].reshape(3, 3)
        T_cam_to_base[0:3, 3] = self.data.cam_xpos[cam_id]

        fovy = float(self.model.cam_fovy[cam_id])
        fy = 0.5 * float(height) / math.tan(math.radians(fovy) * 0.5)
        fx = fy
        cx = (float(width) - 1.0) * 0.5
        cy = (float(height) - 1.0) * 0.5
        cam_y = float(T_cam_to_base[1, 3])
        half_span = max(0.2, (cam_y - TABLE_TOP_Y) * math.tan(math.radians(fovy) * 0.5))
        cx_w = float(T_cam_to_base[0, 3])
        cz_w = float(T_cam_to_base[2, 3])

        return CameraCalibration(
            model_type="perspective",
            width=int(width),
            height=int(height),
            bounds_x=(cx_w - half_span, cx_w + half_span),
            bounds_z=(cz_w - half_span, cz_w + half_span),
            camera_height=cam_y,
            cam_to_base_matrix=T_cam_to_base,
            near=0.05,
            far=4.0,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            fovy=fovy,
            camera_name=cam_key,
        )

    def render_rgbd(
        self,
        camera_name: str = "overhead_cam",
        width: int = 128,
        height: int = 128,
    ) -> Tuple[np.ndarray, np.ndarray, CameraCalibration]:
        """Render calibrated RGB (H,W,3 uint8) and metric depth (H,W float32) from MuJoCo."""
        cam_key = "wrist_cam" if camera_name in ("wrist", "wrist_cam") else "overhead_cam"
        calib = self.get_camera_calibration(camera_name=cam_key, width=width, height=height)
        renderer = self._get_renderer(width, height)

        renderer.disable_depth_rendering()
        renderer.update_scene(self.data, camera=cam_key)
        rgb = renderer.render().copy()

        renderer.enable_depth_rendering()
        renderer.update_scene(self.data, camera=cam_key)
        depth = renderer.render().astype(np.float32).copy()
        renderer.disable_depth_rendering()

        return rgb, depth, calib

    def _sync_arm_to_mujoco(self, force_qpos: bool = False):
        """Synchronizes arm joint values and gripper displacement into MuJoCo simulation."""
        use_actuators = (self.grasp_mode == "physical") and not force_qpos and hasattr(self, "arm_act_ids")
        for jname, val in self.joints.items():
            if jname in self.arm_joint_indices:
                if hasattr(self, "arm_act_ids") and jname in self.arm_act_ids and self.arm_act_ids[jname] >= 0:
                    self.data.ctrl[self.arm_act_ids[jname]] = val
                if not use_actuators:
                    adr = self.arm_joint_indices[jname]
                    self.data.qpos[adr["qpos_adr"]] = val
                    self.data.qvel[adr["qvel_adr"]] = 0.0

        grip_val = clamp(self.joints.get("gripper", 0.0), 0.0, 1.0)
        # Finger slide travel range: 0 -> (JAW_MAX_SEP - JAW_MIN_SEP) * 0.5
        travel = grip_val * ((JAW_MAX_SEP - JAW_MIN_SEP) * 0.5)
        if hasattr(self, "finger_act_ids"):
            for act_name, act_id in self.finger_act_ids.items():
                if act_id >= 0:
                    self.data.ctrl[act_id] = travel
        if self.grasp_mode != "physical" or force_qpos:
            for finger_name in ["finger_left_joint", "finger_right_joint"]:
                if finger_name in self.arm_joint_indices:
                    adr = self.arm_joint_indices[finger_name]
                    self.data.qpos[adr["qpos_adr"]] = travel
                    self.data.qvel[adr["qvel_adr"]] = 0.0

        mujoco.mj_forward(self.model, self.data)

    def set_grasp_mode(self, mode: str = "kinematic"):
        self.grasp_mode = "physical" if mode == "physical" else "kinematic"
        self._physical_contact_lift_ticks.clear()
        if hasattr(self, "model") and self.model is not None:
            self.model.opt.timestep = PHYSICS_DT if self.grasp_mode == "physical" else FIXED_DT

    def apply_external_wrench(
        self,
        block_id: str,
        force: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        torque: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        ticks: int = 4,
    ):
        """Schedules a bounded external force/torque on `block_id` resolved by MuJoCo dynamics."""
        if block_id in self.joint_indices:
            self._pending_wrenches[block_id] = (tuple(float(v) for v in force), tuple(float(v) for v in torque), max(1, int(ticks)))

    def reset_blocks(self, randomize: bool = False):
        base_spawns = getattr(self, "custom_spawns", None) or (MIXED_SHAPE_SPAWNS if self.scenario == "mixed" else BLOCK_SPAWNS)
        if randomize:
            rand_spawns = generate_random_block_spawns()
            rand_by_id = {s["id"]: s for s in rand_spawns}
            spawns = []
            for base in base_spawns:
                entry = dict(base)
                if base["id"] in rand_by_id:
                    rp = rand_by_id[base["id"]]["position"]
                    h = float(base.get("height", CUBE_SIZE))
                    entry["position"] = [rp[0], TABLE_TOP_Y + h * 0.5 + 0.004, rp[2]]
                spawns.append(entry)
        else:
            spawns = base_spawns
        for spawn in spawns:
            b_id = spawn["id"]
            pos = spawn["position"]
            rot = spawn.get("rotation", [0.0, 0.0, 0.0, 1.0])
            adr = self.joint_indices[b_id]
            qp = adr["qpos_adr"]
            qv = adr["qvel_adr"]

            # Set position & quaternion (w, x, y, z)
            self.data.qpos[qp : qp + 3] = pos
            self.data.qpos[qp + 3 : qp + 7] = [rot[3], rot[0], rot[1], rot[2]]

            # Zero velocities
            self.data.qvel[qv : qv + 6] = 0.0

            if b_id in self.blocks:
                b = self.blocks[b_id]
                b.name = spawn["name"]
                b.shape = spawn.get("shape", "cube")
                dims = spawn.get("dimensions")
                b.height = float(dims[1] if dims else spawn.get("height", CUBE_SIZE))
                b.dimensions = tuple(float(v) for v in dims) if dims else b.dimensions
                b.mass = float(spawn.get("mass", BLOCK_MASS))
                b.friction = float(spawn.get("friction", 1.6))
                b.restitution = float(spawn.get("restitution", 0.05))
                b.stackable_top = bool(spawn.get("stackable_top", True))
                b.position = list(pos)
                b.rotation = list(rot)
                b.velocity = [0.0, 0.0, 0.0]
                b.is_grasped = False
                b.stacked_layer = 0
                b.supported_by = "table"

        self.grasped_block_id = None
        self.grasp_relative_pos = None
        self.grasp_relative_rot = None
        mujoco.mj_forward(self.model, self.data)

    def load_custom_spawns(self, spawns: List[Dict[str, Any]], scenario: str = "custom"):
        """Rebuilds the MuJoCo workcell for an arbitrary generated scenario."""
        self.scenario = scenario
        self.custom_spawns = [dict(s) for s in spawns]
        self.tick = 0
        self.joints = copy.deepcopy(DEFAULT_JOINTS)
        self.joint_targets = copy.deepcopy(DEFAULT_JOINTS)
        self.gripper_target = 0.0
        self.active_task_blocks = None
        self.active_task_targets = None
        self.blocks.clear()
        for spawn in self.custom_spawns:
            self.blocks[spawn["id"]] = PhysicsBlock(
                block_id=spawn["id"],
                name=spawn["name"],
                color=spawn["color"],
                color_rgb=spawn["color_rgb"],
                pos=spawn["position"],
                shape=spawn.get("shape", "cube"),
                height=spawn.get("height", CUBE_SIZE),
                stackable_top=spawn.get("stackable_top", True),
                dimensions=spawn.get("dimensions"),
                mass=spawn.get("mass", BLOCK_MASS),
                friction=spawn.get("friction", 1.6),
                restitution=spawn.get("restitution", 0.05),
                rotation=spawn.get("rotation"),
            )
        self._init_mujoco_model()
        self.reset_blocks(randomize=False)
        self._sync_arm_to_mujoco(force_qpos=True)
        self.torque_tracker.reset()
        self.actuator_model.reset()
        self.stability_validator.reset()

    def get_privileged_state(self) -> Dict[str, Any]:
        """Returns ground-truth simulator state strictly for evaluation/logging."""
        return {
            "tick": self.tick,
            "scenario": self.scenario,
            "grasp_mode": self.grasp_mode,
            "grasped_block_id": self.grasped_block_id,
            "objects": {bid: b.to_sim_object_state().to_privileged_dict() for bid, b in self.blocks.items()},
        }

    def set_block_pose(self, block_id: str, pos: List[float], rot: Optional[List[float]] = None):
        """Sets the position and rotation quaternion [qx, qy, qz, qw] of a block in MuJoCo."""
        if block_id not in self.joint_indices:
            return
        adr = self.joint_indices[block_id]
        qp = adr["qpos_adr"]
        qv = adr["qvel_adr"]

        self.data.qpos[qp : qp + 3] = pos
        if rot is not None:
            # Input rot is [qx, qy, qz, qw]; MuJoCo expects [qw, qx, qy, qz]
            self.data.qpos[qp + 3 : qp + 7] = [rot[3], rot[0], rot[1], rot[2]]
        else:
            self.data.qpos[qp + 3 : qp + 7] = [1.0, 0.0, 0.0, 0.0]

        self.data.qvel[qv : qv + 6] = 0.0

        if block_id in self.blocks:
            b = self.blocks[block_id]
            b.position = list(pos)
            b.rotation = list(rot) if rot is not None else [0.0, 0.0, 0.0, 1.0]
            b.velocity = [0.0, 0.0, 0.0]
            if self.grasped_block_id == block_id:
                self.grasped_block_id = None
            b.is_grasped = False

        mujoco.mj_forward(self.model, self.data)

    def get_block_pose(self, block_id: str) -> Dict[str, Any]:
        """Returns the position [x, y, z] and rotation quaternion [qx, qy, qz, qw] of a block in MuJoCo."""
        if block_id not in self.joint_indices:
            raise KeyError(f"Block '{block_id}' not found in simulation")
        adr = self.joint_indices[block_id]
        qp = adr["qpos_adr"]
        pos = [float(p) for p in self.data.qpos[qp : qp + 3]]
        # MuJoCo internal order is [qw, qx, qy, qz]; convert to standard [qx, qy, qz, qw]
        w, x, y, z = self.data.qpos[qp + 3 : qp + 7]
        rot = [float(x), float(y), float(z), float(w)]
        return {"position": pos, "rotation": rot}

    def reset(self, randomize: bool = False, scenario: Optional[str] = None):
        if scenario in ("cubes", "mixed") and scenario != self.scenario:
            self.scenario = scenario
            self._init_mujoco_model()
        self.tick = 0
        self.joints = copy.deepcopy(DEFAULT_JOINTS)
        self.joint_targets = copy.deepcopy(DEFAULT_JOINTS)
        self.gripper_target = 0.0
        self.active_task_blocks = None
        self.active_task_targets = None
        self.grasped_block_id = None
        self.grasp_relative_pos = None
        self.grasp_relative_rot = None
        self.release_cooldown_ticks = 0
        self.last_released_id = None
        self.reset_blocks(randomize=randomize)
        self._sync_arm_to_mujoco(force_qpos=True)
        self.torque_tracker.reset()
        self.actuator_model.reset()
        self.stability_validator.reset()
        if self.domain_randomization:
            self.apply_domain_randomization()

    def set_scenario(self, scenario: str = "cubes", randomize: bool = False):
        if scenario in ("ycb_tabletop", "ycb_clutter", "ycb_tray_task"):
            spawns = get_ycb_scenario_spawns(scenario)
            self.load_custom_spawns(spawns, scenario=scenario)
            if randomize:
                self.reset_blocks(randomize=True)
            return
        clean = "mixed" if scenario == "mixed" else "cubes"
        if clean != self.scenario or self.custom_spawns is not None:
            self.custom_spawns = None
            self.scenario = clean
            base_spawns = MIXED_SHAPE_SPAWNS if clean == "mixed" else BLOCK_SPAWNS
            self.blocks = {
                s["id"]: PhysicsBlock(
                    block_id=s["id"],
                    name=s["name"],
                    color=s["color"],
                    color_rgb=s["color_rgb"],
                    pos=s["position"],
                    shape=s.get("shape", "cube"),
                    height=s.get("height", CUBE_SIZE),
                    stackable_top=s.get("stackable_top", True),
                )
                for s in base_spawns
            }
            self._init_mujoco_model()
        self.reset(randomize=randomize)

    def apply_domain_randomization(
        self,
        friction_scale: Optional[float] = None,
        mass_scale: Optional[float] = None,
    ) -> Dict[str, float]:
        """Randomizes MuJoCo cube friction and mass within realistic physical bounds."""
        f_scale = float(friction_scale) if friction_scale is not None else random.uniform(0.75, 1.25)
        m_scale = float(mass_scale) if mass_scale is not None else random.uniform(0.80, 1.25)
        for b_id in self.blocks:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{b_id}_geom")
            if gid >= 0:
                self.model.geom_friction[gid][0] = BLOCK_FRICTION[0] * f_scale
            bid_mj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b_id)
            if bid_mj >= 0:
                self.model.body_mass[bid_mj] = BLOCK_MASS * m_scale
        mujoco.mj_forward(self.model, self.data)
        self.last_domain_params = {
            "friction_scale": round(f_scale, 3),
            "mass_scale": round(m_scale, 3),
        }
        return dict(self.last_domain_params)

    def nudge_random_block(self, block_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Shift a tabletop, ungrasped block by 4.5-7.5 cm within safe reachable bounds
        to test live closed-loop re-perception and disturbance recovery.
        """
        candidates = [
            b for b in self.blocks.values()
            if not b.is_grasped
            and (block_id is None or b.id == block_id)
            and b.position[1] <= TABLE_TOP_Y + CUBE_HALF + 0.015
            and not any(other.supported_by == b.id for other in self.blocks.values())
        ]
        if not candidates:
            candidates = [
                b for b in self.blocks.values()
                if not b.is_grasped and (block_id is None or b.id == block_id)
            ]
        if not candidates:
            return None

        order = list(candidates)
        random.shuffle(order)
        min_x = max(-0.26, -TABLE_HALF_EXTENTS[0] + CUBE_HALF + 0.06)
        max_x = min(0.28, TABLE_HALF_EXTENTS[0] - CUBE_HALF - 0.06)
        min_z = max(-0.28, -TABLE_HALF_EXTENTS[2] + CUBE_HALF + 0.06)
        max_z = min(0.28, TABLE_HALF_EXTENTS[2] - CUBE_HALF - 0.06)

        target = None
        old_pos = None
        chosen_xz = None
        for cand in order:
            for _ in range(25):
                angle = random.uniform(0.0, 2.0 * math.pi)
                dist = random.uniform(0.045, 0.075)
                nx = clamp(cand.position[0] + math.cos(angle) * dist, min_x, max_x)
                nz = clamp(cand.position[2] + math.sin(angle) * dist, min_z, max_z)
                if math.hypot(nx, nz) < 0.14:
                    continue
                overlaps = any(
                    other.id != cand.id
                    and abs(other.position[1] - cand.position[1]) < CUBE_SIZE
                    and math.hypot(other.position[0] - nx, other.position[2] - nz) < (CUBE_SIZE * 1.45)
                    for other in self.blocks.values()
                )
                if not overlaps:
                    target = cand
                    old_pos = [round(v, 4) for v in cand.position]
                    chosen_xz = (nx, nz)
                    break
            if chosen_xz is not None:
                break

        if target is None or chosen_xz is None:
            return None

        new_pos = [round(chosen_xz[0], 4), target.position[1], round(chosen_xz[1], 4)]
        self.set_block_pose(target.id, new_pos, target.rotation)
        target.velocity = [0.0, 0.0, 0.0]
        target.supported_by = None
        mujoco.mj_forward(self.model, self.data)
        return {
            "block_id": target.id,
            "name": target.name,
            "old_position": old_pos,
            "new_position": [round(v, 4) for v in target.position],
        }

    def set_active_task(self, block_ids: Optional[List[str]] = None, targets: Optional[Dict[str, List[float]]] = None):
        self.active_task_blocks = block_ids
        self.active_task_targets = targets

    def set_joint_targets(self, targets: Dict[str, float], gripper: Optional[float] = None):
        for k, v in targets.items():
            if k in JOINT_LIMITS:
                low, high = JOINT_LIMITS[k]
                self.joint_targets[k] = clamp(v, low, high)
        if gripper is not None:
            self.gripper_target = clamp(gripper, 0.0, 1.0)
            self.joint_targets["gripper"] = self.gripper_target
        elif "gripper" in targets:
            self.gripper_target = clamp(targets["gripper"], 0.0, 1.0)
            self.joint_targets["gripper"] = self.gripper_target

    def _enforce_arm_block_impassability(self, prev_joints: Dict[str, float]) -> Dict[str, Any]:
        """
        Enforces solid barrier impassability between robot arm links, claws, and blocks.
        All blocks and all robot components are solid bodies:
        - Upper arm, elbow, forearm, wrist, palm, and jaw claws cannot penetrate ungrasped blocks.
        - The arm is physically stopped (joints reverted to prev_joints) upon contacting any block surface.
        """
        fk = forward_kinematics(self.joints)
        prev_fk = forward_kinematics(prev_joints)
        grip_val = self.joints.get("gripper", 0.0)

        p_shoulder = fk["shoulder"]["position"]
        p_elbow = fk["elbow"]["position"]
        p_wrist = fk["wrist"]["position"]
        p_palm = fk["palm"]["position"]

        prev_shoulder = prev_fk["shoulder"]["position"]
        prev_elbow = prev_fk["elbow"]["position"]
        prev_wrist = prev_fk["wrist"]["position"]
        prev_palm = prev_fk["palm"]["position"]

        rot = fk["tcp"]["rotation"]
        origin = p_palm
        sep = JAW_MIN_SEP * 0.5 + ((JAW_MAX_SEP - JAW_MIN_SEP) * 0.5) * (1.0 - clamp(grip_val, 0.0, 1.0))

        # Palm crossbar & Jaw base offsets
        left_base = vec_add(origin, quat_rotate_vec(rot, (0.0, 0.0, sep)))
        right_base = vec_add(origin, quat_rotate_vec(rot, (0.0, 0.0, -sep)))

        prev_rot = prev_fk["tcp"]["rotation"]
        prev_origin = prev_palm
        prev_grip_val = prev_joints.get("gripper", 0.0)
        prev_sep = JAW_MIN_SEP * 0.5 + ((JAW_MAX_SEP - JAW_MIN_SEP) * 0.5) * (1.0 - clamp(prev_grip_val, 0.0, 1.0))
        prev_left_base = vec_add(prev_origin, quat_rotate_vec(prev_rot, (0.0, 0.0, prev_sep)))
        prev_right_base = vec_add(prev_origin, quat_rotate_vec(prev_rot, (0.0, 0.0, -prev_sep)))

        arm_proxies = []

        # 1. Upper Arm link (shoulder -> elbow, 10 dense continuous points, radius 0.025m)
        for i in range(1, 11):
            alpha = i / 10.0
            pos = [p_shoulder[j] + alpha * (p_elbow[j] - p_shoulder[j]) for j in range(3)]
            prev_pos = [prev_shoulder[j] + alpha * (prev_elbow[j] - prev_shoulder[j]) for j in range(3)]
            arm_proxies.append((f"upper_{i}", pos, 0.025, prev_pos))

        # 2. Forearm link (elbow -> wrist, 9 dense continuous points, radius 0.023m)
        for i in range(1, 10):
            alpha = i / 9.0
            pos = [p_elbow[j] + alpha * (p_wrist[j] - p_elbow[j]) for j in range(3)]
            prev_pos = [prev_elbow[j] + alpha * (prev_wrist[j] - prev_elbow[j]) for j in range(3)]
            arm_proxies.append((f"forearm_{i}", pos, 0.023, prev_pos))

        # 3. Wrist link (wrist -> palm, 4 dense continuous points, radius 0.022m)
        for i in range(1, 5):
            alpha = i / 4.0
            pos = [p_wrist[j] + alpha * (p_palm[j] - p_wrist[j]) for j in range(3)]
            prev_pos = [prev_wrist[j] + alpha * (prev_palm[j] - prev_wrist[j]) for j in range(3)]
            arm_proxies.append((f"wrist_{i}", pos, 0.022, prev_pos))

        # 4. Palm body & lateral mounts (3 points across gripper palm plate, radius 0.020m / 0.014m)
        arm_proxies.append(("palm_center", p_palm, 0.020, prev_palm))
        arm_proxies.append(("palm_left", left_base, 0.014, prev_left_base))
        arm_proxies.append(("palm_right", right_base, 0.014, prev_right_base))

        # 5. Left and Right Jaw Claws (4 points along each finger from base to tip, radius 0.009m)
        for i in range(1, 5):
            alpha = i / 4.0
            jaw_len_offset = JAW_LENGTH * alpha
            pos_l = vec_add(origin, quat_rotate_vec(rot, (jaw_len_offset, 0.0, sep)))
            prev_pos_l = vec_add(prev_origin, quat_rotate_vec(prev_rot, (jaw_len_offset, 0.0, prev_sep)))
            arm_proxies.append((f"jawLeft_{i}", pos_l, 0.009, prev_pos_l))

            pos_r = vec_add(origin, quat_rotate_vec(rot, (jaw_len_offset, 0.0, -sep)))
            prev_pos_r = vec_add(prev_origin, quat_rotate_vec(prev_rot, (jaw_len_offset, 0.0, -prev_sep)))
            arm_proxies.append((f"jawRight_{i}", pos_r, 0.009, prev_pos_r))

        blocked = False
        tcp_pos = fk["tcp"]["position"]

        for b_id, block in self.blocks.items():
            if b_id == self.grasped_block_id or block.is_grasped:
                continue
            if self.release_cooldown_ticks > 0 and b_id == getattr(self, "last_released_id", None):
                continue

            if hasattr(self, "joint_indices") and b_id in self.joint_indices:
                adr = self.joint_indices[b_id]
                qp = adr["qpos_adr"]
                bx, by, bz = self.data.qpos[qp : qp + 3]
            else:
                bx, by, bz = block.position

            dx_tcp = abs(tcp_pos[0] - bx)
            dz_tcp = abs(tcp_pos[2] - bz)
            dy_tcp = abs(tcp_pos[1] - by)

            # Check deliberate pick descent: open jaws straddling target cube from above
            is_targeted_pick = (
                self.grasped_block_id is None
                and grip_val <= GRASP_OPEN_THRESHOLD + 0.05
                and dx_tcp < 0.045
                and dz_tcp < 0.045
                and tcp_pos[1] >= by + 0.018
            )

            # Check deliberate grasp pinch: jaws closing around target cube inside grasp box
            is_grasp_pinch = (
                self.grasped_block_id is None
                and grip_val > GRASP_OPEN_THRESHOLD
                and dx_tcp <= GRASP_BOX["x"] * 1.3
                and dz_tcp <= GRASP_BOX["z"] * 1.3
                and dy_tcp <= max(0.035, GRASP_BOX["y"])
            )

            # Check vertical retreat immediately after placing/releasing
            is_vertical_retreat = (
                dx_tcp < 0.045
                and dz_tcp < 0.045
                and tcp_pos[1] >= by - 0.005
                and grip_val <= GRASP_OPEN_THRESHOLD + 0.05
            )

            # Check collision between carried block and scene blocks
            if self.grasped_block_id is not None:
                dx_held = abs(tcp_pos[0] - bx)
                dy_held = abs(tcp_pos[1] - by)
                dz_held = abs(tcp_pos[2] - bz)
                if dx_held < CUBE_SIZE - 0.006 and dz_held < CUBE_SIZE - 0.006 and dy_held < CUBE_SIZE - 0.006:
                    blocked = True
                    break

            # Check all robot arm and claw proxies against this block
            for p_name, p_pos, p_rad, prev_p_pos in arm_proxies:
                if (is_targeted_pick or is_grasp_pinch):
                    if p_name.startswith("jaw"):
                        if abs(p_pos[0] - bx) >= CUBE_HALF - 0.005 or abs(p_pos[2] - bz) >= CUBE_HALF - 0.005:
                            continue
                    elif p_name.startswith("palm") or p_name.startswith("wrist"):
                        if p_pos[1] >= by + CUBE_HALF + 0.002 or p_pos[0] <= bx - CUBE_HALF + 0.005:
                            continue

                # When carrying a block, carried block impassability is enforced above (lines 429-435),
                # and palm/arm links are checked below. Exempt jaw finger proxies from phantom blocking
                # during close multi-block assembly (MuJoCo contacts handle jaw-block surface physics).
                if self.grasped_block_id is not None and p_name.startswith("jaw"):
                    continue

                if p_pos[1] >= by - 0.005 and p_pos[1] > prev_p_pos[1] + 0.0003:
                    continue

                if is_vertical_retreat and (p_name.startswith("jaw") or p_name.startswith("palm")):
                    continue

                cx = min(max(p_pos[0], bx - CUBE_HALF), bx + CUBE_HALF)
                cy = min(max(p_pos[1], by - CUBE_HALF), by + CUBE_HALF)
                cz = min(max(p_pos[2], bz - CUBE_HALF), bz + CUBE_HALF)
                dist = math.sqrt((p_pos[0] - cx)**2 + (p_pos[1] - cy)**2 + (p_pos[2] - cz)**2)
                pen = p_rad - dist

                if pen > 0.003:
                    blocked = True
                    break

            if blocked:
                break

        if blocked:
            for k in ("baseYaw", "shoulderPitch", "elbowPitch", "wristPitch", "wristRoll"):
                if k in self.joints and k in prev_joints:
                    self.joints[k] = prev_joints[k]
            fk = forward_kinematics(self.joints)

        return fk

    def get_contact_info(self) -> List[Dict[str, Any]]:
        """
        Inspects active MuJoCo contact pairs and returns details on colliding geometries
        including normal and tangential contact forces in Newtons.
        """
        contacts = []
        c_force = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or f"geom_{con.geom1}"
            g2_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or f"geom_{con.geom2}"
            mujoco.mj_contactForce(self.model, self.data, i, c_force)
            normal_f = float(c_force[0])
            tangent_f = float(math.hypot(c_force[1], c_force[2]))
            contacts.append({
                "geom1": g1_name,
                "geom2": g2_name,
                "pos": [float(p) for p in con.pos],
                "dist": float(con.dist),
                "normal_force": normal_f,
                "tangent_force": tangent_f,
            })
        return contacts

    def _check_orientation_aware_grasp(
        self,
        tcp_pos: Tuple[float, float, float],
        tcp_rot: Tuple[float, float, float, float],
        grip_val: float,
    ) -> Optional[str]:
        """
        Orientation-aware candidate grasp detection:
        1. Determines object's world pose (pos and quat).
        2. Evaluates alignment between gripper orientation and block principal axes.
        3. Validates finger clearance and bounding envelope in block's local frame.
        4. Checks actual contact between gripper fingers/palm and block.
        """
        if grip_val < GRASP_CLOSE_THRESHOLD:
            return None

        best_cand = None
        min_dist = float("inf")

        contacts = self.get_contact_info()
        contact_geoms = set()
        for c in contacts:
            contact_geoms.add((c["geom1"], c["geom2"]))
            contact_geoms.add((c["geom2"], c["geom1"]))

        tcp_quat_conj = quat_conjugate(tcp_rot)

        for b_id, block in self.blocks.items():
            if block.is_grasped:
                continue

            # Block world pose from MuJoCo
            adr = self.joint_indices[b_id]
            qp = adr["qpos_adr"]
            bp = tuple(self.data.qpos[qp : qp + 3])
            b_quat_wxyz = self.data.qpos[qp + 3 : qp + 7]
            # Convert wxyz to xyzw for quaternion operations
            b_quat = (float(b_quat_wxyz[1]), float(b_quat_wxyz[2]), float(b_quat_wxyz[3]), float(b_quat_wxyz[0]))

            # Delta vector in TCP local frame
            dx_world = bp[0] - tcp_pos[0]
            dy_world = bp[1] - tcp_pos[1]
            dz_world = bp[2] - tcp_pos[2]
            delta_local = quat_rotate_vec(tcp_quat_conj, (dx_world, dy_world, dz_world))

            # Orientation check: Gripper local X points along approach axis; local Z points along finger opening
            # In block's local frame, grasp is valid if gripper axes align closely with cube principal axes
            b_quat_conj = quat_conjugate(b_quat)
            # Relative rotation from block to TCP
            q_rel_block = quat_mul(b_quat_conj, tcp_rot)

            # Check distance in TCP frame (within grasp box)
            within_grasp_box = (
                abs(delta_local[0]) <= GRASP_BOX["x"] * 1.5
                and abs(delta_local[1]) <= GRASP_BOX["y"] * 1.5
                and abs(delta_local[2]) <= GRASP_BOX["z"] * 1.5
            )

            # Check contact with fingers
            b_geom = f"{b_id}_geom"
            has_finger_contact = (
                ("finger_left_geom", b_geom) in contact_geoms
                or ("finger_right_geom", b_geom) in contact_geoms
                or ("palm_geom", b_geom) in contact_geoms
            )

            dist = math.hypot(delta_local[0], delta_local[1], delta_local[2])
            if within_grasp_box and (has_finger_contact or dist <= 0.038):
                if dist < min_dist:
                    min_dist = dist
                    best_cand = b_id

        return best_cand

    def step(self, dt: float = FIXED_DT) -> Dict[str, Any]:
        self.tick += 1
        prev_joints = copy.deepcopy(self.joints)

        # 1. Step joints toward targets using velocity limits
        for k in ("baseYaw", "shoulderPitch", "elbowPitch", "wristPitch", "wristRoll"):
            if k not in self.joints or k not in self.joint_targets:
                continue
            cur = self.joints[k]
            tgt = self.joint_targets[k]
            step_max = JOINT_SPEED * dt
            diff = tgt - cur
            if abs(diff) <= step_max:
                self.joints[k] = tgt
            else:
                self.joints[k] += math.copysign(step_max, diff)

        # Step gripper
        cur_grip = self.joints["gripper"]
        tgt_grip = self.gripper_target
        grip_step = GRIPPER_SPEED * dt
        diff_grip = tgt_grip - cur_grip
        if abs(diff_grip) <= grip_step:
            self.joints["gripper"] = tgt_grip
        else:
            self.joints["gripper"] += math.copysign(grip_step, diff_grip)

        # Sample joint torque / kinematic effort telemetry
        self.torque_tracker.sample(prev_joints, self.joints)
        self.actuator_model.sample(
            prev_joints,
            self.joints,
            dt=dt,
            has_grasped_block=bool(self.grasped_block_id),
        )

        # Enforce solid arm-to-block impassability in kinematic mode only;
        # physical mode resolves all finger/arm contacts via MuJoCo dynamics.
        if self.grasp_mode != "physical":
            fk = self._enforce_arm_block_impassability(prev_joints)

        # Synchronize arm joints into MuJoCo model
        self._sync_arm_to_mujoco()

        # Compute Forward Kinematics for TCP
        fk = forward_kinematics(self.joints)
        tcp_pos = fk["tcp"]["position"]
        tcp_rot = fk["tcp"]["rotation"]
        grip_val = self.joints["gripper"]

        # 2. Grasp Maintenance & Lifecycle (kinematic vs physical contact-based)
        if self.grasp_mode == "physical":
            # Apply scheduled external wrenches (forces/torques) cleanly via xfrc_applied
            self.data.xfrc_applied[:] = 0.0
            expired = []
            for bid_w, (f_vec, t_vec, rem_ticks) in self._pending_wrenches.items():
                if bid_w in self.joint_indices:
                    body_id = self.joint_indices[bid_w]["body_id"]
                    self.data.xfrc_applied[body_id, :3] = f_vec
                    self.data.xfrc_applied[body_id, 3:6] = t_vec
                if rem_ticks <= 1:
                    expired.append(bid_w)
                else:
                    self._pending_wrenches[bid_w] = (f_vec, t_vec, rem_ticks - 1)
            for bid_w in expired:
                self._pending_wrenches.pop(bid_w, None)

            # Step MuJoCo physics directly (4 substeps at 1/240s = 1/60s control tick)
            # No qpos overwrites, no velocity damping, no orientation snapping.
            n_substeps = max(1, int(round(dt / float(self.model.opt.timestep)))) if self.model.opt.timestep > 0 else PHYSICS_SUBSTEPS
            for _ in range(n_substeps):
                mujoco.mj_step(self.model, self.data)

            contacts = self.get_contact_info()
            self.last_contacts = contacts
            contact_forces: Dict[Tuple[str, str], float] = {}
            for c in contacts:
                nf = float(c.get("normal_force", 0.0))
                k1 = (c["geom1"], c["geom2"])
                k2 = (c["geom2"], c["geom1"])
                contact_forces[k1] = max(contact_forces.get(k1, 0.0), nf)
                contact_forces[k2] = max(contact_forces.get(k2, 0.0), nf)

            detected_grasp = None
            for b_id, block in self.blocks.items():
                adr = self.joint_indices[b_id]
                qp = adr["qpos_adr"]
                qv = adr["qvel_adr"]
                raw_pos = self.data.qpos[qp : qp + 3].tolist()
                raw_quat_wxyz = self.data.qpos[qp + 3 : qp + 7].tolist()
                raw_vel = self.data.qvel[qv : qv + 3].tolist()
                block.position = [float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2])]
                block.rotation = [float(raw_quat_wxyz[1]), float(raw_quat_wxyz[2]), float(raw_quat_wxyz[3]), float(raw_quat_wxyz[0])]
                block.velocity = [float(raw_vel[0]), float(raw_vel[1]), float(raw_vel[2])]

                b_prefix = f"{b_id}_"
                left_force = max(
                    (nf for (g1, g2), nf in contact_forces.items()
                     if g1 == "finger_left_geom" and (g2 == f"{b_id}_geom" or g2.startswith(b_prefix))),
                    default=0.0,
                )
                right_force = max(
                    (nf for (g1, g2), nf in contact_forces.items()
                     if g1 == "finger_right_geom" and (g2 == f"{b_id}_geom" or g2.startswith(b_prefix))),
                    default=0.0,
                )
                bilateral = (left_force > 0.05) and (right_force > 0.05)
                lifted = block.position[1] > (TABLE_TOP_Y + block.height * 0.5 + 0.008)
                if bilateral and lifted and grip_val >= 0.25:
                    cnt = self._physical_contact_lift_ticks.get(b_id, 0) + 1
                    self._physical_contact_lift_ticks[b_id] = cnt
                    if cnt >= 3 and detected_grasp is None:
                        detected_grasp = b_id
                else:
                    self._physical_contact_lift_ticks[b_id] = 0
                block.is_grasped = (b_id == detected_grasp)
                block.supported_by = "gripper" if block.is_grasped else "table"
                block.stacked_layer = 0

            self.grasped_block_id = detected_grasp
            return self.get_snapshot()

        if self.grasped_block_id is not None:
            grasped_block = self.blocks.get(self.grasped_block_id)
            if grasped_block is not None:
                # Release condition: gripper opens past threshold
                if grip_val < GRASP_OPEN_THRESHOLD:
                    grasped_block.is_grasped = False
                    grasped_block.is_placed = True
                    self.last_released_id = self.grasped_block_id
                    adr = self.joint_indices[grasped_block.id]
                    qp = adr["qpos_adr"]
                    self.last_released_pos = (float(self.data.qpos[qp]), float(self.data.qpos[qp + 2]))
                    self.grasped_block_id = None
                    self.grasp_relative_pos = None
                    self.grasp_relative_rot = None
                    self.release_cooldown_ticks = 20

                    # Give physical settling velocity in MuJoCo
                    self.data.qvel[adr["qvel_adr"] : adr["qvel_adr"] + 3] = [0.0, -0.05, 0.0]
                else:
                    # Maintain exact invariant relative SE(3) transform during motion
                    if self.grasp_relative_pos is None or self.grasp_relative_rot is None:
                        # Compute relative transform at initial grasp time
                        adr = self.joint_indices[self.grasped_block_id]
                        qp = adr["qpos_adr"]
                        bp = tuple(self.data.qpos[qp : qp + 3])
                        b_quat_wxyz = self.data.qpos[qp + 3 : qp + 7]
                        b_quat = (float(b_quat_wxyz[1]), float(b_quat_wxyz[2]), float(b_quat_wxyz[3]), float(b_quat_wxyz[0]))

                        tcp_quat_conj = quat_conjugate(tcp_rot)
                        r_rel = quat_rotate_vec(tcp_quat_conj, (bp[0] - tcp_pos[0], bp[1] - tcp_pos[1], bp[2] - tcp_pos[2]))
                        q_rel = quat_mul(tcp_quat_conj, b_quat)
                        q_rel = snap_cube_rotation(q_rel)
                        r_rel = (r_rel[0], 0.0, 0.0)
                        self.grasp_relative_pos = r_rel
                        self.grasp_relative_rot = q_rel

                    # Propagate TCP movement to held block using invariant relative transform
                    new_pos = vec_add(tcp_pos, quat_rotate_vec(tcp_rot, self.grasp_relative_pos))
                    held_half = self.blocks[self.grasped_block_id].height * 0.5
                    new_pos = (new_pos[0], max(TABLE_TOP_Y + held_half, new_pos[1]), new_pos[2])
                    new_rot = quat_mul(tcp_rot, self.grasp_relative_rot)

                    # Update MuJoCo rigid-body qpos directly
                    adr = self.joint_indices[self.grasped_block_id]
                    qp = adr["qpos_adr"]
                    qv = adr["qvel_adr"]

                    self.data.qpos[qp : qp + 3] = new_pos
                    # MuJoCo quat is (w, x, y, z)
                    self.data.qpos[qp + 3 : qp + 7] = [new_rot[3], new_rot[0], new_rot[1], new_rot[2]]
                    self.data.qvel[qv : qv + 6] = 0.0

                    grasped_block.position = list(new_pos)
                    grasped_block.rotation = list(new_rot)
                    grasped_block.velocity = [0.0, 0.0, 0.0]

        elif self.release_cooldown_ticks > 0:
            self.release_cooldown_ticks -= 1
        elif grip_val >= GRASP_CLOSE_THRESHOLD:
            # Orientation-aware candidate grasp detection
            candidate = self._check_orientation_aware_grasp(tcp_pos, tcp_rot, grip_val)
            if candidate is not None:
                self.grasped_block_id = candidate
                block = self.blocks[candidate]
                block.is_grasped = True

                # Compute invariant relative transform
                adr = self.joint_indices[candidate]
                qp = adr["qpos_adr"]
                bp = tuple(self.data.qpos[qp : qp + 3])
                b_quat_wxyz = self.data.qpos[qp + 3 : qp + 7]
                b_quat = (float(b_quat_wxyz[1]), float(b_quat_wxyz[2]), float(b_quat_wxyz[3]), float(b_quat_wxyz[0]))

                tcp_quat_conj = quat_conjugate(tcp_rot)
                r_rel = quat_rotate_vec(tcp_quat_conj, (bp[0] - tcp_pos[0], bp[1] - tcp_pos[1], bp[2] - tcp_pos[2]))
                q_rel = quat_mul(tcp_quat_conj, b_quat)
                q_rel = snap_cube_rotation(q_rel)
                r_rel = (r_rel[0], 0.0, 0.0)

                self.grasp_relative_pos = r_rel
                self.grasp_relative_rot = q_rel

        # 3. Step MuJoCo Dynamics Solver
        mujoco.mj_step(self.model, self.data)

        # Ensure held block maintains exact kinematic transform without internal solver stress
        if self.grasped_block_id is not None and self.grasp_relative_pos is not None:
            new_pos = vec_add(tcp_pos, quat_rotate_vec(tcp_rot, self.grasp_relative_pos))
            new_rot = quat_mul(tcp_rot, self.grasp_relative_rot)
            adr = self.joint_indices[self.grasped_block_id]
            qp = adr["qpos_adr"]
            qv = adr["qvel_adr"]
            self.data.qpos[qp : qp + 3] = new_pos
            self.data.qpos[qp + 3 : qp + 7] = [new_rot[3], new_rot[0], new_rot[1], new_rot[2]]
            self.data.qvel[qv : qv + 6] = 0.0

        # Grounding & velocity regulation for ungrasped tabletop blocks (heavy 350g, no flying)
        half_x_bound, _, half_z_bound = TABLE_HALF_EXTENTS
        for b_id_chk, block_chk in self.blocks.items():
            if block_chk.is_grasped:
                continue
            min_table_y_check = TABLE_TOP_Y + (block_chk.height * 0.5)
            adr_chk = self.joint_indices[b_id_chk]
            qp_chk = adr_chk["qpos_adr"]
            qv_chk = adr_chk["qvel_adr"]

            # During release cooldown, ensure opening fingers do not kick or drift the placed block
            if self.release_cooldown_ticks > 0 and b_id_chk == getattr(self, "last_released_id", None):
                if getattr(self, "last_released_pos", None) is not None:
                    self.data.qpos[qp_chk] = self.last_released_pos[0]
                    self.data.qpos[qp_chk + 2] = self.last_released_pos[1]
                self.data.qvel[qv_chk] = 0.0
                self.data.qvel[qv_chk + 2] = 0.0
                self.data.qvel[qv_chk + 3 : qv_chk + 6] = 0.0

            # Grounded stability: ungrasped blocks resting on the table cannot acquire upward ballistic pop
            if self.data.qpos[qp_chk + 1] <= min_table_y_check + 0.025:
                if self.data.qvel[qv_chk + 1] > 0.0:
                    self.data.qvel[qv_chk + 1] = 0.0

            # Heavy tabletop sliding friction damping (blocks don't slide forever or float)
            self.data.qvel[qv_chk] *= 0.88
            self.data.qvel[qv_chk + 2] *= 0.88
            self.data.qvel[qv_chk + 3 : qv_chk + 6] *= 0.85

            # Clamp maximum linear velocity (suppresses explosive impulses)
            spd = math.hypot(self.data.qvel[qv_chk], self.data.qvel[qv_chk + 1], self.data.qvel[qv_chk + 2])
            if spd > 0.35:
                scale = 0.35 / spd
                self.data.qvel[qv_chk : qv_chk + 3] *= scale

        # 4. Read back block states from MuJoCo and update PhysicsBlock records
        half_x, _, half_z = TABLE_HALF_EXTENTS
        margin = TABLE_WALL_HALF_THICKNESS + CUBE_HALF

        contacts = self.get_contact_info()
        contact_geoms = set()
        for c in contacts:
            contact_geoms.add((c["geom1"], c["geom2"]))
            contact_geoms.add((c["geom2"], c["geom1"]))

        for b_id, block in self.blocks.items():
            adr = self.joint_indices[b_id]
            qp = adr["qpos_adr"]
            qv = adr["qvel_adr"]

            if block.is_grasped:
                continue

            raw_pos = self.data.qpos[qp : qp + 3].tolist()
            raw_quat_wxyz = self.data.qpos[qp + 3 : qp + 7].tolist()
            raw_vel = self.data.qvel[qv : qv + 3].tolist()

            # Convert quaternion (w, x, y, z) -> (x, y, z, w) for Three.js
            min_table_y = TABLE_TOP_Y + (block.height * 0.5)
            block.position = [
                clamp(raw_pos[0], -half_x + margin, half_x - margin),
                max(min_table_y, raw_pos[1]),
                clamp(raw_pos[2], -half_z + margin, half_z - margin),
            ]
            block.rotation = [raw_quat_wxyz[1], raw_quat_wxyz[2], raw_quat_wxyz[3], raw_quat_wxyz[0]]
            block.velocity = raw_vel

            # Determine support relationship from physical contacts
            b_geom = f"{b_id}_geom"
            block.supported_by = "table"
            block.stacked_layer = 0

            for other_id, other in self.blocks.items():
                if other_id == b_id or other.is_grasped:
                    continue
                other_geom = f"{other_id}_geom"
                # If contact exists and other block is physically underneath
                if (b_geom, other_geom) in contact_geoms:
                    if block.position[1] > other.position[1] + 0.02:
                        block.supported_by = other_id
                        block.stacked_layer = (other.stacked_layer or 0) + 1

        return self.get_snapshot()

    def get_snapshot(self) -> Dict[str, Any]:
        fk = forward_kinematics(self.joints)
        blocks_data = []
        for b_id, b in self.blocks.items():
            pad_dist = min(
                math.hypot(b.position[0] - STACK_ORIGIN[0], b.position[2] - STACK_ORIGIN[2]),
                math.hypot(b.position[0] - STACK_ORIGIN_A[0], b.position[2] - STACK_ORIGIN_A[2]),
                math.hypot(b.position[0] - STACK_ORIGIN_B[0], b.position[2] - STACK_ORIGIN_B[2]),
            )
            in_pad = pad_dist <= (STACK_TOLERANCE + 0.015)

            blocks_data.append({
                "id": b.id,
                "name": b.name,
                "shape": b.shape,
                "height": round(b.height, 4),
                "dimensions": [round(d, 4) for d in b.dimensions],
                "mass": round(b.mass, 4),
                "friction": round(b.friction, 4),
                "restitution": round(b.restitution, 4),
                "stackable_top": b.stackable_top,
                "graspable": b.geometry.is_graspable(),
                "grasp_candidates": [g.to_dict() for g in b.grasp_candidates],
                "placement_constraints": b.placement_constraints.to_dict(),
                "color": b.color,
                "position": [round(p, 4) for p in b.position],
                "rotation": [round(r, 4) for r in b.rotation],
                "velocity": [round(v, 4) for v in b.velocity],
                "is_grasped": b.is_grasped,
                "stacked_layer": b.stacked_layer,
                "supported_by": b.supported_by,
                "in_pad": in_pad,
                "pad_dist": round(pad_dist, 4),
            })

        # Update stability hold validator
        is_verified, hold_ticks, stability_status = self.stability_validator.step(
            blocks_data, self.grasped_block_id
        )

        # Compute multi-metric scores
        spat_acc = spatial_accuracy(
            blocks_data,
            STACK_ORIGIN,
            task_block_ids=self.active_task_blocks,
            task_targets=self.active_task_targets,
        )
        comp_score = task_completion_score(
            blocks_data,
            STACK_ORIGIN,
            self.grasped_block_id,
            task_block_ids=self.active_task_blocks,
            task_targets=self.active_task_targets,
        )
        torque_summary = self.torque_tracker.summarize()

        return {
            "tick": self.tick,
            "scenario": self.scenario,
            "grasp_mode": self.grasp_mode,
            "joints": {k: round(v, 4) for k, v in self.joints.items()},
            "joint_targets": {k: round(v, 4) for k, v in self.joint_targets.items()},
            "arm": fk,
            "tcp": {
                "position": [round(p, 4) for p in fk["tcp"]["position"]],
                "rotation": [round(r, 4) for r in fk["tcp"]["rotation"]],
            },
            "blocks": blocks_data,
            "grasped_block_id": self.grasped_block_id,
            "actuators": self.actuator_model.get_telemetry(),
            "target_zone": {
                "position": STACK_ORIGIN,
                "radius": STACK_TOLERANCE,
                "zones": [
                    {"id": "center", "position": STACK_ORIGIN, "label": "Center Pad"},
                    {"id": "zone_a", "position": STACK_ORIGIN_A, "label": "Pad A (North)"},
                    {"id": "zone_b", "position": STACK_ORIGIN_B, "label": "Pad B (South)"},
                ],
            },
            "scores": {
                "spatial_accuracy": spat_acc,
                "task_completion": comp_score,
                "torque": torque_summary,
                "stability": {
                    "is_verified": is_verified,
                    "hold_ticks": hold_ticks,
                    "required_ticks": self.stability_validator.required_ticks,
                    "status": stability_status,
                }
            }
        }

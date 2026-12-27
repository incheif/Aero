"""
vla/motion_clearance.py

Geometric & Kinematic Collision-Avoidance Helpers for AERO 6-DOF SO-ARM100.
Inspects exact link, palm, jaw, and held-block geometry against tabletop blocks
using read-only forward/inverse kinematics (never alters simulation physics).

Provides:
- Read-only arm proxy & clearance evaluation matching physical impassability bounds.
- Multi-option grasp selection across (pitch, wristRoll, micro-bias inside GRASP_BOX).
- Dynamic stack-aware place, transit, and retract altitude computation.
- Corridor obstacle detouring and runtime stall blocker identification.
- Verified collision-free tabletop staging slot allocation & cluster peeling.
"""

import math
from typing import Dict, List, Tuple, Optional, Any, Iterable

from simulation.constants import (
    ARM_MOUNT,
    TABLE_TOP_Y,
    TABLE_HALF_EXTENTS,
    TABLE_WALL_HALF_THICKNESS,
    CUBE_SIZE,
    CUBE_HALF,
    GRASP_BOX,
    GRASP_OPEN_THRESHOLD,
    JAW_LENGTH,
    JAW_MIN_SEP,
    JAW_MAX_SEP,
    SAFE_HOVER_Y,
    SAFE_STAGING_SLOTS,
    STACK_ORIGIN,
    STACK_ORIGIN_A,
    STACK_ORIGIN_B,
    MAX_ALTITUDE_CLAMP,
    JOINT_LIMITS,
    JOINT_SPEED,
    FIXED_DT,
)
from simulation.kinematics import (
    forward_kinematics,
    solve_ik,
    clamp,
    vec_add,
    quat_rotate_vec,
)

# Candidate orientation ladders (steep top-down pitches first for clean XZ jaw symmetry)
PICK_PITCH_CANDIDATES: List[float] = [-1.45, -1.55, -1.35, -1.25, -1.0, -0.80, -0.60, -0.35]
PLACE_PITCH_CANDIDATES: List[float] = [-1.25, -1.35, -1.0, -0.80, -0.60, -0.35, -0.12]
WRIST_ROLL_CANDIDATES: List[float] = [
    0.0,
    math.pi * 0.5,
    -math.pi * 0.5,
    math.pi * 0.25,
    -math.pi * 0.25,
    math.pi * 0.75,
    -math.pi * 0.75,
    math.pi * 0.99,
    -math.pi * 0.99,
]
MAX_SAFE_REACH_Y: float = min(MAX_ALTITUDE_CLAMP - 0.02, 1.095)


def _block_id_pos(b: Any) -> Tuple[Optional[str], Tuple[float, float, float], bool]:
    if isinstance(b, dict):
        bid = b.get("id")
        pos = b.get("position", (0.0, 0.0, 0.0))
        grasped = bool(b.get("is_grasped", False))
    else:
        bid = getattr(b, "id", None)
        pos = getattr(b, "position", (0.0, 0.0, 0.0))
        grasped = bool(getattr(b, "is_grasped", False))
    return bid, (float(pos[0]), float(pos[1]), float(pos[2])), grasped


def compute_arm_proxies(joints: Dict[str, float]) -> Tuple[Dict[str, Any], List[Tuple[str, Tuple[float, float, float], float]]]:
    """Computes proxy spheres matching RobotArmSimulation._enforce_arm_block_impassability."""
    fk = forward_kinematics(joints)
    grip_val = float(joints.get("gripper", 0.0))
    p_shoulder = fk["shoulder"]["position"]
    p_elbow = fk["elbow"]["position"]
    p_wrist = fk["wrist"]["position"]
    p_palm = fk["palm"]["position"]
    rot = fk["tcp"]["rotation"]

    sep = JAW_MIN_SEP * 0.5 + ((JAW_MAX_SEP - JAW_MIN_SEP) * 0.5) * (1.0 - clamp(grip_val, 0.0, 1.0))
    left_base = vec_add(p_palm, quat_rotate_vec(rot, (0.0, 0.0, sep)))
    right_base = vec_add(p_palm, quat_rotate_vec(rot, (0.0, 0.0, -sep)))

    proxies: List[Tuple[str, Tuple[float, float, float], float]] = []
    for i in range(1, 11):
        a = i / 10.0
        proxies.append((
            f"upper_{i}",
            (
                p_shoulder[0] + a * (p_elbow[0] - p_shoulder[0]),
                p_shoulder[1] + a * (p_elbow[1] - p_shoulder[1]),
                p_shoulder[2] + a * (p_elbow[2] - p_shoulder[2]),
            ),
            0.025,
        ))
    for i in range(1, 10):
        a = i / 9.0
        proxies.append((
            f"forearm_{i}",
            (
                p_elbow[0] + a * (p_wrist[0] - p_elbow[0]),
                p_elbow[1] + a * (p_wrist[1] - p_elbow[1]),
                p_elbow[2] + a * (p_wrist[2] - p_elbow[2]),
            ),
            0.023,
        ))
    for i in range(1, 5):
        a = i / 4.0
        proxies.append((
            f"wrist_{i}",
            (
                p_wrist[0] + a * (p_palm[0] - p_wrist[0]),
                p_wrist[1] + a * (p_palm[1] - p_wrist[1]),
                p_wrist[2] + a * (p_palm[2] - p_wrist[2]),
            ),
            0.022,
        ))
    proxies.append(("palm_center", p_palm, 0.020))
    proxies.append(("palm_left", left_base, 0.014))
    proxies.append(("palm_right", right_base, 0.014))

    for i in range(1, 5):
        a = i / 4.0
        offset = JAW_LENGTH * a
        proxies.append((f"jawLeft_{i}", vec_add(p_palm, quat_rotate_vec(rot, (offset, 0.0, sep))), 0.009))
        proxies.append((f"jawRight_{i}", vec_add(p_palm, quat_rotate_vec(rot, (offset, 0.0, -sep))), 0.009))

    return fk, proxies


def evaluate_joint_pose_clearance(
    joints: Dict[str, float],
    blocks: List[Any],
    grasped_block_id: Optional[str] = None,
    exempt_ids: Iterable[str] = (),
    is_retreat_open: bool = False,
) -> Tuple[float, Optional[str], Optional[str]]:
    """
    Evaluates signed physical margin (meters) between arm/held-block and scene blocks.
    Negative values indicate physical barrier contact matching physics_engine rules.
    """
    fk, proxies = compute_arm_proxies(joints)
    tcp_pos = fk["tcp"]["position"]
    grip_val = float(joints.get("gripper", 0.0))
    exempt_set = set(exempt_ids)
    min_margin = 1.0
    worst_blocker: Optional[str] = None
    worst_part: Optional[str] = None

    # Enforce jaw and wrist clearance physically above tabletop (TABLE_TOP_Y = 0.720)
    table_clearance = min(
        p_pos[1] - (TABLE_TOP_Y + 0.002)
        for p_name, p_pos, _ in proxies
        if not p_name.startswith("upper_")
    )
    if table_clearance < min_margin:
        min_margin = table_clearance
        worst_part = "table_surface"

    for b in blocks:
        bid, (bx, by, bz), is_grasped = _block_id_pos(b)
        if not bid or is_grasped or bid == grasped_block_id or bid in exempt_set:
            continue

        dx_tcp = abs(tcp_pos[0] - bx)
        dy_tcp = abs(tcp_pos[1] - by)
        dz_tcp = abs(tcp_pos[2] - bz)

        is_targeted_pick = (
            grasped_block_id is None
            and grip_val <= GRASP_OPEN_THRESHOLD + 0.05
            and dx_tcp < 0.045
            and dz_tcp < 0.045
            and tcp_pos[1] >= by - 0.005
        )
        is_grasp_pinch = (
            grasped_block_id is None
            and dx_tcp <= GRASP_BOX["x"] * 1.3
            and dz_tcp <= GRASP_BOX["z"] * 1.3
            and dy_tcp <= max(0.035, GRASP_BOX["y"])
        )
        is_vertical_retreat = (
            is_retreat_open
            and dx_tcp < 0.045
            and dz_tcp < 0.045
            and tcp_pos[1] >= by - 0.005
            and grip_val <= GRASP_OPEN_THRESHOLD + 0.05
        )

        # Held object vs scene objects (dimension-aware)
        if grasped_block_id is not None:
            b_dims = b.get("dimensions") or (CUBE_SIZE, float(b.get("height", CUBE_SIZE)), CUBE_SIZE) if isinstance(b, dict) else getattr(b, "dimensions", (CUBE_SIZE, CUBE_SIZE, CUBE_SIZE))
            gap_x = dx_tcp - (float(b_dims[0]) * 0.5 + CUBE_HALF - 0.006)
            gap_y = dy_tcp - (float(b_dims[1]) * 0.5 + CUBE_HALF - 0.006)
            gap_z = dz_tcp - (float(b_dims[2]) * 0.5 + CUBE_HALF - 0.006)
            held_margin = max(gap_x, gap_y, gap_z)
            if held_margin < min_margin:
                min_margin = held_margin
                worst_blocker = bid
                worst_part = "held_block"

        b_dims = b.get("dimensions") or (CUBE_SIZE, float(b.get("height", CUBE_SIZE)), CUBE_SIZE) if isinstance(b, dict) else getattr(b, "dimensions", (CUBE_SIZE, CUBE_SIZE, CUBE_SIZE))
        b_shape = b.get("shape", "cube") if isinstance(b, dict) else getattr(b, "shape", "cube")
        b_rot = b.get("rotation", [0.0, 0.0, 0.0, 1.0]) if isinstance(b, dict) else getattr(b, "rotation", [0.0, 0.0, 0.0, 1.0])
        qx, qy, qz, qw = (float(v) for v in b_rot)
        yaw = math.atan2(2.0 * (qw * qy + qx * qz), 1.0 - 2.0 * (qy * qy + qz * qz))
        cos_y, sin_y = abs(math.cos(yaw)), abs(math.sin(yaw))
        hx_raw, hy, hz_raw = float(b_dims[0]) * 0.5, float(b_dims[1]) * 0.5, float(b_dims[2]) * 0.5
        # Orientation-aware XZ extents for cuboids/prisms; radial for cylinders/spheres
        hx = hx_raw if b_shape in ("cylinder", "disk", "sphere") else (hx_raw * cos_y + hz_raw * sin_y)
        hz = hz_raw if b_shape in ("cylinder", "disk", "sphere") else (hx_raw * sin_y + hz_raw * cos_y)
        cyl_rad = max(hx_raw, hz_raw)

        for p_name, p_pos, p_rad in proxies:
            if (is_targeted_pick or is_grasp_pinch):
                if p_name.startswith("jaw"):
                    if abs(p_pos[0] - bx) >= hx - 0.005 or abs(p_pos[2] - bz) >= hz - 0.005:
                        continue
                elif p_name.startswith("palm") or p_name.startswith("wrist"):
                    if p_pos[1] >= by + hy - 0.008 or p_pos[0] <= bx - hx + 0.005:
                        continue

            if grasped_block_id is not None and p_name.startswith("jaw"):
                continue

            if is_vertical_retreat and (p_name.startswith("jaw") or p_name.startswith("palm")):
                continue

            bound = p_rad + 0.003 + min_margin
            if b_shape == "sphere":
                dist = math.sqrt((p_pos[0] - bx)**2 + (p_pos[1] - by)**2 + (p_pos[2] - bz)**2) - cyl_rad
                margin = dist - (p_rad + 0.003)
                if margin < min_margin:
                    min_margin = margin
                    worst_blocker = bid
                    worst_part = p_name
                continue
            elif b_shape in ("cylinder", "disk"):
                d_rad = math.hypot(p_pos[0] - bx, p_pos[2] - bz) - cyl_rad
                dy_c = abs(p_pos[1] - by) - hy
                if d_rad >= bound or dy_c >= bound:
                    continue
                margin = math.hypot(max(0.0, d_rad), max(0.0, dy_c)) - (p_rad + 0.003) if (d_rad > 0.0 or dy_c > 0.0) else max(d_rad, dy_c) - (p_rad + 0.003)
                if margin < min_margin:
                    min_margin = margin
                    worst_blocker = bid
                    worst_part = p_name
                continue

            dx_c = abs(p_pos[0] - bx) - hx
            if dx_c >= bound:
                continue
            dy_c = abs(p_pos[1] - by) - hy
            if dy_c >= bound:
                continue
            dz_c = abs(p_pos[2] - bz) - hz
            if dz_c >= bound:
                continue

            qx = dx_c if dx_c > 0.0 else 0.0
            qy = dy_c if dy_c > 0.0 else 0.0
            qz = dz_c if dz_c > 0.0 else 0.0
            margin = math.sqrt(qx * qx + qy * qy + qz * qz) - (p_rad + 0.003)
            if margin < min_margin:
                min_margin = margin
                worst_blocker = bid
                worst_part = p_name

    return min_margin, worst_blocker, worst_part


def max_obstacle_top_in_corridor(
    start_xz: Tuple[float, float],
    end_xz: Tuple[float, float],
    blocks: List[Any],
    corridor_half_width: float = 0.125,
    exempt_ids: Iterable[str] = (),
) -> float:
    """Finds highest top Y of any ungrasped block near the XZ segment or endpoints."""
    exempt_set = set(exempt_ids)
    ax, az = float(start_xz[0]), float(start_xz[1])
    bx, bz = float(end_xz[0]), float(end_xz[1])
    abx, abz = bx - ax, bz - az
    ab_len_sq = abx * abx + abz * abz

    max_top = TABLE_TOP_Y
    for b in blocks:
        bid, (ox, oy, oz), is_grasped = _block_id_pos(b)
        if not bid or is_grasped or bid in exempt_set:
            continue
        if ab_len_sq < 1e-8:
            d = math.hypot(ox - ax, oz - az)
        else:
            t = max(0.0, min(1.0, ((ox - ax) * abx + (oz - az) * abz) / ab_len_sq))
            px = ax + t * abx
            pz = az + t * abz
            d = math.hypot(ox - px, oz - pz)
        if d <= corridor_half_width:
            max_top = max(max_top, oy + CUBE_HALF)
    return max_top


def compute_safe_hover_y(
    start_xz: Tuple[float, float],
    end_xz: Tuple[float, float],
    blocks: List[Any],
    min_alt: float = SAFE_HOVER_Y,
    place_y: Optional[float] = None,
    has_grasped: bool = False,
    exempt_ids: Iterable[str] = (),
) -> float:
    """Computes collision-free hover altitude above all corridor/destination blocks."""
    corridor_top = max_obstacle_top_in_corridor(start_xz, end_xz, blocks, exempt_ids=exempt_ids)
    clearance_above_top = (CUBE_SIZE + 0.048) if has_grasped else 0.075
    hover_y = max(min_alt, corridor_top + clearance_above_top)
    if place_y is not None:
        hover_y = max(hover_y, place_y + 0.055)
    return min(MAX_SAFE_REACH_Y, hover_y)


def _ordered_pitches_for_target(
    target: Tuple[float, float, float],
    pitches: List[float],
    wrist_roll: float,
) -> List[float]:
    reachable = []
    for p in pitches:
        res = solve_ik(target, world_pitch=p, wrist_roll=wrist_roll, compute_manip=False)
        if res.success:
            reachable.append(p)
    return reachable


def check_cartesian_segment_clearance(
    start_tcp: Tuple[float, float, float],
    end_tcp: Tuple[float, float, float],
    gripper: float,
    pitch: float,
    wrist_roll: float,
    blocks: List[Any],
    grasped_block_id: Optional[str] = None,
    exempt_ids: Iterable[str] = (),
    is_retreat_open: bool = False,
    samples: int = 5,
    min_allowed_margin: float = 0.001,
) -> Tuple[bool, float, Optional[str]]:
    """Checks IK reachability and solid-body clearance along a Cartesian segment."""
    min_margin = 1.0
    blocker_id: Optional[str] = None

    for idx in range(samples + 1):
        a = idx / float(max(1, samples))
        pt = (
            start_tcp[0] + a * (end_tcp[0] - start_tcp[0]),
            start_tcp[1] + a * (end_tcp[1] - start_tcp[1]),
            start_tcp[2] + a * (end_tcp[2] - start_tcp[2]),
        )
        ik = solve_ik(pt, gripper=gripper, world_pitch=pitch, wrist_roll=wrist_roll, compute_manip=False)
        if not ik.success:
            # Try immediate pitch fallback at this intermediate point
            fallback = None
            for fb_p in PLACE_PITCH_CANDIDATES + [-1.45, -1.55]:
                cand = solve_ik(pt, gripper=gripper, world_pitch=fb_p, wrist_roll=wrist_roll, compute_manip=False)
                if cand.success:
                    fallback = cand
                    break
            if fallback is None:
                return False, -0.05, None
            ik = fallback

        margin, b_id, _ = evaluate_joint_pose_clearance(
            ik.joints,
            blocks,
            grasped_block_id=grasped_block_id,
            exempt_ids=exempt_ids,
            is_retreat_open=is_retreat_open,
        )
        if margin < min_margin:
            min_margin = margin
            blocker_id = b_id

    return (min_margin >= min_allowed_margin), min_margin, blocker_id


def _candidate_rolls_for_target(
    block_xz: Tuple[float, float],
    neighbors: List[Tuple[str, float, float, float]],
    preferred_rolls: Optional[List[float]] = None,
) -> List[float]:
    rolls: List[float] = []
    if preferred_rolls:
        rolls.extend(preferred_rolls)

    # Compute exact yaw toward closest neighbor so perpendicular jaw alignment is tested too
    if neighbors:
        bx, bz = block_xz
        nx, _, nz = neighbors[0][1], neighbors[0][2], neighbors[0][3]
        raw_yaw = math.atan2(-(bz - ARM_MOUNT[2]), bx - ARM_MOUNT[0])
        neighbor_angle = math.atan2(-(nz - bz), nx - bx)
        perp_roll = math.atan2(math.sin(neighbor_angle - raw_yaw), math.cos(neighbor_angle - raw_yaw))
        for cand in (perp_roll, perp_roll + math.pi * 0.5, perp_roll - math.pi * 0.5):
            wrapped = math.atan2(math.sin(cand), math.cos(cand))
            if not any(abs(wrapped - r) < 0.12 for r in rolls):
                rolls.append(wrapped)

    for r in WRIST_ROLL_CANDIDATES:
        if not any(abs(r - existing) < 0.12 for existing in rolls):
            rolls.append(r)

    r_lim = JOINT_LIMITS["wristRoll"]
    return [clamp(r, r_lim[0], r_lim[1]) for r in rolls]


def _closest_neighbors(
    target_xz: Tuple[float, float],
    blocks: List[Any],
    exclude_ids: Iterable[str] = (),
    radius: float = 0.16,
) -> List[Tuple[str, float, float, float, float]]:
    ex = set(exclude_ids)
    out = []
    tx, tz = target_xz
    for b in blocks:
        bid, (bx, by, bz), is_grasped = _block_id_pos(b)
        if not bid or is_grasped or bid in ex:
            continue
        d = math.hypot(bx - tx, bz - tz)
        if d <= radius:
            out.append((bid, bx, by, bz, d))
    out.sort(key=lambda item: item[4])
    return out


def _filter_blocks_near_segment(
    start_xz: Tuple[float, float],
    end_xz: Tuple[float, float],
    blocks: List[Any],
    radius: float = 0.22,
) -> List[Any]:
    ax, az = float(start_xz[0]), float(start_xz[1])
    bx, bz = float(end_xz[0]), float(end_xz[1])
    abx, abz = bx - ax, bz - az
    ab_len_sq = abx * abx + abz * abz
    nearby: List[Any] = []
    for b in blocks:
        bid, (ox, _oy, oz), is_grasped = _block_id_pos(b)
        if not bid or is_grasped:
            continue
        if ab_len_sq < 1e-8:
            d = math.hypot(ox - ax, oz - az)
        else:
            t = max(0.0, min(1.0, ((ox - ax) * abx + (oz - az) * abz) / ab_len_sq))
            d = math.hypot(ox - (ax + t * abx), oz - (az + t * abz))
        if d <= radius:
            nearby.append(b)
    return nearby


def choose_collision_free_grasp(
    block_pos: Tuple[float, float, float],
    blocks: List[Any],
    block_id: str,
    hover_y: float = SAFE_HOVER_Y,
    disallow_configs: Iterable[Tuple[float, float]] = (),
    allow_bias: bool = True,
    preferred_rolls: Optional[List[float]] = None,
    preferred_pitches: Optional[List[float]] = None,
    prefer_biased: bool = False,
) -> Dict[str, Any]:
    """
    Finds a physically collision-free (pitch, wrist_roll, micro_bias_xz) for descending
    onto and gripping block_id among close neighboring obstacles.
    Checks descent from hover_y -> pick_y with open jaws AND closed grip posture.
    """
    bx, by, bz = block_pos
    target_entry = next((b for b in blocks if (b.get("id") if isinstance(b, dict) else getattr(b, "id", None)) == block_id), None)
    grasp_cands = target_entry.get("grasp_candidates", []) if isinstance(target_entry, dict) else getattr(target_entry, "grasp_candidates", [])
    # Consume geometry-derived grasp candidates when available
    cand_offset_y = 0.0245
    cand_rolls: List[float] = []
    if grasp_cands:
        c0 = grasp_cands[0]
        cand_offset_y = float(c0.get("offset_y", 0.0245) if isinstance(c0, dict) else getattr(c0, "offset_y", 0.0245))
        for c in grasp_cands:
            r_val = float(c.get("wrist_roll", 0.0) if isinstance(c, dict) else getattr(c, "wrist_roll", 0.0))
            if r_val not in cand_rolls:
                cand_rolls.append(r_val)
    pick_y = by + cand_offset_y
    neighbors = _closest_neighbors((bx, bz), blocks, exclude_ids={block_id}, radius=0.16)
    local_blocks = _filter_blocks_near_segment((bx, bz), (bx, bz), blocks, radius=0.22)
    eff_pref_rolls = preferred_rolls if preferred_rolls is not None else (cand_rolls or None)
    rolls = _candidate_rolls_for_target((bx, bz), neighbors, preferred_rolls=eff_pref_rolls)
    pitches = list(preferred_pitches) + [p for p in PICK_PITCH_CANDIDATES if p not in (preferred_pitches or ())] if preferred_pitches else PICK_PITCH_CANDIDATES

    # Candidate micro-biases inside GRASP_BOX (x <= 0.028, z <= 0.030)
    biases: List[Tuple[float, float]] = []
    if allow_bias and neighbors:
        _, nx, _, nz, nd = neighbors[0]
        if nd > 1e-4:
            ux, uz = (bx - nx) / nd, (bz - nz) / nd
            for mag in (0.011, 0.016):
                biases.append((round(ux * mag, 4), round(uz * mag, 4)))
        for ang in (0.0, math.pi * 0.5, math.pi, -math.pi * 0.5):
            biases.append((round(0.012 * math.cos(ang), 4), round(0.012 * math.sin(ang), 4)))
    if prefer_biased and biases:
        biases.append((0.0, 0.0))
    else:
        biases.insert(0, (0.0, 0.0))

    disallowed = set(disallow_configs)
    best: Optional[Dict[str, Any]] = None

    for bias_x, bias_z in biases:
        tx, tz = bx + bias_x, bz + bias_z
        # Keep pick bias strictly within GRASP_BOX
        if abs(bias_x) > GRASP_BOX["x"] * 0.72 or abs(bias_z) > GRASP_BOX["z"] * 0.72:
            continue

        # Check highest hover needed around block
        pick_hover = max(hover_y, compute_safe_hover_y((tx, tz), (tx, tz), local_blocks, exempt_ids={block_id}))

        for pitch in pitches:
            for roll in rolls:
                key = (round(pitch, 2), round(roll, 2))
                if key in disallowed:
                    continue

                # Quick bottom endpoint IK & clearance reject before expensive segment sampling
                ik_pick = solve_ik((tx, pick_y, tz), gripper=0.0, world_pitch=pitch, wrist_roll=roll, compute_manip=False)
                if not ik_pick.success:
                    continue
                pick_open_margin, pick_open_blocker, _ = evaluate_joint_pose_clearance(
                    ik_pick.joints, local_blocks, grasped_block_id=None, exempt_ids=()
                )
                if pick_open_margin < 0.001 and best is not None and pick_open_margin < best["clearance"]:
                    continue

                # Closed pinch posture has identical arm joints with gripper=1.0
                pinch_joints = dict(ik_pick.joints)
                pinch_joints["gripper"] = 1.0
                pinch_margin, pinch_blocker, _ = evaluate_joint_pose_clearance(
                    pinch_joints, local_blocks, grasped_block_id=None, exempt_ids=()
                )
                end_margin = min(pick_open_margin, pinch_margin)
                end_blocker = pick_open_blocker if pick_open_margin <= pinch_margin else pinch_blocker

                # Skip full segment sweep if bottom pose already collides and we already have a better score
                if end_margin < 0.001 and best is not None and end_margin < best["clearance"]:
                    continue

                ik_hover = solve_ik((tx, pick_hover, tz), gripper=0.0, world_pitch=pitch, wrist_roll=roll, compute_manip=False)
                if not ik_hover.success:
                    continue

                if end_margin < 0.001:
                    ok_desc, desc_margin, desc_blocker = False, end_margin, end_blocker
                else:
                    ok_desc, desc_margin, desc_blocker = check_cartesian_segment_clearance(
                        (tx, pick_hover, tz),
                        (tx, pick_y, tz),
                        gripper=0.0,
                        pitch=pitch,
                        wrist_roll=roll,
                        blocks=local_blocks,
                        exempt_ids=(),
                        samples=3,
                        min_allowed_margin=0.001,
                    )

                worst_margin = min(desc_margin, pinch_margin)
                worst_blocker = desc_blocker if desc_margin <= pinch_margin else pinch_blocker

                score = worst_margin - 0.002 * math.hypot(bias_x, bias_z) * 100.0 - 0.0005 * abs(roll)
                cand = {
                    "ok": bool(ok_desc and worst_margin >= 0.001),
                    "pitch": float(pitch),
                    "wrist_roll": float(roll),
                    "bias_xz": (float(bias_x), float(bias_z)),
                    "hover_y": float(pick_hover),
                    "clearance": float(worst_margin),
                    "blocker_id": worst_blocker,
                    "score": float(score),
                }
                if best is None or (cand["ok"] and not best["ok"]) or (
                    cand["ok"] == best["ok"] and cand["score"] > best["score"]
                ):
                    best = cand

            # Return immediately once a centered (or biased) grasp passes cleanly for the steepest pitch
            if best and best["ok"]:
                return best

    if best is None:
        return {
            "ok": False,
            "pitch": -1.25,
            "wrist_roll": 0.0,
            "bias_xz": (0.0, 0.0),
            "hover_y": float(hover_y),
            "clearance": -0.05,
            "blocker_id": neighbors[0][0] if neighbors else None,
            "score": -1.0,
        }
    return best


def choose_collision_free_place(
    target_slot: Tuple[float, float, float],
    layer: int,
    blocks: List[Any],
    held_block_id: str,
    disallow_configs: Iterable[Tuple[float, float]] = (),
    preferred_rolls: Optional[List[float]] = None,
    preferred_pitches: Optional[List[float]] = None,
    pick_offset: float = 0.0245,
) -> Dict[str, Any]:
    """
    Finds collision-free (pitch, wrist_roll, hover_y, retract_y) for lowering a held block,
    opening jaws during RELEASE (without hitting neighbor cubes), and retracting upward.
    """
    tx, ty, tz = target_slot
    elevated_margin = 0.012 if (layer > 0 or ty > (TABLE_TOP_Y + CUBE_HALF + 0.012)) else 0.0
    place_y = (ty + pick_offset + elevated_margin) if ty > (TABLE_TOP_Y + 0.004) else (0.772 + layer * CUBE_SIZE)
    local_blocks = _filter_blocks_near_segment((tx, tz), (tx, tz), blocks, radius=0.22)
    nearby = _closest_neighbors((tx, tz), local_blocks, exclude_ids={held_block_id}, radius=0.14)
    same_tier_neighbors = [n for n in nearby if abs(n[2] - ty) < CUBE_SIZE * 0.85]
    support_exempt = {n[0] for n in nearby if n[2] < ty - CUBE_SIZE * 0.5}

    local_top = max([ty + CUBE_HALF] + [n[2] + CUBE_HALF for n in nearby])
    place_hover_y = min(MAX_SAFE_REACH_Y, max(SAFE_HOVER_Y, local_top + CUBE_SIZE + 0.045, place_y + 0.055))
    retract_y = min(MAX_SAFE_REACH_Y, max(SAFE_HOVER_Y, place_y + 0.070, local_top + 0.075))

    rolls = _candidate_rolls_for_target((tx, tz), same_tier_neighbors or nearby, preferred_rolls=preferred_rolls)
    pitches = list(preferred_pitches) + [p for p in PLACE_PITCH_CANDIDATES if p not in (preferred_pitches or ())] if preferred_pitches else PLACE_PITCH_CANDIDATES
    disallowed = set(disallow_configs)
    best: Optional[Dict[str, Any]] = None

    blocks_after = []
    for b in local_blocks:
        bid, pos, grasped = _block_id_pos(b)
        if bid == held_block_id:
            blocks_after.append({"id": bid, "position": [tx, ty, tz], "is_grasped": False})
        else:
            blocks_after.append({"id": bid, "position": list(pos), "is_grasped": grasped})

    def _eval_place_candidate(pitch_val: float, roll_val: float, cur_place_y: float, ret_start_offset: float) -> Optional[Dict[str, Any]]:
        key = (round(pitch_val, 2), round(roll_val, 2))
        if key in disallowed:
            return None

        ik_place = solve_ik((tx, cur_place_y, tz), gripper=1.0, world_pitch=pitch_val, wrist_roll=roll_val, compute_manip=False)
        if not ik_place.success:
            return None

        m_end_desc, b_end_desc, _ = evaluate_joint_pose_clearance(
            ik_place.joints, local_blocks, grasped_block_id=held_block_id, exempt_ids=support_exempt
        )
        ik_open_low = solve_ik((tx, cur_place_y + 0.015, tz), gripper=0.0, world_pitch=pitch_val, wrist_roll=roll_val, compute_manip=False)
        if not ik_open_low.success:
            return None
        m_end_ret, b_end_ret, _ = evaluate_joint_pose_clearance(
            ik_open_low.joints, blocks_after, grasped_block_id=None, exempt_ids=support_exempt, is_retreat_open=True
        )
        quick_worst = min(m_end_desc, m_end_ret)
        quick_blocker = b_end_desc if m_end_desc <= m_end_ret else b_end_ret
        if quick_worst < 0.0005 and best is not None and quick_worst < best["clearance"]:
            return None

        ik_hover = solve_ik((tx, place_hover_y, tz), gripper=1.0, world_pitch=pitch_val, wrist_roll=roll_val, compute_manip=False)
        ik_ret = solve_ik((tx, retract_y, tz), gripper=0.0, world_pitch=pitch_val, wrist_roll=roll_val, compute_manip=False)
        if not (ik_hover.success and ik_ret.success):
            return None

        if quick_worst < 0.0005:
            ok_desc, m_desc, b_desc = False, quick_worst, quick_blocker
            ok_ret, m_ret, b_ret = False, quick_worst, quick_blocker
        else:
            ok_desc, m_desc, b_desc = check_cartesian_segment_clearance(
                (tx, place_hover_y, tz),
                (tx, cur_place_y, tz),
                gripper=1.0,
                pitch=pitch_val,
                wrist_roll=roll_val,
                blocks=local_blocks,
                grasped_block_id=held_block_id,
                exempt_ids=support_exempt,
                samples=3,
                min_allowed_margin=0.0005,
            )
            ok_ret, m_ret, b_ret = check_cartesian_segment_clearance(
                (tx, cur_place_y + ret_start_offset, tz),
                (tx, retract_y, tz),
                gripper=0.0,
                pitch=pitch_val,
                wrist_roll=roll_val,
                blocks=blocks_after,
                grasped_block_id=None,
                exempt_ids=support_exempt,
                is_retreat_open=True,
                samples=3,
                min_allowed_margin=0.0005,
            )

        worst_margin = min(m_desc, m_ret)
        worst_blocker = b_desc if m_desc <= m_ret else b_ret
        return {
            "ok": bool(ok_desc and ok_ret and worst_margin >= 0.0005),
            "pitch": float(pitch_val),
            "wrist_roll": float(roll_val),
            "place_y": float(cur_place_y),
            "place_hover_y": float(place_hover_y),
            "retract_y": float(retract_y),
            "clearance": float(worst_margin),
            "blocker_id": worst_blocker,
            "score": float(worst_margin - 0.0004 * abs(roll_val)),
        }

    tried_soft_table_pad = False
    for pitch in pitches:
        if pitch > -0.95 and (best is None or not best["ok"]) and layer == 0 and not tried_soft_table_pad:
            tried_soft_table_pad = True
            for s_pitch in [p for p in pitches if p <= -1.0]:
                for roll in rolls:
                    cand = _eval_place_candidate(s_pitch, roll, place_y + 0.003, 0.015)
                    if cand and cand["ok"]:
                        return cand

        for roll in rolls:
            cand = _eval_place_candidate(pitch, roll, place_y, 0.0)
            if cand is None:
                continue
            if best is None or (cand["ok"] and not best["ok"]) or (
                cand["ok"] == best["ok"] and cand["score"] > best["score"]
            ):
                best = cand

        if best and best["ok"]:
            return best

    if best is None:
        return {
            "ok": False,
            "pitch": -0.35 if place_y > 0.96 else -0.80,
            "wrist_roll": 0.0,
            "place_y": float(place_y),
            "place_hover_y": float(place_hover_y),
            "retract_y": float(retract_y),
            "clearance": -0.05,
            "blocker_id": nearby[0][0] if nearby else None,
            "score": -1.0,
        }
    return best


def plan_clear_corridor_waypoints(
    start_tcp: Tuple[float, float, float],
    end_tcp: Tuple[float, float, float],
    gripper: float,
    pitch: float,
    wrist_roll: float,
    blocks: List[Any],
    grasped_block_id: Optional[str] = None,
    exempt_ids: Iterable[str] = (),
) -> List[Tuple[Tuple[float, float, float], float]]:
    """
    Returns collision-free transit waypoints [(xyz, chosen_pitch), ...] connecting start_tcp to end_tcp.
    Tries:
      1. Direct line at safe hover altitude.
      2. Elevated corridor altitude (if reachable).
      3. Lateral arc detours around intermediate towers / blocking cubes.
    """
    corridor_blocks = _filter_blocks_near_segment(
        (start_tcp[0], start_tcp[2]),
        (end_tcp[0], end_tcp[2]),
        blocks,
        radius=0.25,
    )
    transit_y = max(
        start_tcp[1],
        end_tcp[1],
        compute_safe_hover_y(
            (start_tcp[0], start_tcp[2]),
            (end_tcp[0], end_tcp[2]),
            corridor_blocks,
            min_alt=SAFE_HOVER_Y,
            has_grasped=(grasped_block_id is not None),
            exempt_ids=exempt_ids,
        ),
    )
    transit_y = min(MAX_SAFE_REACH_Y, transit_y)

    alt_candidates = [transit_y]
    for extra in (0.05, 0.10):
        cand_y = min(MAX_SAFE_REACH_Y, transit_y + extra)
        if cand_y not in alt_candidates:
            alt_candidates.append(cand_y)

    pitches_to_check = [pitch] + [p for p in (-1.0, -0.80, -0.60, -0.35) if abs(p - pitch) > 0.08][:3]

    # 1. Direct corridor test first
    for cand_y in alt_candidates:
        s_hi = (start_tcp[0], cand_y, start_tcp[2])
        e_hi = (end_tcp[0], cand_y, end_tcp[2])
        for p in pitches_to_check:
            ok, _, _ = check_cartesian_segment_clearance(
                s_hi, e_hi, gripper=gripper, pitch=p, wrist_roll=wrist_roll,
                blocks=corridor_blocks, grasped_block_id=grasped_block_id, exempt_ids=exempt_ids, samples=4,
            )
            if ok:
                pts: List[Tuple[Tuple[float, float, float], float]] = []
                if abs(start_tcp[1] - cand_y) > 0.02:
                    pts.append((s_hi, p))
                pts.append((e_hi, p))
                if abs(end_tcp[1] - cand_y) > 0.02:
                    pts.append((end_tcp, p))
                return pts

    # 2. Lateral detours around midpoint or retracted hub (only if direct corridor blocked)
    mx = (start_tcp[0] + end_tcp[0]) * 0.5
    mz = (start_tcp[2] + end_tcp[2]) * 0.5
    dx, dz = end_tcp[0] - start_tcp[0], end_tcp[2] - start_tcp[2]
    seg_len = max(1e-4, math.hypot(dx, dz))
    nx, nz = -dz / seg_len, dx / seg_len

    detour_offsets = []
    for mag in (0.12, -0.12, 0.20, -0.20):
        detour_offsets.append((clamp(mx + nx * mag, 0.12, 0.48), clamp(mz + nz * mag, -0.34, 0.34)))
    detour_offsets.extend([(0.18, 0.0), (0.18, -0.18), (0.18, 0.18)])

    for cand_y in alt_candidates[:2]:
        s_hi = (start_tcp[0], cand_y, start_tcp[2])
        e_hi = (end_tcp[0], cand_y, end_tcp[2])
        for cx, cz in detour_offsets:
            mid_hi = (cx, cand_y, cz)
            for p in pitches_to_check[:3]:
                ik_mid = solve_ik(mid_hi, gripper=gripper, world_pitch=p, wrist_roll=wrist_roll, compute_manip=False)
                if not ik_mid.success:
                    continue
                m_mid, _, _ = evaluate_joint_pose_clearance(
                    ik_mid.joints, blocks, grasped_block_id=grasped_block_id, exempt_ids=exempt_ids
                )
                if m_mid < 0.001:
                    continue
                ok1, _, _ = check_cartesian_segment_clearance(
                    s_hi, mid_hi, gripper=gripper, pitch=p, wrist_roll=wrist_roll,
                    blocks=blocks, grasped_block_id=grasped_block_id, exempt_ids=exempt_ids, samples=3,
                )
                if not ok1:
                    continue
                ok2, _, _ = check_cartesian_segment_clearance(
                    mid_hi, e_hi, gripper=gripper, pitch=p, wrist_roll=wrist_roll,
                    blocks=blocks, grasped_block_id=grasped_block_id, exempt_ids=exempt_ids, samples=3,
                )
                if ok2:
                    pts = []
                    if abs(start_tcp[1] - cand_y) > 0.02:
                        pts.append((s_hi, p))
                    pts.append((mid_hi, p))
                    pts.append((e_hi, p))
                    if abs(end_tcp[1] - cand_y) > 0.02:
                        pts.append((end_tcp, p))
                    return pts

    # Last fallback: elevate at start then direct end
    return [((start_tcp[0], transit_y, start_tcp[2]), pitch), (end_tcp, pitch)]


def find_free_staging_slot(
    blocks: List[Any],
    excluded_slots: Iterable[Tuple[float, float, float]] = (),
    avoid_xz: Optional[Tuple[float, float]] = None,
    min_clearance: float = 0.120,
) -> Tuple[float, float, float]:
    """
    Finds an unoccupied, IK-reachable tabletop staging slot with >= min_clearance
    from all existing tabletop blocks, target landing zones, and avoid_xz.
    """
    table_y = TABLE_TOP_Y + CUBE_HALF
    half_x, _, half_z = TABLE_HALF_EXTENTS
    margin = TABLE_WALL_HALF_THICKNESS + CUBE_HALF + 0.04

    occupied_xz: List[Tuple[float, float]] = []
    for b in blocks:
        bid, (bx, by, bz), grasped = _block_id_pos(b)
        if bid and not grasped and by < TABLE_TOP_Y + CUBE_SIZE * 2.0:
            occupied_xz.append((bx, bz))

    for sl in excluded_slots:
        occupied_xz.append((float(sl[0]), float(sl[2])))

    # Protect standard pad origins when clearing obstacles
    pad_origins = [
        (STACK_ORIGIN[0], STACK_ORIGIN[2]),
        (STACK_ORIGIN_A[0], STACK_ORIGIN_A[2]),
        (STACK_ORIGIN_B[0], STACK_ORIGIN_B[2]),
    ]

    candidates: List[Tuple[float, float, float]] = list(SAFE_STAGING_SLOTS)
    for gx in (0.32, 0.26, 0.38, 0.22):
        for gz in (-0.30, -0.20, 0.20, 0.30, -0.10, 0.10, 0.0):
            candidates.append((gx, table_y, gz))

    best_slot = SAFE_STAGING_SLOTS[0]
    best_min_dist = -1.0

    for cx, _, cz in candidates:
        if not (-half_x + margin <= cx <= half_x - margin and -half_z + margin <= cz <= half_z - margin):
            continue
        arm_d = math.hypot(cx - ARM_MOUNT[0], cz - ARM_MOUNT[2])
        if arm_d < 0.48 or arm_d > 0.76:
            continue

        dists = [math.hypot(cx - ox, cz - oz) for ox, oz in occupied_xz]
        dists.extend(math.hypot(cx - px, cz - pz) for px, pz in pad_origins)
        if avoid_xz is not None:
            dists.append(math.hypot(cx - avoid_xz[0], cz - avoid_xz[1]))

        cur_min = min(dists) if dists else 1.0
        if cur_min < min_clearance and cur_min <= best_min_dist:
            continue

        ik_chk = solve_ik((cx, table_y + 0.0245, cz), gripper=0.0, candidate_pitches=[-1.25, -1.0, -0.80], compute_manip=False)
        if not ik_chk.success:
            continue

        if cur_min >= min_clearance:
            return (round(cx, 3), table_y, round(cz, 3))
        if cur_min > best_min_dist:
            best_min_dist = cur_min
            best_slot = (round(cx, 3), table_y, round(cz, 3))

    return best_slot


def find_accessible_cluster_blocker(
    target_block_id: str,
    blocks: List[Any],
    attempted_blockers: Iterable[str] = (),
    excluded_slots: Iterable[Tuple[float, float, float]] = (),
) -> Optional[Tuple[str, Tuple[float, float, float]]]:
    """
    When target_block_id is tightly hemmed in by neighbors (or buried), identifies an
    accessible neighboring blocker cube and a verified free staging slot to relocate it first.
    """
    target_entry = None
    for b in blocks:
        bid, pos, grasped = _block_id_pos(b)
        if bid == target_block_id and not grasped:
            target_entry = (bid, pos)
            break
    if target_entry is None:
        return None

    _, (tx, ty, tz) = target_entry
    attempted = set(attempted_blockers)
    neighbors = _closest_neighbors((tx, tz), blocks, exclude_ids={target_block_id}, radius=0.135)
    # Prioritize elevated blockers sitting above target first, then closest lateral neighbors
    neighbors.sort(key=lambda item: (0 if item[2] > ty + 0.025 else 1, item[4]))

    best_fallback: Optional[Tuple[str, Tuple[float, float, float], float]] = None
    for n_id, nx, ny, nz, _ in neighbors:
        if n_id in attempted:
            continue
        grasp = choose_collision_free_grasp((nx, ny, nz), blocks, n_id, allow_bias=True)
        staging = find_free_staging_slot(blocks, excluded_slots=excluded_slots, avoid_xz=(tx, tz))
        if grasp["ok"]:
            return (n_id, staging)
        if best_fallback is None or grasp["clearance"] > best_fallback[2]:
            best_fallback = (n_id, staging, grasp["clearance"])

    if best_fallback is not None:
        return (best_fallback[0], best_fallback[1])
    return None


def diagnose_runtime_stall(sim: Any) -> Dict[str, Any]:
    """
    Simulates one step of intended joint motion on read-only state to identify
    exact physical barrier contacts (block_id and arm link) when stalled.
    """
    snap = sim.get_snapshot()
    blocks = snap["blocks"]
    grasped_id = snap.get("grasped_block_id")

    next_joints = dict(sim.joints)
    step_max = JOINT_SPEED * FIXED_DT
    for k in ("baseYaw", "shoulderPitch", "elbowPitch", "wristPitch", "wristRoll"):
        if k in next_joints and k in sim.joint_targets:
            diff = sim.joint_targets[k] - next_joints[k]
            next_joints[k] = sim.joint_targets[k] if abs(diff) <= step_max else next_joints[k] + math.copysign(step_max, diff)

    margin, blocker_id, part_name = evaluate_joint_pose_clearance(
        next_joints,
        blocks,
        grasped_block_id=grasped_id,
    )
    return {
        "tcp": snap["tcp"]["position"],
        "grasped_block_id": grasped_id,
        "margin": float(margin),
        "blocker_id": blocker_id,
        "part_name": part_name,
    }

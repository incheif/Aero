"""
Image-based object detector for tabletop workspace.
Segments tabletop blocks directly from raw CameraObservation (RGB image).
Operates strictly as a sensor boundary without access to hidden physics state.
"""

import math
from collections import deque
from typing import List, Tuple, Optional, Dict
import numpy as np
from PIL import Image

from .models import ObjectDetection
from simulation.sensor_interfaces import CameraObservation, RobotStateObservation
from simulation.constants import TABLE_TOP_Y, TABLE_HALF_EXTENTS, ARM_MOUNT, DEFAULT_JOINTS
from simulation.kinematics import forward_kinematics


_COLOR_CODES = {
    1: "red",
    2: "orange",
    3: "yellow",
    4: "green",
    5: "blue",
    6: "purple",
}


def rgb_to_hsv(r: int, g: int, b: int) -> Tuple[float, float, float]:
    """Convert RGB [0..255] to HSV (H in [0..360), S in [0..1], V in [0..1])."""
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    c_max = max(rf, gf, bf)
    c_min = min(rf, gf, bf)
    delta = c_max - c_min

    # Hue
    if delta == 0.0:
        h = 0.0
    elif c_max == rf:
        h = (60.0 * ((gf - bf) / delta)) % 360.0
    elif c_max == gf:
        h = (60.0 * ((bf - rf) / delta) + 120.0) % 360.0
    else:
        h = (60.0 * ((rf - gf) / delta) + 240.0) % 360.0

    # Saturation
    s = 0.0 if c_max == 0.0 else delta / c_max

    # Value
    v = c_max
    return h, s, v


def classify_block_color(r: int, g: int, b: int) -> Optional[str]:
    """
    Classifies a single RGB pixel into one of the canonical block colors.
    Returns None if background or table.
    """
    h, s, v = rgb_to_hsv(r, g, b)

    # Discard table and background (low saturation or very low value)
    if s < 0.35 or v < 0.30:
        return None

    # Distinguish primary and secondary blocks
    if h >= 345.0 or h < 14.0:
        return "red"
    elif 14.0 <= h < 38.0:
        return "orange"
    elif 38.0 <= h < 70.0:
        return "yellow"
    elif 70.0 <= h < 165.0:
        return "green"
    elif 190.0 <= h < 255.0:
        return "blue"
    elif 260.0 <= h < 320.0:
        return "purple"

    return None


def classify_rgb_name(r: int, g: int, b: int) -> Optional[str]:
    """Classify an RGB triplet into a color name including neutral/natural tones."""
    c = classify_block_color(r, g, b)
    if c is not None:
        return c
    h, s, v = rgb_to_hsv(r, g, b)
    if v < 0.22:
        return "black"
    if s < 0.18:
        return "white" if v > 0.72 else "gray"
    if 14.0 <= h < 48.0 and v < 0.68:
        return "brown"
    return "tan" if v >= 0.65 else "gray"


class BlockColorDetector:
    """
    Segmenter and detector for tabletop colored blocks.
    Takes only CameraObservation and returns detected objects with 2D bounds and centroids.
    """
    def __init__(self, min_cluster_pixels: int = 4, use_rgbd: bool = True):
        self.min_cluster_pixels = min_cluster_pixels
        self.use_rgbd = use_rgbd
        self._rgbd_detector: Optional["RGBDObjectDetector"] = None

    def detect(
        self,
        observation: CameraObservation,
        robot_state: Optional[RobotStateObservation] = None,
    ) -> List[ObjectDetection]:
        """
        Process camera observation. Uses calibrated 3D RGB-D instance segmentation
        for perspective/MuJoCo observations, and fast HSV clustering for legacy
        orthographic analytical observations.
        """
        if (
            self.use_rgbd
            and observation.depth is not None
            and observation.calibration.model_type == "perspective"
        ):
            if self._rgbd_detector is None:
                self._rgbd_detector = RGBDObjectDetector(min_cluster_pixels=max(8, self.min_cluster_pixels))
            return self._rgbd_detector.detect(observation, robot_state=robot_state)
        rgb_arr = np.asarray(observation.rgb, dtype=np.uint8)
        height, width = rgb_arr.shape[0], rgb_arr.shape[1]

        # Vectorized RGB -> HSV over whole frame
        rf = rgb_arr[:, :, 0].astype(np.float32) * (1.0 / 255.0)
        gf = rgb_arr[:, :, 1].astype(np.float32) * (1.0 / 255.0)
        bf = rgb_arr[:, :, 2].astype(np.float32) * (1.0 / 255.0)

        c_max = np.maximum(np.maximum(rf, gf), bf)
        c_min = np.minimum(np.minimum(rf, gf), bf)
        delta = c_max - c_min

        s = np.where(c_max > 0.0, delta / np.maximum(c_max, 1e-6), 0.0)
        active = (s >= 0.35) & (c_max >= 0.30) & (delta > 0.0)
        if not np.any(active):
            return []

        h = np.zeros_like(c_max)
        safe_delta = np.where(delta > 0.0, delta, 1.0)
        mask_r = active & (c_max == rf)
        mask_g = active & (~mask_r) & (c_max == gf)
        mask_b = active & (~mask_r) & (~mask_g)
        h[mask_r] = (60.0 * ((gf[mask_r] - bf[mask_r]) / safe_delta[mask_r])) % 360.0
        h[mask_g] = (60.0 * ((bf[mask_g] - rf[mask_g]) / safe_delta[mask_g]) + 120.0) % 360.0
        h[mask_b] = (60.0 * ((rf[mask_b] - gf[mask_b]) / safe_delta[mask_b]) + 240.0) % 360.0

        label_grid = np.zeros((height, width), dtype=np.uint8)
        label_grid[active & ((h >= 345.0) | (h < 14.0))] = 1
        label_grid[active & (h >= 14.0) & (h < 38.0)] = 2
        label_grid[active & (h >= 38.0) & (h < 70.0)] = 3
        label_grid[active & (h >= 70.0) & (h < 165.0)] = 4
        label_grid[active & (h >= 190.0) & (h < 255.0)] = 5
        label_grid[active & (h >= 260.0) & (h < 320.0)] = 6

        active_ys, active_xs = np.nonzero(label_grid)
        if active_ys.size == 0:
            return []

        # Connected-component BFS over sparse colored pixels only
        labels_list = label_grid.tolist()
        visited = [[False] * width for _ in range(height)]
        detections: List[ObjectDetection] = []
        neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1))

        for y_val, x_val in zip(active_ys.tolist(), active_xs.tolist()):
            if visited[y_val][x_val]:
                continue
            code = labels_list[y_val][x_val]
            visited[y_val][x_val] = True
            q = deque([(x_val, y_val)])
            cluster_xs: List[int] = []
            cluster_ys: List[int] = []

            while q:
                cx, cy = q.popleft()
                cluster_xs.append(cx)
                cluster_ys.append(cy)
                for dx, dy in neighbors:
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < width and 0 <= ny < height:
                        if not visited[ny][nx] and labels_list[ny][nx] == code:
                            visited[ny][nx] = True
                            q.append((nx, ny))

            area = len(cluster_xs)
            if area >= self.min_cluster_pixels:
                xs_arr = np.asarray(cluster_xs, dtype=np.intp)
                ys_arr = np.asarray(cluster_ys, dtype=np.intp)
                u_min, u_max = int(xs_arr.min()), int(xs_arr.max())
                v_min, v_max = int(ys_arr.min()), int(ys_arr.max())
                centroid_u = float(xs_arr.mean())
                centroid_v = float(ys_arr.mean())

                pix = rgb_arr[ys_arr, xs_arr]
                r_avg = int(pix[:, 0].mean())
                g_avg = int(pix[:, 1].mean())
                b_avg = int(pix[:, 2].mean())

                # Estimate 2D orientation (PCA) & shape class from pixel cluster geometry
                dx_c = xs_arr.astype(np.float64) - centroid_u
                dy_c = ys_arr.astype(np.float64) - centroid_v
                yaw_rad = 0.0
                major_px = float(max(1, u_max - u_min + 1))
                minor_px = float(max(1, v_max - v_min + 1))
                if area >= 6:
                    cov_xx = float(np.mean(dx_c * dx_c))
                    cov_yy = float(np.mean(dy_c * dy_c))
                    cov_xy = float(np.mean(dx_c * dy_c))
                    yaw_rad = 0.5 * float(np.arctan2(2.0 * cov_xy, cov_xx - cov_yy))
                    cos_a = float(np.cos(yaw_rad))
                    sin_a = float(np.sin(yaw_rad))
                    proj_u = dx_c * cos_a + dy_c * sin_a
                    proj_v = -dx_c * sin_a + dy_c * cos_a
                    span_u = float(proj_u.max() - proj_u.min() + 1.0)
                    span_v = float(proj_v.max() - proj_v.min() + 1.0)
                    major_px = max(span_u, span_v)
                    minor_px = min(span_u, span_v)

                aspect = major_px / max(1.0, minor_px)
                fill_ratio = float(area) / max(1.0, major_px * minor_px)
                if aspect >= 1.28:
                    est_shape = "cuboid"
                elif fill_ratio < 0.84:
                    est_shape = "cylinder"
                else:
                    est_shape = "cube"

                half_y = yaw_rad * 0.5
                ori_quat = (0.0, float(np.sin(half_y)), 0.0, float(np.cos(half_y)))
                base_conf = 0.90 if (area >= 16 and fill_ratio >= 0.65) else 0.74
                conf = min(0.99, base_conf + min(0.08, (area / 100.0) * 0.08))
                detections.append(
                    ObjectDetection(
                        class_name="block",
                        color_name=_COLOR_CODES[code],
                        color_rgb=(r_avg, g_avg, b_avg),
                        bbox_xyxy=(u_min, v_min, u_max, v_max),
                        centroid_uv=(centroid_u, centroid_v),
                        pixel_area=area,
                        estimated_shape=est_shape,
                        yaw_rad=float(yaw_rad),
                        orientation_quat=ori_quat,
                        extent_px=(float(major_px), float(minor_px)),
                        confidence=float(conf),
                        semantic_label=est_shape,
                        category_confidence=float(conf * 0.92),
                        geometry_confidence=float(conf * 0.90),
                        instance_id=len(detections) + 1,
                        mask_area_px=area,
                        timestamp=observation.timestamp,
                    )
                )

        return detections

    def detect_multiview(
        self,
        overhead_obs: CameraObservation,
        wrist_obs: Optional[CameraObservation] = None,
        robot_state: Optional[RobotStateObservation] = None,
    ) -> List[ObjectDetection]:
        """
        Fuse overhead and wrist-mounted RGB-D detections in robot_base_frame.
        Wrist-camera observations refine uncertain/occluded detections when nearby.
        """
        oh_dets = self.detect(overhead_obs, robot_state=robot_state)
        if wrist_obs is None or wrist_obs.depth is None:
            return oh_dets
        wr_dets = self.detect(wrist_obs, robot_state=robot_state)
        if not wr_dets:
            return oh_dets

        fused = list(oh_dets)
        for wd in wr_dets:
            if wd.position_base is None:
                continue
            matched = None
            best_d = 0.055
            for od in fused:
                if od.position_base is None:
                    continue
                d = math.hypot(od.position_base[0] - wd.position_base[0], od.position_base[2] - wd.position_base[2])
                if d < best_d:
                    best_d = d
                    matched = od
            if matched is None:
                wd.instance_id = len(fused) + 1
                fused.append(wd)
            elif matched.semantic_label == "unknown" and wd.semantic_label != "unknown":
                matched.semantic_label = wd.semantic_label
                matched.class_name = wd.class_name
                matched.category_confidence = wd.category_confidence
                matched.confidence = max(matched.confidence, wd.confidence)
        return fused


class RGBDObjectDetector:
    """
    Calibrated RGB-D instance segmenter, shape classifier, and metric 3D estimator.
    Segments objects by 3D height above the table plane + 3D spatial/color continuity,
    enabling instance separation even when objects share identical colors.
    Never reads simulator object IDs, geometry labels, or ground-truth positions.
    """

    def __init__(
        self,
        min_cluster_pixels: int = 8,
        height_threshold_m: float = 0.005,
        depth_jump_m: float = 0.025,
        color_jump: float = 65.0,
        table_top_y: float = TABLE_TOP_Y,
        classifier_mode: str = "heuristic",
    ):
        self.min_cluster_pixels = min_cluster_pixels
        self.height_threshold_m = height_threshold_m
        self.depth_jump_m = depth_jump_m
        self.color_jump = color_jump
        self.table_top_y = table_top_y
        self.classifier_mode = classifier_mode
        self._learned_classifier = None

    def detect(
        self,
        observation: CameraObservation,
        robot_state: Optional[RobotStateObservation] = None,
    ) -> List[ObjectDetection]:
        if observation.depth is None:
            return []

        rgb_arr = np.asarray(observation.rgb, dtype=np.uint8)
        depth_arr = np.asarray(observation.depth, dtype=np.float32)
        calib = observation.calibration
        height, width = depth_arr.shape[:2]

        pts_base = calib.deproject_depth_image(depth_arr)
        xs_3d = pts_base[:, :, 0]
        ys_3d = pts_base[:, :, 1]
        zs_3d = pts_base[:, :, 2]

        # Foreground mask: points resting on/above tabletop within workspace bounds,
        # excluding table perimeter walls and robot pedestal mount.
        max_x = TABLE_HALF_EXTENTS[0] - 0.035
        max_z = TABLE_HALF_EXTENTS[2] - 0.035
        dist_mount = np.hypot(xs_3d - ARM_MOUNT[0], zs_3d - ARM_MOUNT[2])

        fg_mask = (
            (depth_arr > calib.near)
            & (depth_arr < calib.far)
            & (ys_3d > self.table_top_y + self.height_threshold_m)
            & (ys_3d < self.table_top_y + 0.25)
            & (np.abs(xs_3d) <= max_x)
            & (np.abs(zs_3d) <= max_z)
            & (dist_mount > 0.11)
        )

        # Exclude robot arm & gripper links using robot's own joint telemetry (FK)
        if robot_state is not None and len(robot_state.joint_positions) >= 5:
            j_dict = {
                "baseYaw": float(robot_state.joint_positions[0]),
                "shoulderPitch": float(robot_state.joint_positions[1]),
                "elbowPitch": float(robot_state.joint_positions[2]),
                "wristPitch": float(robot_state.joint_positions[3]),
                "wristRoll": float(robot_state.joint_positions[4]),
                "gripper": float(robot_state.gripper_position),
            }
        else:
            j_dict = dict(DEFAULT_JOINTS)

        fk = forward_kinematics(j_dict)
        tcp_p = fk["tcp"]["position"]
        palm_p = fk["palm"]["position"]
        wrist_p = fk["wrist"]["position"]
        elbow_p = fk["elbow"]["position"]
        # Mask out pixels near elevated arm links/gripper (only when above table surface)
        forearm_p = fk["forearm"]["position"]
        for link_p, rad_m, min_h in (
            (tcp_p, 0.085, 0.032),
            (palm_p, 0.075, 0.032),
            (wrist_p, 0.065, 0.035),
            (forearm_p, 0.070, 0.035),
            (elbow_p, 0.075, 0.035),
        ):
            d_link = np.hypot(xs_3d - link_p[0], zs_3d - link_p[2])
            fg_mask &= ~((d_link < rad_m) & (ys_3d > self.table_top_y + min_h))

        fg_ys, fg_xs = np.nonzero(fg_mask)
        if fg_ys.size == 0:
            return []

        # Connected-component segmentation using 3D spatial continuity + RGB similarity
        visited = np.zeros((height, width), dtype=bool)
        fg_grid = fg_mask
        rgb_f = rgb_arr.astype(np.float32)
        neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1))
        detections: List[ObjectDetection] = []
        inst_counter = 0

        for sy, sx in zip(fg_ys.tolist(), fg_xs.tolist()):
            if visited[sy, sx]:
                continue
            visited[sy, sx] = True
            q = deque([(sx, sy)])
            c_xs: List[int] = []
            c_ys: List[int] = []

            while q:
                cx, cy = q.popleft()
                c_xs.append(cx)
                c_ys.append(cy)
                p0 = pts_base[cy, cx]
                c0 = rgb_f[cy, cx]
                for dx, dy in neighbors:
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < width and 0 <= ny < height and fg_grid[ny, nx] and not visited[ny, nx]:
                        p1 = pts_base[ny, nx]
                        dist_3d = float(np.linalg.norm(p1 - p0))
                        if dist_3d > self.depth_jump_m:
                            continue
                        # Split adjacent touching objects by chromaticity only across gaps/seams,
                        # preserving multi-colored textures on continuous object surfaces.
                        if dist_3d > 0.012 and abs(float(p1[1] - p0[1])) < 0.008:
                            s0 = max(1.0, float(c0.sum()))
                            s1 = max(1.0, float(rgb_f[ny, nx].sum()))
                            chrom_diff = float(np.linalg.norm((rgb_f[ny, nx] / s1) - (c0 / s0)))
                            if chrom_diff > 0.32:
                                continue
                        visited[ny, nx] = True
                        q.append((nx, ny))

            area = len(c_xs)
            if area < self.min_cluster_pixels:
                continue

            xs_idx = np.asarray(c_xs, dtype=np.intp)
            ys_idx = np.asarray(c_ys, dtype=np.intp)
            pts = pts_base[ys_idx, xs_idx]

            # Filter out floating robot arm links (near arm mount / centerline and high above table)
            min_y = float(np.percentile(pts[:, 1], 5))
            max_y = float(np.percentile(pts[:, 1], 97))
            cx_m = float(np.mean(pts[:, 0]))
            cz_m = float(np.mean(pts[:, 2]))
            if cx_m < 0.12 and abs(cz_m) < 0.12 and min_y > self.table_top_y + 0.045:
                continue
            if min_y > self.table_top_y + 0.125 and abs(cz_m) < 0.10:
                continue

            u_min, u_max = int(xs_idx.min()), int(xs_idx.max())
            v_min, v_max = int(ys_idx.min()), int(ys_idx.max())
            centroid_u = float(xs_idx.mean())
            centroid_v = float(ys_idx.mean())

            # Use top-surface points for accurate footprint, PCA orientation, and color
            dy_m = float(max(0.012, min(0.22, max_y - self.table_top_y)))
            top_thresh = max(self.table_top_y + 0.004, max_y - max(0.012, 0.30 * dy_m))
            top_mask = pts[:, 1] >= top_thresh
            top_pts = pts[top_mask] if np.sum(top_mask) >= 6 else pts
            top_xs = xs_idx[top_mask] if np.sum(top_mask) >= 6 else xs_idx
            top_ys = ys_idx[top_mask] if np.sum(top_mask) >= 6 else ys_idx

            cx_m = float(np.mean(top_pts[:, 0]))
            cz_m = float(np.mean(top_pts[:, 2]))
            pix = rgb_arr[top_ys, top_xs]
            r_avg = int(np.median(pix[:, 0]))
            g_avg = int(np.median(pix[:, 1]))
            b_avg = int(np.median(pix[:, 2]))
            color_name = classify_rgb_name(r_avg, g_avg, b_avg)

            # Estimate metric dimensions & orientation via 2D PCA in XZ plane
            dx_pts = top_pts[:, 0] - cx_m
            dz_pts = top_pts[:, 2] - cz_m
            yaw_rad = 0.0
            if len(top_pts) >= 6:
                cov_xx = float(np.mean(dx_pts * dx_pts))
                cov_zz = float(np.mean(dz_pts * dz_pts))
                cov_xz = float(np.mean(dx_pts * dz_pts))
                yaw_rad = 0.5 * float(np.arctan2(2.0 * cov_xz, cov_xx - cov_zz))
            cos_a = math.cos(yaw_rad)
            sin_a = math.sin(yaw_rad)
            proj_1 = dx_pts * cos_a + dz_pts * sin_a
            proj_2 = -dx_pts * sin_a + dz_pts * cos_a

            # Pixel size compensation at object depth
            mean_d = float(np.median(depth_arr[top_ys, top_xs]))
            px_m = (mean_d / float(calib.fx)) if (calib.fx and calib.fx > 0) else 0.006
            dx_m = float(max(0.014, (np.percentile(proj_1, 98) - np.percentile(proj_1, 2)) + px_m))
            dz_m = float(max(0.014, (np.percentile(proj_2, 98) - np.percentile(proj_2, 2)) + px_m))
            center_y = self.table_top_y + dy_m * 0.5

            # Shape & semantic classification from 3D geometry
            min_span = min(dx_m, dz_m)
            max_span = max(dx_m, dz_m)
            aspect = max_span / max(1e-4, min_span)
            area_m2 = float(len(top_pts)) * (px_m * px_m)
            rect_area = max(1e-6, dx_m * dz_m)
            fill_ratio = area_m2 / rect_area

            # Top surface profile (dome vs flat vs hollow)
            top_95 = float(np.percentile(top_pts[:, 1], 95))
            top_mean = float(np.mean(top_pts[:, 1]))
            top_drop = (top_95 - top_mean) / max(1e-4, dy_m)

            # Center vs outer rim height for hollow containers (mug/bowl/tray)
            r_xz = np.hypot(dx_pts, dz_pts)
            inner_mask = r_xz < (0.35 * max_span)
            outer_mask = r_xz > (0.60 * 0.5 * max_span)
            rim_dip = 0.0
            if np.any(inner_mask) and np.any(outer_mask):
                rim_dip = float(np.mean(top_pts[outer_mask, 1]) - np.mean(top_pts[inner_mask, 1]))

            if aspect >= 1.32:
                est_shape = "cuboid"
            elif fill_ratio < 0.90 and rim_dip <= 0.002 and top_drop > 0.14:
                est_shape = "sphere"
            elif fill_ratio < 0.90 and dy_m < 0.030:
                est_shape = "disk"
            elif fill_ratio < 0.90:
                est_shape = "cylinder"
            elif top_drop > 0.17:
                est_shape = "pyramid"
            else:
                est_shape = "cube"

            # Heuristic geometry semantic label (baseline)
            if min_span <= 0.034 and aspect >= 2.0 and dy_m <= 0.042:
                sem_label = "marker"
            elif max_span >= 0.135 and min_span >= 0.085 and dy_m <= 0.045:
                sem_label = "tray"
            elif rim_dip > 0.003 and max_span >= 0.095 and aspect < 1.35:
                sem_label = "bowl"
            elif rim_dip > 0.002 and 0.055 <= max_span < 0.105 and dy_m >= 0.058:
                sem_label = "mug"
            elif (est_shape == "cylinder" or (aspect < 1.25 and dy_m >= 0.082)) and 0.048 <= max_span <= 0.085 and dy_m >= 0.065:
                sem_label = "can"
            elif est_shape == "cuboid" and 0.012 <= dy_m <= 0.032 and 0.055 <= min_span <= 0.095 and 0.088 <= max_span <= 0.138:
                sem_label = "sponge"
            elif dy_m >= 0.115 and max_span <= 0.095:
                sem_label = "bottle"
            elif est_shape == "cuboid" and dy_m >= 0.032:
                sem_label = "box"
            else:
                sem_label = est_shape

            half_y = yaw_rad * 0.5
            ori_quat = (0.0, float(math.sin(half_y)), 0.0, float(math.cos(half_y)))
            geom_conf = min(0.98, 0.72 + min(0.26, area / 220.0))
            cat_conf = min(0.96, 0.74 + (0.16 if area >= 25 else 0.05))

            if self.classifier_mode in ("learned", "hybrid"):
                if self._learned_classifier is None:
                    from .semantic_classifier import SyntheticRGBDClassifier
                    self._learned_classifier = SyntheticRGBDClassifier()
                _, hsv_s, hsv_v = rgb_to_hsv(r_avg, g_avg, b_avg)
                l_label, l_conf, is_uncertain = self._learned_classifier.predict(
                    min_span, max_span, dy_m, aspect, fill_ratio, top_drop, rim_dip, hsv_s, hsv_v
                )
                if self.classifier_mode == "learned":
                    sem_label = l_label
                    cat_conf = l_conf
                elif is_uncertain and area < 18:
                    sem_label = "unknown"
                    cat_conf = min(cat_conf, l_conf)

            # Explicit uncertainty representation for low-support / ambiguous fragments
            if area < 14 or geom_conf < 0.65 or cat_conf < 0.55:
                sem_label = "unknown"
                cat_conf = min(cat_conf, 0.48)

            conf = 0.5 * (geom_conf + cat_conf)
            inst_counter += 1

            detections.append(
                ObjectDetection(
                    class_name=sem_label if sem_label not in ("cube", "cuboid", "cylinder", "disk", "sphere", "pyramid") else "block",
                    color_name=color_name,
                    color_rgb=(r_avg, g_avg, b_avg),
                    bbox_xyxy=(u_min, v_min, u_max, v_max),
                    centroid_uv=(centroid_u, centroid_v),
                    pixel_area=area,
                    position_camera=None,
                    position_base=(cx_m, center_y, cz_m),
                    dimensions=(dx_m, dy_m, dz_m),
                    estimated_shape=est_shape,
                    yaw_rad=float(yaw_rad),
                    orientation_quat=ori_quat,
                    extent_px=(float(u_max - u_min + 1), float(v_max - v_min + 1)),
                    confidence=float(conf),
                    semantic_label=sem_label,
                    category_confidence=float(cat_conf),
                    geometry_confidence=float(geom_conf),
                    instance_id=inst_counter,
                    mask_area_px=area,
                    timestamp=observation.timestamp,
                )
            )

        return detections

    def detect_multiview(
        self,
        overhead_obs: CameraObservation,
        wrist_obs: Optional[CameraObservation] = None,
        robot_state: Optional[RobotStateObservation] = None,
    ) -> List[ObjectDetection]:
        """
        Fuse overhead and wrist-mounted RGB-D detections in robot_base_frame.
        Wrist-camera observations refine uncertain/occluded detections when nearby.
        """
        oh_dets = self.detect(overhead_obs, robot_state=robot_state)
        if wrist_obs is None or wrist_obs.depth is None:
            return oh_dets
        wr_dets = self.detect(wrist_obs, robot_state=robot_state)
        if not wr_dets:
            return oh_dets

        fused = list(oh_dets)
        for wd in wr_dets:
            if wd.position_base is None:
                continue
            matched = None
            best_d = 0.055
            for od in fused:
                if od.position_base is None:
                    continue
                d = math.hypot(od.position_base[0] - wd.position_base[0], od.position_base[2] - wd.position_base[2])
                if d < best_d:
                    best_d = d
                    matched = od
            if matched is None:
                wd.instance_id = len(fused) + 1
                fused.append(wd)
            elif matched.semantic_label == "unknown" and wd.semantic_label != "unknown":
                matched.semantic_label = wd.semantic_label
                matched.class_name = wd.class_name
                matched.category_confidence = wd.category_confidence
                matched.confidence = max(matched.confidence, wd.confidence)
        return fused


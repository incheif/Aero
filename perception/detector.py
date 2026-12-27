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
from simulation.sensor_interfaces import CameraObservation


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


class BlockColorDetector:
    """
    Segmenter and detector for tabletop colored blocks.
    Takes only CameraObservation and returns detected objects with 2D bounds and centroids.
    """
    def __init__(self, min_cluster_pixels: int = 4):
        self.min_cluster_pixels = min_cluster_pixels

    def detect(self, observation: CameraObservation) -> List[ObjectDetection]:
        """
        Process camera observation using vectorized HSV classification and sparse
        connected-component clustering over colored pixels (<1 ms on 128x128 frames).
        """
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
                        timestamp=observation.timestamp,
                    )
                )

        return detections


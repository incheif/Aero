"""
3D Localisation module for workspace objects.
Transforms image-space detections into calibrated 3D metric coordinates in robot_base_frame.
"""

from typing import List, Tuple, Optional
import numpy as np

from simulation.constants import TABLE_TOP_Y, CUBE_SIZE, CUBE_HALF
from simulation.sensor_interfaces import CameraCalibration, CameraObservation
from .models import ObjectDetection


class Object3DLocalizer:
    """
    Localizes 2D bounding boxes and centroids to 3D metric coordinates in robot_base_frame.
    Uses calibrated orthographic projection and synthetic/sensor depth.
    """
    def __init__(self, table_top_y: float = TABLE_TOP_Y):
        self.table_top_y = table_top_y

    def localize(
        self,
        detections: List[ObjectDetection],
        observation: CameraObservation
    ) -> List[ObjectDetection]:
        """
        Computes 3D position_base and dimensions for each detection.
        Modifies detections in place and returns the list.
        """
        calib = observation.calibration
        depth_map = observation.depth

        for det in detections:
            if det.position_base is not None and det.dimensions is not None:
                continue

            u, v = det.centroid_uv
            if calib.model_type == "perspective" and depth_map is not None:
                iu = max(0, min(observation.width - 1, int(round(u))))
                iv = max(0, min(observation.height - 1, int(round(v))))
                u_min = max(0, iu - 1)
                u_max = min(observation.width - 1, iu + 1)
                v_min = max(0, iv - 1)
                v_max = min(observation.height - 1, iv + 1)
                median_depth = float(np.median(depth_map[v_min:v_max + 1, u_min:u_max + 1]))
                px, py, pz = calib.deproject_pixel_depth(u, v, median_depth)
                dy_m = float(max(0.015, min(0.20, py - self.table_top_y)))
                center_y = self.table_top_y + dy_m * 0.5
                px_m = (median_depth / float(calib.fx)) if (calib.fx and calib.fx > 0) else 0.006
                if det.extent_px is not None:
                    px_w, px_h = det.extent_px
                else:
                    u1, v1, u2, v2 = det.bbox_xyxy
                    px_w = max(1.0, float(u2 - u1 + 1))
                    px_h = max(1.0, float(v2 - v1 + 1))
                dx_m = float(max(0.015, min(0.25, px_w * px_m)))
                dz_m = float(max(0.015, min(0.25, px_h * px_m)))
                det.position_base = (float(px), float(center_y), float(pz))
                det.dimensions = (dx_m, dy_m, dz_m)
                continue

            # 1. Horizontal coordinates (X, Z) on table plane (orthographic)
            x_m, z_m = calib.pixel_to_world(u, v)

            # Estimate metric XZ extent from oriented cluster extents or 2D bounding box
            if det.extent_px is not None:
                px_w, px_h = det.extent_px
            else:
                u1, v1, u2, v2 = det.bbox_xyxy
                px_w = max(1.0, float(u2 - u1))
                px_h = max(1.0, float(v2 - v1))
            dx_m = (px_w / max(1.0, float(calib.width - 1))) * (calib.bounds_x[1] - calib.bounds_x[0])
            dz_m = (px_h / max(1.0, float(calib.height - 1))) * (calib.bounds_z[1] - calib.bounds_z[0])
            dx_m = float(max(0.018, min(0.14, dx_m)))
            dz_m = float(max(0.018, min(0.14, dz_m)))

            # 2. Vertical coordinate (Y) and height estimate
            if depth_map is not None:
                iu = int(round(u))
                iv = int(round(v))
                # Sample local median in 3x3 window around centroid
                u_min = max(0, iu - 1)
                u_max = min(observation.width - 1, iu + 1)
                v_min = max(0, iv - 1)
                v_max = min(observation.height - 1, iv + 1)

                depth_patch = depth_map[v_min:v_max + 1, u_min:u_max + 1]
                median_depth = float(np.median(depth_patch))

                # Camera looks down from camera_height onto top face of object
                top_y = calib.depth_to_y(median_depth)
                if top_y <= self.table_top_y + 0.075 and top_y > self.table_top_y + 0.008:
                    dy_m = float(max(0.015, min(0.12, top_y - self.table_top_y)))
                    center_y = self.table_top_y + dy_m * 0.5
                else:
                    dy_m = CUBE_SIZE
                    center_y = top_y - CUBE_HALF

                # Fallback safeguard if depth is noisy or out of bounds
                if center_y < self.table_top_y:
                    center_y = self.table_top_y + CUBE_HALF
            else:
                # Default tabletop assumption
                dy_m = CUBE_SIZE
                center_y = self.table_top_y + CUBE_HALF

            det.position_base = (float(x_m), float(center_y), float(z_m))
            det.dimensions = (dx_m, float(dy_m), dz_m)

        return detections


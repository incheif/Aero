# AERO Curated YCB Scanned Object Assets

This document records the authentic scanned object assets from the **YCB Object and Model Set** (Calli et al., *The YCB Object and Model Set: Towards Common Benchmarks for Manipulation Research*, 2015) used in the AERO SO-101 manipulation workcell.

## Source & License

- **Dataset**: YCB Object and Model Set (`google_16k` RGB-D scanned textured meshes)
- **Source URL**: `http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/<object>_google_16k.tgz`
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Coordinate Alignment**: Original YCB `google_16k` meshes are Z-up in metric meters (`1 unit = 1 m`) with arbitrary scan offsets. AERO centers each mesh at its bounding-box midpoint `(0, 0, 0)` and rotates Z-up to AERO's Y-up MuJoCo convention `(x, y, z)_Zup -> (x, z, -y)_Yup` with **zero scaling** (original metric dimensions preserved verbatim).

## Selected Objects & SO-101 Compatibility

The SO-101 parallel-jaw gripper has a maximum pad-to-pad opening of **92 mm** (`JAW_MAX_SEP - JAW_THICKNESS = 0.092 m`), minimum pad-to-pad gap of **4 mm** (`JAW_MIN_SEP - JAW_THICKNESS = 0.004 m`), and ~400 g recommended payload.

| YCB ID | Semantic Label | Approx. Dimensions (m) | Mass (kg) | Friction | Restitution | Grasp Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `040_large_marker` | `marker` | `0.142 x 0.022 x 0.022` | `0.028` | `1.5` | `0.05` | Top-down pinch across 22 mm shaft |
| `009_gelatin_box` | `box` | `0.028 x 0.073 x 0.085` | `0.097` | `1.7` | `0.04` | Pinch across 28 mm narrow face |
| `008_pudding_box` | `box` | `0.035 x 0.086 x 0.110` | `0.187` | `1.7` | `0.04` | Pinch across 35 mm narrow face |
| `026_sponge` | `sponge` | `0.068 x 0.026 x 0.114` | `0.022` | `1.9` | `0.02` | Pinch across 68 mm width |
| `005_tomato_soup_can` | `can` | `0.068 x 0.102 x 0.068` | `0.349` | `1.6` | `0.05` | Pinch across 68 mm cylinder |
| `025_mug` | `mug` | `0.080 x 0.092 x 0.080` | `0.118` | `1.5` | `0.05` | Body pinch (80 mm) or rim grasp |
| `013_apple` | `apple` | `0.074 x 0.072 x 0.074` | `0.068` | `1.4` | `0.08` | Spherical pinch across 74 mm diameter |
| `024_bowl` | `bowl` | `0.124 x 0.048 x 0.124` | `0.147` | `1.6` | `0.05` | Rim grasp (124 mm outer > 92 mm jaw) |
| `ycb_tray` | `tray` | `0.200 x 0.022 x 0.160` | `0.320` | `1.8` | `0.02` | Workcell placement fixture |

## Collision Geometry & Inertia

- Visual meshes (`*_vis`) use the scanned `aligned.obj` + `texture_map.png` with `contype="0" conaffinity="0" group="0"`.
- Physics collision (`*_geom`, `group="3"`) uses simplified primitive/composite collision geoms (cylinders, boxes, spheres, and multi-wall tray/bowl decomposition) matched to each object's true scanned bounding box, with MuJoCo computing inertial tensors from the collision geometry and documented object mass.

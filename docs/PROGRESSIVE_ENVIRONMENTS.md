# AERO Progressive Environment Complexity

This document describes AERO's progressive robotic manipulation environment designed to support future action-conditioned world-model research without sacrificing deterministic reproducibility or physical realism.

## 1. Progressive Difficulty Levels

- **Level 1 (Structured Baseline):** Uniform `55 mm` cubes in reproducible tabletop layouts (`BLOCK_SPAWNS` or seeded). Serves as the regression baseline.
- **Level 2 (Object Diversity):** Cuboids (rectangular prisms with asymmetric horizontal axes), cylinders/disks, spheres, and tapered prisms/pyramids with randomized yaw orientations and varied mass, friction, and restitution (`ScenarioConfig(level=2)`).
- **Level 3 (Clutter & Uncertainty):** Tight spatial clustering, narrow grasp corridors, perception uncertainty, and deterministic seeded external disturbances (`DisturbanceInjector`) during execution (`ScenarioConfig(level=3)`).
- **Level 4 (Out of Scope):** Articulated mechanisms and deformable/soft-body objects are intentionally excluded in this phase.

## 2. Unified Object Representation & Privileged State Separation

- **`simulation/object_model.py`** defines:
  - `ObjectGeometry`, `PhysicalProperties`, `VisualAppearance`, `GraspCandidate`, `PlacementConstraints`
  - `SimObjectState`: privileged ground-truth simulator state (`to_privileged_dict()`), used strictly for evaluation and offline diagnostics.
  - `PerceivedObject`: non-privileged sensory representation derived from camera/depth/tracker observations.
- **`vla/trajectory_recorder.py`** records `(initial_observation, robot_joint_state, action, next_observation, outcome, collisions_and_failures, seed, scenario_config)` while keeping `privileged_eval_state` in a separate evaluation-only field that can be stripped (`include_privileged_eval=False`) for observation-based world-model datasets.

## 3. Capability Status Matrix

| Capability | Status | Notes |
| --- | --- | --- |
| Unified object representation (`ObjectGeometry`, `SimObjectState`, `PerceivedObject`) | Implemented & Tested | Separates privileged simulator state from perception outputs |
| Level 1–3 deterministic seeded `ScenarioGenerator` | Implemented & Tested | Validates reachability, gripper span (`<= 85 mm`), and non-intersection |
| Non-cube collision, stacking & grasp selection (`cube`, `cuboid`, `cylinder`, `disk`, `sphere`, `prism`, `pyramid`) | Implemented & Tested | Orientation-aware XZ extents and cylinder/sphere clearance |
| Physical contact-based MuJoCo grasping mode (`grasp_mode="physical"`) | Implemented & Tested | Actuated fingers (`±18 N`), bilateral contact + lift detection, no silent fallback |
| Force/torque disturbances (`DisturbanceInjector` + `apply_external_wrench`) | Implemented & Tested | Applied via `xfrc_applied` in physical mode |
| Oriented RGB-D rendering & PCA orientation/shape perception | Implemented & Tested | Estimates `(dx, dy, dz)`, `yaw_rad`, `estimated_shape`, and `confidence` |
| Non-privileged `PerceptionPipeline` planner bridge | Partially Supported | Planner consumes `track_id`s cleanly when `preferred_block_ids` are not hardcoded simulator IDs; live `/studio` still uses `sim.get_snapshot()` by default |
| Articulated & deformable objects (Level 4) | Unsupported | Outside current scope |
| Objects with minimum horizontal span `> 85 mm` | Unsupported (Rejected) | Flagged `graspable = False` and rejected before execution |

## 4. Measured Performance (Windows Host, 6-Object Scenes)

- **Pure Physics Step (`MujocoSimulation.step()`):**
  - `kinematic` mode: `2.027 ms/tick` (Level 1, `493.25 Hz`), `1.694 ms/tick` (Level 2, `590.17 Hz`), `1.605 ms/tick` (Level 3, `623.18 Hz`).
  - `physical` mode: `2.587 ms/tick` (Level 1, `386.48 Hz`), `4.343 ms/tick` (Level 2, `230.26 Hz`), `3.852 ms/tick` (Level 3, `259.57 Hz`).
- **Perception Pipeline (`PerceptionPipeline.observe()`, 128×128 RGB-D + PCA + tracker):** `13.63 ms/frame` (`73.37 Hz`).
- **Complete Closed-Loop Planning & Execution (`run_task` over 305 ticks):** `851.8 ms` total (`2.793 ms/tick`, `358.08 Hz` average without per-tick camera rendering).
- *(Note: On battery/CPU-throttled host states, wall-clock step times were observed to degrade to `18.9–25.7 ms/tick` (`38.9–52.6 Hz`), so 60 Hz real-time operation is not guaranteed under thermal/power throttling.)*

## 5. Known Limitations & Unsupported Object Types

- **Unsupported Object Types:**
  - Articulated objects (hinges, drawers, doors) and deformable/cloth/fluid objects (Level 4).
  - Oversized rigid objects whose minimum horizontal span exceeds the SO-101/SO-100 effective gripper jaw width (`MAX_GRIPPER_JAW_WIDTH_M = 0.085 m`). These are flagged as `graspable = False` and rejected by `PrimitiveSkillExecutor`.
- **Perception Limitations:**
  - `BlockColorDetector` relies on HSV color clustering; heavily occluded or identically colored touching objects can merge into a single connected component.
  - `Object3DLocalizer` estimates vertical extent from top-down depth relative to the table surface; stacked objects above `75 mm` fall back to nominal `CUBE_SIZE` height estimation.
- **Physics & Grasp Limitations:**
  - MuJoCo grasps use orientation-aware kinematic attachment (`grasp_relative_pos`) once jaws close within contact threshold rather than full soft-finger frictional squeeze, which preserves 60 Hz real-time simulation speed while still enforcing pre-grasp jaw clearance and post-grasp collision checks.

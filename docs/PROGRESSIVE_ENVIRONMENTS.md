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

## 3. Known Limitations & Unsupported Object Types

- **Unsupported Object Types:**
  - Articulated objects (hinges, drawers, doors) and deformable/cloth/fluid objects (Level 4).
  - Oversized rigid objects whose minimum horizontal span exceeds the SO-101/SO-100 effective gripper jaw width (`MAX_GRIPPER_JAW_WIDTH_M = 0.085 m`). These are flagged as `graspable = False` and rejected by `PrimitiveSkillExecutor`.
- **Perception Limitations:**
  - `BlockColorDetector` relies on HSV color clustering; heavily occluded or identically colored touching objects can merge into a single connected component.
  - `Object3DLocalizer` estimates vertical extent from top-down depth relative to the table surface; stacked objects above `75 mm` fall back to nominal `CUBE_SIZE` height estimation.
- **Physics & Grasp Limitations:**
  - MuJoCo grasps use orientation-aware kinematic attachment (`grasp_relative_pos`) once jaws close within contact threshold rather than full soft-finger frictional squeeze, which preserves 60 Hz real-time simulation speed while still enforcing pre-grasp jaw clearance and post-grasp collision checks.

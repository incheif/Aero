<div align="center">

<img src="logo.png" alt="AERO Logo" width="140" />

# AERO: Agentic Execution for Robotic Operations

[![Live Studio](https://img.shields.io/badge/Live%20Studio-aero--live.onrender.com-10B981?style=flat-square)](https://aero-live.onrender.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=flat-square)](https://python.org)
[![Three.js](https://img.shields.io/badge/Three.js-WebGL%2060%20FPS-000000.svg?style=flat-square)](https://threejs.org/)
[![H-JEPA + RL](https://img.shields.io/badge/Autonomy-H--JEPA%20%2B%20Contextual%20RL-6366F1.svg?style=flat-square)](#-autonomy-h-jepa--contextual-rl)
[![Security Policy](https://img.shields.io/badge/Security-Per--Session%20BYOK-green.svg?style=flat-square)](SECURITY.md)

**AERO (Agentic Execution for Robotic Operations) is a simulation-first robotic manipulation platform that turns natural-language instructions into physically grounded 60 Hz motion. It combines overhead RGB/depth perception, 3D semantic spatial mapping, a canonical Subgoal DAG planner, H-JEPA predictive monitoring, contextual reinforcement learning, and a Three.js WebGL studio with multi-camera sensing and interactive 3D internal hardware anatomy.**

[Live Studio](https://aero-live.onrender.com/) · [Quick Start](#-quick-start) · [Key Experiences](#-key-experiences) · [Autonomy & RL](#-autonomy-h-jepa--contextual-rl) · [Multi-Zone & Spatial Tasks](#-multi-zone--spatial-tasks) · [Example Commands](#-example-natural-language-commands)

</div>

---

## 🌐 Live Studio

Try AERO directly in your browser (runs with zero API key out of the box, with optional session-isolated Gemini BYOK in Settings):

**https://aero-live.onrender.com/**

---

## 📸 Visual Showcase

### 🏠 AERO Home & System Portal

<div align="center">

![AERO Home Page](docs/assets/aero_home_page.png)
*Editorial product portal with scroll-synchronized 3D robot choreography, architecture overview, and direct launch into Studio or Internal Anatomy.*

</div>

### 🎮 Interactive 3D Robotics Studio (`/studio`)

<div align="center">

![AERO Studio Demo](docs/assets/aero_studio_demo.gif)
*Live Studio demo: natural-language 3-layer tower execution, multi-camera split views (Studio, Overhead RGB, Wrist, Depth), and real-time telemetry.*

![AERO 3D Manipulation Dashboard](docs/assets/aero_dashboard_studio.png)
*Three.js 60 FPS workstation showing verified 3-layer tower assembly, 100.0% spatial accuracy, and Feetech STS3215 actuator metrics.*

</div>

### 🔧 Internal Hardware Anatomy (`/exploded`)

<div align="center">

![AERO Internal Anatomy Demo](docs/assets/aero_anatomy_demo.gif)
*Live Internal Anatomy demo: exploded-view teardown, X-ray shells, section cut plane, and real-time 6-axis joint articulation.*

![AERO Exploded View](docs/assets/aero_exploded_view.png)
*Interactive 3D SO-ARM100 teardown with pinned component callouts for Feetech STS3215 servos, 1:345 gear stages, and magnetic encoders.*

</div>

### 📋 Real-Time Execution Stream & Telemetry

<div align="center">

![AERO Real-Time Execution Logs](docs/assets/aero_execution_logs.png)
*Chronological execution stream with categorized event badges, H-JEPA latent residual tracking, and 18-tick physical stability verification.*

</div>

---

## 🌟 System Architecture

AERO routes every command through a single canonical pipeline so VLA reasoning, DAG planning, physical execution, and evaluation stay aligned:

```mermaid
flowchart TD
    subgraph Input ["Input & Perception (12 Hz / 60 Hz)"]
        CMD["Natural Language Command"]
        PERC["128x128 RGB + Depth Camera -> Semantic Mapper"]
    end

    subgraph Planning ["Canonical Planning & Grounding"]
        FEAS["Physical Feasibility Gate"]
        VLA["Offline VLA / Optional Session Gemini"]
        DAG["Recursive Subgoal DAG + Contextual RL"]
    end

    subgraph Control ["Kinematics, Monitoring & Physics"]
        CLR["Collision Clearance + Wrist Roll Selection"]
        IK["Analytical IK + S-Curve Controller (60 Hz)"]
        JEPA["H-JEPA World Model + Failure Detector"]
        SIM["60 Hz Rigid-Body / MuJoCo Physics"]
    end

    subgraph UI ["WebGL Workstation"]
        STUDIO["3D Studio + Multi-Camera Monitor"]
        ANAT["3D Exploded Anatomy (/exploded)"]
    end

    CMD --> FEAS -->|Valid| VLA
    PERC --> VLA
    VLA --> DAG
    DAG --> CLR --> IK --> SIM
    SIM --> JEPA
    JEPA -->|Stall / Anomaly| DAG
    SIM --> STUDIO
    SIM --> ANAT
```

---

## ✨ Key Experiences

### 1. Interactive 3D Robotics Studio (`/studio`)
* **Multi-Camera Sensing:** Switch or split between the **Main 3D Studio**, **Overhead RGB**, **Eye-in-Hand Wrist Camera**, and **Metric Depth** views, plus an expandable **Sensor Monitor** PiP showing the **2D Occupancy Map**.
* **Perception Overlays:** Toggle 3D camera **FOV** frustums, **3D perception bounding boxes**, and live **TCP trajectory trails**.
* **Telemetry & Workcell Controls:** Inspect live Subgoal DAG progress, H-JEPA latent residual and recovery counts, 18-tick stability verification, Feetech STS3215 actuator power/torque, perception track tables, and trigger **Reset**, **Randomize**, or **Nudge** disturbance tests.
* **Themes & Layouts:** Switch between Graphite, Midnight, Precision Light, and Warm Lab themes with resizable panels.

### 2. Interactive 3D Exploded View (`/exploded`)
* **Hardware Teardown:** Inspect the SO-ARM100 assembly with a smooth **Explode** slider, **X-Ray** shell mode, live **Section Cut** plane, and pinned component callouts.
* **Real-Time Joint Articulation:** Drive all 6 servo axes (base yaw, shoulder pitch, elbow pitch, wrist pitch, wrist roll, and parallel gripper) with live specs for the **Feetech STS3215** bus servos, 1:345 metal gear stages, and 12-bit magnetic encoders.

### 3. Per-Session Gemini BYOK & Zero-Key Offline Mode
* **Zero-Dependency Default:** Without an API key, AERO runs 100% locally via its deterministic `InstructionInterpreter`, embedded VLA spatial planner, and `RecursiveDAGPlanner` (`AUTONOMOUS VLA` mode).
* **Session-Isolated BYOK:** Enter your own Google Gemini API key via the **Gemini Key** modal (`Alt+K`) and select `gemini-2.5-flash`, `gemini-1.5-flash`, or `gemini-1.5-pro`. Keys stay in browser `localStorage` and bind strictly to your private `UserSession` (`SessionManager`, max 5 concurrent sessions) without ever inheriting host `.env` credentials.

---

## 🧠 Autonomy, H-JEPA & Contextual RL

AERO handles tight clutter and physical disturbances without hardcoded per-layout scripts:

* **Vectorized Perception & 60 Hz Timing:** Vectorized NumPy RGB-to-HSV detection (`~1.7 ms/frame`), fast-path `solve_ik(compute_manip=False)` for 60 Hz trajectory tracking, bounding-box clearance pruning, and `asyncio.to_thread` command compilation keep the simulation loop well within the 16.6 ms (60 Hz) budget.
* **H-JEPA Predictive Monitoring:** Evaluates 60 Hz latent prediction residuals (`models/hjepa_6dof_world_model.npz`) alongside `FailureDetectorAgent` stall/timeout checks.
* **Autonomous Stall Recovery (`ClosedLoopRecoveryOrchestrator`):** Forward-simulates one joint step (`diagnose_runtime_stall`) to identify the exact colliding link and obstacle, gates descents on wrist-roll settling (`<= 0.10 rad`), detects occupied target slots, and dynamically splices `CLEAR_OBSTACLE` or sibling-swap subgoals into the live DAG.
* **Contextual Q-Learning (`RLPolicyLearner`):** Encodes local block geometry (`skill | tier | clutter | axis | corridor | task_family`, blended with a 4-part family-invariant key) to select among **5 pre-built manipulation strategies**:
  1. `direct_steep` (default top-down grasp)
  2. `perp_wrist_roll` (rotates jaws perpendicular to the closest neighbor)
  3. `biased_offset` (micro-shifts grasp inside the legal grasp box away from blockers)
  4. `elevated_corridor` (raises transit hover `+7 cm` over tall stacks)
  5. `peel_neighbor_first` (proactively relocates an obstructing neighbor before grasping)
* **Persistent Experience:** Updates Q-values on stalls, recoveries, HITL demonstrations, and subgoal completions (`models/rl_policy.json` locally; note that Render's free tier uses an ephemeral filesystem across restarts).

---

## 🗼 Multi-Zone & Spatial Tasks

The tabletop workcell contains **6 distinct color-coded 55 mm cubes** (Cyan/Blue, Yellow, Magenta/Red, Emerald/Green, Orange, and Purple) with vertical reach clamped at `Y <= 1.12 m` (supporting up to 5 vertical tower layers):

* **Dual Distinct Towers:** Partitions blocks across twin landing zones (`STACK_ORIGIN_A` and `STACK_ORIGIN_B`) with dynamic transit altitude clamping.
* **Pyramids & Staircases:** Builds 3-block stepped pyramids, 5-block square pyramids, 6-block 3-tier pyramids, and stepped multi-column staircases with zero-impulse `SOFT_RELEASE` holds.
* **Open-Ended Shapes, Letters & Relative Placement:** Arranges blocks into geometric patterns (`spiral`, `triangle`, `cross`, `zigzag`, `diagonal`, `grid`), letters (`D`, `L`, `T`, etc.), warm/cool spatial sorting, and relative commands (`"put red on top of green"`, `"place orange next to yellow"`).
* **Active Frontier Exploration & ColorSeek:** Supports 4-quadrant tabletop scanning (`EXPLORE`) and 5 Hz RGB visual servoing (`COLORSEEK`).

---

## 🏁 Quick Start

### 1. Installation

```bash
git clone https://github.com/incheif/Aero.git
cd Aero

python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch Locally

```bash
python run_dashboard.py
```

The server starts on **`http://127.0.0.1:8000`** (serving `/`, `/studio`, `/exploded`, and `/logs`). No `.env` file or API key is required.

### 3. Run Tests

```bash
python -m pytest
```

---

## 💬 Example Natural-Language Commands

| Category | Example Instruction | Action Performed |
| :--- | :--- | :--- |
| **Multi-Layer Tower** | `"Make a 3-layer tower of red, blue and yellow."` | Stacks 3 layers in exact color order with zero-impulse release |
| **Full Tower** | `"Build a 5 layer tower with all 5 blocks on the target pad."` | Vertical 5-layer assembly within reach envelope |
| **Pyramid Geometry** | `"Build a 6-block pyramid tower."` | Assembles a 3-tier stepped pyramid (3 base + 2 mid + 1 apex) |
| **Dual Towers** | `"Make 2 distinct towers: 3 blocks and 2 blocks."` | Partitions cubes across twin landing pads with elevated transit |
| **Spatial Patterns** | `"Make a spiral pattern with the blocks."` | Computes collision-checked tabletop coordinates and places all 6 cubes |
| **Relative Placement** | `"Put red on top of green."` | Resolves anchor coordinates and stacks target cube directly on top |
| **Visual Servoing** | `"Run ColorSeek visual servoing."` | 5 Hz RGB centroid closed-loop servoing |
| **Expressive Gesture** | `"Wave high to greet me."` | Multi-waypoint communicative arm gesture |
| **Active SLAM** | `"Explore the workspace and scan table quadrants."` | 4-quadrant survey updating the 3D semantic occupancy map |
| **Feasibility Reject** | `"Build a tower of 8 blocks."` | Rejects infeasible request against physical block/reach limits |

---

## 🔬 Benchmark Telemetry & Verification

1. **18-Tick Physical Stability Hold:** Placed blocks must remain stationary for 18 consecutive physics ticks (`0.30 s`) before a task is marked verified.
2. **Spatial Accuracy Metric:** Evaluates `0.7 * Position Precision + 0.3 * Upright Orientation Alignment` against canonical DAG target slots.
3. **Actuator Bus Telemetry:** Tracks simulated **Feetech STS3215** power draw (W), peak torque (Nm), average load (%), and thermal metrics.

---

## 🌐 ROS 2 Ecosystem Integration (Standalone Package)

A standalone ROS 2 package (`vla_robot_arm`) is included under `ros2_ws/` for robotics engineers integrating with ROS 2 Humble or Iron (not required to run the web studio):

| Topic Name | Type | Description |
| :--- | :--- | :--- |
| `/vla/natural_language_command` | `std_msgs/String` | High-level natural-language instructions |
| `/vla/cognitive_thought` | `std_msgs/String` | Cognitive reasoning trace and action status |
| `/vla/action_plan` | `std_msgs/String` | Synthesized waypoints and action primitives |
| `/vla/semantic_map` | `std_msgs/String` | 3D Tabletop Semantic Spatial Affordance memory |
| `/vla/frontier_status` | `std_msgs/String` | Tabletop quadrant exploration metrics |

```bash
cd ros2_ws
colcon build --packages-select vla_robot_arm
source install/setup.bash
ros2 launch vla_robot_arm vla_robot_arm.launch.py
```

---

## 📂 Repository Structure

```text
Aero/
├── dashboard/                  # FastAPI server, multi-tenant sessions, WebSockets, Three.js UI
│   ├── server.py               # 60 Hz simulation loop, REST/WS APIs, SessionManager
│   └── static/                 # home.html, index.html (/studio), exploded.html, logs.html, css/, js/
├── models/                     # Trained H-JEPA checkpoint (.npz) & episodic memory (.json)
├── perception/                 # Vectorized RGB block detector, 3D localizer, multi-object tracker
├── ros2_ws/                    # Standalone ROS 2 workspace package (vla_robot_arm)
├── simulation/                 # 60 Hz rigid-body & MuJoCo physics engines, analytical IK, cameras
├── tests/                      # Unit, physics, MuJoCo, H-JEPA, RL, HITL, and latency test suites
├── vla/                        # VLA engine, Subgoal DAG, motion clearance, RL policy, agents
│   ├── agents/                 # FailureDetector, DialogueSupervisor, EpisodicMemory, Narrator, Decomposer
│   ├── closed_loop_recovery.py # H-JEPA monitoring + autonomous DAG repair orchestrator
│   ├── rl_policy_learner.py    # Contextual tabular Q-learner over 5 manipulation strategies
│   ├── motion_clearance.py     # Collision-free grasp/place, corridor detours, stall diagnosis
│   └── ...                     # GoogleVLAAgent, InstructionInterpreter, RecursiveDAGPlanner, Controller
├── render.yaml                 # Render deployment blueprint
├── requirements.txt            # Python dependencies
└── run_dashboard.py            # Application entrypoint
```

---

## 📄 License & Community Standards

* **License:** Distributed under the [MIT License](LICENSE). Copyright (c) 2026 Dhruv Gupta.
* **Code of Conduct:** [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
* **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md)
* **Security:** [SECURITY.md](SECURITY.md)

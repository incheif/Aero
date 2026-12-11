/**
 * AERO | Scroll-Driven Frame-by-Frame Robot Arm Choreography
 * Keeps the 3D SO-100 cobot visible and lit from frame 0, then synchronizes
 * natural-language compilation and a 3-layer stacking sequence with scroll progress.
 */

(function () {
  'use strict';

  function initScrollRobotStory() {
    const storyContainer = document.getElementById('scroll-story');
    const canvas = document.getElementById('scrolly-robot-canvas');
    if (!storyContainer || !canvas || typeof THREE === 'undefined') {
      return;
    }

    const slideHero = document.getElementById('slide-hero');
    const heroCopyCol = document.getElementById('hero-copy-col');
    const suspenseIndicator = document.getElementById('suspense-indicator');
    const slidePrompt = document.getElementById('slide-prompt');
    const instructionBox = document.getElementById('instruction-box');
    const instructionTypedText = document.getElementById('instruction-typed-text');
    const instructionStatusPill = document.getElementById('instruction-status-pill');
    const instructionPillText = document.getElementById('instruction-pill-text');
    const compilerSteps = Array.from(document.querySelectorAll('.compiler-step'));
    const slideRobotHud = document.getElementById('slide-robot-hud');
    const hudFrameCounter = document.getElementById('hud-frame-counter');
    const hudPhaseLabel = document.getElementById('hud-phase-label');
    const hudProgressFill = document.getElementById('hud-progress-fill');
    const slideCtas = document.getElementById('slide-ctas');
    const storyCtaHeroBlock = document.getElementById('story-cta-hero-block');
    const storyBottomBar = document.getElementById('story-bottom-bar');
    const chapterBtns = Array.from(document.querySelectorAll('.chapter-btn'));
    const btnSkipToStudio = document.getElementById('btn-skip-to-studio');
    const btnSkipIntro = document.getElementById('btn-skip-intro');

    function scrollToCommands(e) {
      if (e) e.preventDefault();
      const target = document.getElementById('commands') || document.getElementById('overview');
      if (target) {
        target.scrollIntoView({ behavior: 'smooth' });
      }
    }

    btnSkipToStudio?.addEventListener('click', scrollToCommands);
    btnSkipIntro?.addEventListener('click', scrollToCommands);

    chapterBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const targetP = parseFloat(btn.getAttribute('data-progress') || '0');
        const totalScrollable = storyContainer.offsetHeight - window.innerHeight;
        if (totalScrollable <= 0) return;
        const y = storyContainer.offsetTop + totalScrollable * targetP;
        window.scrollTo({ top: y, behavior: 'smooth' });
      });
    });

    // 1. Setup Three.js Scene (Graphite Workstation Canvas)
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0c0f);
    scene.fog = new THREE.Fog(0x0b0c0f, 6.5, 19);

    const width = window.innerWidth;
    const height = window.innerHeight;
    const camera = new THREE.PerspectiveCamera(36, width / height, 0.05, 30);

    const renderer = new THREE.WebGLRenderer({
      canvas: canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    renderer.setSize(width, height, false);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;

    // 2. Calibrated Studio Lighting (Illuminated from scroll = 0)
    const hemiLight = new THREE.HemisphereLight(0xdce3ec, 0x14171e, 0.85);
    scene.add(hemiLight);

    const ambLight = new THREE.AmbientLight(0xffffff, 0.42);
    scene.add(ambLight);

    const keySpot = new THREE.SpotLight(0xffffff, 2.35);
    keySpot.position.set(1.9, 3.5, 1.8);
    keySpot.angle = 0.65;
    keySpot.penumbra = 0.55;
    keySpot.castShadow = true;
    keySpot.shadow.mapSize.width = 1024;
    keySpot.shadow.mapSize.height = 1024;
    keySpot.shadow.bias = -0.0006;
    scene.add(keySpot);

    const fillSpot = new THREE.SpotLight(0x93c5fd, 1.05);
    fillSpot.position.set(-2.0, 2.8, 1.2);
    fillSpot.angle = 0.75;
    fillSpot.penumbra = 0.8;
    scene.add(fillSpot);

    const rimLight = new THREE.DirectionalLight(0xffffff, 0.58);
    rimLight.position.set(-1.6, 2.2, -2.0);
    scene.add(rimLight);

    // 3. Environment: Floor & Workcell Table
    const gridHelper = new THREE.GridHelper(16, 32, 0x2b313d, 0x14171d);
    gridHelper.position.y = 0.001;
    scene.add(gridHelper);

    const floorGeo = new THREE.PlaneGeometry(16, 16);
    const floorMat = new THREE.MeshStandardMaterial({ color: 0x0b0c0f, roughness: 0.95, metalness: 0.05 });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const tableTop = new THREE.Mesh(
      new THREE.BoxGeometry(1.4, 0.08, 0.9),
      new THREE.MeshStandardMaterial({ color: 0x161920, roughness: 0.42, metalness: 0.30 })
    );
    tableTop.position.set(0.0, 0.68, 0.0);
    tableTop.receiveShadow = true;
    tableTop.castShadow = true;
    scene.add(tableTop);

    const trim = new THREE.Mesh(
      new THREE.BoxGeometry(1.42, 0.02, 0.92),
      new THREE.MeshStandardMaterial({ color: 0x262b36, roughness: 0.28, metalness: 0.65 })
    );
    trim.position.set(0.0, 0.71, 0.0);
    scene.add(trim);

    const legGeo = new THREE.CylinderGeometry(0.032, 0.032, 0.64, 16);
    const legMat = new THREE.MeshStandardMaterial({ color: 0x52525b, metalness: 0.85, roughness: 0.3 });
    [
      [0.64, 0.32, 0.39],
      [-0.64, 0.32, 0.39],
      [0.64, 0.32, -0.39],
      [-0.64, 0.32, -0.39],
    ].forEach(([lx, ly, lz]) => {
      const leg = new THREE.Mesh(legGeo, legMat);
      leg.position.set(lx, ly, lz);
      leg.castShadow = true;
      scene.add(leg);
    });

    // 4. Articulated Cobot Arm
    const PALETTE = {
      WHITE: 0xf1f3f7,
      BLACK: 0x181a20,
      METAL: 0x9ca3af,
      RUBBER: 0x272a33,
    };

    const baseMat = new THREE.MeshStandardMaterial({ color: PALETTE.BLACK, roughness: 0.6 });
    const metalMat = new THREE.MeshStandardMaterial({ color: PALETTE.METAL, metalness: 0.85, roughness: 0.25 });
    const whiteMat = new THREE.MeshStandardMaterial({ color: PALETTE.WHITE, roughness: 0.35 });
    const rubberMat = new THREE.MeshStandardMaterial({ color: PALETTE.RUBBER, roughness: 0.9 });

    const root = new THREE.Group();
    root.position.set(-0.28, 0.72, 0.0);
    scene.add(root);

    const pedestalBase = new THREE.Mesh(new THREE.CylinderGeometry(0.096, 0.096, 0.036, 32), baseMat);
    pedestalBase.position.y = 0.018;
    pedestalBase.castShadow = true;
    pedestalBase.receiveShadow = true;
    root.add(pedestalBase);

    const pedestalTaper = new THREE.Mesh(new THREE.CylinderGeometry(0.044, 0.068, 0.066, 32), baseMat);
    pedestalTaper.position.y = 0.069;
    pedestalTaper.castShadow = true;
    root.add(pedestalTaper);

    const flange = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.046, 0.008, 32), metalMat);
    flange.position.y = 0.106;
    root.add(flange);

    const yawGroup = new THREE.Group();
    yawGroup.position.set(0.0, 0.11, 0.0);
    root.add(yawGroup);

    const shoulderCan = new THREE.Mesh(new THREE.CylinderGeometry(0.038, 0.038, 0.072, 28), metalMat);
    shoulderCan.rotation.x = Math.PI / 2;
    yawGroup.add(shoulderCan);

    const shoulderGroup = new THREE.Group();
    yawGroup.add(shoulderGroup);

    const upperLink = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.052, 0.052), whiteMat);
    upperLink.position.set(0.19, 0.0, 0.0);
    upperLink.castShadow = true;
    shoulderGroup.add(upperLink);

    const elbowGroup = new THREE.Group();
    elbowGroup.position.set(0.38, 0.0, 0.0);
    shoulderGroup.add(elbowGroup);

    const elbowCan = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.042, 0.066, 28), metalMat);
    elbowCan.rotation.x = Math.PI / 2;
    elbowGroup.add(elbowCan);

    const forearmLink = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.044, 0.044), whiteMat);
    forearmLink.position.set(0.16, 0.0, 0.0);
    forearmLink.castShadow = true;
    elbowGroup.add(forearmLink);

    const wristGroup = new THREE.Group();
    wristGroup.position.set(0.32, 0.0, 0.0);
    elbowGroup.add(wristGroup);

    const wristCan = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, 0.054, 24), metalMat);
    wristCan.rotation.x = Math.PI / 2;
    wristGroup.add(wristCan);

    const palm = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.042, 0.065), baseMat);
    palm.position.set(0.035, 0.0, 0.0);
    palm.castShadow = true;
    wristGroup.add(palm);

    const jawGeo = new THREE.BoxGeometry(0.06, 0.024, 0.012);
    const jawLeft = new THREE.Mesh(jawGeo, whiteMat);
    jawLeft.position.set(0.085, 0.0, 0.05);
    jawLeft.castShadow = true;
    wristGroup.add(jawLeft);

    const jawRight = new THREE.Mesh(jawGeo, whiteMat);
    jawRight.position.set(0.085, 0.0, -0.05);
    jawRight.castShadow = true;
    wristGroup.add(jawRight);

    const padGeo = new THREE.BoxGeometry(0.05, 0.02, 0.004);
    const padLeft = new THREE.Mesh(padGeo, rubberMat);
    padLeft.position.set(0.0, 0.0, -0.006);
    jawLeft.add(padLeft);

    const padRight = new THREE.Mesh(padGeo, rubberMat);
    padRight.position.set(0.0, 0.0, 0.006);
    jawRight.add(padRight);

    const tcpMarker = new THREE.Object3D();
    tcpMarker.position.set(0.085, 0.0, 0.0);
    wristGroup.add(tcpMarker);

    // 5. Tabletop Cubes
    function createCube(colorHex) {
      const geo = new THREE.BoxGeometry(0.055, 0.055, 0.055);
      const mat = new THREE.MeshStandardMaterial({
        color: colorHex,
        roughness: 0.26,
        metalness: 0.05,
        emissive: colorHex,
        emissiveIntensity: 0.25,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;

      const edges = new THREE.EdgesGeometry(geo);
      const line = new THREE.LineSegments(
        edges,
        new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.45 })
      );
      mesh.add(line);
      scene.add(mesh);
      return mesh;
    }

    const cubeRed = createCube(0xef4444);
    const cubeBlue = createCube(0x38bdf8);
    const cubeGreen = createCube(0x10b981);
    const cubeYellow = createCube(0xfacc15);
    const cubeOrange = createCube(0xf97316);
    const cubePurple = createCube(0x9333ea);

    const TOWER_X = 0.18;
    const TOWER_Z = 0.0;
    const TABLE_Y = 0.72;
    const CUBE_HALF = 0.0275;
    const CUBE_SIZE = 0.055;

    const redBasePos = [TOWER_X, TABLE_Y + CUBE_HALF, TOWER_Z];
    cubeRed.position.set(...redBasePos);

    const blueStart = [0.12, TABLE_Y + CUBE_HALF, -0.22];
    const greenStart = [0.12, TABLE_Y + CUBE_HALF, 0.22];
    cubeBlue.position.set(...blueStart);
    cubeGreen.position.set(...greenStart);

    cubeYellow.position.set(0.30, TABLE_Y + CUBE_HALF, -0.11);
    cubeYellow.rotation.y = 0.22;
    cubeOrange.position.set(0.28, TABLE_Y + CUBE_HALF, 0.13);
    cubeOrange.rotation.y = -0.28;
    cubePurple.position.set(0.16, TABLE_Y + CUBE_HALF, -0.25);
    cubePurple.rotation.y = 0.18;

    const blueStacked = [TOWER_X, TABLE_Y + CUBE_HALF + CUBE_SIZE, TOWER_Z];
    const greenStacked = [TOWER_X, TABLE_Y + CUBE_HALF + CUBE_SIZE * 2, TOWER_Z];

    function smoothstep(min, max, val) {
      const x = Math.max(0, Math.min(1, (val - min) / (max - min)));
      return x * x * (3 - 2 * x);
    }

    function lerp(a, b, t) {
      return a + (b - a) * t;
    }

    function vec3Lerp(a, b, t) {
      return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
    }

    // 6. Analytical 5-DOF IK
    const BASE_X = -0.28;
    const BASE_Y = 0.83;
    const BASE_Z = 0.0;
    const L1 = 0.38;
    const L2 = 0.32;
    const L3 = 0.085;
    const PHI = -Math.PI / 2;

    function solveIK(tx, ty, tz) {
      const dx = tx - BASE_X;
      const dz = tz - BASE_Z;
      const yaw = -Math.atan2(dz, dx);
      const target_r = Math.sqrt(dx * dx + dz * dz);
      const wr = target_r;
      const wy = (ty - BASE_Y) + L3;
      const D = Math.sqrt(wr * wr + wy * wy);
      const maxReach = (L1 + L2) * 0.999;
      const minReach = Math.abs(L1 - L2) * 1.001;
      const clampedD = Math.max(minReach, Math.min(maxReach, D));
      const cosElbow = Math.max(-1, Math.min(1, (clampedD * clampedD - L1 * L1 - L2 * L2) / (2 * L1 * L2)));
      const elbow = -Math.acos(cosElbow);
      const alpha = Math.atan2(wy, wr);
      const beta = Math.atan2(L2 * Math.sin(-elbow), L1 + L2 * Math.cos(-elbow));
      const shoulder = alpha + beta;
      const wrist = PHI - (shoulder + elbow);
      return { yaw, shoulder, elbow, wrist };
    }

    const standbyIK = { yaw: 0.0, shoulder: 0.72, elbow: -1.18, wrist: -0.32 };
    const tempTcpWorld = new THREE.Vector3();

    // Responsive camera target: offset left on wide viewports so robot rests gracefully in right half
    function getCameraFraming(p) {
      const isNarrow = window.innerWidth <= 820;
      const heroTargetX = isNarrow ? 0.08 : -0.20;
      const actionTargetX = 0.12;
      const endTargetX = isNarrow ? 0.08 : -0.14;

      if (p < 0.22) {
        return {
          pos: [2.15, 1.54, 1.88],
          target: [heroTargetX, 0.80, 0.0],
        };
      }
      if (p <= 0.44) {
        const k = smoothstep(0.22, 0.44, p);
        return {
          pos: [lerp(2.15, 2.02, k), lerp(1.54, 1.46, k), lerp(1.88, 1.78, k)],
          target: [lerp(heroTargetX, actionTargetX, k), lerp(0.80, 0.78, k), 0.0],
        };
      }
      if (p <= 0.78) {
        return {
          pos: [2.02, 1.46, 1.78],
          target: [actionTargetX, 0.78, 0.0],
        };
      }
      const kEnd = smoothstep(0.78, 0.90, p);
      return {
        pos: [lerp(2.02, 2.15, kEnd), lerp(1.46, 1.52, kEnd), lerp(1.78, 1.86, kEnd)],
        target: [lerp(actionTargetX, endTargetX, kEnd), 0.80, 0.0],
      };
    }

    // 7. Scroll-Synchronized Kinematics (0.00-0.22 Hero, 0.22-0.44 Compile, 0.44-0.78 Execute, 0.78-1.00 Launch)
    let phaseLabel = 'Standby Pose';
    let execPct = 0;

    function updateKinematics(p) {
      let ik = { ...standbyIK };
      let gripper = 1.0;
      let carryingBlue = false;
      let carryingGreen = false;

      if (p <= 0.44) {
        const sub = smoothstep(0.36, 0.44, p);
        ik.yaw = lerp(0.0, -0.08, sub);
        ik.shoulder = lerp(0.72, 0.65, sub);
        ik.elbow = lerp(-1.18, -1.06, sub);
        ik.wrist = lerp(-0.32, -0.28, sub);
        cubeBlue.position.set(...blueStart);
        cubeGreen.position.set(...greenStart);
        phaseLabel = 'Standby Pose';
        execPct = 0;
      } else if (p <= 0.61) {
        const t = (p - 0.44) / 0.17;
        execPct = t * 0.5;
        const wp_hoverBlue = [blueStart[0], blueStart[1] + 0.14, blueStart[2]];
        const wp_graspBlue = [blueStart[0], blueStart[1], blueStart[2]];
        const wp_liftBlue = [blueStart[0], 0.98, blueStart[2]];
        const wp_transitBlue = [blueStacked[0], 0.98, blueStacked[2]];
        const wp_placeBlue = [blueStacked[0], blueStacked[1], blueStacked[2]];
        const wp_clearBlue = [blueStacked[0], 0.96, blueStacked[2]];

        if (t < 0.18) {
          const k = smoothstep(0.0, 0.18, t);
          const targetIK = solveIK(...wp_hoverBlue);
          ik.yaw = lerp(-0.08, targetIK.yaw, k);
          ik.shoulder = lerp(0.65, targetIK.shoulder, k);
          ik.elbow = lerp(-1.06, targetIK.elbow, k);
          ik.wrist = lerp(-0.28, targetIK.wrist, k);
          cubeBlue.position.set(...blueStart);
          phaseLabel = 'Approaching Blue Cube';
        } else if (t < 0.28) {
          const k = smoothstep(0.18, 0.28, t);
          const pt = vec3Lerp(wp_hoverBlue, wp_graspBlue, k);
          ik = solveIK(...pt);
          cubeBlue.position.set(...blueStart);
          phaseLabel = 'Descending to Grasp Blue';
        } else if (t < 0.35) {
          const k = smoothstep(0.28, 0.35, t);
          ik = solveIK(...wp_graspBlue);
          gripper = lerp(1.0, 0.0, k);
          cubeBlue.position.set(...blueStart);
          phaseLabel = 'Clamping Gripper Jaws';
        } else if (t < 0.48) {
          const k = smoothstep(0.35, 0.48, t);
          const pt = vec3Lerp(wp_graspBlue, wp_liftBlue, k);
          ik = solveIK(...pt);
          gripper = 0.0;
          carryingBlue = true;
          phaseLabel = 'Lifting Blue Cube';
        } else if (t < 0.68) {
          const k = smoothstep(0.48, 0.68, t);
          const pt = vec3Lerp(wp_liftBlue, wp_transitBlue, k);
          ik = solveIK(...pt);
          gripper = 0.0;
          carryingBlue = true;
          phaseLabel = 'Transiting Over Red Base';
        } else if (t < 0.80) {
          const k = smoothstep(0.68, 0.80, t);
          const pt = vec3Lerp(wp_transitBlue, wp_placeBlue, k);
          ik = solveIK(...pt);
          gripper = 0.0;
          carryingBlue = true;
          phaseLabel = 'Placing Blue on Red';
        } else if (t < 0.88) {
          const k = smoothstep(0.80, 0.88, t);
          ik = solveIK(...wp_placeBlue);
          gripper = lerp(0.0, 1.0, k);
          cubeBlue.position.set(...blueStacked);
          phaseLabel = 'Stationary Jaw Release';
        } else {
          const k = smoothstep(0.88, 1.0, t);
          const pt = vec3Lerp(wp_placeBlue, wp_clearBlue, k);
          ik = solveIK(...pt);
          cubeBlue.position.set(...blueStacked);
          phaseLabel = 'Clearing Layer 2';
        }
        cubeGreen.position.set(...greenStart);
      } else if (p <= 0.78) {
        cubeBlue.position.set(...blueStacked);
        const t = (p - 0.61) / 0.17;
        execPct = 0.5 + t * 0.5;
        const wp_clearBlue = [blueStacked[0], 0.96, blueStacked[2]];
        const wp_hoverGreen = [greenStart[0], greenStart[1] + 0.14, greenStart[2]];
        const wp_graspGreen = [greenStart[0], greenStart[1], greenStart[2]];
        const wp_liftGreen = [greenStart[0], 1.02, greenStart[2]];
        const wp_transitGreen = [greenStacked[0], 1.02, greenStacked[2]];
        const wp_placeGreen = [greenStacked[0], greenStacked[1], greenStacked[2]];
        const wp_clearGreen = [greenStacked[0], 1.05, greenStacked[2]];

        if (t < 0.16) {
          const k = smoothstep(0.0, 0.16, t);
          ik = solveIK(...vec3Lerp(wp_clearBlue, wp_hoverGreen, k));
          cubeGreen.position.set(...greenStart);
          phaseLabel = 'Approaching Green Cube';
        } else if (t < 0.26) {
          const k = smoothstep(0.16, 0.26, t);
          ik = solveIK(...vec3Lerp(wp_hoverGreen, wp_graspGreen, k));
          cubeGreen.position.set(...greenStart);
          phaseLabel = 'Descending to Grasp Green';
        } else if (t < 0.34) {
          const k = smoothstep(0.26, 0.34, t);
          ik = solveIK(...wp_graspGreen);
          gripper = lerp(1.0, 0.0, k);
          cubeGreen.position.set(...greenStart);
          phaseLabel = 'Clamping Gripper Jaws';
        } else if (t < 0.48) {
          const k = smoothstep(0.34, 0.48, t);
          ik = solveIK(...vec3Lerp(wp_graspGreen, wp_liftGreen, k));
          gripper = 0.0;
          carryingGreen = true;
          phaseLabel = 'Lifting Green Cube';
        } else if (t < 0.66) {
          const k = smoothstep(0.48, 0.66, t);
          ik = solveIK(...vec3Lerp(wp_liftGreen, wp_transitGreen, k));
          gripper = 0.0;
          carryingGreen = true;
          phaseLabel = 'Transiting Over Tower';
        } else if (t < 0.78) {
          const k = smoothstep(0.66, 0.78, t);
          ik = solveIK(...vec3Lerp(wp_transitGreen, wp_placeGreen, k));
          gripper = 0.0;
          carryingGreen = true;
          phaseLabel = 'Placing Green at Apex';
        } else if (t < 0.86) {
          const k = smoothstep(0.78, 0.86, t);
          ik = solveIK(...wp_placeGreen);
          gripper = lerp(0.0, 1.0, k);
          cubeGreen.position.set(...greenStacked);
          phaseLabel = 'Verifying 18 Tick Stability';
        } else {
          const k = smoothstep(0.86, 1.0, t);
          ik = solveIK(...vec3Lerp(wp_placeGreen, wp_clearGreen, k));
          cubeGreen.position.set(...greenStacked);
          phaseLabel = '3 Layer Stack Complete';
        }
      } else {
        cubeBlue.position.set(...blueStacked);
        cubeGreen.position.set(...greenStacked);
        ik = solveIK(greenStacked[0], 1.05, greenStacked[2]);
        gripper = 1.0;
        execPct = 1.0;
        phaseLabel = '3 Layer Stack Verified';
      }

      yawGroup.rotation.y = ik.yaw;
      shoulderGroup.rotation.z = ik.shoulder;
      elbowGroup.rotation.z = ik.elbow;
      wristGroup.rotation.z = ik.wrist;

      const sep = 0.0335 + 0.0185 * gripper;
      jawLeft.position.z = sep;
      jawRight.position.z = -sep;

      root.updateMatrixWorld(true);
      tcpMarker.getWorldPosition(tempTcpWorld);

      if (carryingBlue) cubeBlue.position.copy(tempTcpWorld);
      if (carryingGreen) cubeGreen.position.copy(tempTcpWorld);

      const framing = getCameraFraming(p);
      camera.position.set(...framing.pos);
      camera.lookAt(...framing.target);
    }

    // 8. Synchronize Beat Visibility
    function updateSlides(p) {
      // Chapter indicator sync
      let activeChapter = 0;
      if (p >= 0.78) activeChapter = 3;
      else if (p >= 0.44) activeChapter = 2;
      else if (p >= 0.22) activeChapter = 1;
      chapterBtns.forEach((btn, idx) => {
        btn.classList.toggle('active', idx === activeChapter);
      });

      if (storyBottomBar) {
        const hideBottom = p >= 0.96;
        storyBottomBar.style.opacity = hideBottom ? '0' : '1';
      }

      // Beat 1: Hero (0.00 - 0.22)
      if (slideHero) {
        let op = 1.0;
        let y = 0;
        if (p > 0.14) {
          op = smoothstep(0.22, 0.14, p);
          y = lerp(0, -18, smoothstep(0.14, 0.22, p));
        }
        slideHero.style.opacity = String(op);
        slideHero.style.pointerEvents = op > 0.15 ? 'auto' : 'none';
        if (heroCopyCol) {
          heroCopyCol.style.transform = `translateY(${y}px)`;
        }
        if (suspenseIndicator) {
          suspenseIndicator.style.opacity = String(p < 0.05 ? 1 : smoothstep(0.10, 0.05, p));
        }
      }

      // Beat 2: Natural-Language Compiler (0.20 - 0.44)
      if (slidePrompt) {
        let op = 0;
        let y = 16;
        if (p >= 0.20 && p <= 0.25) {
          op = smoothstep(0.20, 0.25, p);
          y = lerp(16, 0, op);
        } else if (p > 0.25 && p <= 0.39) {
          op = 1.0;
          y = 0;
        } else if (p > 0.39 && p <= 0.44) {
          op = smoothstep(0.44, 0.39, p);
          y = lerp(0, -16, smoothstep(0.39, 0.44, p));
        }
        slidePrompt.style.opacity = String(op);
        slidePrompt.style.transform = `translateY(${y}px)`;
        slidePrompt.style.pointerEvents = op > 0.15 ? 'auto' : 'none';

        const fullInstruction = 'Build a 3 layer tower: stack blue on red, then green on top.';
        const typeT = Math.max(0, Math.min(1, (p - 0.24) / 0.10));
        const count = Math.floor(typeT * fullInstruction.length);
        if (instructionTypedText && op > 0.02) {
          instructionTypedText.textContent = fullInstruction.slice(0, count);
        }

        const stepThresholds = [0.4, 0.72, 0.98];
        compilerSteps.forEach((stepEl, i) => {
          stepEl.classList.toggle('is-active', typeT >= stepThresholds[i]);
        });

        if (typeT >= 1.0) {
          instructionBox?.classList.add('active-executing');
          instructionStatusPill?.classList.add('status-dispatched');
          if (instructionPillText) instructionPillText.textContent = 'Compiled · 3 subgoals dispatched';
        } else {
          instructionBox?.classList.remove('active-executing');
          instructionStatusPill?.classList.remove('status-dispatched');
          if (instructionPillText) {
            instructionPillText.textContent = typeT > 0 ? 'Parsing instruction…' : 'Awaiting prompt';
          }
        }
      }

      // Beat 3: Execution Corner HUD (0.43 - 0.79)
      if (slideRobotHud) {
        let op = 0;
        if (p >= 0.43 && p <= 0.46) op = smoothstep(0.43, 0.46, p);
        else if (p > 0.46 && p <= 0.76) op = 1.0;
        else if (p > 0.76 && p <= 0.79) op = smoothstep(0.79, 0.76, p);

        slideRobotHud.style.opacity = String(op);
        const framePct = Math.min(100, Math.round(execPct * 100));
        if (hudFrameCounter) {
          hudFrameCounter.textContent = `${framePct < 10 ? '0' + framePct : framePct} / 100`;
        }
        if (hudPhaseLabel) {
          hudPhaseLabel.textContent = phaseLabel;
        }
        if (hudProgressFill) {
          hudProgressFill.style.width = `${framePct}%`;
        }
      }

      // Beat 4: Completion & Product Launch (0.78 - 1.00)
      if (slideCtas) {
        let op = 0;
        let y = 16;
        if (p >= 0.78 && p <= 0.84) {
          op = smoothstep(0.78, 0.84, p);
          y = lerp(16, 0, op);
        } else if (p > 0.84) {
          op = 1.0;
          y = 0;
        }
        slideCtas.style.opacity = String(op);
        slideCtas.style.pointerEvents = op > 0.15 ? 'auto' : 'none';
        if (storyCtaHeroBlock) {
          storyCtaHeroBlock.style.transform = `translateY(${y}px)`;
        }
      }
    }

    function renderCurrent(p) {
      updateKinematics(p);
      updateSlides(p);
      renderer.render(scene, camera);
    }

    let ticking = false;
    let lastProgress = 0.0;

    function onScroll() {
      const rect = storyContainer.getBoundingClientRect();
      const totalScrollable = storyContainer.offsetHeight - window.innerHeight;
      if (totalScrollable <= 0) return;

      const scrolled = -rect.top;
      const p = Math.max(0, Math.min(1, scrolled / totalScrollable));
      lastProgress = p;

      if (!ticking) {
        requestAnimationFrame(() => {
          renderCurrent(lastProgress);
          ticking = false;
        });
        ticking = true;
      }
    }

    function onResize() {
      const w = window.innerWidth;
      const h = window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
      renderCurrent(lastProgress);
    }

    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onResize);

    onScroll();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initScrollRobotStory);
  } else {
    initScrollRobotStory();
  }
})();

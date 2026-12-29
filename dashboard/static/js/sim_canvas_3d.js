/**
 * Three.js 3D Viewport & Panda-style Cobot Kinematic Renderer
 * Directly ports and enhances the system from new_project_1 (RobotArm.tsx & ArenaCanvas.tsx).
 */

class SimCanvas3D {
  constructor(canvasElement) {
    this.canvas = canvasElement;
    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.controls = null;

    // Kinematic Robot Arm Groups
    this.arm = {
      base: null,
      yaw: null,
      shoulder: null,
      elbow: null,
      wrist: null,
      wristRoll: null,
      palm: null,
      jawLeft: null,
      jawRight: null,
      tcpMarker: null,
    };

    // Scene Meshes
    this.cubes = {};
    this.targetPad = null;
    this.tcpTrailLine = null;
    this.trailPoints = [];

    // Camera Rigs
    this.activeCameraView = 'orbit'; // 'orbit', 'play', 'top', 'wrist', 'table'
    this.cameraRigs = {
      orbit: { pos: [1.42, 1.28, 1.32], target: [0.06, 0.80, 0.0] },
      play: { pos: [1.22, 1.18, 1.12], target: [0.16, 0.78, 0.04] },
      top: { pos: [0.08, 3.45, 0.02], target: [0.08, 0.72, 0.0] },
      table: { pos: [1.15, 1.12, 0.92], target: [0.38, 0.76, 0.14] },
    };

    // Display Toggles
    this.showTrails = true;
    this.showSemanticLabels = true;
    this.showColliders = false;
    this.showPerceptionBoxes = true;
    this.showFrustums = true;
    this.showGrid = true;
    this.perceptionMeshes = {};
    this.sensorFrustumGroup = null;
    this.wristSensorBeam = null;
    this.plannedPathLine = null;
    this.ghostTargetMesh = null;

    // Multi-View Screen Management State (1 = single view, 2+ = split screen)
    this.mainScreens = ['studio'];
    this.paneProvider = null;

    // Live WebGL PiP Sensor Feed State
    this.hudFeedMode = 'rgb';
    this.pipFrameCounter = 0;
    this.pipSize = 160;
    this.pipCanvas = null;
    this.pipCtx = null;
    this.pipRenderTarget = null;
    this.pipReadBuffer = null;
    this.pipImageData = null;
    this.overheadSensorCam = null;
    this.wristSensorCam = null;
    this.depthMaterial = null;

    // Performance Mode ('smooth' 60 FPS optimized for laptops, or 'hd' for high-end GPUs)
    this.perfMode = localStorage.getItem('AERO_PERF_MODE') || 'smooth';

    // Kinematic joint interpolation for judder-free 60 FPS motion
    this.targetJoints = null;
    this.currentJoints = null;
    this.cubeTargets = {};

    // Colors matching monochromatic noir palette
    this.PALETTE = {
      WHITE: 0xf4f4f5,
      BLACK: 0x18181b,
      METAL: 0xa1a1aa,
      RUBBER: 0x27272a,
      GRAPHITE: 0x3f3f46,
      TRAIL: 0xffffff,
    };

    this.init();
  }

  init() {
    const container = this.canvas.parentElement || this.canvas;
    const width = container.clientWidth || window.innerWidth || 960;
    const height = container.clientHeight || window.innerHeight || 540;

    // 1. Three.js Scene & Fog (Precision Graphite)
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0c0d10);
    this.scene.fog = new THREE.Fog(0x0c0d10, 8, 22);

    // 2. Camera & Controls (40 deg FOV for well-proportioned framing)
    this.camera = new THREE.PerspectiveCamera(40, width / height, 0.04, 25);
    const initialRig = this.cameraRigs.orbit;
    this.camera.position.set(...initialRig.pos);

    // 3. WebGL Renderer with Laptop-Optimized Fillrate and Tone Mapping
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    this.renderer.setSize(width, height, false);

    // Smooth mode limits DPR to 1.2 to eliminate GPU fillrate bottlenecks on laptops
    const dprCap = this.perfMode === 'smooth' ? 1.2 : 1.75;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, dprCap));

    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = this.perfMode === 'smooth' ? THREE.PCFShadowMap : THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;

    // Orbit Controls
    if (typeof THREE.OrbitControls !== 'undefined') {
      this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
      this.controls.enableDamping = true;
      this.controls.dampingFactor = 0.08;
      this.controls.target.set(...initialRig.target);
      this.controls.minDistance = 0.6;
      this.controls.maxDistance = 5.0;
      this.controls.maxPolarAngle = Math.PI / 2 - 0.04;
    }

    // 4. Studio Lighting (StudioEnv from new_project_1)
    this.setupLighting();

    // 5. Studio Environment: Floor, Table, Target Zone
    this.setupEnvironment();

    // 6. Articulated Panda Robot Arm (RobotArm.tsx from new_project_1)
    this.buildRobotArm();

    // 7. TCP Trajectory Trail & Planned Preview
    this.setupTrailLine();
    this.setupPlannedPreview();

    // 8. 3D Sensor Visualizations & Live Sensor Cameras
    this.setupSensorVisualizations();
    this.setupSensorCameras();

    // 9. Initial Default Blocks (Guarantees blocks render instantly on scene load without network wait)
    this.initDefaultBlocks();

    // Dynamic Viewport Resize Observer for seamless full-space filling
    if (window.ResizeObserver && this.canvas.parentElement) {
      this.resizeObserver = new ResizeObserver(() => {
        this.onWindowResize();
      });
      this.resizeObserver.observe(this.canvas.parentElement);
    }
    window.addEventListener('resize', () => this.onWindowResize());

    // Trigger initial adjustment once DOM is fully rendered
    setTimeout(() => this.onWindowResize(), 60);

    // Initialize Theme (Graphite, Midnight, Light Engineering, or High Contrast)
    const activeTheme = (typeof document !== 'undefined' && document.documentElement.getAttribute('data-theme')) || 'graphite';
    this.setTheme(activeTheme);

    // Animation Loop
    this.animate();
  }

  _buildObjectGeometry(shape, dimensions) {
    const dims = Array.isArray(dimensions) && dimensions.length === 3 ? dimensions : null;
    if (shape === 'disk' || shape === 'cylinder') {
      const r = dims ? Math.max(0.012, 0.5 * Math.max(dims[0], dims[2])) : 0.032;
      const h = dims ? Math.max(0.012, dims[1]) : 0.022;
      return new THREE.CylinderGeometry(r, r, h, 28);
    }
    if (shape === 'sphere') {
      const r = dims ? Math.max(0.012, 0.5 * Math.max(dims[0], dims[1], dims[2])) : 0.025;
      return new THREE.SphereGeometry(r, 24, 20);
    }
    if (shape === 'pyramid') {
      const g = new THREE.ConeGeometry(0.036, 0.055, 4);
      g.rotateY(Math.PI / 4);
      return g;
    }
    if (dims) {
      return new THREE.BoxGeometry(dims[0], dims[1], dims[2]);
    }
    return new THREE.BoxGeometry(0.055, 0.055, 0.055);
  }

  // Dynamic Block & Shape Management
  updateBlocks(blocks) {
    if (!blocks || !Array.isArray(blocks)) return;
    const activeIds = new Set(blocks.map((b) => b.id));
    Object.keys(this.cubes).forEach((oldId) => {
      if (!activeIds.has(oldId)) {
        const oldMesh = this.cubes[oldId];
        this.scene.remove(oldMesh);
        if (oldMesh.geometry) oldMesh.geometry.dispose();
        if (oldMesh.material) oldMesh.material.dispose();
        delete this.cubes[oldId];
        if (this.cubeTargets) delete this.cubeTargets[oldId];
      }
    });

    blocks.forEach((b) => {
      const targetShape = b.shape || 'cube';
      const dims = b.dimensions || null;
      const geomKey = `${targetShape}:${dims ? dims.join(',') : 'default'}`;
      let mesh = this.cubes[b.id];
      const hex = parseInt(b.color.replace('#', '0x'), 16);
      const colorObj = new THREE.Color(hex);

      if (mesh && mesh.userData && mesh.userData.geomKey !== geomKey) {
        this.scene.remove(mesh);
        if (mesh.geometry) mesh.geometry.dispose();
        if (mesh.material) mesh.material.dispose();
        mesh = null;
      }

      if (!mesh) {
        const geo = this._buildObjectGeometry(targetShape, dims);
        const mat = new THREE.MeshStandardMaterial({
          color: colorObj,
          roughness: targetShape === 'sphere' ? 0.16 : 0.22,
          metalness: 0.0,
          emissive: colorObj,
          emissiveIntensity: 0.36,
        });
        mesh = new THREE.Mesh(geo, mat);
        mesh.userData = { shape: targetShape, geomKey };
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.position.set(b.position[0], b.position[1], b.position[2]);

        if (targetShape !== 'sphere') {
          const edges = new THREE.EdgesGeometry(geo);
          const edgeLine = new THREE.LineSegments(
            edges,
            new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.55, linewidth: 1.5 })
          );
          mesh.add(edgeLine);
        }

        this.scene.add(mesh);
        this.cubes[b.id] = mesh;
      } else {
        // Dynamically update material color if changed or re-spawned
        if (mesh.material && mesh.material.color && mesh.material.color.getHex() !== hex) {
          mesh.material.color.setHex(hex);
          if (mesh.material.emissive) {
            mesh.material.emissive.setHex(hex);
            mesh.material.emissiveIntensity = 0.38;
          }
        }
      }

      if (!this.cubeTargets) this.cubeTargets = {};
      this.cubeTargets[b.id] = {
        pos: b.position,
        rot: b.rotation || [0, 0, 0, 1],
      };
    });
  }

  // Pre-instantiate canonical blocks so tabletop is populated the moment DOM mounts
  initDefaultBlocks() {
    const DEFAULT_BLOCKS = [
      { id: 'block_magenta', name: 'Red Cube', color: '#FF1E27', position: [0.26, 0.7535, 0.12], rotation: [0, 0, 0, 1] },
      { id: 'block_cyan', name: 'Blue Cube', color: '#1E60FF', position: [0.24, 0.7535, -0.18], rotation: [0, 0, 0, 1] },
      { id: 'block_yellow', name: 'Yellow Cube', color: '#FFC300', position: [0.21, 0.7535, -0.05], rotation: [0, 0, 0, 1] },
      { id: 'block_emerald', name: 'Green Cube', color: '#00B341', position: [0.22, 0.7535, 0.24], rotation: [0, 0, 0, 1] },
      { id: 'block_orange', name: 'Orange Cube', color: '#FF5500', position: [0.34, 0.7535, -0.06], rotation: [0, 0, 0, 1] },
      { id: 'block_purple', name: 'Purple Cube', color: '#9333EA', position: [0.20, 0.7535, -0.27], rotation: [0, 0, 0, 1] },
    ];
    this.updateBlocks(DEFAULT_BLOCKS);
  }

  toggleTrails(show) {
    this.showTrails = (show !== undefined ? !!show : !this.showTrails);
    if (this.tcpTrailLine) this.tcpTrailLine.visible = this.showTrails;
    return this.showTrails;
  }

  toggleFrustums(show) {
    this.showFrustums = (show !== undefined ? !!show : !this.showFrustums);
    if (this.sensorFrustumGroup) this.sensorFrustumGroup.visible = this.showFrustums;
    if (this.wristSensorBeam) this.wristSensorBeam.visible = this.showFrustums;
    return this.showFrustums;
  }

  togglePerceptionBoxes(show) {
    this.showPerceptionBoxes = (show !== undefined ? !!show : !this.showPerceptionBoxes);
    Object.values(this.perceptionMeshes).forEach((m) => {
      m.visible = this.showPerceptionBoxes;
    });
    return this.showPerceptionBoxes;
  }

  toggleGrid(show) {
    this.showGrid = (show !== undefined ? !!show : !this.showGrid);
    if (this.gridHelper) this.gridHelper.visible = this.showGrid;
    return this.showGrid;
  }

  setTheme(themeName) {
    this.currentTheme = themeName || 'graphite';
    let bgColor = 0x0c0d10;
    let floorColor = 0x08090c;
    let tableColor = 0x161920;
    let trimColor = 0x222630;
    let grid1 = 0x353c4a;
    let grid2 = 0x161920;
    let ambIntensity = 0.45;
    let hemiSky = 0xcfd8dc;
    let hemiGround = 0x161920;
    let hemiIntensity = 0.75;

    if (themeName === 'graphite' || themeName === 'monochrome' || themeName === 'cyberpunk') {
      bgColor = 0x0c0d10;
      floorColor = 0x08090c;
      tableColor = 0x161920;
      trimColor = 0x222630;
      grid1 = 0x353c4a;
      grid2 = 0x161920;
      ambIntensity = 0.45;
      hemiSky = 0xcfd8dc;
      hemiGround = 0x161920;
      hemiIntensity = 0.75;
    } else if (themeName === 'midnight' || themeName === 'high-contrast') {
      bgColor = 0x080d18;
      floorColor = 0x050912;
      tableColor = 0x0f182a;
      trimColor = 0x1d2d48;
      grid1 = 0x264470;
      grid2 = 0x0f182a;
      ambIntensity = 0.45;
      hemiSky = 0x93c5fd;
      hemiGround = 0x0f182a;
      hemiIntensity = 0.75;
    } else if (themeName === 'light') {
      bgColor = 0xeef1f5;
      floorColor = 0xe2e6ee;
      tableColor = 0xfafbfd;
      trimColor = 0xcfd6e2;
      grid1 = 0x9aa4b5;
      grid2 = 0xdce1ea;
      ambIntensity = 0.65;
      hemiSky = 0xffffff;
      hemiGround = 0xcbd5e1;
      hemiIntensity = 0.85;
    } else if (themeName === 'solar-light' || themeName === 'solar-amber') {
      bgColor = 0xf5f2eb;
      floorColor = 0xe8e2d5;
      tableColor = 0xfefcf8;
      trimColor = 0xd5c9b3;
      grid1 = 0xb89660;
      grid2 = 0xe3dac8;
      ambIntensity = 0.65;
      hemiSky = 0xfffbeb;
      hemiGround = 0xebd9c6;
      hemiIntensity = 0.85;
    }

    if (this.scene) {
      if (this.scene.background) this.scene.background.setHex(bgColor);
      if (this.scene.fog) {
        this.scene.fog.color.setHex(bgColor);
        this.scene.fog.near = 7;
        this.scene.fog.far = 24;
      }
    }

    if (this.floorMat) this.floorMat.color.setHex(floorColor);
    if (this.tableMat) this.tableMat.color.setHex(tableColor);
    if (this.trimMat) this.trimMat.color.setHex(trimColor);

    if (this.gridHelper && this.scene) {
      this.scene.remove(this.gridHelper);
      if (this.gridHelper.geometry) this.gridHelper.geometry.dispose();
      if (this.gridHelper.material) this.gridHelper.material.dispose();
      this.gridHelper = new THREE.GridHelper(16, 32, grid1, grid2);
      this.gridHelper.position.y = 0.001;
      this.gridHelper.matrixAutoUpdate = false;
      this.gridHelper.updateMatrix();
      this.gridHelper.visible = (this.showGrid !== false);
      this.scene.add(this.gridHelper);
    }

    if (this.ambLight) this.ambLight.intensity = ambIntensity;
    if (this.hemiLight) {
      this.hemiLight.color.setHex(hemiSky);
      this.hemiLight.groundColor.setHex(hemiGround);
      this.hemiLight.intensity = hemiIntensity;
    }
  }

  setupLighting() {
    // Procedural Studio Softbox Environment Map (IBL) for realistic metallic & satin reflections
    if (typeof THREE.PMREMGenerator !== 'undefined') {
      try {
        const pmrem = new THREE.PMREMGenerator(this.renderer);
        const envScene = new THREE.Scene();
        envScene.background = new THREE.Color(0x161922);

        const overheadPanel = new THREE.Mesh(
          new THREE.PlaneGeometry(6, 6),
          new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide })
        );
        overheadPanel.position.set(0, 4.5, 0);
        overheadPanel.rotation.x = Math.PI / 2;
        envScene.add(overheadPanel);

        const keyPanel = new THREE.Mesh(
          new THREE.PlaneGeometry(4, 3),
          new THREE.MeshBasicMaterial({ color: 0xf8fafc, side: THREE.DoubleSide })
        );
        keyPanel.position.set(4.0, 2.4, 3.5);
        keyPanel.lookAt(0, 0.8, 0);
        envScene.add(keyPanel);

        const coolFill = new THREE.Mesh(
          new THREE.PlaneGeometry(5, 3),
          new THREE.MeshBasicMaterial({ color: 0x7dd3fc, side: THREE.DoubleSide })
        );
        coolFill.position.set(-4.5, 2.0, -2.5);
        coolFill.lookAt(0, 0.8, 0);
        envScene.add(coolFill);

        this.scene.environment = pmrem.fromScene(envScene, 0.04).texture;
        pmrem.dispose();
      } catch (e) { }
    }

    const hemiLight = new THREE.HemisphereLight(0xe2e8f0, 0x18181b, 0.85);
    this.scene.add(hemiLight);
    this.hemiLight = hemiLight;

    const ambLight = new THREE.AmbientLight(0xffffff, 0.35);
    this.scene.add(ambLight);
    this.ambLight = ambLight;

    // Key Spotlight aimed directly at tabletop workcell
    const keySpot = new THREE.SpotLight(0xffffff, 2.6);
    keySpot.position.set(1.6, 3.2, 1.5);
    keySpot.target.position.set(0.06, 0.78, 0.0);
    keySpot.angle = 0.65;
    keySpot.penumbra = 0.55;
    keySpot.castShadow = true;
    const shadowSize = this.perfMode === 'smooth' ? 1024 : 2048;
    keySpot.shadow.mapSize.width = shadowSize;
    keySpot.shadow.mapSize.height = shadowSize;
    keySpot.shadow.bias = -0.0005;
    keySpot.shadow.camera.near = 0.5;
    keySpot.shadow.camera.far = 6.0;
    this.scene.add(keySpot);
    this.scene.add(keySpot.target);
    this.keySpot = keySpot;

    // Fill Spotlight
    const fillSpot = new THREE.SpotLight(0xdbeafe, 1.25);
    fillSpot.position.set(-1.8, 2.6, 1.3);
    fillSpot.target.position.set(0.06, 0.78, 0.0);
    fillSpot.angle = 0.78;
    fillSpot.penumbra = 0.85;
    this.scene.add(fillSpot);
    this.scene.add(fillSpot.target);

    // Rim light separating black servos & chassis from background
    const rimLight = new THREE.DirectionalLight(0xf1f5f9, 0.75);
    rimLight.position.set(-1.5, 2.4, -2.0);
    this.scene.add(rimLight);
  }

  setupEnvironment() {
    // 1. Grid Floor (Monochrome Zinc Grid)
    const gridHelper = new THREE.GridHelper(16, 32, 0x3f3f46, 0x18181b);
    gridHelper.position.y = 0.001;
    gridHelper.matrixAutoUpdate = false;
    gridHelper.updateMatrix();
    this.scene.add(gridHelper);
    this.gridHelper = gridHelper;

    // Floor Contact Shadow Plane (Pure Noir)
    const floorGeo = new THREE.PlaneGeometry(16, 16);
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0x09090b,
      roughness: 0.95,
      metalness: 0.05,
    });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    floor.matrixAutoUpdate = false;
    floor.updateMatrix();
    this.scene.add(floor);
    this.floorMat = floorMat;

    // 2. Workcell Table (dimensions: 1.4m x 0.08m x 0.9m at Y=0.72m top)
    const tableTopGeo = new THREE.BoxGeometry(1.4, 0.08, 0.9);
    const tableMat = new THREE.MeshStandardMaterial({
      color: 0x18181b,
      roughness: 0.4,
      metalness: 0.3,
    });
    const tableTop = new THREE.Mesh(tableTopGeo, tableMat);
    tableTop.position.set(0.0, 0.68, 0.0);
    tableTop.receiveShadow = true;
    tableTop.castShadow = true;
    tableTop.matrixAutoUpdate = false;
    tableTop.updateMatrix();
    this.scene.add(tableTop);
    this.tableMat = tableMat;

    // Table Rim Bevel Trim (Zinc Metallic Accent)
    const trimGeo = new THREE.BoxGeometry(1.42, 0.02, 0.92);
    const trimMat = new THREE.MeshStandardMaterial({
      color: 0x27272a,
      roughness: 0.25,
      metalness: 0.7,
    });
    const trim = new THREE.Mesh(trimGeo, trimMat);
    trim.position.set(0.0, 0.71, 0.0);
    trim.matrixAutoUpdate = false;
    trim.updateMatrix();
    this.scene.add(trim);
    this.trimMat = trimMat;

    // 4 Brushed Steel Table Legs
    const legGeo = new THREE.CylinderGeometry(0.032, 0.032, 0.64, 16);
    const legMat = new THREE.MeshStandardMaterial({ color: 0x52525b, metalness: 0.85, roughness: 0.3 });
    const legOffsets = [
      [0.64, 0.32, 0.39],
      [-0.64, 0.32, 0.39],
      [0.64, 0.32, -0.39],
      [-0.64, 0.32, -0.39],
    ];
    legOffsets.forEach(([lx, ly, lz]) => {
      const leg = new THREE.Mesh(legGeo, legMat);
      leg.position.set(lx, ly, lz);
      leg.castShadow = true;
      leg.matrixAutoUpdate = false;
      leg.updateMatrix();
      this.scene.add(leg);
    });

    // 3. ESD Workbench Lab Mat (5 cm calibration grid across active workcell)
    const matTexCanvas = document.createElement('canvas');
    matTexCanvas.width = 512;
    matTexCanvas.height = 384;
    const mctx = matTexCanvas.getContext('2d');
    mctx.fillStyle = '#14171f';
    mctx.fillRect(0, 0, 512, 384);
    mctx.strokeStyle = 'rgba(56, 189, 248, 0.14)';
    mctx.lineWidth = 1;
    const stepX = 512 / 18;
    const stepY = 384 / 14;
    for (let i = 1; i < 18; i++) {
      mctx.beginPath();
      mctx.moveTo(i * stepX, 12);
      mctx.lineTo(i * stepX, 372);
      mctx.stroke();
    }
    for (let j = 1; j < 14; j++) {
      mctx.beginPath();
      mctx.moveTo(12, j * stepY);
      mctx.lineTo(500, j * stepY);
      mctx.stroke();
    }
    mctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
    mctx.lineWidth = 2;
    mctx.strokeRect(12, 12, 488, 360);
    // Subtle center workcell reticle
    mctx.beginPath();
    mctx.moveTo(246, 192);
    mctx.lineTo(266, 192);
    mctx.moveTo(256, 182);
    mctx.lineTo(256, 202);
    mctx.stroke();

    const matTex = new THREE.CanvasTexture(matTexCanvas);
    matTex.anisotropy = 4;
    const labMat = new THREE.Mesh(
      new THREE.PlaneGeometry(0.92, 0.70),
      new THREE.MeshStandardMaterial({
        map: matTex,
        roughness: 0.72,
        metalness: 0.08,
      })
    );
    labMat.rotation.x = -Math.PI / 2;
    labMat.position.set(0.04, 0.7204, 0.0);
    labMat.receiveShadow = true;
    labMat.matrixAutoUpdate = false;
    labMat.updateMatrix();
    this.scene.add(labMat);

    // 4. Overhead Stereo Camera Bar & Vertical Stanchion Rig at (0.08, 1.85, 0.0)
    const camRigGroup = new THREE.Group();
    const rigMetalMat = new THREE.MeshStandardMaterial({ color: 0x27272a, metalness: 0.75, roughness: 0.3 });
    const lensGlassMat = new THREE.MeshStandardMaterial({ color: 0x090d16, metalness: 0.9, roughness: 0.1 });

    // Vertical rear mast from back table edge up to camera bar
    const rearPost = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.014, 1.16, 14), rigMetalMat);
    rearPost.position.set(0.08, 1.30, -0.43);
    camRigGroup.add(rearPost);
    // Horizontal cantilever arm to (0.08, 1.86, 0.0)
    const boomArm = new THREE.Mesh(new THREE.BoxGeometry(0.024, 0.022, 0.45), rigMetalMat);
    boomArm.position.set(0.08, 1.87, -0.215);
    camRigGroup.add(boomArm);
    // Stereo camera bar housing (sits at Y=1.855, above optical center Y=1.835)
    const camBar = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.024, 0.036), rigMetalMat);
    camBar.position.set(0.08, 1.855, 0.0);
    camRigGroup.add(camBar);
    [-0.042, 0.042].forEach((lx) => {
      const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.009, 0.009, 0.012, 16), lensGlassMat);
      lens.position.set(0.08 + lx, 1.842, 0.0);
      camRigGroup.add(lens);
    });
    const camStatusDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.004, 10, 10),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
    );
    camStatusDot.position.set(0.08, 1.855, 0.020);
    camRigGroup.add(camStatusDot);
    this.scene.add(camRigGroup);

    // 5. Clean, unmarked tabletop (all target spot decals removed)
    this.targetPads = [];
    this.targetPad = null;
  }

  _createFeetechSTS3215(hasHorn = true, hornColor = 0x94a3b8) {
    const group = new THREE.Group();

    // 1. Matte black injection-molded composite body (45.2mm x 24.7mm x 35.0mm)
    const bodyMat = new THREE.MeshStandardMaterial({
      color: 0x17191e,
      roughness: 0.65,
      metalness: 0.18,
    });
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.0452, 0.0247, 0.035), bodyMat);
    body.castShadow = true;
    body.receiveShadow = true;
    group.add(body);

    // Stepped upper gearhead cap (iconic STS3215 profile)
    const cap = new THREE.Mesh(new THREE.BoxGeometry(0.0454, 0.006, 0.0352), bodyMat);
    cap.position.set(0.0, 0.011, 0.0);
    group.add(cap);

    // 4 Corner Mounting Flanges + Stainless M2.5 Socket Cap Screws
    const flangeMat = new THREE.MeshStandardMaterial({ color: 0x1e222a, roughness: 0.55, metalness: 0.25 });
    const screwMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.2, metalness: 0.95 });
    for (const sx of [-1, 1]) {
      const ear = new THREE.Mesh(new THREE.BoxGeometry(0.0055, 0.0032, 0.035), flangeMat);
      ear.position.set(sx * 0.0248, -0.004, 0.0);
      group.add(ear);
      for (const sz of [-1, 1]) {
        const bolt = new THREE.Mesh(new THREE.CylinderGeometry(0.0016, 0.0016, 0.0045, 10), screwMat);
        bolt.position.set(sx * 0.0248, -0.0032, sz * 0.0115);
        group.add(bolt);
      }
    }

    // 2. Anodized aluminum heatsink center band with cooling fins
    const heatSinkMat = new THREE.MeshStandardMaterial({
      color: 0x3b4252,
      roughness: 0.28,
      metalness: 0.85,
    });
    const heatSink = new THREE.Mesh(new THREE.BoxGeometry(0.0458, 0.021, 0.014), heatSinkMat);
    heatSink.position.y = -0.001;
    group.add(heatSink);

    const finMat = new THREE.MeshStandardMaterial({ color: 0x111317, roughness: 0.5, metalness: 0.8 });
    for (let f = -2; f <= 2; f++) {
      const fin = new THREE.Mesh(new THREE.BoxGeometry(0.0462, 0.0214, 0.0013), finMat);
      fin.position.set(0.0, -0.001, f * 0.0026);
      group.add(fin);
    }

    // Subtle Feetech STS3215 Spec Badge on side
    const labelMesh = new THREE.Mesh(
      new THREE.BoxGeometry(0.001, 0.010, 0.022),
      new THREE.MeshStandardMaterial({ color: 0x0ea5e9, roughness: 0.4, metalness: 0.2 })
    );
    labelMesh.position.set(0.0228, 0.001, 0.0);
    group.add(labelMesh);

    // 3. Stepped Output Spline Gearbox Boss
    const collarMat = new THREE.MeshStandardMaterial({ color: 0x1f242d, roughness: 0.38, metalness: 0.82 });
    const boss = new THREE.Mesh(new THREE.CylinderGeometry(0.0115, 0.012, 0.0045, 20), collarMat);
    boss.position.set(0.0115, 0.0155, 0.0);
    group.add(boss);

    const spline = new THREE.Mesh(new THREE.CylinderGeometry(0.0042, 0.0042, 0.004, 16), screwMat);
    spline.position.set(0.0115, 0.0182, 0.0);
    group.add(spline);

    // 4. Machined Aluminum 25T Horn Disc with 4 Radial Fasteners + Center Lock Bolt
    if (hasHorn) {
      const hornMat = new THREE.MeshStandardMaterial({
        color: hornColor,
        roughness: 0.22,
        metalness: 0.88,
      });
      const horn = new THREE.Mesh(new THREE.CylinderGeometry(0.0135, 0.0135, 0.0032, 24), hornMat);
      horn.position.set(0.0115, 0.0195, 0.0);
      group.add(horn);

      const centerScrew = new THREE.Mesh(new THREE.CylinderGeometry(0.0028, 0.0028, 0.0042, 12), screwMat);
      centerScrew.position.set(0.0115, 0.0202, 0.0);
      group.add(centerScrew);

      for (let h = 0; h < 4; h++) {
        const ha = (h * Math.PI) / 2;
        const hBolt = new THREE.Mesh(new THREE.CylinderGeometry(0.0013, 0.0013, 0.0038, 8), screwMat);
        hBolt.position.set(0.0115 + Math.cos(ha) * 0.0092, 0.0198, Math.sin(ha) * 0.0092);
        group.add(hBolt);
      }
    }

    // 5. Rear Dual 3-Pin JST TTL Bus Ports & 3-Conductor Ribbon Lead
    const connMat = new THREE.MeshStandardMaterial({ color: 0xe5e7eb, roughness: 0.45 });
    const socket = new THREE.Mesh(new THREE.BoxGeometry(0.007, 0.0065, 0.017), connMat);
    socket.position.set(-0.021, -0.0085, 0.0);
    group.add(socket);

    const wireColors = [0xef4444, 0x18181b, 0xf8fafc];
    wireColors.forEach((wc, idx) => {
      const wMesh = new THREE.Mesh(
        new THREE.CylinderGeometry(0.0009, 0.0009, 0.020, 6),
        new THREE.MeshStandardMaterial({ color: wc, roughness: 0.7 })
      );
      wMesh.position.set(-0.026, -0.0085, (idx - 1) * 0.0036);
      wMesh.rotation.z = Math.PI / 2;
      group.add(wMesh);
    });

    return group;
  }

  _createTaperedLinkShape(length, rStart, rEnd, cutout = true) {
    const shape = new THREE.Shape();
    shape.absarc(0, 0, rStart, Math.PI * 0.5, Math.PI * 1.5, false);
    shape.lineTo(length, -rEnd);
    shape.absarc(length, 0, rEnd, -Math.PI * 0.5, Math.PI * 0.5, false);
    shape.lineTo(0, rStart);

    if (cutout && length > 0.14) {
      const hole = new THREE.Path();
      const x0 = 0.048;
      const x1 = length - 0.048;
      const hw0 = rStart * 0.44;
      const hw1 = rEnd * 0.44;
      hole.moveTo(x0, hw0);
      hole.lineTo(x1, hw1);
      hole.lineTo(x1, -hw1);
      hole.lineTo(x0, -hw0);
      hole.closePath();
      shape.holes.push(hole);
    }
    return shape;
  }

  _createSO101JawMesh(isLeft, frameMat, padMat, metalMat) {
    const jawGroup = new THREE.Group();

    // Sculpted SO-101 tapered finger profile in X-Z plane (extruded in Y)
    // Inner gripping face sits toward z = 0 (at local z = -0.004 for left, +0.004 for right)
    const sign = isLeft ? 1 : -1;
    const fingerShape = new THREE.Shape();
    fingerShape.moveTo(-0.044, sign * 0.004);
    fingerShape.lineTo(0.024, sign * 0.004);
    fingerShape.lineTo(0.046, sign * 0.006);
    fingerShape.lineTo(0.046, sign * 0.011);
    fingerShape.lineTo(0.018, sign * 0.017);
    fingerShape.lineTo(-0.036, sign * 0.018);
    fingerShape.lineTo(-0.046, sign * 0.012);
    fingerShape.closePath();

    const geo = new THREE.ExtrudeGeometry(fingerShape, {
      depth: 0.032,
      bevelEnabled: true,
      bevelThickness: 0.0018,
      bevelSize: 0.0015,
      bevelSegments: 2,
    });
    // ExtrudeGeometry extrudes along +Z; rotate so shape X->X, shape Y->Z, depth->Y
    geo.rotateX(Math.PI / 2);
    geo.translate(0, 0.016, 0);

    const fingerMesh = new THREE.Mesh(geo, frameMat);
    fingerMesh.castShadow = true;
    fingerMesh.receiveShadow = true;
    jawGroup.add(fingerMesh);

    // Machined linear carriage block on back of finger
    const carriage = new THREE.Mesh(new THREE.BoxGeometry(0.024, 0.026, 0.011), metalMat);
    carriage.position.set(-0.034, 0.0, sign * 0.011);
    carriage.castShadow = true;
    jawGroup.add(carriage);

    // Two M3 mounting screws on carriage
    const screwMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.95, roughness: 0.15 });
    for (const sy of [-0.008, 0.008]) {
      const bolt = new THREE.Mesh(new THREE.CylinderGeometry(0.0018, 0.0018, 0.014, 10), screwMat);
      bolt.rotation.x = Math.PI / 2;
      bolt.position.set(-0.034, sy, sign * 0.011);
      jawGroup.add(bolt);
    }

    // Ribbed high-friction TPU/Silicone Gripper Pad on inner face
    const padBase = new THREE.Mesh(new THREE.BoxGeometry(0.048, 0.028, 0.004), padMat);
    padBase.position.set(0.008, 0.0, -sign * 0.0055);
    jawGroup.add(padBase);

    for (let g = -2; g <= 2; g++) {
      const rib = new THREE.Mesh(new THREE.BoxGeometry(0.0032, 0.026, 0.0016), padMat);
      rib.position.set(0.008 + g * 0.009, 0.0, -sign * 0.0076);
      jawGroup.add(rib);
    }

    return jawGroup;
  }

  buildRobotArm() {
    // Mount position: [-0.28, 0.72, 0]
    const root = new THREE.Group();
    root.position.set(-0.28, 0.72, 0.0);
    this.arm.base = root;

    // Materials Palette matching authentic LeRobot SO-ARM101 two-tone 3D-printed PLA/PETG & CNC Hardware
    const petgDarkMat = new THREE.MeshStandardMaterial({ color: 0x1b1f27, roughness: 0.58, metalness: 0.14 });
    const petgWarmMat = new THREE.MeshStandardMaterial({ color: 0xd9dee7, roughness: 0.46, metalness: 0.06 });
    const petgAccentMat = new THREE.MeshStandardMaterial({ color: 0x0ea5e9, roughness: 0.38, metalness: 0.25 });
    const metalMat = new THREE.MeshStandardMaterial({ color: 0xb0bac9, metalness: 0.90, roughness: 0.20 });
    const fastenerMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.95, roughness: 0.14 });
    const rubberMat = new THREE.MeshStandardMaterial({ color: 0x10b981, roughness: 0.90, metalness: 0.04 });
    const hornColor = 0xcbd5e1;

    // 1. Desk Mount Plate (octagonal with 4 stainless M4 corner bolts)
    const basePlate = new THREE.Mesh(new THREE.CylinderGeometry(0.092, 0.096, 0.016, 8), petgDarkMat);
    basePlate.position.y = 0.008;
    basePlate.castShadow = true;
    basePlate.receiveShadow = true;
    root.add(basePlate);

    // 4 Corner Mounting Screws on tabletop flange
    for (let i = 0; i < 4; i++) {
      const angle = (i * Math.PI) / 2 + Math.PI / 4;
      const bx = Math.cos(angle) * 0.076;
      const bz = Math.sin(angle) * 0.076;
      const bolt = new THREE.Mesh(new THREE.CylinderGeometry(0.0035, 0.0035, 0.004, 8), fastenerMat);
      bolt.position.set(bx, 0.017, bz);
      root.add(bolt);
    }

    // Side-mounted Waveshare bus adapter PCB plate
    const pcbMount = new THREE.Mesh(new THREE.BoxGeometry(0.044, 0.005, 0.068), new THREE.MeshStandardMaterial({ color: 0x064e3b, roughness: 0.4 }));
    pcbMount.position.set(-0.068, 0.012, 0.0);
    root.add(pcbMount);

    const pcbLed = new THREE.Mesh(new THREE.SphereGeometry(0.0025, 8, 8), new THREE.MeshBasicMaterial({ color: 0x10b981 }));
    pcbLed.position.set(-0.078, 0.016, 0.022);
    root.add(pcbLed);

    // Upright Pedestal Tower with weight-saving ribbing
    const pedestalTower = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.068, 0.076, 24), petgDarkMat);
    pedestalTower.position.y = 0.054;
    pedestalTower.castShadow = true;
    root.add(pedestalTower);

    // Embedded Feetech STS3215 #1 (Base Yaw Motor)
    const servo1 = this._createFeetechSTS3215(true, hornColor);
    servo1.position.set(0.0, 0.088, 0.0);
    servo1.rotation.y = Math.PI / 2;
    servo1.rotation.z = Math.PI;
    root.add(servo1);

    // Base Turntable Bearing Collar (at Pedestal Height 0.11m)
    const flange = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.048, 0.008, 32), metalMat);
    flange.position.y = 0.106;
    root.add(flange);

    // 2. Base Yaw Turntable Group (at Pedestal Height 0.11m)
    const yawGroup = new THREE.Group();
    yawGroup.position.set(0.0, 0.11, 0.0);
    root.add(yawGroup);
    this.arm.yaw = yawGroup;

    // Dual-clevis Shoulder Bracket (SO-ARM100 U-fork with side lightening cutouts)
    const shoulderForkBase = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.046, 0.014, 24), petgDarkMat);
    shoulderForkBase.position.y = 0.007;
    yawGroup.add(shoulderForkBase);

    // Dual upright clevis ears
    const leftEar = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.064, 0.044), petgDarkMat);
    leftEar.position.set(0.0, 0.038, 0.036);
    yawGroup.add(leftEar);

    const rightEar = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.064, 0.044), petgDarkMat);
    rightEar.position.set(0.0, 0.038, -0.036);
    yawGroup.add(rightEar);

    // Feetech STS3215 #2 (Shoulder Lift Motor) housed in left clevis
    const servo2 = this._createFeetechSTS3215(true, hornColor);
    servo2.position.set(0.0, 0.038, 0.036);
    servo2.rotation.x = Math.PI / 2;
    yawGroup.add(servo2);

    // Passive Pivot Bearing Cap on right clevis
    const bearingCap = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.008, 16), metalMat);
    bearingCap.rotation.x = Math.PI / 2;
    bearingCap.position.set(0.0, 0.038, -0.045);
    yawGroup.add(bearingCap);

    // 3. Shoulder Group (Pitches in Z at Y=0.038m above yaw turntable)
    const shoulderGroup = new THREE.Group();
    shoulderGroup.position.set(0.0, 0.038, 0.0);
    yawGroup.add(shoulderGroup);
    this.arm.shoulder = shoulderGroup;

    // Upper Arm Link (length 0.38m along local X)
    // Solid beveled SO-ARM101 tapered 3D-printed body (zero hollow gaps)
    const upperShape = this._createTaperedLinkShape(0.38, 0.027, 0.023, false);
    const upperBodyGeo = new THREE.ExtrudeGeometry(upperShape, {
      depth: 0.040,
      bevelEnabled: true,
      bevelThickness: 0.0018,
      bevelSize: 0.0015,
      bevelSegments: 2,
    });
    const upperBody = new THREE.Mesh(upperBodyGeo, petgWarmMat);
    upperBody.position.set(0.0, 0.0, -0.020);
    upperBody.castShadow = true;
    upperBody.receiveShadow = true;
    shoulderGroup.add(upperBody);

    // Flush stainless M3 assembly bolts & accent spine along upper arm
    for (let r = 0; r < 4; r++) {
      const rx = 0.065 + r * 0.082;
      const boltPin = new THREE.Mesh(new THREE.CylinderGeometry(0.0032, 0.0032, 0.0445, 12), metalMat);
      boltPin.rotation.x = Math.PI / 2;
      boltPin.position.set(rx, (r % 2 === 0 ? 0.013 : -0.013), 0.0);
      shoulderGroup.add(boltPin);
    }
    const upperAccentCap = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.005, 0.043), petgAccentMat);
    upperAccentCap.position.set(0.19, 0.025, 0.0);
    shoulderGroup.add(upperAccentCap);

    // 3-wire TTL daisy-chain ribbon cable routed along upper arm
    const cableHarness = new THREE.Mesh(new THREE.BoxGeometry(0.31, 0.003, 0.008), new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.8 }));
    cableHarness.position.set(0.19, 0.029, 0.012);
    shoulderGroup.add(cableHarness);

    // Feetech STS3215 #3 (Elbow Flex Motor) at X=0.38m + Opposite Bearing Cap
    const servo3 = this._createFeetechSTS3215(true, hornColor);
    servo3.position.set(0.38, 0.0, 0.032);
    servo3.rotation.x = Math.PI / 2;
    shoulderGroup.add(servo3);
    const elbowCap = new THREE.Mesh(new THREE.CylinderGeometry(0.013, 0.013, 0.007, 18), metalMat);
    elbowCap.rotation.x = Math.PI / 2;
    elbowCap.position.set(0.38, 0.0, -0.027);
    shoulderGroup.add(elbowCap);

    // 4. Elbow Group (at X=0.38m of upper arm)
    const elbowGroup = new THREE.Group();
    elbowGroup.position.set(0.38, 0.0, 0.0);
    shoulderGroup.add(elbowGroup);
    this.arm.elbow = elbowGroup;

    // Forearm Link (length 0.32m along local X) — Solid beveled SO-101 tapered body
    const forearmShape = this._createTaperedLinkShape(0.32, 0.023, 0.019, false);
    const forearmBodyGeo = new THREE.ExtrudeGeometry(forearmShape, {
      depth: 0.034,
      bevelEnabled: true,
      bevelThickness: 0.0016,
      bevelSize: 0.0012,
      bevelSegments: 2,
    });
    const forearmBody = new THREE.Mesh(forearmBodyGeo, petgWarmMat);
    forearmBody.position.set(0.0, 0.0, -0.017);
    forearmBody.castShadow = true;
    forearmBody.receiveShadow = true;
    elbowGroup.add(forearmBody);

    for (let r = 0; r < 3; r++) {
      const rx = 0.065 + r * 0.092;
      const fBolt = new THREE.Mesh(new THREE.CylinderGeometry(0.003, 0.003, 0.038, 12), metalMat);
      fBolt.rotation.x = Math.PI / 2;
      fBolt.position.set(rx, (r % 2 === 0 ? 0.011 : -0.011), 0.0);
      elbowGroup.add(fBolt);
    }

    const forearmSpine = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.0045, 0.036), petgAccentMat);
    forearmSpine.position.set(0.16, 0.021, 0.0);
    elbowGroup.add(forearmSpine);

    // Feetech STS3215 #4 (Wrist Pitch Motor) at X=0.32m + Opposite Bearing Cap
    const servo4 = this._createFeetechSTS3215(true, hornColor);
    servo4.position.set(0.32, 0.0, 0.027);
    servo4.rotation.x = Math.PI / 2;
    elbowGroup.add(servo4);
    const wristCap = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, 0.006, 16), metalMat);
    wristCap.rotation.x = Math.PI / 2;
    wristCap.position.set(0.32, 0.0, -0.023);
    elbowGroup.add(wristCap);

    // 5. Wrist Group (at X=0.32m of forearm, pitches in Z)
    const wristGroup = new THREE.Group();
    wristGroup.position.set(0.32, 0.0, 0.0);
    elbowGroup.add(wristGroup);
    this.arm.wrist = wristGroup;

    // Wrist pitch clevis
    const wristClevis = new THREE.Mesh(new THREE.BoxGeometry(0.036, 0.036, 0.048), petgDarkMat);
    wristClevis.position.set(0.016, 0.0, 0.0);
    wristGroup.add(wristClevis);

    // In-line cylindrical housing for Feetech STS3215 #5 (Wrist Roll Motor)
    const wristRollHousing = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.075, 24), petgDarkMat);
    wristRollHousing.rotation.z = Math.PI / 2;
    wristRollHousing.position.set(0.065, 0.0, 0.0);
    wristRollHousing.castShadow = true;
    wristGroup.add(wristRollHousing);

    // 6. Wrist Roll Group (Rotates around local X: approach axis)
    const wristRollGroup = new THREE.Group();
    wristRollGroup.position.set(0.0, 0.0, 0.0);
    wristGroup.add(wristRollGroup);
    this.arm.wristRoll = wristRollGroup;

    // Feetech STS3215 #5 (Wrist Roll) Output Horn rotating at X=0.105m
    const rollHorn = new THREE.Mesh(
      new THREE.CylinderGeometry(0.019, 0.019, 0.0065, 24),
      new THREE.MeshStandardMaterial({ color: hornColor, metalness: 0.88, roughness: 0.22 })
    );
    rollHorn.rotation.z = Math.PI / 2;
    rollHorn.position.set(0.105, 0.0, 0.0);
    wristRollGroup.add(rollHorn);

    // Palm / Linear Rail Gripper Chassis (at X = 0.13m)
    const palm = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.044, 0.088), petgDarkMat);
    palm.position.set(0.13, 0.0, 0.0);
    palm.castShadow = true;
    wristRollGroup.add(palm);
    this.arm.palm = palm;

    // Twin Stainless Linear Guide Rods along Z for parallel jaw carriages
    for (const ry of [-0.014, 0.014]) {
      const guideRod = new THREE.Mesh(new THREE.CylinderGeometry(0.0025, 0.0025, 0.102, 12), fastenerMat);
      guideRod.rotation.x = Math.PI / 2;
      guideRod.position.set(0.146, ry, 0.0);
      wristRollGroup.add(guideRod);
    }

    // Feetech STS3215 #6 (Gripper Drive Motor) + Linkage Bar mounted on palm
    const servo6 = this._createFeetechSTS3215(true, hornColor);
    servo6.position.set(0.124, -0.022, 0.0);
    servo6.scale.set(0.76, 0.76, 0.76);
    wristRollGroup.add(servo6);

    // Eye-in-Hand Wrist Camera PCB + CNC Shroud + Multi-Element Glass Lens
    const camPcb = new THREE.Mesh(
      new THREE.BoxGeometry(0.024, 0.004, 0.036),
      new THREE.MeshStandardMaterial({ color: 0x064e3b, roughness: 0.4, metalness: 0.2 })
    );
    camPcb.position.set(0.122, 0.024, 0.0);
    wristRollGroup.add(camPcb);

    const wristPod = new THREE.Mesh(
      new THREE.BoxGeometry(0.028, 0.018, 0.032),
      new THREE.MeshStandardMaterial({ color: 0x20242c, metalness: 0.65, roughness: 0.32 })
    );
    wristPod.position.set(0.124, 0.033, 0.0);
    wristRollGroup.add(wristPod);

    const wristLensBarrel = new THREE.Mesh(
      new THREE.CylinderGeometry(0.0078, 0.0085, 0.009, 18),
      metalMat
    );
    wristLensBarrel.rotation.z = Math.PI / 2;
    wristLensBarrel.position.set(0.140, 0.033, 0.0);
    wristRollGroup.add(wristLensBarrel);

    const wristLens = new THREE.Mesh(
      new THREE.CylinderGeometry(0.0055, 0.0055, 0.002, 16),
      new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.95, roughness: 0.06 })
    );
    wristLens.rotation.z = Math.PI / 2;
    wristLens.position.set(0.145, 0.033, 0.0);
    wristRollGroup.add(wristLens);

    const statusLedMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: 0x38bdf8,
      emissiveIntensity: 1.4,
      roughness: 0.2,
    });
    const statusLed = new THREE.Mesh(new THREE.SphereGeometry(0.0038, 12, 12), statusLedMat);
    statusLed.position.set(0.124, 0.043, 0.011);
    wristRollGroup.add(statusLed);
    this.arm.statusLed = statusLed;

    // Mounted Eye-in-Hand PerspectiveCamera looking forward/slightly down between jaws
    const wristCam = new THREE.PerspectiveCamera(58, 1.0, 0.032, 4.0);
    wristCam.position.set(0.142, 0.042, 0.0);
    const wristLookMat = new THREE.Matrix4().lookAt(
      new THREE.Vector3(0.142, 0.042, 0.0),
      new THREE.Vector3(0.265, -0.022, 0.0),
      new THREE.Vector3(0, 1, 0)
    );
    wristCam.quaternion.setFromRotationMatrix(wristLookMat);
    wristRollGroup.add(wristCam);
    this.wristSensorCam = wristCam;

    // 7. Authentic SO-101 Sculpted Parallel Gripper Clamps (centered at X = 0.18m matching TCP)
    const jawLeft = this._createSO101JawMesh(true, petgWarmMat, rubberMat, metalMat);
    jawLeft.position.set(0.18, 0.0, 0.045);
    wristRollGroup.add(jawLeft);
    this.arm.jawLeft = jawLeft;

    const jawRight = this._createSO101JawMesh(false, petgWarmMat, rubberMat, metalMat);
    jawRight.position.set(0.18, 0.0, -0.045);
    wristRollGroup.add(jawRight);
    this.arm.jawRight = jawRight;

    // 8. TCP Glowing Indicator (mid-finger pinch point: at X = 0.18m, exactly at pad center)
    const tcpGroup = new THREE.Group();
    tcpGroup.position.set(0.18, 0.0, 0.0);

    const tcpSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.006, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0xffffff })
    );
    tcpGroup.add(tcpSphere);
    wristRollGroup.add(tcpGroup);
    this.arm.tcpMarker = tcpGroup;

    this.scene.add(root);
  }

  setupTrailLine() {
    const maxPoints = 120;
    const geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(maxPoints * 3);
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));

    const material = new THREE.LineBasicMaterial({
      color: this.PALETTE.TRAIL,
      transparent: true,
      opacity: 0.8,
      linewidth: 2,
    });

    this.tcpTrailLine = new THREE.Line(geometry, material);
    this.scene.add(this.tcpTrailLine);
  }

  setupPlannedPreview() {
    // Disabled: green ghost destination cube and planned trajectory lines removed per user request
    this.plannedPathLine = null;
    this.ghostTargetMesh = null;
  }

  setupSensorCameras() {
    this.overheadSensorCam = new THREE.PerspectiveCamera(38, 1.0, 0.12, 4.0);
    this.overheadSensorCam.position.set(0.08, 1.835, 0.0);
    this.overheadSensorCam.up.set(0, 0, -1);
    this.overheadSensorCam.lookAt(0.08, 0.72, 0.0);

    this.pipCanvas = document.getElementById('vla-pip-canvas');
    this.pipCtx = this.pipCanvas ? this.pipCanvas.getContext('2d') : null;
    this.pipRenderTarget = new THREE.WebGLRenderTarget(this.pipSize, this.pipSize, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      depthBuffer: true,
    });
    this.pipReadBuffer = new Uint8Array(this.pipSize * this.pipSize * 4);
    if (this.pipCtx) {
      this.pipImageData = this.pipCtx.createImageData(this.pipSize, this.pipSize);
    }

    this.depthMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uNear: { value: 0.65 },
        uFar: { value: 1.35 },
      },
      vertexShader: `
        varying float vViewDist;
        void main() {
          vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
          vViewDist = -mvPos.z;
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: `
        uniform float uNear;
        uniform float uFar;
        varying float vViewDist;
        void main() {
          float t = clamp((uFar - vViewDist) / (uFar - uNear), 0.0, 1.0);
          vec3 col = mix(vec3(0.03, 0.06, 0.14), vec3(0.02, 0.72, 0.84), smoothstep(0.0, 0.45, t));
          col = mix(col, vec3(0.96, 0.72, 0.18), smoothstep(0.45, 0.82, t));
          col = mix(col, vec3(1.0, 0.96, 0.88), smoothstep(0.82, 1.0, t));
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
  }

  setupSensorVisualizations() {
    this.sensorFrustumGroup = new THREE.Group();

    // 1. Overhead Camera Frustum (from 0.08, 1.85, 0.0 to table bounds [-0.35, 0.35])
    const camPos = new THREE.Vector3(0.08, 1.85, 0.0);
    const corners = [
      new THREE.Vector3(-0.35, 0.722, -0.35),
      new THREE.Vector3(0.35, 0.722, -0.35),
      new THREE.Vector3(0.35, 0.722, 0.35),
      new THREE.Vector3(-0.35, 0.722, 0.35),
    ];

    const frustumMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.35,
    });

    const fPoints = [
      camPos, corners[0],
      camPos, corners[1],
      camPos, corners[2],
      camPos, corners[3],
      corners[0], corners[1],
      corners[1], corners[2],
      corners[2], corners[3],
      corners[3], corners[0]
    ];
    const fGeo = new THREE.BufferGeometry().setFromPoints(fPoints);
    const fLines = new THREE.LineSegments(fGeo, frustumMat);
    this.sensorFrustumGroup.add(fLines);

    // Subtle overhead camera icon marker at (0.08, 1.85, 0.0)
    const camIcon = new THREE.Mesh(
      new THREE.BoxGeometry(0.04, 0.02, 0.04),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
    );
    camIcon.position.copy(camPos);
    this.sensorFrustumGroup.add(camIcon);

    // 2. Wrist Camera / Laser Sensor Beam (originates from TCP and shoots down)
    const beamGeo = new THREE.CylinderGeometry(0.003, 0.038, 0.20, 16, 1, true);
    const beamMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.28,
      side: THREE.DoubleSide
    });
    this.wristSensorBeam = new THREE.Mesh(beamGeo, beamMat);
    this.wristSensorBeam.visible = true;
    this.sensorFrustumGroup.add(this.wristSensorBeam);

    this.scene.add(this.sensorFrustumGroup);
  }

  updateFromTelemetry(data) {
    if (!data) return;

    // 1. Update Target Arm Joints for Smooth Frame Interpolation
    const joints = data.joints;
    if (joints) {
      if (!this.currentJoints) {
        this.currentJoints = {
          baseYaw: joints.baseYaw || 0,
          shoulderPitch: joints.shoulderPitch || 0,
          elbowPitch: joints.elbowPitch || 0,
          wristPitch: joints.wristPitch || 0,
          wristRoll: joints.wristRoll || 0,
          gripper: joints.gripper || 0,
        };
      }
      this.targetJoints = {
        baseYaw: joints.baseYaw || 0,
        shoulderPitch: joints.shoulderPitch || 0,
        elbowPitch: joints.elbowPitch || 0,
        wristPitch: joints.wristPitch || 0,
        wristRoll: joints.wristRoll || 0,
        gripper: joints.gripper || 0,
      };
    }

    // 2. Update Dynamic Cubes with vivid, high-contrast recognizable colors
    this.updateBlocks(data.blocks);

    // 3. Update 3D Perception Bounding Volumes (Estimated Track Positions)
    if (this.showPerceptionBoxes && data.perception && data.perception.tracks) {
      const activeTrackIds = new Set();
      data.perception.tracks.forEach((track) => {
        activeTrackIds.add(track.track_id);
        let pMesh = this.perceptionMeshes[track.track_id];
        if (!pMesh) {
          const pGeo = new THREE.BoxGeometry(0.062, 0.062, 0.062);
          const pEdges = new THREE.EdgesGeometry(pGeo);
          const pMat = new THREE.LineBasicMaterial({
            color: 0x38bdf8,
            linewidth: 2,
            transparent: true,
            opacity: 0.9
          });
          pMesh = new THREE.LineSegments(pEdges, pMat);
          this.scene.add(pMesh);
          this.perceptionMeshes[track.track_id] = pMesh;
        }
        if (track.position) {
          pMesh.visible = true;
          pMesh.position.set(track.position[0], track.position[1], track.position[2]);
        }
      });
      // Hide inactive
      Object.keys(this.perceptionMeshes).forEach((tid) => {
        if (!activeTrackIds.has(tid)) {
          this.perceptionMeshes[tid].visible = false;
        }
      });
    } else {
      Object.values(this.perceptionMeshes).forEach((m) => { m.visible = false; });
    }

    // 4. Update TCP Trail Line
    if (this.showTrails && data.tcp_trail && data.tcp_trail.length > 1) {
      const pts = data.tcp_trail;
      const positions = this.tcpTrailLine.geometry.attributes.position.array;
      for (let i = 0; i < pts.length; i++) {
        positions[i * 3] = pts[i][0];
        positions[i * 3 + 1] = pts[i][1];
        positions[i * 3 + 2] = pts[i][2];
      }
      this.tcpTrailLine.geometry.setDrawRange(0, pts.length);
      this.tcpTrailLine.geometry.attributes.position.needsUpdate = true;
    } else if (this.tcpTrailLine) {
      this.tcpTrailLine.geometry.setDrawRange(0, 0);
    }

    // 4b. Planned Path Preview & Target Ghost Cube (disabled per user request)
    if (this.plannedPathLine) {
      this.plannedPathLine.geometry.setDrawRange(0, 0);
      this.plannedPathLine.visible = false;
    }
    if (this.ghostTargetMesh) {
      this.ghostTargetMesh.visible = false;
    }

    // 4c. Update Wrist Status LED Color (amber grasp / green active / red error / cyan idle)
    if (this.arm.statusLed && this.arm.statusLed.material) {
      const vlaStatus = (data.vla && data.vla.status) ? String(data.vla.status).toUpperCase() : 'IDLE';
      let ledHex = 0x38bdf8;
      if (data.grasped_block_id) ledHex = 0xf59e0b;
      else if (vlaStatus === 'EXECUTING' || vlaStatus === 'PLANNING') ledHex = 0x10b981;
      else if (vlaStatus === 'ERROR') ledHex = 0xef4444;
      this.arm.statusLed.material.color.setHex(ledHex);
      this.arm.statusLed.material.emissive.setHex(ledHex);
    }

    // 4. Update Wrist Camera if active
    if (this.activeCameraView === 'wrist' && data.tcp) {
      const tcpPos = data.tcp.position;
      this.camera.position.set(tcpPos[0] - 0.22, tcpPos[1] + 0.18, tcpPos[2]);
      this.camera.lookAt(tcpPos[0], tcpPos[1], tcpPos[2]);
    }

    // 5. Update Sensor Frustums and Wrist Laser Beam
    if (this.sensorFrustumGroup) {
      this.sensorFrustumGroup.visible = this.showFrustums;
    }
    if (this.wristSensorBeam && data.tcp && data.tcp.position) {
      const tcp = data.tcp.position;
      const alt = Math.max(0.02, tcp[1] - 0.72);
      this.wristSensorBeam.position.set(tcp[0], 0.72 + alt * 0.5, tcp[2]);
      this.wristSensorBeam.scale.set(1.0, alt / 0.20, 1.0);
      let nearBlock = false;
      if (data.blocks) {
        for (let b of data.blocks) {
          const bp = b.position;
          if (Math.hypot(bp[0] - tcp[0], bp[2] - tcp[2]) < 0.06 && Math.abs(bp[1] - tcp[1]) < 0.12) {
            nearBlock = true;
            break;
          }
        }
      }
      this.wristSensorBeam.material.color.setHex(nearBlock ? 0xf59e0b : 0x38bdf8);
      this.wristSensorBeam.material.opacity = nearBlock ? 0.45 : 0.25;
    }
  }

  setCameraView(viewName) {
    this.activeCameraView = viewName;
    const allowOrbit = this.mainScreens.includes('studio') && viewName !== 'wrist';
    if (this.controls) this.controls.enabled = allowOrbit;
    if (viewName === 'wrist') {
      return;
    }

    const rig = this.cameraRigs[viewName] || this.cameraRigs.orbit;

    // Smooth transition
    this.camera.position.set(...rig.pos);
    if (this.controls) {
      this.controls.target.set(...rig.target);
      this.controls.update();
    }
  }

  zoomIn(factor = 1.2) {
    if (!this.controls) return;
    this.controls.dollyIn(factor);
    this.controls.update();
  }

  zoomOut(factor = 1.2) {
    if (!this.controls) return;
    this.controls.dollyOut(factor);
    this.controls.update();
  }

  resetCamera() {
    this.setCameraView(this.activeCameraView || 'orbit');
  }

  togglePerfMode() {
    this.perfMode = this.perfMode === 'smooth' ? 'hd' : 'smooth';
    localStorage.setItem('AERO_PERF_MODE', this.perfMode);
    const dprCap = this.perfMode === 'smooth' ? 1.2 : 1.75;
    if (this.renderer) {
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, dprCap));
      this.renderer.shadowMap.type = this.perfMode === 'smooth' ? THREE.PCFShadowMap : THREE.PCFSoftShadowMap;
      if (this.keySpot) {
        const size = this.perfMode === 'smooth' ? 1024 : 2048;
        this.keySpot.shadow.mapSize.width = size;
        this.keySpot.shadow.mapSize.height = size;
        if (this.keySpot.shadow.map) {
          this.keySpot.shadow.map.dispose();
          this.keySpot.shadow.map = null;
        }
      }
      this.onWindowResize();
    }
    return this.perfMode;
  }

  onWindowResize() {
    if (!this.canvas || !this.renderer || !this.camera) return;
    const container = this.canvas.parentElement || this.canvas;
    const width = container.clientWidth || this.canvas.clientWidth || window.innerWidth;
    const height = container.clientHeight || this.canvas.clientHeight || window.innerHeight;
    if (width <= 0 || height <= 0) return;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  animate() {
    requestAnimationFrame(() => this.animate());

    if (this.controls && this.controls.enabled) {
      this.controls.update();
    }

    // Kinematic smoothing: interpolate joint angles for judder-free 60 FPS motion
    if (this.targetJoints && this.currentJoints && this.arm.yaw) {
      const j = this.targetJoints;
      const cur = this.currentJoints;
      const alpha = 0.55;
      cur.baseYaw += (j.baseYaw - cur.baseYaw) * alpha;
      cur.shoulderPitch += (j.shoulderPitch - cur.shoulderPitch) * alpha;
      cur.elbowPitch += (j.elbowPitch - cur.elbowPitch) * alpha;
      cur.wristPitch += (j.wristPitch - cur.wristPitch) * alpha;
      cur.wristRoll = (cur.wristRoll || 0) + ((j.wristRoll || 0) - (cur.wristRoll || 0)) * alpha;
      cur.gripper += (j.gripper - cur.gripper) * alpha;

      this.arm.yaw.rotation.y = cur.baseYaw;
      this.arm.shoulder.rotation.z = cur.shoulderPitch;
      this.arm.elbow.rotation.z = cur.elbowPitch;
      this.arm.wrist.rotation.z = cur.wristPitch;
      if (this.arm.wristRoll) this.arm.wristRoll.rotation.x = cur.wristRoll;

      const minSep = 0.069 / 2;
      const maxSep = 0.125 / 2;
      const sep = minSep + (maxSep - minSep) * (1.0 - cur.gripper);

      if (this.arm.jawLeft) this.arm.jawLeft.position.z = sep;
      if (this.arm.jawRight) this.arm.jawRight.position.z = -sep;
    }

    // Kinematic smoothing: interpolate dynamic cubes
    if (this.cubeTargets) {
      for (const [id, target] of Object.entries(this.cubeTargets)) {
        const mesh = this.cubes[id];
        if (mesh && target.pos) {
          mesh.position.x += (target.pos[0] - mesh.position.x) * 0.55;
          mesh.position.y += (target.pos[1] - mesh.position.y) * 0.55;
          mesh.position.z += (target.pos[2] - mesh.position.z) * 0.55;
          mesh.position.y = Math.max(0.7475, mesh.position.y);
          if (target.rot) {
            mesh.quaternion.slerp(new THREE.Quaternion(target.rot[0], target.rot[1], target.rot[2], target.rot[3]), 0.55);
          }
        }
      }
    }

    // Subtle pulsing of target pad rings
    if (this.targetPads && this.targetPads.length) {
      const op = 0.55 + Math.sin(Date.now() * 0.003) * 0.22;
      this.targetPads.forEach((pad) => {
        const ring = pad.children[1];
        if (ring && ring.material) {
          ring.material.opacity = op;
        }
      });
    }

    // Subtle pulsing of target ghost cube
    if (this.ghostTargetMesh && this.ghostTargetMesh.visible) {
      this.ghostTargetMesh.material.opacity = 0.14 + Math.sin(Date.now() * 0.006) * 0.07;
    }

    // Throttled 30 FPS real 3D WebGL Vision HUD rendering for OVERHEAD / WRIST / DEPTH
    this.renderPipHud();

    // Render 1, 2, or 3+ selected views across the main viewport
    this.renderMainScreens();
  }

  setMainScreens(screens, paneProvider = null) {
    this.mainScreens = (Array.isArray(screens) && screens.length > 0) ? [...screens] : ['studio'];
    this.paneProvider = paneProvider;
    if (this.controls) {
      this.controls.enabled = this.mainScreens.includes('studio') && this.activeCameraView !== 'wrist';
    }
  }

  _pushHideOverlays() {
    const saved = {
      frustum: this.sensorFrustumGroup ? this.sensorFrustumGroup.visible : false,
      plan: this.plannedPathLine ? this.plannedPathLine.visible : false,
      ghost: this.ghostTargetMesh ? this.ghostTargetMesh.visible : false,
      trail: this.tcpTrailLine ? this.tcpTrailLine.visible : false,
      tcp: this.arm.tcpMarker ? this.arm.tcpMarker.visible : false,
      boxes: [],
    };
    if (this.sensorFrustumGroup) this.sensorFrustumGroup.visible = false;
    if (this.plannedPathLine) this.plannedPathLine.visible = false;
    if (this.ghostTargetMesh) this.ghostTargetMesh.visible = false;
    if (this.tcpTrailLine) this.tcpTrailLine.visible = false;
    if (this.arm.tcpMarker) this.arm.tcpMarker.visible = false;
    Object.values(this.perceptionMeshes).forEach((m) => {
      saved.boxes.push([m, m.visible]);
      m.visible = false;
    });
    return saved;
  }

  _popOverlays(saved) {
    if (!saved) return;
    if (this.sensorFrustumGroup) this.sensorFrustumGroup.visible = saved.frustum;
    if (this.plannedPathLine) this.plannedPathLine.visible = saved.plan;
    if (this.ghostTargetMesh) this.ghostTargetMesh.visible = saved.ghost;
    if (this.tcpTrailLine) this.tcpTrailLine.visible = saved.trail;
    if (this.arm.tcpMarker) this.arm.tcpMarker.visible = saved.tcp;
    saved.boxes.forEach(([m, v]) => { m.visible = v; });
  }

  renderMainScreens() {
    if (!this.renderer || !this.scene || !this.camera) return;

    const isDefaultSingle = this.mainScreens.length === 1 && this.mainScreens[0] === 'studio';
    const cw = this.canvas.clientWidth || 1;
    const ch = this.canvas.clientHeight || 1;

    if (isDefaultSingle) {
      this.renderer.setScissorTest(false);
      if (Math.abs(this.camera.aspect - (cw / ch)) > 0.002) {
        this.camera.aspect = cw / ch;
        this.camera.updateProjectionMatrix();
      }
      this.renderer.setViewport(0, 0, cw, ch);
      this.renderer.render(this.scene, this.camera);
      return;
    }

    const panes = this.paneProvider ? this.paneProvider() : [];
    const canvasRect = this.canvas.getBoundingClientRect();
    if (!panes || panes.length === 0 || canvasRect.width <= 0 || canvasRect.height <= 0) {
      this.renderer.setScissorTest(false);
      this.renderer.setViewport(0, 0, cw, ch);
      this.renderer.render(this.scene, this.camera);
      return;
    }

    // Clear whole canvas first so split grid dividers are clean black
    this.renderer.setScissorTest(false);
    this.renderer.setViewport(0, 0, canvasRect.width, canvasRect.height);
    this.renderer.clear();
    this.renderer.setScissorTest(true);

    const prevOverride = this.scene.overrideMaterial;
    for (let i = 0; i < panes.length; i++) {
      const pane = panes[i];
      const screenType = pane.dataset ? pane.dataset.screen : null;
      if (!screenType || screenType === 'map') continue;

      const pr = pane.getBoundingClientRect();
      const w = Math.max(1, Math.round(pr.width));
      const h = Math.max(1, Math.round(pr.height));
      const x = Math.round(pr.left - canvasRect.left);
      const y = Math.round(canvasRect.height - (pr.bottom - canvasRect.top));

      this.renderer.setViewport(x, y, w, h);
      this.renderer.setScissor(x, y, w, h);

      if (screenType === 'studio') {
        if (Math.abs(this.camera.aspect - (w / h)) > 0.002) {
          this.camera.aspect = w / h;
          this.camera.updateProjectionMatrix();
        }
        this.scene.overrideMaterial = prevOverride;
        this.renderer.render(this.scene, this.camera);
      } else {
        const cam = (screenType === 'wrist' && this.wristSensorCam)
          ? this.wristSensorCam
          : this.overheadSensorCam;
        if (!cam) continue;
        cam.aspect = w / h;
        cam.updateProjectionMatrix();
        const saved = this._pushHideOverlays();
        this.scene.overrideMaterial = (screenType === 'depth' && this.depthMaterial)
          ? this.depthMaterial
          : prevOverride;
        this.renderer.render(this.scene, cam);
        this.scene.overrideMaterial = prevOverride;
        this._popOverlays(saved);
      }
    }

    this.scene.overrideMaterial = prevOverride;
    this.renderer.setScissorTest(false);
  }

  renderPipHud() {
    if (!this.renderer || !this.pipRenderTarget || !this.pipCtx || !this.pipCanvas) return;
    if (this.hudFeedMode === 'map' || this.pipCanvas.offsetParent === null) return;
    if ((this.pipFrameCounter++ % 2) !== 0) return;

    const activeCam = (this.hudFeedMode === 'wrist' && this.wristSensorCam)
      ? this.wristSensorCam
      : this.overheadSensorCam;
    if (!activeCam) return;

    // Ensure square aspect & no lingering scissor clipping on the offscreen PiP target
    this.renderer.setScissorTest(false);
    if (Math.abs(activeCam.aspect - 1.0) > 0.002) {
      activeCam.aspect = 1.0;
      activeCam.updateProjectionMatrix();
    }

    const saved = this._pushHideOverlays();
    const prevOverride = this.scene.overrideMaterial;
    if (this.hudFeedMode === 'depth' && this.depthMaterial) {
      this.scene.overrideMaterial = this.depthMaterial;
    }

    const prevTarget = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.pipRenderTarget);
    this.renderer.clear();
    this.renderer.render(this.scene, activeCam);
    this.renderer.readRenderTargetPixels(
      this.pipRenderTarget, 0, 0, this.pipSize, this.pipSize, this.pipReadBuffer
    );
    this.renderer.setRenderTarget(prevTarget);
    this.scene.overrideMaterial = prevOverride;

    this._popOverlays(saved);

    // Flip Y rows from WebGL bottom-up origin into top-down 2D canvas
    const w = this.pipSize;
    const h = this.pipSize;
    const rowBytes = w * 4;
    const dst = this.pipImageData.data;
    const src = this.pipReadBuffer;
    for (let y = 0; y < h; y++) {
      const srcOffset = (h - 1 - y) * rowBytes;
      const dstOffset = y * rowBytes;
      dst.set(src.subarray(srcOffset, srcOffset + rowBytes), dstOffset);
    }
    this.pipCtx.putImageData(this.pipImageData, 0, 0);
  }
}

window.SimCanvas3D = SimCanvas3D;

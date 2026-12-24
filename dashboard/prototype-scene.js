// prototype-scene.js
// Three.js scene that visualizes the Aggie scout pipeline end-to-end:
// boustrophedon walk through a tomato row, per-plant scan dwell, v2.0
// detection bbox overlays, and per-plant healthy/diseased classification.
//
// Designed to LOOK like a real prototype mockup: PBR materials, sun light
// + shadows, soft ambient sky, procedural plants with foliage clusters,
// and a Go2-style quadruped with subtle trot animation.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

(() => {

const COLORS = {
  sky:       0x87ceeb,
  ground:    0x7a8d59,
  mulch:     0x1a1a1a,
  walk_col:  0x7c5c3a,
  plant:     0x3a8c3a,
  plant_dis: 0xb19a3a,
  stem:      0x5e3f1f,
  body:      0xfbb913,
  body_dark: 0x171717,
  joint:     0x222222,
  collar:    0x003366,
  bbox_ok:   0x3ddcff,
  flag_red:  0xff5a5f,
};

const FIELD = {
  rowLength: 8.0,
  plantSpacing: 0.8,
  plantCount: 10,
  mulchWidth: 0.8,
  walkColWidth: 0.6,
  walkYLeft: -0.55,
  walkYRight: 0.55,
  rowYCenter: 0.0,
};

const canvas = document.getElementById('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;

const scene = new THREE.Scene();
scene.background = new THREE.Color(COLORS.sky);
scene.fog = new THREE.Fog(COLORS.sky, 12, 40);

const camera = new THREE.PerspectiveCamera(48, 1, 0.1, 200);
camera.position.set(-3.5, 2.8, 4.5);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(FIELD.rowLength / 2, 0.5, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 1.8;
controls.maxDistance = 22;
controls.maxPolarAngle = Math.PI * 0.49;

// -------- Lighting --------
const ambient = new THREE.HemisphereLight(0xc8e1ff, 0x534831, 0.6);
scene.add(ambient);

const sun = new THREE.DirectionalLight(0xfff2d6, 1.55);
sun.position.set(6, 10, 4);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.left = -15;
sun.shadow.camera.right = 15;
sun.shadow.camera.top = 15;
sun.shadow.camera.bottom = -15;
sun.shadow.camera.near = 0.5;
sun.shadow.camera.far = 40;
sun.shadow.bias = -0.0005;
scene.add(sun);

const rim = new THREE.DirectionalLight(0xb0d5ff, 0.30);
rim.position.set(-5, 6, -4);
scene.add(rim);

// -------- Ground (grass) --------
{
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(60, 60),
    new THREE.MeshStandardMaterial({
      color: COLORS.ground, roughness: 0.95, metalness: 0.02,
    })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);
}

// -------- Walking columns (soil/dirt) on both sides of the plant row --------
function buildWalkColumn(yCenter) {
  const geo = new THREE.PlaneGeometry(FIELD.rowLength + 2.0, FIELD.walkColWidth);
  const mat = new THREE.MeshStandardMaterial({
    color: COLORS.walk_col, roughness: 0.9, metalness: 0.05,
  });
  const m = new THREE.Mesh(geo, mat);
  m.rotation.x = -Math.PI / 2;
  m.position.set(FIELD.rowLength / 2, 0.005, yCenter);
  m.receiveShadow = true;
  scene.add(m);
}
buildWalkColumn(FIELD.walkYLeft);
buildWalkColumn(FIELD.walkYRight);

// Connecting walkway at the far end of the row that joins the two
// walking columns — this is the dirt patch the dog U-turns across so
// it doesn't appear to teleport over the plants.
{
  const turnLength = (FIELD.walkYRight - FIELD.walkYLeft) + FIELD.walkColWidth;
  const geo = new THREE.PlaneGeometry(FIELD.walkColWidth, turnLength);
  const mat = new THREE.MeshStandardMaterial({
    color: COLORS.walk_col, roughness: 0.9, metalness: 0.05,
  });
  const m = new THREE.Mesh(geo, mat);
  m.rotation.x = -Math.PI / 2;
  m.position.set(FIELD.rowLength + 0.6, 0.006, 0);
  m.receiveShadow = true;
  scene.add(m);
}

// -------- Mulch strip in the middle (plant row) --------
{
  const geo = new THREE.PlaneGeometry(FIELD.rowLength + 1.0, FIELD.mulchWidth);
  const mat = new THREE.MeshStandardMaterial({
    color: COLORS.mulch, roughness: 0.55, metalness: 0.10,
  });
  const m = new THREE.Mesh(geo, mat);
  m.rotation.x = -Math.PI / 2;
  m.position.set(FIELD.rowLength / 2, 0.008, FIELD.rowYCenter);
  m.receiveShadow = true;
  scene.add(m);
}

// -------- Plants: procedural tomato seedling-style with stem + foliage clusters --------
function buildPlant(x, isDiseased) {
  const group = new THREE.Group();
  // Stem
  const stem = new THREE.Mesh(
    new THREE.CylinderGeometry(0.012, 0.018, 0.30, 8),
    new THREE.MeshStandardMaterial({
      color: COLORS.stem, roughness: 0.95, metalness: 0,
    })
  );
  stem.position.y = 0.15;
  stem.castShadow = true; stem.receiveShadow = true;
  group.add(stem);

  // Foliage clusters — 4-6 small spheres for "leafy" volume
  const foliageColor = isDiseased ? COLORS.plant_dis : COLORS.plant;
  const foliageMat = new THREE.MeshStandardMaterial({
    color: foliageColor, roughness: 0.7, metalness: 0,
    flatShading: false,
  });
  const nLeaves = 5 + Math.floor(Math.random() * 3);
  for (let i = 0; i < nLeaves; i++) {
    const r = 0.05 + Math.random() * 0.04;
    const leaf = new THREE.Mesh(
      new THREE.SphereGeometry(r, 14, 10),
      foliageMat
    );
    const ang = (i / nLeaves) * Math.PI * 2 + Math.random() * 0.6;
    const dist = 0.04 + Math.random() * 0.08;
    leaf.position.set(
      Math.cos(ang) * dist,
      0.25 + Math.random() * 0.10,
      Math.sin(ang) * dist
    );
    leaf.scale.set(1, 0.6, 1.0);
    leaf.castShadow = true; leaf.receiveShadow = true;
    group.add(leaf);
  }

  group.position.set(x, 0.01, FIELD.rowYCenter);
  scene.add(group);
  return { group, isDiseased };
}

const plants = [];
// Pre-seed which plants are "diseased" for the demo.
const diseasedIdx = new Set([2, 5, 7]);
for (let i = 0; i < FIELD.plantCount; i++) {
  const x = (i + 1) * FIELD.plantSpacing;
  plants.push(buildPlant(x, diseasedIdx.has(i)));
}

// -------- Robot dog (Go2-style) — procedural, with subtle trot --------
function buildRobot() {
  const robot = new THREE.Group();

  const bodyMat = new THREE.MeshStandardMaterial({
    color: COLORS.body, roughness: 0.45, metalness: 0.30,
  });
  const darkMat = new THREE.MeshStandardMaterial({
    color: COLORS.body_dark, roughness: 0.55, metalness: 0.25,
  });
  const jointMat = new THREE.MeshStandardMaterial({
    color: COLORS.joint, roughness: 0.5, metalness: 0.6,
  });

  // Main chassis
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(0.55, 0.22, 0.30),
    bodyMat
  );
  body.position.y = 0.30;
  body.castShadow = true;
  robot.add(body);

  // Top sensor housing (LiDAR mock)
  const top = new THREE.Mesh(
    new THREE.CylinderGeometry(0.06, 0.06, 0.05, 24),
    darkMat
  );
  top.position.set(0, 0.46, 0);
  top.castShadow = true;
  robot.add(top);

  // Head (forward)
  const head = new THREE.Mesh(
    new THREE.BoxGeometry(0.14, 0.12, 0.16),
    darkMat
  );
  head.position.set(0.32, 0.32, 0);
  head.castShadow = true;
  robot.add(head);

  // Camera lens (front of head) — cyan-tinted glass look
  const lens = new THREE.Mesh(
    new THREE.CircleGeometry(0.030, 24),
    new THREE.MeshStandardMaterial({
      color: COLORS.bbox_ok, roughness: 0.10, metalness: 0.70,
      emissive: COLORS.bbox_ok, emissiveIntensity: 0.6,
    })
  );
  lens.position.set(0.40, 0.32, 0);
  lens.rotation.y = Math.PI / 2;
  robot.add(lens);
  robot.userData.lens = lens;

  // Aggie collar (NC A&T blue + gold accent)
  const collar = new THREE.Mesh(
    new THREE.TorusGeometry(0.07, 0.014, 10, 24),
    new THREE.MeshStandardMaterial({
      color: COLORS.collar, roughness: 0.40, metalness: 0.35,
    })
  );
  collar.position.set(0.18, 0.30, 0);
  collar.rotation.y = Math.PI / 2;
  robot.add(collar);

  // Legs — 4 of them as 2-segment articulated joints (thigh + calf).
  const legPositions = [
    { x:  0.20, z:  0.12, name: 'FL' },
    { x:  0.20, z: -0.12, name: 'FR' },
    { x: -0.20, z:  0.12, name: 'RL' },
    { x: -0.20, z: -0.12, name: 'RR' },
  ];
  const legs = [];
  for (const pos of legPositions) {
    const hip = new THREE.Group();
    hip.position.set(pos.x, 0.30, pos.z);
    robot.add(hip);

    const thigh = new THREE.Mesh(
      new THREE.CylinderGeometry(0.022, 0.020, 0.15, 10),
      darkMat
    );
    thigh.position.y = -0.075;
    thigh.castShadow = true;
    hip.add(thigh);

    const knee = new THREE.Group();
    knee.position.y = -0.15;
    hip.add(knee);

    const calf = new THREE.Mesh(
      new THREE.CylinderGeometry(0.018, 0.014, 0.15, 10),
      jointMat
    );
    calf.position.y = -0.075;
    calf.castShadow = true;
    knee.add(calf);

    const foot = new THREE.Mesh(
      new THREE.SphereGeometry(0.022, 14, 10),
      darkMat
    );
    foot.position.y = -0.15;
    foot.castShadow = true;
    knee.add(foot);

    legs.push({ hip, knee, name: pos.name });
  }
  robot.userData.legs = legs;
  scene.add(robot);
  return robot;
}

const robot = buildRobot();

// -------- PiP (dog's-eye view) -----------------------------------------
// A second Three.js camera glued to the dog's head, rendered into a
// small canvas in the bottom-left corner. Detection bboxes are projected
// from the world into this view via a second 2D overlay canvas, so the
// PiP shows what Aggie "sees" while scanning.
const pipCanvas = document.getElementById('pipCanvas');
const pipRenderer = pipCanvas ? new THREE.WebGLRenderer({
  canvas: pipCanvas, antialias: true,
}) : null;
if (pipRenderer) {
  pipRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  pipRenderer.shadowMap.enabled = false;
  pipRenderer.outputColorSpace = THREE.SRGBColorSpace;
  pipRenderer.toneMapping = THREE.ACESFilmicToneMapping;
  pipRenderer.toneMappingExposure = 1.0;
}
const dogCam = new THREE.PerspectiveCamera(60, 320 / 200, 0.05, 60);
// Mount the camera on the robot's chassis, in front of the lens, looking
// down the local +X axis. We add it as a child so it inherits the dog's
// world transform automatically.
robot.add(dogCam);
dogCam.position.set(0.42, 0.32, 0);
dogCam.rotation.set(0, -Math.PI / 2, 0);  // local +X → world look direction

function resizePip() {
  if (!pipRenderer) return;
  const rect = pipCanvas.getBoundingClientRect();
  pipRenderer.setSize(rect.width, rect.height, false);
  dogCam.aspect = rect.width / rect.height;
  dogCam.updateProjectionMatrix();
  const bb = document.getElementById('pipBboxes');
  if (bb) {
    bb.width = rect.width;
    bb.height = rect.height;
  }
}
window.addEventListener('resize', resizePip);
resizePip();

// -------- v2.0 detection bbox overlay (3D billboard above each plant) ----
function makeBbox(color) {
  // Pretty rectangular frame (slightly tilted) above a plant, like a HUD.
  const g = new THREE.Group();
  const w = 0.18, h = 0.18, thick = 0.006;
  const mat = new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide });
  const bars = [
    [w, thick, thick,  0,  h/2, 0],
    [w, thick, thick,  0, -h/2, 0],
    [thick, h, thick,  w/2,  0, 0],
    [thick, h, thick, -w/2,  0, 0],
  ];
  for (const [sx, sy, sz, x, y, z] of bars) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat);
    m.position.set(x, y, z);
    g.add(m);
  }
  return g;
}

const bboxOverlays = plants.map((p, i) => {
  const bb = makeBbox(p.isDiseased ? COLORS.flag_red : COLORS.bbox_ok);
  bb.position.set(p.group.position.x, 0.30, FIELD.rowYCenter);
  bb.visible = false;
  scene.add(bb);
  return bb;
});

// -------- Scout path waypoints (boustrophedon) ----
const TURN_X = FIELD.rowLength + 0.6;   // centre of the U-turn walkway
const path = [];
// Left pass at y = walkYLeft, facing +x
for (let i = 0; i < FIELD.plantCount; i++) {
  path.push({
    x: (i + 1) * FIELD.plantSpacing, y: FIELD.walkYLeft,
    yaw: 0, kind: 'plant', plantIdx: i, pass: 'left',
  });
}
// U-turn: 3 arc waypoints across the connecting walkway. Yaw rotates
// 180° smoothly (0 → -π/2 → -π) so the dog FACES the direction of
// travel (+Z) at the mid-turn, then ends pointing -X for the right pass.
path.push({ x: TURN_X, y: FIELD.walkYLeft,  yaw: 0,            kind: 'transit', pass: 'turn' });
path.push({ x: TURN_X, y: 0,                yaw: -Math.PI / 2, kind: 'transit', pass: 'turn' });
path.push({ x: TURN_X, y: FIELD.walkYRight, yaw: -Math.PI,     kind: 'transit', pass: 'turn' });
// Right pass at y = walkYRight, facing -x, reverse order
for (let i = FIELD.plantCount - 1; i >= 0; i--) {
  path.push({
    x: (i + 1) * FIELD.plantSpacing, y: FIELD.walkYRight,
    yaw: Math.PI, kind: 'plant', plantIdx: i, pass: 'right',
  });
}

let state = {
  playing: true,        // auto-start so the user sees motion immediately
  speed: 2.0,           // 2x baseline so the dog's progress is visible

  wpIdx: 0,
  phase: 'walk',          // 'walk' | 'dwell'
  dwellLeft: 0,            // seconds remaining
  bboxTime: 0,
  battery: 100,
  // Track UNIQUE plants seen at least once (the same plant scanned from
  // left and right passes counts once). diseasedFound tracks which
  // diseased plants we've already alerted on.
  scannedPlants: new Set(),
  diseasedFound: new Set(),
  pass: 'left',
  cameraMode: 'orbit',     // 'orbit' | 'follow'
  lastTime: performance.now(),
};

// Initialize robot position to first waypoint - some offset back
robot.position.set(0, 0, FIELD.walkYLeft);
robot.rotation.y = 0;

// -------- Narration script --------
const narration = {
  el: document.getElementById('narration'),
  current: '',
  show(html, ms = 3200) {
    if (html === this.current) return;
    this.current = html;
    this.el.innerHTML = html;
    this.el.classList.add('show');
    clearTimeout(this._t);
    this._t = setTimeout(() => this.el.classList.remove('show'), ms);
  },
};

// -------- HUD update --------
const T = {
  phase: document.getElementById('t_phase'),
  scanned: document.getElementById('t_scanned'),
  healthy: document.getElementById('t_healthy'),
  diseased: document.getElementById('t_diseased'),
  battery: document.getElementById('t_battery'),
  pass: document.getElementById('t_pass'),
  flagged: document.getElementById('t_flagged'),
};
function refreshHUD() {
  const scanned   = state.scannedPlants.size;
  const diseased  = state.diseasedFound.size;
  const healthy   = scanned - diseased;
  T.phase.textContent = state.phase.toUpperCase();
  T.scanned.textContent = `${scanned} / ${FIELD.plantCount}`;
  T.healthy.textContent = healthy;
  T.diseased.textContent = diseased;
  T.battery.textContent = state.battery.toFixed(0) + '%';
  T.pass.textContent = state.pass;
  if (diseased === 0) {
    T.flagged.textContent = '—';
  } else {
    const indices = [...state.diseasedFound].sort((a, b) => a - b)
      .map(i => `#${i + 1}`).join(', ');
    T.flagged.textContent = indices;
  }
}

// -------- Control buttons --------
document.getElementById('btnPlay').addEventListener('click', () => {
  state.playing = !state.playing;
  document.getElementById('btnPlay').textContent = state.playing ? '⏸ Pause' : '▶ Play';
  if (state.playing) {
    narration.show(`<span class="badge">START</span>Aggie begins boustrophedon scout: 10 plants × 2 sides.`);
  }
});
document.getElementById('btnReset').addEventListener('click', () => {
  state.wpIdx = 0;
  state.phase = 'walk';
  state.dwellLeft = 0;
  state.battery = 100;
  state.scannedPlants.clear();
  state.diseasedFound.clear();
  state.pass = 'left';
  robot.position.set(0, 0, FIELD.walkYLeft);
  robot.rotation.y = 0;
  bboxOverlays.forEach(b => b.visible = false);
  refreshHUD();
  narration.show('Reset to start.', 1800);
});
document.getElementById('btnSpeed').addEventListener('click', (e) => {
  const speeds = [1, 2, 4, 0.5];
  state.speed = speeds[(speeds.indexOf(state.speed) + 1) % speeds.length];
  e.target.textContent = `⏵ ${state.speed}x`;
});
document.getElementById('btnView').addEventListener('click', (e) => {
  state.cameraMode = state.cameraMode === 'orbit' ? 'follow' : 'orbit';
  e.target.textContent = state.cameraMode === 'orbit' ? '📷 Camera' : '🤖 Follow';
});

// Fullscreen toggle — combines the browser Fullscreen API with an
// "immersive" body class that fades out HUD overlays so the 3D
// animation fills the entire viewport.
const btnFull = document.getElementById('btnFull');
btnFull.addEventListener('click', async () => {
  const isFs = !!document.fullscreenElement;
  if (!isFs) {
    document.body.classList.add('immersive');
    try { await document.documentElement.requestFullscreen({ navigationUI: 'hide' }); }
    catch (_) { /* user-gesture may be required on some browsers */ }
    btnFull.textContent = '⤡ Exit fullscreen';
  } else {
    document.body.classList.remove('immersive');
    try { await document.exitFullscreen(); } catch (_) {}
    btnFull.textContent = '🖥 Fullscreen';
  }
  // The renderer needs a beat to pick up the new viewport size.
  requestAnimationFrame(resize);
});
document.addEventListener('fullscreenchange', () => {
  if (!document.fullscreenElement) {
    document.body.classList.remove('immersive');
    btnFull.textContent = '🖥 Fullscreen';
  }
  resize();
});
// Pressing 'F' also toggles fullscreen — useful for demos.
window.addEventListener('keydown', (e) => {
  if (e.key === 'f' || e.key === 'F') btnFull.click();
});

// -------- Trot animation helper --------
function animateLegs(t, walkRate) {
  const legs = robot.userData.legs;
  // Diagonal pair gait: FL+RR vs FR+RL
  const pairs = { 'FL': 0, 'RR': 0, 'FR': Math.PI, 'RL': Math.PI };
  legs.forEach(({ hip, knee, name }) => {
    const ph = pairs[name];
    const stride = Math.sin(t * 6 * walkRate + ph) * 0.25;
    hip.rotation.x = stride;
    // Bend knee on swing phase (positive stride = forward swing)
    knee.rotation.x = -Math.max(0, stride) * 1.6;
  });
}

// -------- Resize --------
function resize() {
  // Always derive from the actual viewport rather than canvas.clientWidth
  // (which lags during fullscreen transitions). updateStyle=true so the
  // canvas's CSS dimensions get rewritten too — otherwise the drawing
  // buffer is correct but the canvas element stays at its old size.
  const w = window.innerWidth;
  const h = window.innerHeight;
  renderer.setSize(w, h, true);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
// Fullscreen transitions don't always emit a 'resize' event before the
// new size is queryable — listen on fullscreenchange and do a couple of
// follow-up resizes a frame apart to catch the late layout.
function resizeBurst() {
  resize();
  requestAnimationFrame(resize);
  setTimeout(resize, 60);
}
document.addEventListener('fullscreenchange', resizeBurst);
resize();

// -------- Main loop --------
const WALK_SPEED = 0.80;   // m/s — punchy demo pace
const TURN_RATE  = 1.80;   // rad/s
const DWELL_SEC  = 1.2;
const POS_EPS    = 0.035;
const ANG_EPS    = 0.05;

document.getElementById('loading').style.display = 'none';
refreshHUD();
narration.show(`<span class="badge">READY</span>Press ▶ Play to start the scout demo.`);

function tick(now) {
  const dt = Math.min(0.05, (now - state.lastTime) / 1000) * state.speed;
  state.lastTime = now;

  // Pulse the camera lens regardless
  robot.userData.lens.material.emissiveIntensity = 0.45 + 0.30 * Math.sin(now * 0.005);

  // Bbox subtle scale pulse on visible overlays
  state.bboxTime += dt;
  for (const bb of bboxOverlays) {
    if (bb.visible) {
      const s = 1.0 + 0.06 * Math.sin(state.bboxTime * 4);
      bb.scale.set(s, s, s);
      bb.lookAt(camera.position);
    }
  }

  if (state.playing && state.wpIdx < path.length) {
    const wp = path[state.wpIdx];
    state.pass = wp.pass;

    if (state.phase === 'walk') {
      // Move toward waypoint
      const dx = wp.x - robot.position.x;
      const dz = wp.y - robot.position.z;
      const dist = Math.hypot(dx, dz);

      // Smoothly rotate yaw toward the waypoint's target heading WHILE
      // moving so the dog visibly traces the U-turn instead of spinning
      // in place at each waypoint.
      const dy = wp.yaw - robot.rotation.y;
      const yawErr = Math.atan2(Math.sin(dy), Math.cos(dy));
      if (Math.abs(yawErr) > ANG_EPS) {
        robot.rotation.y += Math.sign(yawErr) *
          Math.min(Math.abs(yawErr), TURN_RATE * dt);
      } else {
        robot.rotation.y = wp.yaw;
      }

      if (dist < POS_EPS) {
        // Arrived. Snap to exact position.
        robot.position.x = wp.x;
        robot.position.z = wp.y;
        if (wp.kind === 'plant' && Math.abs(yawErr) <= ANG_EPS) {
          state.phase = 'dwell';
          state.dwellLeft = DWELL_SEC;
          bboxOverlays[wp.plantIdx].visible = true;
          const p = plants[wp.plantIdx];
          const tag = p.isDiseased ? 'DISEASED' : 'HEALTHY';
          const color = p.isDiseased ? '#ff5a5f' : '#3ddcff';
          narration.show(
            `<span class="badge" style="background:${color};color:#0a0a0a">${tag}</span>` +
            `Plant ${wp.plantIdx + 1} (${wp.pass} pass) scanned — v2.0 detector finds tomato.`,
            2400
          );
        } else if (wp.kind === 'transit' && Math.abs(yawErr) <= ANG_EPS) {
          // Mid-U-turn waypoint — just advance, no dwell.
          if (wp.y === 0) {
            narration.show(
              `<span class="badge">U-TURN</span>End of row — dog walks across the connecting path to the right column.`,
              2400
            );
          }
          state.wpIdx++;
        }
        // If yaw still off, keep ticking with no motion so it rotates.
      } else {
        // Step toward waypoint
        const speedNow = WALK_SPEED * dt;
        const step = Math.min(speedNow, dist);
        robot.position.x += (dx / dist) * step;
        robot.position.z += (dz / dist) * step;
        // Drain battery proportionally to motion
        state.battery = Math.max(0, state.battery - 0.005 * dt * 60);
        animateLegs(now * 0.001, 1.0);
      }
      state.phase === 'walk' && (T.phase.textContent =
        wp.kind === 'transit' ? 'U-TURN' : 'WALK');
    } else if (state.phase === 'dwell') {
      state.dwellLeft -= dt;
      if (state.dwellLeft <= 0) {
        const wpDone = path[state.wpIdx];
        const pIdx = wpDone.plantIdx;
        const p = plants[pIdx];
        const firstTime = !state.scannedPlants.has(pIdx);
        state.scannedPlants.add(pIdx);
        if (p.isDiseased && !state.diseasedFound.has(pIdx)) {
          state.diseasedFound.add(pIdx);
          narration.show(
            `<span class="badge" style="background:#ff5a5f;color:#0a0a0a">🚨 DISEASED</span>` +
            `Plant <b>#${pIdx + 1}</b> is sick — Aggie flags it on the dashboard.`,
            3200
          );
        } else if (!p.isDiseased && firstTime) {
          // Quieter healthy narration only on first-time scan of each plant.
          narration.show(
            `<span class="badge" style="background:#3ddcff;color:#0a0a0a">HEALTHY</span>` +
            `Plant #${pIdx + 1} looks healthy on the ${wpDone.pass} side.`,
            1800
          );
        } else if (p.isDiseased) {
          // Second-pass confirmation of a known diseased plant.
          narration.show(
            `<span class="badge" style="background:#ff5a5f;color:#0a0a0a">CONFIRMED</span>` +
            `Plant #${pIdx + 1} diseased — second-side confirmation.`,
            2400
          );
        }
        state.phase = 'walk';
        state.wpIdx++;
      }
      T.phase.textContent = 'SCAN DWELL';
    }

    refreshHUD();
  } else if (state.wpIdx >= path.length && state.playing) {
    state.playing = false;
    document.getElementById('btnPlay').textContent = '▶ Play';
    const total = state.scannedPlants.size;
    const sick = state.diseasedFound.size;
    const sickList = [...state.diseasedFound].sort((a, b) => a - b)
      .map(i => `#${i + 1}`).join(', ') || 'none';
    narration.show(
      `<span class="badge" style="background:#3ddcff;color:#0a0a0a">DONE</span>` +
      `Scout complete — ${total - sick} healthy, ${sick} diseased (${sickList}). ` +
      `Each plant inspected from both sides for confidence.`,
      8000
    );
  }

  // Camera modes
  if (state.cameraMode === 'follow') {
    const camOffset = new THREE.Vector3(-1.2, 0.9, 0).applyAxisAngle(
      new THREE.Vector3(0, 1, 0), robot.rotation.y
    );
    const desired = robot.position.clone().add(camOffset);
    camera.position.lerp(desired, 0.07);
    controls.target.lerp(robot.position, 0.10);
  }
  controls.update();
  renderer.render(scene, camera);

  // --- PiP: render dog's-eye view + bbox overlay ----------------------
  if (pipRenderer) {
    pipRenderer.render(scene, dogCam);
    drawPipBboxes();
  }

  requestAnimationFrame(tick);
}

// Project the currently-scanned plant (and any nearby scanned plants)
// into the PiP camera and draw v2.0-style bboxes on the overlay canvas.
const _pipBboxes = document.getElementById('pipBboxes');
const _pipCtx = _pipBboxes ? _pipBboxes.getContext('2d') : null;
const _ndcVec = new THREE.Vector3();
function drawPipBboxes() {
  if (!_pipCtx) return;
  const w = _pipBboxes.width;
  const h = _pipBboxes.height;
  _pipCtx.clearRect(0, 0, w, h);
  // Iterate every plant. If it's in front of the dog (z<0 in camera frame
  // = +X in dog local) we project + draw a small bbox at its 2D location.
  // Highlight the currently-scanned plant in red/cyan and pulse it.
  const wp = path[Math.min(state.wpIdx, path.length - 1)];
  const dwelling = (state.phase === 'dwell');
  const currentIdx = wp && wp.kind === 'plant' ? wp.plantIdx : -1;
  for (let i = 0; i < plants.length; i++) {
    const p = plants[i];
    _ndcVec.copy(p.group.position);
    _ndcVec.y = 0.18;            // aim at mid-foliage height
    _ndcVec.project(dogCam);
    if (_ndcVec.z > 1 || _ndcVec.z < -1) continue;  // outside frustum
    const sx = (_ndcVec.x + 1) * 0.5 * w;
    const sy = (1 - (_ndcVec.y + 1) * 0.5) * h;
    // Skip off-screen
    if (sx < -50 || sx > w + 50 || sy < -50 || sy > h + 50) continue;
    // Size shrinks with distance to camera (perspective-ish heuristic).
    const camWorld = new THREE.Vector3();
    dogCam.getWorldPosition(camWorld);
    const dist = camWorld.distanceTo(p.group.position);
    const boxSize = Math.max(18, 90 / Math.max(0.3, dist));
    const isCurrent = (i === currentIdx);
    const isDiseased = p.isDiseased;
    const color = isDiseased
      ? (isCurrent && dwelling ? '#ff5a5f' : 'rgba(255,90,95,.55)')
      : (isCurrent && dwelling ? '#3ddcff' : 'rgba(61,220,255,.55)');
    _pipCtx.lineWidth = isCurrent && dwelling ? 3 : 1.5;
    _pipCtx.strokeStyle = color;
    const sz = isCurrent && dwelling
      ? boxSize * (1.0 + 0.06 * Math.sin(state.bboxTime * 6))
      : boxSize;
    const bx = sx - sz / 2;
    const by = sy - sz / 2;
    _pipCtx.strokeRect(bx, by, sz, sz);
    if (isCurrent && dwelling) {
      const tag = `${isDiseased ? 'DISEASED' : 'tomato_plant'} ${isDiseased ? '0.94' : '0.87'}`;
      _pipCtx.font = 'bold 11px system-ui,sans-serif';
      _pipCtx.fillStyle = color;
      const tw = _pipCtx.measureText(tag).width + 8;
      _pipCtx.fillRect(bx, by - 14, tw, 14);
      _pipCtx.fillStyle = '#0a0a0a';
      _pipCtx.fillText(tag, bx + 4, by - 4);
    }
  }
}

requestAnimationFrame(tick);
})();

// aggie-3d.js — Go2 lidar 3D point cloud viewer.
// =============================================================
// Same idea as the Unitree app's lidar tab: a rotating 3D scatter
// of the live point cloud with the dog at the origin. Points are
// colored by height. Plant centroids (from server-side clustering)
// drop in as green/orange spheres so the operator can see where
// Aggie has decided "there's a plant here."
//
// Backend pushes:
//   { type: "lidar",
//     points: [x, y, z, x, y, z, ...]   // float32, body frame, meters
//     plants: [{x, y, label, conf}, ...]
//     yaw:    radians (optional)
//   }
// =============================================================

const stage  = document.getElementById('aggieStage');
const canvas = document.getElementById('aggieCanvas');

function waitForThree(retries = 50) {
  return new Promise((resolve, reject) => {
    const tick = () => {
      if (typeof THREE !== 'undefined') return resolve();
      if (--retries <= 0) return reject(new Error('THREE failed to load'));
      setTimeout(tick, 100);
    };
    tick();
  });
}

waitForThree().then(init).catch(err => {
  console.warn('Aggie lidar viewer disabled:', err);
  stage.innerHTML = `<div style="display:grid;place-items:center;height:100%;color:var(--ink-dim);font-family:'JetBrains Mono',monospace;font-size:11px;letter-spacing:1.5px;text-align:center">— lidar viewer needs three.js —<br><span style="font-size:10px;opacity:.6">network blocked the CDN load</span></div>`;
});

function init() {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x0a1410, 1);

  const scene  = new THREE.Scene();
  scene.fog    = new THREE.Fog(0x0a1410, 4, 12);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 60);
  camera.position.set(3.5, 2.8, 3.5);
  camera.lookAt(0, 0.3, 0);

  // Lights — only for the dog marker and plant balls. The point cloud
  // itself uses an unlit material.
  scene.add(new THREE.HemisphereLight(0xa8c0a0, 0x1a2a1c, 0.8));
  const sun = new THREE.DirectionalLight(0xffffff, 1.1);
  sun.position.set(4, 6, 3);
  scene.add(sun);

  // Reference grid (1m squares, 8m across).
  const grid = new THREE.GridHelper(8, 8, 0xd4ff3a, 0x223322);
  grid.material.opacity = 0.18;
  grid.material.transparent = true;
  scene.add(grid);

  // Dog marker — a flat triangle pointing forward (+X in body frame).
  const dogGeom = new THREE.ConeGeometry(0.18, 0.45, 8);
  // Default cone points along +Y; rotate so it points +X.
  dogGeom.rotateZ(-Math.PI / 2);
  dogGeom.translate(0.08, 0.05, 0); // lift slightly off ground
  const dogMat  = new THREE.MeshStandardMaterial({
    color: 0xd4ff3a, emissive: 0x4a6b00, metalness: 0.3, roughness: 0.5,
  });
  const dog = new THREE.Mesh(dogGeom, dogMat);
  scene.add(dog);

  // Point cloud — pre-allocate buffers for MAX_POINTS so we don't
  // realloc per frame. We reuse the buffers and update `drawRange`.
  const MAX_POINTS = 4000;
  const positions  = new Float32Array(MAX_POINTS * 3);
  const colors     = new Float32Array(MAX_POINTS * 3);
  const pcGeom     = new THREE.BufferGeometry();
  pcGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
  pcGeom.setAttribute('color',    new THREE.BufferAttribute(colors,    3).setUsage(THREE.DynamicDrawUsage));
  pcGeom.setDrawRange(0, 0);
  const pcMat = new THREE.PointsMaterial({
    size: 0.05, vertexColors: true, sizeAttenuation: true,
    transparent: true, opacity: 0.95,
  });
  const cloud = new THREE.Points(pcGeom, pcMat);
  scene.add(cloud);

  // Plant centroid markers — small floating spheres.
  const plantsGroup = new THREE.Group();
  scene.add(plantsGroup);

  // Overlay text canvas for status (3D scene + DOM overlay).
  const overlay = document.createElement('div');
  Object.assign(overlay.style, {
    position: 'absolute', left: '8px', top: '8px',
    color: 'rgba(212, 255, 58, 0.85)',
    font: '10px "JetBrains Mono", monospace',
    pointerEvents: 'none', userSelect: 'none',
  });
  overlay.textContent = 'LIDAR · 3D · waiting for robot…';
  stage.style.position = stage.style.position || 'relative';
  stage.appendChild(overlay);

  // ----- resize handling --------------------------------------------------
  function resize() {
    const r = stage.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return;
    renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / r.height;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  setTimeout(resize, 0);

  // ----- live data ingestion ---------------------------------------------
  let latestYaw   = 0;
  let lastLidarMs = 0;
  let nPoints     = 0;
  let pointAgeSec = 0;

  function colorForHeight(z) {
    // Cool (low) → warm (high): blue → cyan → green → yellow → orange
    const t = Math.max(0, Math.min(1, (z + 0.3) / 2.3));
    if (t < 0.25) {
      const u = t / 0.25;
      return [0.20, 0.40 + u * 0.50, 1.00];                       // blue → cyan
    } else if (t < 0.5) {
      const u = (t - 0.25) / 0.25;
      return [0.20, 0.90, 1.00 - u * 0.70];                       // cyan → green
    } else if (t < 0.75) {
      const u = (t - 0.5) / 0.25;
      return [0.20 + u * 0.70, 0.90, 0.30];                       // green → yellow
    } else {
      const u = (t - 0.75) / 0.25;
      return [0.90, 0.90 - u * 0.40, 0.30 - u * 0.20];            // yellow → orange
    }
  }

  function ingest(msg) {
    if (msg.points) {
      // Backend sends flat [x, y, z, x, y, z, ...]. Body-frame: +x forward,
      // +y left, +z up. Three.js convention: +x right, +y up, +z toward
      // camera. Remap: (xb, yb, zb) -> (-yb, zb, -xb).
      const src = msg.points;
      const n   = Math.min(Math.floor(src.length / 3), MAX_POINTS);
      for (let i = 0; i < n; i++) {
        const xb = src[i * 3 + 0];
        const yb = src[i * 3 + 1];
        const zb = src[i * 3 + 2];
        positions[i * 3 + 0] = -yb;
        positions[i * 3 + 1] =  zb;
        positions[i * 3 + 2] = -xb;
        const [r, g, b] = colorForHeight(zb);
        colors[i * 3 + 0] = r;
        colors[i * 3 + 1] = g;
        colors[i * 3 + 2] = b;
      }
      nPoints = n;
      pcGeom.setDrawRange(0, n);
      pcGeom.attributes.position.needsUpdate = true;
      pcGeom.attributes.color.needsUpdate    = true;
    }
    if (typeof msg.yaw === 'number') latestYaw = msg.yaw;
    if (msg.plants !== undefined) updatePlants(msg.plants || []);
    lastLidarMs = Date.now();
  }

  // Pool of reusable spheres for plant markers.
  const plantPool = [];
  function makePlantMarker(color) {
    const geom = new THREE.SphereGeometry(0.10, 12, 8);
    const mat  = new THREE.MeshStandardMaterial({
      color, emissive: color, emissiveIntensity: 0.4,
      metalness: 0.1, roughness: 0.4,
    });
    return new THREE.Mesh(geom, mat);
  }
  function updatePlants(plants) {
    while (plantPool.length < plants.length) {
      const m = makePlantMarker(0x5cdc7f);
      plantsGroup.add(m);
      plantPool.push(m);
    }
    for (let i = 0; i < plantPool.length; i++) {
      const m = plantPool[i];
      if (i >= plants.length) { m.visible = false; continue; }
      const p = plants[i];
      const isDisease = p.label && p.label !== 'healthy';
      m.material.color.setHex(isDisease ? 0xff6b3a : 0x5cdc7f);
      m.material.emissive.setHex(isDisease ? 0x802211 : 0x1f5a2e);
      // Body-frame xy -> Three.js scene.
      m.position.set(-p.y, 0.50, -p.x);
      m.visible = true;
    }
  }

  // ----- render loop ------------------------------------------------------
  let theta = Math.PI * 1.4; // camera azimuth (slow auto-rotate)
  let lastT = performance.now();
  function frame() {
    const now = performance.now();
    const dt  = (now - lastT) / 1000;
    lastT = now;

    // Auto-rotate camera around the dog (the Unitree-app look).
    theta += dt * 0.18;
    const radius = 4.0;
    camera.position.x =  Math.sin(theta) * radius;
    camera.position.z =  Math.cos(theta) * radius;
    camera.position.y =  2.5;
    camera.lookAt(0, 0.4, 0);

    // Dog marker yaw follows latest reported yaw (mostly 0 if the backend
    // didn't supply it).
    dog.rotation.y = -latestYaw;

    // Overlay status.
    if (lastLidarMs) {
      pointAgeSec = (Date.now() - lastLidarMs) / 1000;
      overlay.textContent = `LIDAR · ${nPoints} pts · age ${pointAgeSec.toFixed(1)}s`;
      overlay.style.color = pointAgeSec > 2 ? 'rgba(255, 130, 60, 0.8)'
                                            : 'rgba(212, 255, 58, 0.85)';
    }

    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  frame();

  // Expose ingestion API so dashboard.js can push lidar messages.
  window.aggieLidar = { update: ingest };
}

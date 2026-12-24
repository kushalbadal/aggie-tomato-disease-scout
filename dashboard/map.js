// map.js — top-down live render of the scout's 2D map.
// Polls /api/robot/map at 2 Hz; draws occupancy grid + dog + plant POIs.

const canvas = document.getElementById('mapCanvas');
const ctx    = canvas.getContext('2d');
const W = canvas.width, H = canvas.height;

let paused = false;
let lastMap = null;

function worldToCanvas(wx, wy, extent) {
  // Map world (wx,wy) ∈ [-extent, +extent] → canvas pixel.
  // World +x → canvas right; world +y → canvas UP (so flip y when drawing).
  const sx = (wx + extent) / (2 * extent) * W;
  const sy = H - (wy + extent) / (2 * extent) * H;
  return [sx, sy];
}

function drawGrid(extent) {
  ctx.strokeStyle = 'rgba(255,255,255,0.04)';
  ctx.lineWidth = 1;
  for (let m = -extent; m <= extent; m += 1) {
    const [x, _y1] = worldToCanvas(m, 0, extent);
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    const [_x2, y] = worldToCanvas(0, m, extent);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }
  // Axes through origin
  ctx.strokeStyle = 'rgba(212,255,58,0.12)';
  ctx.lineWidth = 1;
  const [ox, oy] = worldToCanvas(0, 0, extent);
  ctx.beginPath(); ctx.moveTo(ox, 0); ctx.lineTo(ox, H); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(0, oy); ctx.lineTo(W, oy); ctx.stroke();
}

function drawOccupancy(occ) {
  const { extent_m, cell_m, grid_n, occupied } = occ;
  const cellPx = W / grid_n; // pixels per cell
  ctx.fillStyle = '#3a4a3e';
  const rows = occupied.rows, cols = occupied.cols;
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i], c = cols[i];
    // Grid (r,c) -> world via center: wx = -extent + (c+0.5)*cell_m, wy = -extent + (r+0.5)*cell_m
    // Canvas pixel: column index in canvas (with y flipped)
    const xPx = c * cellPx;
    const yPx = H - (r + 1) * cellPx;
    ctx.fillRect(xPx, yPx, Math.ceil(cellPx), Math.ceil(cellPx));
  }
}

function drawDog(pose, extent) {
  const [cx, cy] = worldToCanvas(pose.x, pose.y, extent);
  // Triangle: 14 px tall, pointing in dog's yaw direction.
  // World yaw 0 = +x direction (canvas right). Canvas y is flipped.
  const sz = 12;
  const yaw = pose.yaw || 0;
  // In canvas: angle = -yaw (because canvas y is flipped vs world)
  const a = -yaw;
  const p1 = [cx + sz * Math.cos(a),                cy + sz * Math.sin(a)];                  // nose
  const p2 = [cx + sz * Math.cos(a + 2.4),          cy + sz * Math.sin(a + 2.4)];            // back-left
  const p3 = [cx + sz * Math.cos(a - 2.4),          cy + sz * Math.sin(a - 2.4)];            // back-right
  ctx.fillStyle = '#d4ff3a';
  ctx.beginPath();
  ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.lineTo(p3[0], p3[1]); ctx.closePath();
  ctx.fill();
  // Outline
  ctx.strokeStyle = '#0a0a0a';
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

function plantColor(verdict) {
  if (verdict === 'diseased')   return '#ff5a5f';
  if (verdict === 'suspect' || verdict === 'suspicious') return '#ff9f6b';
  if (verdict === 'healthy')    return '#4ade80';
  return '#c0d0bb';  // unknown verdict
}

function drawPlants(plants, extent) {
  ctx.lineWidth = 2;
  plants.forEach(p => {
    const [px, py] = worldToCanvas(p.wx, p.wy, extent);
    ctx.fillStyle = plantColor(p.verdict);
    ctx.beginPath(); ctx.arc(px, py, 7, 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = '#0a0a0a';
    ctx.stroke();
  });
}

function render(map) {
  // Clear + dark background
  ctx.fillStyle = '#060d0a';
  ctx.fillRect(0, 0, W, H);
  if (!map || !map.available) {
    ctx.fillStyle = '#7a8c78';
    // Scale the empty-state text with the canvas (index uses 900px, map.html 600px)
    ctx.font = `${Math.round(W * 0.035)}px JetBrains Mono`;
    ctx.textAlign = 'center';
    ctx.fillText('Robot not connected', W / 2, H / 2);
    return;
  }
  const extent = (map.occupancy && map.occupancy.extent_m) || 10;
  drawGrid(extent);
  if (map.occupancy && map.occupancy.occupied) drawOccupancy(map.occupancy);
  if (map.plants_scanned)                       drawPlants(map.plants_scanned, extent);
  if (map.pose)                                  drawDog(map.pose, extent);
}

function updateStats(map) {
  if (!map || !map.available) {
    document.getElementById('poseVal').textContent = '— —';
    document.getElementById('poseYaw').textContent = 'yaw —';
    document.getElementById('hitsVal').textContent = '—';
    document.getElementById('cellsVal').textContent = '— cells';
    document.getElementById('plantsList').innerHTML =
      '<div style="color:var(--ink-dim);font-size:10px">Robot not connected.</div>';
    return;
  }
  const p = map.pose || {x:0,y:0,yaw:0};
  document.getElementById('poseVal').textContent =
    `${p.x.toFixed(2)} , ${p.y.toFixed(2)}`;
  document.getElementById('poseYaw').textContent =
    `yaw ${(p.yaw * 57.30).toFixed(1)}°`;
  const occ = map.occupancy || {};
  document.getElementById('hitsVal').textContent = (occ.n_hits || 0).toLocaleString();
  document.getElementById('cellsVal').textContent = `${occ.n_occupied || 0} cells`;
  const plants = map.plants_scanned || [];
  if (plants.length === 0) {
    document.getElementById('plantsList').innerHTML =
      '<div style="color:var(--ink-dim);font-size:10px">No scans yet — run a scout to populate.</div>';
  } else {
    document.getElementById('plantsList').innerHTML = plants.map((pl, i) => {
      const dot = `<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${plantColor(pl.verdict)};margin-right:6px"></span>`;
      const v = pl.verdict || 'unknown';
      return `<div class="plant-row">
        <span>${dot}#${i+1} · ${pl.wx.toFixed(2)},${pl.wy.toFixed(2)}</span>
        <span style="color:var(--ink-dim)">${v}</span>
      </div>`;
    }).join('');
  }
}

async function poll() {
  if (paused) return;
  try {
    const r = await fetch('/api/robot/map');
    const data = await r.json();
    lastMap = data;
    render(data);
    updateStats(data);
  } catch (e) {
    render(null);
    updateStats(null);
  }
}

document.getElementById('resetBtn').addEventListener('click', async () => {
  if (!confirm('Reset map? Re-centers world frame at dog\'s current pose and clears the occupancy grid.')) return;
  try {
    await fetch('/api/robot/map/reset', { method: 'POST' });
    poll();
  } catch (e) {}
});

document.getElementById('pauseBtn').addEventListener('click', (e) => {
  paused = !paused;
  e.target.textContent = paused ? '▶ Resume' : '⏸ Pause';
});

// Render once immediately, then poll @ 2 Hz
poll();
setInterval(poll, 500);

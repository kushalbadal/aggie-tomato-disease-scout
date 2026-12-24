// dashboard.js — Aggie web dashboard (brain)
// =============================================================
// 3-stage cascade: Stage 1 v6 plant (YOLO11l-seg multi-prompt) →
//   Stage 3a leaf-seg v7 (YOLO11l-seg multi-prompt, +tile fallback) →
//   Stage 3b YOLO11x-cls (10 classes, +TTA, +suspicious tier).
// + multi-frame fusion across robot scan angles + fruit filter.
// =============================================================

const BACKEND_WS = (() => {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${location.host}/ws/dashboard`;
})();

const $ = (id) => document.getElementById(id);

let ws = null;
let wsRetries = 0;
const counts = { healthy: 0, disease: 0, weed: 0, pest: 0 };
let logEntries = [];

// ---- ONNX model state ------------------------------------------------------
let yoloSession = null;
let clsSession = null;
let clsNames = [];
let modelsReady = false;
let inferBusy = false;
let inferCount = 0;
let inferStart = performance.now();

const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD  = [0.229, 0.224, 0.225];
const CLS_SIZE = 224;
const YOLO_SIZE = 640;
const YOLO_CONF = 0.40;
const YOLO_IOU = 0.50;
const YOLO_MAX_DET = 10;
const DEBUG_YOLO = false;
const SEG_MASK_SIZE = 160;
const NUM_MASK_COEFFS = 32;

const TREATMENTS = {
  bacterial_spot: 'Remove infected leaves. Apply copper-based bactericide. Avoid overhead watering.',
  early_blight: 'Remove lower infected leaves. Apply chlorothalonil or mancozeb fungicide.',
  late_blight: 'Remove and destroy infected plants immediately. Apply mefenoxam or chlorothalonil.',
  leaf_mold: 'Improve air circulation. Reduce humidity. Remove infected leaves.',
  mosaic_virus: 'No cure — remove and destroy infected plants. Control aphids.',
  septoria: 'Remove infected lower leaves. Apply mancozeb. Stake plants for airflow.',
  spider_mites: 'Spray undersides with water jet. Apply neem oil or insecticidal soap.',
  target_spot: 'Remove infected leaves. Improve spacing. Apply azoxystrobin fungicide.',
  yellow_leaf_curl: 'No cure — remove infected plants. Control whitefly populations.',
  healthy: 'Plant looks healthy. Continue regular monitoring.',
};

// ---- IndexedDB --------------------------------------------------------------
let idb = null;

function openIDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open('aggie-detections', 2);
    req.onupgradeneeded = (e) => {
      const d = e.target.result;
      if (!d.objectStoreNames.contains('det')) d.createObjectStore('det', { keyPath: 'id', autoIncrement: true });
    };
    req.onsuccess = () => { idb = req.result; resolve(); };
    req.onerror = () => reject(req.error);
  });
}

function idbAdd(rec) {
  try { idb.transaction('det', 'readwrite').objectStore('det').add(rec); } catch {}
}

function idbGetAll() {
  return new Promise((resolve, reject) => {
    const req = idb.transaction('det', 'readonly').objectStore('det').getAll();
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function idbClear() {
  try { idb.transaction('det', 'readwrite').objectStore('det').clear(); } catch {}
}

// ---- Model loading ----------------------------------------------------------
async function loadModels() {
  const el = $('modelStatus');
  try {
    el.textContent = 'Loading leaf detector...';
    console.log('[model] loading leaf detector');
    const t0 = performance.now();

    yoloSession = await ort.InferenceSession.create('/models/leaf-segmenter/leaf-seg.onnx', {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });

    el.textContent = 'Loading classifier...';
    console.log('[model] loading classifier');

    clsSession = await ort.InferenceSession.create('/models/disease-classifier/disease.onnx', {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });

    const resp = await fetch('/models/disease-classifier/disease.json');
    if (resp.ok) clsNames = (await resp.json()).class_names || [];

    // Warmup both models
    const warmY = new Float32Array(3 * YOLO_SIZE * YOLO_SIZE);
    await yoloSession.run({ [yoloSession.inputNames[0]]: new ort.Tensor('float32', warmY, [1, 3, YOLO_SIZE, YOLO_SIZE]) });
    const warmC = new Float32Array(3 * CLS_SIZE * CLS_SIZE);
    await clsSession.run({ [clsSession.inputNames[0]]: new ort.Tensor('float32', warmC, [1, 3, CLS_SIZE, CLS_SIZE]) });

    const dt = performance.now() - t0;
    console.log(`[model] both loaded in ${dt.toFixed(0)}ms`);
    el.textContent = `Models ready (${dt.toFixed(0)}ms)`;
    modelsReady = true;
  } catch (e) {
    console.error('[model] load failed', e);
    el.textContent = 'Model load failed';
  }
}

// ---- YOLO preprocessing (letterbox) -----------------------------------------
function letterbox(img) {
  const c = letterbox._c || (letterbox._c = document.createElement('canvas'));
  c.width = YOLO_SIZE; c.height = YOLO_SIZE;
  const ctx = c.getContext('2d');
  // Ultralytics YOLOv8 trains with letterbox pad color (114,114,114).
  ctx.fillStyle = 'rgb(114, 114, 114)';
  ctx.fillRect(0, 0, YOLO_SIZE, YOLO_SIZE);

  const iw = img.naturalWidth || img.width;
  const ih = img.naturalHeight || img.height;
  const scale = Math.min(YOLO_SIZE / iw, YOLO_SIZE / ih);
  const nw = Math.round(iw * scale);
  const nh = Math.round(ih * scale);
  const dx = Math.round((YOLO_SIZE - nw) / 2);
  const dy = Math.round((YOLO_SIZE - nh) / 2);

  ctx.drawImage(img, dx, dy, nw, nh);

  const { data } = ctx.getImageData(0, 0, YOLO_SIZE, YOLO_SIZE);
  const n = YOLO_SIZE * YOLO_SIZE;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i]       = data[i * 4]     / 255;
    out[i + n]   = data[i * 4 + 1] / 255;
    out[i + 2*n] = data[i * 4 + 2] / 255;
  }
  return { pixels: out, scale, dx, dy, origW: iw, origH: ih };
}

// ---- YOLO postprocessing ----------------------------------------------------
function parseYoloOutput(raw, shape, lbInfo) {
  // shape could be [1, 5, 8400] or [1, 8400, 5]
  let numBoxes, numFields;
  if (shape[1] < shape[2]) {
    numFields = shape[1]; numBoxes = shape[2];
  } else {
    numFields = shape[2]; numBoxes = shape[1];
  }

  if (DEBUG_YOLO) {
    console.log('[yolo-parse] numFields:', numFields, 'numBoxes:', numBoxes,
                'lbInfo:', JSON.stringify({ scale: lbInfo.scale, dx: lbInfo.dx, dy: lbInfo.dy, origW: lbInfo.origW, origH: lbInfo.origH }));
  }

  const hasMask = numFields > 5;

  // Detect if coords are normalized [0-1] or pixel [0-640] by sampling the best detection
  let bestSampleIdx = -1, bestSampleConf = 0;
  for (let i = 0; i < numBoxes; i++) {
    const c = shape[1] < shape[2] ? raw[4 * numBoxes + i] : raw[i * numFields + 4];
    if (c > bestSampleConf) { bestSampleConf = c; bestSampleIdx = i; }
  }
  let coordsNormalized = false;
  if (bestSampleIdx >= 0) {
    const sx = shape[1] < shape[2] ? raw[2 * numBoxes + bestSampleIdx] : raw[bestSampleIdx * numFields + 2];
    coordsNormalized = sx <= 1.5;
  }

  let dbgPassConf = 0, dbgFailSize = 0, dbgBestConf = 0, dbgBestIdx = -1;
  const dets = [];
  for (let i = 0; i < numBoxes; i++) {
    let cx, cy, w, h, conf;
    if (shape[1] < shape[2]) {
      cx = raw[0 * numBoxes + i];
      cy = raw[1 * numBoxes + i];
      w  = raw[2 * numBoxes + i];
      h  = raw[3 * numBoxes + i];
      conf = raw[4 * numBoxes + i];
    } else {
      cx = raw[i * numFields + 0];
      cy = raw[i * numFields + 1];
      w  = raw[i * numFields + 2];
      h  = raw[i * numFields + 3];
      conf = raw[i * numFields + 4];
    }

    if (conf > dbgBestConf) { dbgBestConf = conf; dbgBestIdx = i; }
    if (conf < YOLO_CONF) continue;
    dbgPassConf++;

    if (coordsNormalized) {
      cx *= YOLO_SIZE; cy *= YOLO_SIZE; w *= YOLO_SIZE; h *= YOLO_SIZE;
    }

    // Letterbox-space bbox (for mask cropping)
    const lbX1 = cx - w / 2, lbY1 = cy - h / 2;
    const lbX2 = cx + w / 2, lbY2 = cy + h / 2;

    // Un-letterbox to original image coords
    let x1 = (lbX1 - lbInfo.dx) / lbInfo.scale;
    let y1 = (lbY1 - lbInfo.dy) / lbInfo.scale;
    let x2 = (lbX2 - lbInfo.dx) / lbInfo.scale;
    let y2 = (lbY2 - lbInfo.dy) / lbInfo.scale;

    if (DEBUG_YOLO && dbgPassConf <= 3) {
      console.log(`[yolo-parse] det ${dbgPassConf}: i=${i} conf=${conf.toFixed(4)} cx=${cx.toFixed(2)} cy=${cy.toFixed(2)} w=${w.toFixed(2)} h=${h.toFixed(2)} → pre-clamp x1=${x1.toFixed(2)} y1=${y1.toFixed(2)} x2=${x2.toFixed(2)} y2=${y2.toFixed(2)}`);
    }

    x1 = Math.max(0, Math.min(x1, lbInfo.origW));
    y1 = Math.max(0, Math.min(y1, lbInfo.origH));
    x2 = Math.max(0, Math.min(x2, lbInfo.origW));
    y2 = Math.max(0, Math.min(y2, lbInfo.origH));

    if (x2 - x1 < 2 || y2 - y1 < 2) { dbgFailSize++; continue; }

    const det = { x1, y1, x2, y2, conf, lbX1, lbY1, lbX2, lbY2 };
    if (hasMask && shape[1] < shape[2]) {
      det.maskCoeffs = new Float32Array(NUM_MASK_COEFFS);
      for (let k = 0; k < NUM_MASK_COEFFS; k++) {
        det.maskCoeffs[k] = raw[(5 + k) * numBoxes + i];
      }
    }
    dets.push(det);
  }

  if (DEBUG_YOLO) {
    const bi = dbgBestIdx;
    if (bi >= 0) {
      const bcx = raw[0 * numBoxes + bi], bcy = raw[1 * numBoxes + bi];
      const bw = raw[2 * numBoxes + bi], bh = raw[3 * numBoxes + bi];
      console.log(`[yolo-parse] bestConf=${dbgBestConf.toFixed(4)} @i=${bi} cx=${bcx.toFixed(2)} cy=${bcy.toFixed(2)} w=${bw.toFixed(2)} h=${bh.toFixed(2)}`);
    }
    console.log(`[yolo-parse] passConf=${dbgPassConf} failSize=${dbgFailSize} final=${dets.length}`);
  }

  dets.sort((a, b) => b.conf - a.conf);
  return nms(dets, YOLO_IOU).slice(0, YOLO_MAX_DET);
}

function nms(dets, iouThresh) {
  const keep = [];
  const used = new Set();
  for (let i = 0; i < dets.length; i++) {
    if (used.has(i)) continue;
    keep.push(dets[i]);
    for (let j = i + 1; j < dets.length; j++) {
      if (used.has(j)) continue;
      if (iou(dets[i], dets[j]) > iouThresh) used.add(j);
    }
  }
  return keep;
}

function iou(a, b) {
  const ix1 = Math.max(a.x1, b.x1), iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2), iy2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (areaA + areaB - inter + 1e-6);
}

// ---- Mask generation from seg prototypes ------------------------------------
function generateDetMasks(dets, protoData, lbInfo) {
  const MH = SEG_MASK_SIZE, MW = SEG_MASK_SIZE;
  const maskScale = MW / YOLO_SIZE;

  for (const det of dets) {
    if (!det.maskCoeffs) continue;

    const mask = new Float32Array(MH * MW);
    for (let k = 0; k < NUM_MASK_COEFFS; k++) {
      const c = det.maskCoeffs[k];
      if (Math.abs(c) < 1e-6) continue;
      const off = k * MH * MW;
      for (let j = 0; j < MH * MW; j++) mask[j] += c * protoData[off + j];
    }

    for (let j = 0; j < mask.length; j++) mask[j] = 1 / (1 + Math.exp(-mask[j]));

    const mx1 = Math.max(0, Math.floor(det.lbX1 * maskScale));
    const my1 = Math.max(0, Math.floor(det.lbY1 * maskScale));
    const mx2 = Math.min(MW - 1, Math.ceil(det.lbX2 * maskScale));
    const my2 = Math.min(MH - 1, Math.ceil(det.lbY2 * maskScale));

    const binary = new Uint8Array(MH * MW);
    let maskPixels = 0;
    for (let y = my1; y <= my2; y++) {
      for (let x = mx1; x <= mx2; x++) {
        if (mask[y * MW + x] > 0.5) { binary[y * MW + x] = 1; maskPixels++; }
      }
    }

    det.maskBinary = binary;
    det.maskW = MW;
    det.maskH = MH;
    det.maskAreaFrac = maskPixels / (MH * MW);
    det.polygon = extractMaskPolygon(binary, MW, MH, lbInfo);
  }
}

function extractMaskPolygon(binary, w, h, lbInfo) {
  const leftEdge = [], rightEdge = [];
  for (let y = 0; y < h; y++) {
    let left = -1, right = -1;
    for (let x = 0; x < w; x++) {
      if (binary[y * w + x]) { if (left === -1) left = x; right = x; }
    }
    if (left !== -1) { leftEdge.push({ x: left, y }); rightEdge.push({ x: right, y }); }
  }
  if (leftEdge.length < 2) return [];

  const rawPoly = [...leftEdge];
  for (let i = rightEdge.length - 1; i >= 0; i--) rawPoly.push(rightEdge[i]);

  const ms = YOLO_SIZE / SEG_MASK_SIZE;
  const poly = rawPoly.map(p => ({
    x: Math.max(0, Math.min(1, (p.x * ms - lbInfo.dx) / lbInfo.scale / lbInfo.origW)),
    y: Math.max(0, Math.min(1, (p.y * ms - lbInfo.dy) / lbInfo.scale / lbInfo.origH)),
  }));

  if (poly.length > 60) {
    const step = Math.ceil(poly.length / 60);
    const out = [];
    for (let i = 0; i < poly.length; i += step) out.push(poly[i]);
    return out;
  }
  return poly;
}

// ---- Classifier preprocessing -----------------------------------------------
function preprocessCrop(img, x1, y1, x2, y2) {
  const c = preprocessCrop._c || (preprocessCrop._c = document.createElement('canvas'));
  c.width = CLS_SIZE; c.height = CLS_SIZE;
  const ctx = c.getContext('2d');
  const sw = x2 - x1, sh = y2 - y1;
  ctx.drawImage(img, x1, y1, sw, sh, 0, 0, CLS_SIZE, CLS_SIZE);
  const { data } = ctx.getImageData(0, 0, CLS_SIZE, CLS_SIZE);
  const n = CLS_SIZE * CLS_SIZE;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i]       = (data[i*4]     / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    out[i + n]   = (data[i*4 + 1] / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    out[i + 2*n] = (data[i*4 + 2] / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return out;
}

function preprocessCropMasked(img, det, lbInfo) {
  const c = preprocessCropMasked._c || (preprocessCropMasked._c = document.createElement('canvas'));
  c.width = CLS_SIZE; c.height = CLS_SIZE;
  const ctx = c.getContext('2d');
  const sw = det.x2 - det.x1, sh = det.y2 - det.y1;
  ctx.drawImage(img, det.x1, det.y1, sw, sh, 0, 0, CLS_SIZE, CLS_SIZE);

  if (det.maskBinary) {
    const imageData = ctx.getImageData(0, 0, CLS_SIZE, CLS_SIZE);
    const d = imageData.data;
    const ms = YOLO_SIZE / SEG_MASK_SIZE;
    for (let py = 0; py < CLS_SIZE; py++) {
      for (let px = 0; px < CLS_SIZE; px++) {
        const ox = det.x1 + (px / CLS_SIZE) * sw;
        const oy = det.y1 + (py / CLS_SIZE) * sh;
        const mx = Math.round((ox * lbInfo.scale + lbInfo.dx) / ms);
        const my = Math.round((oy * lbInfo.scale + lbInfo.dy) / ms);
        if (mx >= 0 && mx < det.maskW && my >= 0 && my < det.maskH && !det.maskBinary[my * det.maskW + mx]) {
          const idx = (py * CLS_SIZE + px) * 4;
          d[idx] = 124; d[idx+1] = 116; d[idx+2] = 104;
        }
      }
    }
    ctx.putImageData(imageData, 0, 0);
  }

  const { data } = ctx.getImageData(0, 0, CLS_SIZE, CLS_SIZE);
  const n = CLS_SIZE * CLS_SIZE;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i]       = (data[i*4]     / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    out[i + n]   = (data[i*4 + 1] / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    out[i + 2*n] = (data[i*4 + 2] / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return out;
}

function softmax(a) {
  const mx = Math.max(...a);
  const ex = a.map(v => Math.exp(v - mx));
  const s = ex.reduce((p, v) => p + v);
  return ex.map(v => v / s);
}

// ---- WebSocket --------------------------------------------------------------
function connect() {
  ws = new WebSocket(BACKEND_WS);
  ws.addEventListener('open', () => { wsRetries = 0; setServerStatus(true, 'Connected'); });
  ws.addEventListener('close', () => {
    setServerStatus(false, 'Reconnecting...');
    wsRetries++;
    setTimeout(connect, Math.min(1000 * 2 ** wsRetries, 15000));
  });
  ws.addEventListener('error', () => setServerStatus(false, 'No backend'));
  ws.addEventListener('message', (ev) => {
    try { handleMessage(JSON.parse(ev.data)); } catch (e) { console.warn('bad msg', e); }
  });
}

function setServerStatus(live, text) {
  $('serverConn').className = 'conn-pill' + (live ? ' live' : '');
  $('serverText').textContent = text;
}
function setPhoneStatus(on) {
  $('phoneConn').className = 'conn-pill' + (on ? ' live' : '');
  $('phoneText').textContent = on ? 'Phone linked' : 'No phone';
  $('feedMeta').textContent = on ? '-- live --' : '-- offline --';
  $('feedEmpty').classList.toggle('hidden', on);
}

function handleMessage(msg) {
  switch (msg.type) {
    case 'state':
      setPhoneStatus(msg.phones_connected > 0);
      // Counts are session-scoped and start at 0; we deliberately ignore
      // msg.summary (which is all-time totals from detections.db) so the
      // "Today" panel doesn't show historical numbers on page load.
      break;
    case 'phone_connected':
      setPhoneStatus(true);
      addBubble('system', 'Phone connected');
      break;
    case 'phone_disconnected':
      setPhoneStatus(false);
      $('feedImg').classList.remove('live');
      setFeedBorder('gray');
      clearDetCanvas();
      addBubble('system', 'Phone disconnected');
      break;
    case 'robot_connected':
      setRobotStatus(true);
      addBubble('system', 'Aggie (robot) connected — streaming live camera');
      break;
    case 'robot_disconnected':
      setRobotStatus(false);
      $('feedImg').classList.remove('live');
      setFeedBorder('gray');
      clearDetCanvas();
      window._detConfWindow = [];
      window._lastPrescreen = null;
      const lds = document.getElementById('liveDetStats');
      if (lds) lds.style.display = 'none';
      const pb = document.getElementById('prescreenBadge');
      if (pb) pb.style.display = 'none';
      addBubble('system', 'Aggie (robot) disconnected');
      break;
    case 'robot_battery':
      setBattery(msg.soc);
      break;
    case 'frame':
      onFrame(msg);
      break;
    case 'lidar':
      if (window.aggieLidar) window.aggieLidar.update(msg);
      break;
    case 'scan_request':
      onScanRequest(msg);
      break;
    case 'detection':
      addLogEntry(msg);
      window.dispatchEvent(new CustomEvent('aggie-detection', { detail: msg }));
      break;
    case 'scout_finished':
      onScoutFinished(msg);
      break;
    case 'chat_response':
      addBubble('aggie', msg.reply);
      if (msg.intent === 'patrol_start') {
        window.dispatchEvent(new CustomEvent('aggie-state', { detail: 'patrol' }));
        $('aggieState').textContent = 'PATROL';
      } else if (msg.intent === 'stop') {
        window.dispatchEvent(new CustomEvent('aggie-state', { detail: 'idle' }));
        $('aggieState').textContent = 'IDLE';
      }
      break;
  }
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

// ---- Detection canvas overlay -----------------------------------------------
const detCanvas = $('detCanvas');
const detCtx = detCanvas ? detCanvas.getContext('2d') : null;

function clearDetCanvas() {
  if (detCtx) {
    detCtx.clearRect(0, 0, detCanvas.width, detCanvas.height);
    detCanvas.width = 0;
    detCanvas.height = 0;
  }
  // Also clear the server-side stage-1 polygon overlay so a stale
  // mask doesn't linger after disconnect / phone-disconnect.
  const sc = document.getElementById('serverDetCanvas');
  if (sc) {
    const sctx = sc.getContext('2d');
    sctx.clearRect(0, 0, sc.width, sc.height);
    sc.width = 0;
    sc.height = 0;
  }
  window._lastServerDets = [];
}

// Update the cyan stage-1 latency badge in the top-left of the feed.
// Measures wall-clock interval between consecutive frame messages that
// carried server-side detection data — a reasonable proxy for end-to-end
// "what the dashboard sees" latency. Label is taken from the active
// detector reported by /api/project_status (v5.0 / v4.0 / v2.0).
function updateServerLatencyPill(msg) {
  const pill = document.getElementById('serverLatencyPill');
  if (!pill) return;
  const now = performance.now();
  if (window._lastServerMs) {
    const dt = Math.round(now - window._lastServerMs);
    const nbox = (msg.detections || []).length;
    const tag = window._activeDetectorTag || 'stage 1';
    pill.style.display = '';
    pill.textContent = `${tag} · ${dt} ms · ${nbox} box${nbox === 1 ? '' : 'es'}`;
    pill.style.borderColor = nbox > 0 ? 'rgba(61,220,255,.85)' : 'rgba(120,120,120,.45)';
  }
  window._lastServerMs = now;
}

// Live-detection stats for robot-mode testing — best conf in last
// 30 frames + a small histogram. Renders into #liveDetStats if present.
window._detConfWindow = [];
function updateLiveDetectStats(dets) {
  const box = document.getElementById('liveDetStats');
  if (!box) return;
  const best = (dets || []).reduce((m, d) => Math.max(m, +d.conf || 0), 0);
  window._detConfWindow.push(best);
  if (window._detConfWindow.length > 30) window._detConfWindow.shift();
  const w = window._detConfWindow;
  const max = Math.max(...w, 0).toFixed(2);
  const avg = (w.reduce((a, b) => a + b, 0) / Math.max(w.length, 1)).toFixed(2);
  const hit = w.filter(c => c > 0.30).length;
  box.innerHTML =
    `<strong>${window._activeDetectorTag || 'detector'}</strong>` +
    `&nbsp;·&nbsp;max ${max}&nbsp;·&nbsp;avg ${avg}` +
    `&nbsp;·&nbsp;${hit}/${w.length} ≥0.30`;
  box.style.display = '';
}

// Stage 2 verdict badge — colored pill under the feed showing the
// pre-detector's most recent healthy/suspect call. Stays empty when
// the backend isn't sending prescreen data (model missing, no plant
// detected this frame).
function updatePrescreenBadge(pre) {
  const box = document.getElementById('prescreenBadge');
  if (!box) return;
  if (!pre) {
    box.style.display = 'none';
    return;
  }
  const isHealthy = pre.verdict === 'healthy';
  const color = isHealthy ? '#82d268' : '#ff7058';
  box.style.display = '';
  box.style.color = color;
  box.style.borderColor = color;
  box.innerHTML =
    `<strong>Stage 2:</strong>&nbsp;${pre.verdict}` +
    `&nbsp;·&nbsp;conf ${pre.confidence.toFixed(2)}` +
    (pre.probs
      ? `&nbsp;<span style="opacity:.7">[H ${pre.probs.healthy.toFixed(2)} · S ${pre.probs.suspect.toFixed(2)}]</span>`
      : '');
}

// Snapshot: composite the live feed + bbox overlays into a PNG download.
function saveFeedSnapshot() {
  const img = document.getElementById('feedImg');
  if (!img || !img.naturalWidth) return;
  const w = img.naturalWidth, h = img.naturalHeight;
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  ctx.drawImage(img, 0, 0, w, h);
  // Overlay active stage-1 detector results (polygon if seg model).
  const dets = window._lastServerDets || [];
  const tagPrefix = window._activeDetectorTag || 'tomato_plant';
  ctx.lineWidth = 3;
  ctx.strokeStyle = '#3ddcff';
  ctx.font = 'bold 14px system-ui, sans-serif';
  ctx.fillStyle = '#3ddcff';
  for (const d of dets) {
    if (d.polygon && d.polygon.length >= 3) {
      ctx.beginPath();
      ctx.moveTo(d.polygon[0].x * w, d.polygon[0].y * h);
      for (let i = 1; i < d.polygon.length; i++) {
        ctx.lineTo(d.polygon[i].x * w, d.polygon[i].y * h);
      }
      ctx.closePath();
      ctx.fillStyle = 'rgba(61, 220, 255, 0.20)';
      ctx.fill();
      ctx.strokeStyle = '#3ddcff';
      ctx.stroke();
    } else {
      const bx = d.x1, by = d.y1;
      const bw = d.x2 - d.x1, bh = d.y2 - d.y1;
      ctx.strokeRect(bx, by, bw, bh);
    }
    const bx = d.x1, by = d.y1;
    const tag = `${tagPrefix} ${d.conf}`;
    const tw = ctx.measureText(tag).width + 10;
    ctx.fillStyle = '#3ddcff';
    ctx.fillRect(bx, Math.max(0, by - 18), tw, 18);
    ctx.fillStyle = '#0a0a0a';
    ctx.fillText(tag, bx + 5, Math.max(13, by - 5));
    ctx.fillStyle = '#3ddcff';
  }
  // dump as PNG download
  const ts = new Date().toISOString().slice(0, 19).replace(/[T:]/g, '-');
  const a = document.createElement('a');
  a.href = c.toDataURL('image/png');
  a.download = `aggie_snapshot_${ts}.png`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

function toggleBboxes() {
  window._showBboxes = window._showBboxes === false ? true : false;
  const c = document.getElementById('serverDetCanvas');
  if (c) c.style.display = window._showBboxes === false ? 'none' : '';
  const btn = document.getElementById('toggleBboxBtn');
  if (btn) btn.style.opacity = window._showBboxes === false ? '0.5' : '1';
}

function drawServerDetections(dets, imgW, imgH) {
  // Server-side stage-1 plant bboxes drawn on top of the feed image
  // (active detector reported by /api/project_status). We add a sibling
  // canvas so they survive even when the client cascade hasn't produced
  // its own overlay yet.
  let c = document.getElementById('serverDetCanvas');
  const feedImg = $('feedImg');
  const wrap = $('feedWrap');
  if (!feedImg || !wrap) return;
  if (!c) {
    c = document.createElement('canvas');
    c.id = 'serverDetCanvas';
    c.style.position = 'absolute';
    c.style.pointerEvents = 'none';
    c.style.left = '0';
    c.style.top = '0';
    wrap.appendChild(c);
  }
  const r = feedImg.getBoundingClientRect();
  const wr = wrap.getBoundingClientRect();
  c.style.left = (r.left - wr.left) + 'px';
  c.style.top  = (r.top  - wr.top)  + 'px';
  c.width  = r.width;
  c.height = r.height;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const sx = r.width  / imgW;
  const sy = r.height / imgH;
  // Pick polygon/bbox color from the latest Stage 2 verdict if present:
  //   healthy → green, suspect → red, otherwise the default cyan.
  const pre = window._lastPrescreen;
  let strokeRGB = '#3ddcff';      // cyan
  let fillRGBA  = 'rgba(61, 220, 255, 0.18)';
  if (pre) {
    if (pre.verdict === 'healthy') {
      strokeRGB = '#82d268';
      fillRGBA  = 'rgba(130, 210, 104, 0.20)';
    } else if (pre.verdict === 'suspect') {
      strokeRGB = '#ff7058';
      fillRGBA  = 'rgba(255, 112, 88, 0.22)';
    }
  }
  ctx.lineWidth = 3;
  ctx.strokeStyle = strokeRGB;
  ctx.font = 'bold 12px system-ui, sans-serif';
  ctx.fillStyle = strokeRGB;
  const tagPrefix = window._activeDetectorTag || 'plant';
  for (const d of dets) {
    // Prefer polygon (segmentation mask) over bbox when available.
    if (d.polygon && d.polygon.length >= 3) {
      // Polygon coords are NORMALIZED [0..1] from the backend.
      ctx.beginPath();
      ctx.moveTo(d.polygon[0].x * c.width, d.polygon[0].y * c.height);
      for (let i = 1; i < d.polygon.length; i++) {
        ctx.lineTo(d.polygon[i].x * c.width, d.polygon[i].y * c.height);
      }
      ctx.closePath();
      ctx.fillStyle = fillRGBA;
      ctx.fill();
      ctx.strokeStyle = strokeRGB;
      ctx.stroke();
      ctx.fillStyle = strokeRGB;
    } else {
      const x = d.x1 * sx, y = d.y1 * sy;
      const w = (d.x2 - d.x1) * sx, h = (d.y2 - d.y1) * sy;
      ctx.strokeRect(x, y, w, h);
    }
    // Label badge anchored at the bbox top-left (consistent regardless of poly).
    const lx = d.x1 * sx, ly = d.y1 * sy;
    let tag = `${tagPrefix} ${d.conf}`;
    if (pre) tag += `  ·  ${pre.verdict}`;
    const tw = ctx.measureText(tag).width + 8;
    ctx.fillRect(lx, ly - 16, tw, 16);
    ctx.fillStyle = '#0a0a0a';
    ctx.fillText(tag, lx + 4, ly - 4);
    ctx.fillStyle = strokeRGB;
  }
  // Cheap live-stats: latest detection count + best conf.
  if (typeof updateLiveDetectStats === 'function') {
    updateLiveDetectStats(dets);
  }
}

function drawDetections(dets, imgW, imgH) {
  if (!detCtx) return;
  const feedImg = $('feedImg');
  const wrap = $('feedWrap');
  const imgRect = feedImg.getBoundingClientRect();
  const wrapRect = wrap.getBoundingClientRect();

  // Position canvas exactly over the rendered image
  const offX = imgRect.left - wrapRect.left;
  const offY = imgRect.top - wrapRect.top;
  detCanvas.style.left = offX + 'px';
  detCanvas.style.top = offY + 'px';
  detCanvas.style.width = imgRect.width + 'px';
  detCanvas.style.height = imgRect.height + 'px';
  detCanvas.width = imgRect.width;
  detCanvas.height = imgRect.height;

  detCtx.clearRect(0, 0, detCanvas.width, detCanvas.height);

  const dispW = imgRect.width, dispH = imgRect.height;
  const sx = 0, sy = 0, sw = dispW, sh = dispH;

  for (const d of dets) {
    const color = d.category === 'healthy' ? '#4ade80' : '#ff5a5f';
    const fillColor = d.category === 'healthy' ? 'rgba(74,222,128,0.25)' : 'rgba(255,90,95,0.25)';

    if (d.polygon && d.polygon.length > 2) {
      detCtx.fillStyle = fillColor;
      detCtx.beginPath();
      detCtx.moveTo(sx + d.polygon[0].x * sw, sy + d.polygon[0].y * sh);
      for (let i = 1; i < d.polygon.length; i++) {
        detCtx.lineTo(sx + d.polygon[i].x * sw, sy + d.polygon[i].y * sh);
      }
      detCtx.closePath();
      detCtx.fill();
      detCtx.strokeStyle = color;
      detCtx.lineWidth = 2;
      detCtx.stroke();
    } else {
      const bx1 = sx + (d.x1 / imgW) * sw, by1 = sy + (d.y1 / imgH) * sh;
      const bx2 = sx + (d.x2 / imgW) * sw, by2 = sy + (d.y2 / imgH) * sh;
      detCtx.strokeStyle = color;
      detCtx.lineWidth = 3;
      detCtx.strokeRect(bx1, by1, bx2 - bx1, by2 - by1);
    }

    const x1 = sx + (d.x1 / imgW) * sw;
    const y1 = sy + (d.y1 / imgH) * sh;
    const sevText = d.severity != null ? ` · ${d.severity}%` : '';
    const label = `${(d.cls || '').replace(/_/g, ' ')} ${(d.clsConf * 100).toFixed(0)}%${sevText}`;
    detCtx.font = 'bold 12px "JetBrains Mono", monospace';
    const tm = detCtx.measureText(label);
    const lh = 18;
    const ly = y1 - lh - 2;

    detCtx.fillStyle = color;
    detCtx.fillRect(x1, ly, tm.width + 10, lh);
    detCtx.fillStyle = d.category === 'healthy' ? '#0a1410' : '#fff';
    detCtx.fillText(label, x1 + 5, ly + 13);
  }
}

// ---- Live feed + inference --------------------------------------------------
const _dec = new Image();
let borderTimer = null;

function setFeedBorder(type) {
  const w = $('feedWrap');
  w.classList.remove('border-healthy', 'border-disease', 'border-gray');
  w.classList.add('border-' + type);
  clearTimeout(borderTimer);
  borderTimer = setTimeout(() => {
    w.classList.remove('border-healthy', 'border-disease');
    w.classList.add('border-gray');
  }, 2000);
}

async function onFrame(msg) {
  const img = $('feedImg');
  img.src = msg.data;
  img.classList.add('live');

  // Native camera resolution + measured fps surfaced in feedMeta so the
  // operator can see exactly what's coming off the dog (no client-side
  // resize; CSS only constrains the *displayed* size — see 1:1 toggle).
  const now = performance.now();
  if (window._lastFrameAt) {
    const dt = now - window._lastFrameAt;
    if (dt > 0) {
      window._fpsEma = window._fpsEma == null
        ? 1000 / dt
        : 0.8 * window._fpsEma + 0.2 * (1000 / dt);
    }
  }
  window._lastFrameAt = now;
  const fpsStr = window._fpsEma ? `${window._fpsEma.toFixed(1)} fps` : '--';
  const meta = document.getElementById('feedMeta');
  if (meta) meta.textContent = `${msg.w}×${msg.h} · ${fpsStr}`;

  // Server-side stage-1 detections (active plant detector). The client
  // cascade still runs for leaf-level disease classification — stage-1
  // is overlaid in cyan as a coarser "plant here" prior. We ALWAYS
  // call drawServerDetections so an empty-detection frame clears any
  // stale polygon left over from the previous detected frame.
  if (msg.detections !== undefined) {
    const dets = msg.detections || [];
    window._lastServerDets = dets;
    window._lastServerW = msg.w;
    window._lastServerH = msg.h;
    // Stage 2 verdict (healthy/suspect) colors the bbox + lights the badge.
    window._lastPrescreen = msg.prescreen || null;
    if (window._showBboxes !== false) drawServerDetections(dets, msg.w, msg.h);
    updateServerLatencyPill(msg);
    updatePrescreenBadge(msg.prescreen);
  }

  // Per-frame client-side leaf cascade is obsolete: scout mode runs
  // Stage 1 server-side, and full diagnosis is offline via /api/runs.
  // Clear any stale labels so the overlay doesn't lie.
  const _ol = document.getElementById('feedOverlayLabel');
  if (_ol) _ol.textContent = '';
  const _pill = document.getElementById('inferPill');
  if (_pill) _pill.textContent = '';
  return;

  // (legacy client cascade below — kept for reference, never runs)
  if (!modelsReady || inferBusy) return;
  inferBusy = true;

  try {
    _dec.src = msg.data;
    await _dec.decode();

    const t0 = performance.now();

    // Stage 1: YOLO leaf detection
    const lb = letterbox(_dec);
    const yoloTensor = new ort.Tensor('float32', lb.pixels, [1, 3, YOLO_SIZE, YOLO_SIZE]);
    const tYolo0 = performance.now();
    const yoloOut = await yoloSession.run({ [yoloSession.inputNames[0]]: yoloTensor });
    const tYolo = performance.now() - tYolo0;

    const rawTensor = yoloOut[yoloSession.outputNames[0]];
    const yoloDims = rawTensor.dims;
    const yoloData = new Float32Array(rawTensor.data);
    const protoTensor = yoloOut[yoloSession.outputNames[1]];
    const protoData = protoTensor ? new Float32Array(protoTensor.data) : null;

    if (DEBUG_YOLO) {
      const numAnchors = yoloDims[2];
      let confMax = 0, confSum = 0;
      for (let i = 4 * numAnchors; i < 5 * numAnchors; i++) {
        const v = yoloData[i];
        if (v > confMax) confMax = v;
        confSum += v;
      }
      console.log('[yolo-debug] outputNames:', yoloSession.outputNames);
      console.log('[yolo-debug] output dims:', Array.from(yoloDims));
      console.log('[yolo-debug] data length:', yoloData.length, 'type:', yoloData.constructor.name);
      console.log('[yolo-debug] conf channel: max=', confMax.toFixed(4),
                  'mean=', (confSum / numAnchors).toFixed(4));
    }

    const leafDets = parseYoloOutput(yoloData, yoloDims, lb);
    if (protoData) generateDetMasks(leafDets, protoData, lb);

    const ol = $('feedOverlayLabel');

    if (leafDets.length === 0) {
      clearDetCanvas();
      ol.textContent = 'NO LEAVES DETECTED';
      ol.className = 'feed-overlay-label uncertain';
      setFeedBorder('gray');
      send({ type: 'detection_result', label: 'uncertain', confidence: 0, category: 'uncertain' });

      inferCount++;
      const elapsed = (performance.now() - inferStart) / 1000;
      if (elapsed > 1) {
        const dt = performance.now() - t0;
        $('inferPill').textContent = `Leaf · 0 found · ${dt.toFixed(0)}ms`;
        inferCount = 0; inferStart = performance.now();
      }
      inferBusy = false;
      return;
    }

    // Stage 2: classify each leaf crop (mask-aware)
    const tCls0 = performance.now();
    const results = [];
    for (const det of leafDets) {
      const cropPixels = det.maskBinary
        ? preprocessCropMasked(_dec, det, lb)
        : preprocessCrop(_dec, det.x1, det.y1, det.x2, det.y2);
      const clsTensor = new ort.Tensor('float32', cropPixels, [1, 3, CLS_SIZE, CLS_SIZE]);
      const clsOut = await clsSession.run({ [clsSession.inputNames[0]]: clsTensor });
      const logits = Array.from(Object.values(clsOut)[0].data);
      const probs = softmax(logits);
      let best = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;

      const cls = clsNames[best] || `class_${best}`;
      const category = cls === 'healthy' ? 'healthy' : 'disease';
      const severity = (category === 'disease' && det.maskAreaFrac)
        ? Math.round(det.maskAreaFrac * 100) : null;
      results.push({
        x1: det.x1, y1: det.y1, x2: det.x2, y2: det.y2,
        leafConf: det.conf,
        cls, clsConf: probs[best], category, severity,
        polygon: det.polygon || [],
        top3: probs.map((p, i) => ({ cls: clsNames[i], p })).sort((a, b) => b.p - a.p).slice(0, 3),
      });
    }
    const tCls = performance.now() - tCls0;
    const dt = performance.now() - t0;

    // Draw detections on canvas overlay
    drawDetections(results, lb.origW, lb.origH);

    // Determine primary detection
    let primary;
    const diseased = results.filter(r => r.category === 'disease');
    if (diseased.length > 0) {
      primary = diseased.reduce((a, b) => b.clsConf > a.clsConf ? b : a);
    } else {
      primary = results.reduce((a, b) => b.clsConf > a.clsConf ? b : a);
    }

    // Update overlay label
    ol.textContent = `${primary.cls.replace(/_/g, ' ').toUpperCase()} · ${(primary.clsConf * 100).toFixed(0)}%`;
    ol.className = 'feed-overlay-label ' + primary.category;

    // Set border
    setFeedBorder(primary.category === 'healthy' ? 'healthy' : 'disease');

    // Log and broadcast
    const rec = {
      timestamp: new Date().toISOString(),
      class: primary.category,
      label: primary.cls,
      confidence: primary.clsConf,
      category: primary.category,
      n_leaves: results.length,
      classes: results.map(r => r.cls),
      source: 'dashboard',
    };
    addLogEntry(rec);
    window.dispatchEvent(new CustomEvent('aggie-detection', { detail: rec }));
    if (idb) { idbAdd(rec); updateHistoryStats(); }
    send({
      type: 'detection_result',
      label: primary.cls,
      confidence: primary.clsConf,
      category: primary.category,
      detections: results.map(r => ({
        x1: r.x1, y1: r.y1, x2: r.x2, y2: r.y2,
        cls: r.cls, clsConf: r.clsConf, category: r.category,
        severity: r.severity,
        polygon: r.polygon,
      })),
      frameW: lb.origW,
      frameH: lb.origH,
    });

    // FPS counter
    inferCount++;
    const elapsed = (performance.now() - inferStart) / 1000;
    if (elapsed > 1) {
      $('inferPill').textContent = `Leaf · ${results.length} found · ${dt.toFixed(0)}ms (yolo ${tYolo.toFixed(0)} + cls ${tCls.toFixed(0)})`;
      inferCount = 0; inferStart = performance.now();
    }
  } catch (e) {
    console.warn('[inference]', e);
  } finally {
    inferBusy = false;
  }
}

// ---- Scan request (high-quality capture from phone) -------------------------
async function onScanRequest(msg) {
  if (!modelsReady) return;

  try {
    const img = new Image();
    img.src = msg.data;
    await img.decode();

    const lb = letterbox(img);
    const yoloTensor = new ort.Tensor('float32', lb.pixels, [1, 3, YOLO_SIZE, YOLO_SIZE]);
    const yoloOut = await yoloSession.run({ [yoloSession.inputNames[0]]: yoloTensor });
    const rawTensor = yoloOut[yoloSession.outputNames[0]];
    const yoloDims = rawTensor.dims;
    const yoloData = new Float32Array(rawTensor.data);
    const protoTensor = yoloOut[yoloSession.outputNames[1]];
    const protoData = protoTensor ? new Float32Array(protoTensor.data) : null;
    const leafDets = parseYoloOutput(yoloData, yoloDims, lb);
    if (protoData) generateDetMasks(leafDets, protoData, lb);

    if (leafDets.length === 0) {
      send({
        type: 'scan_result',
        label: 'no_leaf',
        confidence: 0,
        category: 'uncertain',
        summary: 'No leaves detected in scan.',
        timestamp: msg.timestamp,
      });
      return;
    }

    const results = [];
    for (const det of leafDets) {
      const cropPixels = det.maskBinary
        ? preprocessCropMasked(img, det, lb)
        : preprocessCrop(img, det.x1, det.y1, det.x2, det.y2);
      const clsTensor = new ort.Tensor('float32', cropPixels, [1, 3, CLS_SIZE, CLS_SIZE]);
      const clsOut = await clsSession.run({ [clsSession.inputNames[0]]: clsTensor });
      const logits = Array.from(Object.values(clsOut)[0].data);
      const probs = softmax(logits);
      let best = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
      const cls = clsNames[best] || `class_${best}`;
      const category = cls === 'healthy' ? 'healthy' : 'disease';
      const severity = (category === 'disease' && det.maskAreaFrac)
        ? Math.round(det.maskAreaFrac * 100) : null;
      results.push({
        x1: det.x1, y1: det.y1, x2: det.x2, y2: det.y2,
        leafConf: det.conf, cls, clsConf: probs[best], category, severity,
        polygon: det.polygon || [],
      });
    }

    // Draw annotated image
    const annotCanvas = document.createElement('canvas');
    annotCanvas.width = img.naturalWidth || img.width;
    annotCanvas.height = img.naturalHeight || img.height;
    const actx = annotCanvas.getContext('2d');
    const aw = img.naturalWidth || img.width, ah = img.naturalHeight || img.height;
    actx.drawImage(img, 0, 0);
    for (const r of results) {
      const color = r.category === 'healthy' ? '#4ade80' : '#ff5a5f';
      if (r.polygon && r.polygon.length > 2) {
        actx.fillStyle = r.category === 'healthy' ? 'rgba(74,222,128,0.25)' : 'rgba(255,90,95,0.25)';
        actx.beginPath();
        actx.moveTo(r.polygon[0].x * aw, r.polygon[0].y * ah);
        for (let i = 1; i < r.polygon.length; i++) actx.lineTo(r.polygon[i].x * aw, r.polygon[i].y * ah);
        actx.closePath();
        actx.fill();
        actx.strokeStyle = color;
        actx.lineWidth = 2;
        actx.stroke();
      } else {
        actx.strokeStyle = color;
        actx.lineWidth = 3;
        actx.strokeRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1);
      }
      actx.font = 'bold 14px monospace';
      const sevText = r.severity != null ? ` · ${r.severity}%` : '';
      const label = `${r.cls.replace(/_/g, ' ')} ${(r.clsConf * 100).toFixed(0)}%${sevText}`;
      actx.fillStyle = color;
      actx.fillRect(r.x1, r.y1 - 18, actx.measureText(label).width + 8, 18);
      actx.fillStyle = r.category === 'healthy' ? '#0a1410' : '#fff';
      actx.fillText(label, r.x1 + 4, r.y1 - 4);
    }
    const annotatedImage = annotCanvas.toDataURL('image/jpeg', 0.85);

    // Build summary
    const healthyCount = results.filter(r => r.category === 'healthy').length;
    const diseaseCount = results.filter(r => r.category !== 'healthy').length;
    let summary = `${results.length} leaf${results.length > 1 ? 'es' : ''}:`;
    if (healthyCount > 0) summary += ` ${healthyCount} healthy`;
    if (diseaseCount > 0) summary += `${healthyCount > 0 ? ',' : ''} ${diseaseCount} diseased`;
    const uniqueClasses = [...new Set(results.map(r => r.cls))];
    if (uniqueClasses.length > 0) summary += ` (${uniqueClasses.join(', ').replace(/_/g, ' ')})`;

    let primary;
    const diseased = results.filter(r => r.category === 'disease');
    if (diseased.length > 0) primary = diseased.reduce((a, b) => b.clsConf > a.clsConf ? b : a);
    else primary = results.reduce((a, b) => b.clsConf > a.clsConf ? b : a);

    const rec = {
      timestamp: msg.timestamp || new Date().toISOString(),
      class: primary.category,
      label: primary.cls,
      confidence: primary.clsConf,
      category: primary.category,
      n_leaves: results.length,
      classes: results.map(r => r.cls),
      source: 'scan',
    };
    addLogEntry(rec);
    if (idb) { idbAdd(rec); updateHistoryStats(); }

    // Show SCAN badge on feed
    const ol = $('feedOverlayLabel');
    if (ol) {
      ol.textContent = `SCAN: ${primary.cls.replace(/_/g, ' ').toUpperCase()} ${(primary.clsConf * 100).toFixed(0)}%`;
      ol.className = 'feed-overlay-label ' + primary.category;
    }

    send({
      type: 'scan_result',
      label: primary.cls,
      confidence: primary.clsConf,
      category: primary.category,
      severity: primary.severity || 0,
      treatment: TREATMENTS[primary.cls] || '',
      summary,
      annotated_image: annotatedImage,
      n_leaves: results.length,
      classes: results.map(r => r.cls),
      timestamp: msg.timestamp,
    });

    console.log(`[scan] ${results.length} leaves: ${summary}`);
  } catch (e) {
    console.error('[scan] error', e);
    send({ type: 'scan_result', label: 'error', confidence: 0, category: 'uncertain', summary: 'Scan analysis failed.' });
  }
}

// ---- Detection log ----------------------------------------------------------
function addLogEntry(msg) {
  const cls = msg.class || msg.category || 'unknown';
  if (cls in counts) counts[cls]++;
  refreshCounts();

  const time = new Date(msg.timestamp || Date.now());
  const tStr = time.toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute: '2-digit' });
  logEntries.unshift({
    time: tStr, cls,
    label: (msg.label || cls).replace(/_/g, ' '),
    confidence: msg.confidence || 0,
    plantId: msg.plant_id || 0,
    nLeaves: msg.n_leaves || 0,
  });
  if (logEntries.length > 40) logEntries.pop();
  renderLog();
}

function renderLog() {
  const tbl = $('logTable');
  if (!logEntries.length) {
    tbl.innerHTML = '<div class="dt-row"><div class="dt-time">--:--</div><div><span class="dt-tag">SYSTEM</span></div><div class="dt-msg">Waiting for detections...</div><div class="dt-conf">--</div></div>';
    return;
  }
  tbl.innerHTML = logEntries.map(r => `
    <div class="dt-row">
      <div class="dt-time">${r.time}</div>
      <div><span class="dt-tag ${r.cls}">${r.cls}</span></div>
      <div class="dt-msg">${esc(r.label)}${r.nLeaves ? `<span class="label">${r.nLeaves} leaf</span>` : ''}</div>
      <div class="dt-conf">${(r.confidence * 100).toFixed(0)}%</div>
    </div>`).join('');
  $('logMeta').textContent = `${logEntries.length} events`;
}

function refreshCounts() {
  $('cHealthy').textContent = counts.healthy;
  $('cDisease').textContent = counts.disease;
  $('cWeed').textContent = counts.weed;
  $('cPest').textContent = counts.pest;
  const t = Object.values(counts).reduce((a, b) => a + b, 0);
  $('totalCount').textContent = `${t} ${t === 1 ? 'plant' : 'plants'}`;
}

function hydrateCounts(s) {
  Object.assign(counts, { healthy: s.healthy||0, disease: s.disease||0, weed: s.weed||0, pest: s.pest||0 });
  refreshCounts();
}

// ---- History + export -------------------------------------------------------
async function updateHistoryStats() {
  if (!idb) return;
  try {
    const all = await idbGetAll();
    const h = all.filter(r => r.category === 'healthy').length;
    $('historyStats').textContent = `${all.length.toLocaleString()} detections · ${h.toLocaleString()} healthy · ${(all.length - h).toLocaleString()} diseased`;
  } catch {}
}

async function exportCSV() {
  if (!idb) return;
  const all = await idbGetAll();
  if (!all.length) { alert('No detections to export.'); return; }
  const lines = ['Timestamp,Class,Label,Confidence,Category,N_Leaves,Classes'];
  for (const r of all) {
    const classes = (r.classes || []).join(';');
    lines.push(`${r.timestamp},${r.class},${r.label},${(r.confidence||0).toFixed(4)},${r.category},${r.n_leaves||0},${classes}`);
  }
  const blob = new Blob([lines.join('\n')], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `detections-${new Date().toISOString().slice(0,19).replace(/[T:]/g,'-')}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

async function clearHistory() {
  if (!confirm('Clear all detection history?')) return;
  if (idb) idbClear();
  logEntries = [];
  Object.keys(counts).forEach(k => counts[k] = 0);
  refreshCounts();
  renderLog();
  $('historyStats').textContent = '0 detections';
}

// ---- Chat -------------------------------------------------------------------
function addBubble(who, text) {
  const d = document.createElement('div');
  d.className = `bubble ${who}`;
  if (who === 'aggie') d.innerHTML = `<div class="who">Aggie</div>${esc(text)}`;
  else d.textContent = text;
  $('chatHistory').appendChild(d);
  $('chatHistory').scrollTop = $('chatHistory').scrollHeight;
}

function sendChat() {
  const input = $('chatInput');
  const text = input.value.trim();
  if (!text) return;
  addBubble('user', text);
  send({ type: 'chat', text });
  input.value = '';
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

// ---- Self-test --------------------------------------------------------------
async function runSelfTest() {
  const el = $('selfTestResult');
  if (!modelsReady) { el.textContent = 'Models not loaded yet.'; return; }
  el.innerHTML = 'Running self-test...';

  async function testImage(url, expectedLabel) {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.src = url;
    await img.decode();

    const lb = letterbox(img);
    const yoloTensor = new ort.Tensor('float32', lb.pixels, [1, 3, YOLO_SIZE, YOLO_SIZE]);
    const yoloOut = await yoloSession.run({ [yoloSession.inputNames[0]]: yoloTensor });
    const rawTensor = yoloOut[yoloSession.outputNames[0]];
    const yoloDims = rawTensor.dims;
    const yoloData = new Float32Array(rawTensor.data);

    if (DEBUG_YOLO) {
      const numAnchors = yoloDims[2];
      let confMax = 0, confSum = 0;
      for (let i = 4 * numAnchors; i < 5 * numAnchors; i++) {
        const v = yoloData[i];
        if (v > confMax) confMax = v;
        confSum += v;
      }
      console.log(`[yolo-debug] [self-test:${expectedLabel}] outputNames:`, yoloSession.outputNames);
      console.log(`[yolo-debug] [self-test:${expectedLabel}] output dims:`, Array.from(yoloDims));
      console.log(`[yolo-debug] [self-test:${expectedLabel}] data length:`, yoloData.length, 'type:', yoloData.constructor.name);
      console.log(`[yolo-debug] [self-test:${expectedLabel}] conf channel: max=`, confMax.toFixed(4),
                  'mean=', (confSum / numAnchors).toFixed(4),
                  'samples first 10:',
                  Array.from(yoloData.slice(4 * numAnchors, 4 * numAnchors + 10)).map(v => v.toFixed(3)));
      console.log(`[yolo-debug] [self-test:${expectedLabel}] all-data first 8:`,
                  Array.from(yoloData.slice(0, 8)).map(v => v.toFixed(3)));
    }

    const leafDets = parseYoloOutput(yoloData, yoloDims, lb);

    if (leafDets.length === 0) {
      return { nLeaves: 0, predicted: 'no_leaf', confidence: 0, img };
    }

    const det = leafDets[0];
    const cropPixels = preprocessCrop(img, det.x1, det.y1, det.x2, det.y2);
    const clsTensor = new ort.Tensor('float32', cropPixels, [1, 3, CLS_SIZE, CLS_SIZE]);
    const clsOut = await clsSession.run({ [clsSession.inputNames[0]]: clsTensor });
    const logits = Array.from(Object.values(clsOut)[0].data);
    const probs = softmax(logits);
    let best = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;

    console.log(`[self-test] ${expectedLabel} image -> YOLO found ${leafDets.length} leaf, classifier: ${clsNames[best]} ${(probs[best]*100).toFixed(1)}%`);
    return { nLeaves: leafDets.length, predicted: clsNames[best], confidence: probs[best], det, img };
  }

  try {
    const blight = await testImage('/dashboard/test-blight.jpg', 'late_blight');
    const healthy = await testImage('/dashboard/test-healthy.jpg', 'healthy');

    const line = (res, expected) => {
      const ok = res.predicted === expected;
      return `${ok ? '✓' : '✗'} YOLO: ${res.nLeaves} leaf, cls: ${res.predicted} ${(res.confidence*100).toFixed(0)}%`;
    };

    el.innerHTML = `<div>Blight: ${esc(line(blight, 'late_blight'))}</div><div>Healthy: ${esc(line(healthy, 'healthy'))}</div>`;
    const allOk = blight.predicted === 'late_blight' && healthy.predicted === 'healthy';
    el.style.color = allOk ? 'var(--ok)' : 'var(--danger)';
  } catch (e) {
    console.error('[self-test] error', e);
    el.textContent = `Self-test error: ${e.message}`;
    el.style.color = 'var(--danger)';
  }
}

// ---- Wire UI ----------------------------------------------------------------
$('chatSend').addEventListener('click', sendChat);
$('chatInput').addEventListener('keydown', e => { if (e.key === 'Enter') sendChat(); });
document.querySelectorAll('.chip').forEach(c => {
  c.addEventListener('click', () => {
    if (c.id === 'barkChip') { triggerBark(); return; }
    $('chatInput').value = c.dataset.q;
    sendChat();
  });
});

async function triggerBark() {
  const chip = $('barkChip');
  const orig = chip.textContent;
  chip.style.pointerEvents = 'none';
  chip.textContent = '🐶 ...';
  try {
    const r = await fetch('/api/robot/bark', { method: 'POST' });
    const j = await r.json().catch(() => ({}));
    if (j.status === 'ok') {
      addBubble('aggie', 'Aggie Pride! 🐶');
    } else {
      addBubble('system', `Bark failed: ${j.error || 'unknown'}`);
    }
  } catch (e) {
    addBubble('system', `Bark error: ${e.message}`);
  } finally {
    setTimeout(() => {
      chip.style.pointerEvents = '';
      chip.textContent = orig;
    }, 2500);
  }
}
$('exportCsv').addEventListener('click', exportCSV);
$('selfTestBtn').addEventListener('click', runSelfTest);
$('clearLogBtn').addEventListener('click', clearHistory);

// Scout Runs panel moved to its own page: /dashboard/runs.html
// (logic lives in dashboard/runs.js). Nav link in index.html top bar.

// Feed action bar
const _snapBtn = document.getElementById('snapshotBtn');
if (_snapBtn) _snapBtn.addEventListener('click', saveFeedSnapshot);
const _bboxBtn = document.getElementById('toggleBboxBtn');
if (_bboxBtn) _bboxBtn.addEventListener('click', toggleBboxes);
const _natBtn = document.getElementById('nativeSizeBtn');
if (_natBtn) _natBtn.addEventListener('click', () => {
  const wrap = document.getElementById('feedWrap');
  const on = wrap.classList.toggle('native-size');
  _natBtn.style.background = on ? 'rgba(212,255,58,.35)' : 'rgba(0,0,0,.62)';
  _natBtn.style.color = on ? '#0a0a0a' : '#fff';
});

// ---- Boot -------------------------------------------------------------------
(async () => {
  await openIDB().catch(e => console.warn('IndexedDB unavailable', e));
  updateHistoryStats();
  connect();
  if (typeof ort !== 'undefined') loadModels();
  else {
    console.warn('[model] onnxruntime-web not loaded');
    $('modelStatus').textContent = 'No ONNX runtime';
  }
  initFarmBar();
  pollRobotStatus();
})();


// ============================================================================
// Farm Info bar  (farmer name, field info, connect-to-robot)
// ============================================================================
function setRobotStatus(on) {
  const pill = $('robotPill');
  pill.classList.toggle('live', on);
  $('robotText').textContent = on ? 'Robot online' : 'Robot offline';
  $('scoutBtn').style.display       = on ? 'none' : '';
  $('disconnectBtn').style.display  = on ? '' : 'none';
  $('startScoutBtn').style.display  = on ? '' : 'none';
  $('cancelScoutBtn').style.display = 'none'; // only visible while scouting
  const pat = document.getElementById('scoutPattern');
  const mapSel = document.getElementById('scoutMap');
  if (pat) pat.style.display = on ? '' : 'none';
  if (mapSel) mapSel.style.display = on && pat && pat.value === 'field' ? '' : 'none';
  if (pat) pat.onchange = () => {
    if (mapSel) mapSel.style.display = pat.value === 'field' ? '' : 'none';
  };
  $('feedTitle').textContent        = on ? 'Aggie Camera (Live)' : 'Live Camera';
  $('batteryPill').style.display    = on ? '' : 'none';
  if (!on) {
    $('batteryText').textContent = '--%';
    $('batteryIcon').textContent = '🔋';
  }
  if (on) {
    $('feedMeta').textContent = '-- live --';
    $('feedEmpty').classList.add('hidden');
  }
  const mc = document.getElementById('manualControl');
  if (mc) mc.style.display = on ? '' : 'none';
}

function setScoutRunning(on) {
  $('startScoutBtn').style.display  = on ? 'none' : '';
  $('cancelScoutBtn').style.display = on ? ''    : 'none';
  // Disable manual control during autonomous scout so the two can't fight.
  document.querySelectorAll('#manualControl .mctl').forEach(b => b.disabled = on);
  const ms = document.getElementById('manualStatus');
  if (ms) ms.textContent = on
    ? 'manual control disabled during scout'
    : 'hold a button or WASD/QE · space = stop';
}

// ---- Manual teleop ----------------------------------------------------------
// Each direction button (or key) sends one /api/robot/move per ~100 ms while
// held. Releasing the button/key clears the interval AND sends one explicit
// /api/robot/stop. We also send /api/robot/stop on window blur so leaving the
// tab doesn't leave the dog walking.

(function setupManualControl() {
  const panel = document.getElementById('manualControl');
  if (!panel) return;

  let activeKeys = new Set();   // currently-held keys
  let activeBtn  = null;        // currently-held mouse button
  let tickTimer  = null;

  // Map keyboard → (vx, vy, yaw)
  const KEY_MAP = {
    'w': [0.20, 0, 0],   'arrowup':    [0.20, 0, 0],
    's': [-0.20, 0, 0],  'arrowdown':  [-0.20, 0, 0],
    'a': [0, 0.15, 0],   'arrowleft':  [0, 0.15, 0],
    'd': [0, -0.15, 0],  'arrowright': [0, -0.15, 0],
    'q': [0, 0, 0.6],
    'e': [0, 0, -0.6],
  };

  function currentVelocity() {
    // Sum contributions from each held key (clamped by server).
    let vx = 0, vy = 0, yaw = 0;
    for (const k of activeKeys) {
      const v = KEY_MAP[k];
      if (v) { vx += v[0]; vy += v[1]; yaw += v[2]; }
    }
    if (activeBtn) {
      vx  += parseFloat(activeBtn.dataset.vx  || '0');
      vy  += parseFloat(activeBtn.dataset.vy  || '0');
      yaw += parseFloat(activeBtn.dataset.yaw || '0');
    }
    return [vx, vy, yaw];
  }

  async function tick() {
    const [vx, vy, yaw] = currentVelocity();
    if (vx === 0 && vy === 0 && yaw === 0) {
      sendStop();
      return;
    }
    const qs = new URLSearchParams({ vx, vy, yaw });
    try {
      await fetch(`/api/robot/move?${qs.toString()}`, { method: 'POST' });
    } catch (e) { /* ignore single-tick errors; deadman handles it */ }
  }

  async function sendStop() {
    try { await fetch('/api/robot/stop', { method: 'POST' }); }
    catch (e) { /* best-effort */ }
  }

  function startTicking() {
    if (tickTimer) return;
    tick();   // send first tick immediately for snappy response
    tickTimer = setInterval(tick, 100);   // 10 Hz
  }
  function stopTicking() {
    if (tickTimer) { clearInterval(tickTimer); tickTimer = null; }
    sendStop();
  }

  // Mouse buttons
  panel.querySelectorAll('.mctl').forEach(btn => {
    const press = (e) => {
      e.preventDefault();
      if (btn.disabled) return;
      // Stop button is just a manual stop, no held-motion.
      if (btn.id === 'manualStopBtn') { stopTicking(); return; }
      activeBtn = btn;
      btn.classList.add('active');
      startTicking();
    };
    const release = () => {
      if (activeBtn === btn) {
        activeBtn = null;
        btn.classList.remove('active');
        if (activeKeys.size === 0) stopTicking();
        else tick();   // remaining keys still pressed
      }
    };
    btn.addEventListener('mousedown',  press);
    btn.addEventListener('touchstart', press, { passive: false });
    btn.addEventListener('mouseup',    release);
    btn.addEventListener('mouseleave', release);
    btn.addEventListener('touchend',   release);
    btn.addEventListener('touchcancel',release);
  });

  // Keyboard
  window.addEventListener('keydown', (e) => {
    // Ignore keypresses inside text inputs.
    const tag = (e.target && e.target.tagName) || '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    if (panel.style.display === 'none') return;
    const k = e.key.toLowerCase();
    if (k === ' ') { e.preventDefault(); stopTicking(); return; }
    if (!(k in KEY_MAP)) return;
    if (e.repeat) return;   // ignore OS-level key-repeat; the interval handles it
    e.preventDefault();
    activeKeys.add(k);
    startTicking();
  });
  window.addEventListener('keyup', (e) => {
    const k = e.key.toLowerCase();
    if (activeKeys.has(k)) {
      activeKeys.delete(k);
      if (activeKeys.size === 0 && activeBtn === null) stopTicking();
      else tick();
    }
  });
  // Safety: leaving the tab should stop the dog.
  window.addEventListener('blur', () => {
    activeKeys.clear();
    activeBtn = null;
    panel.querySelectorAll('.mctl.active').forEach(b => b.classList.remove('active'));
    stopTicking();
  });
})();

function setBattery(soc) {
  if (typeof soc !== 'number' || soc < 0 || soc > 100) return;
  $('batteryPill').style.display = '';
  $('batteryText').textContent = `${soc}%`;
  let icon = '🔋';
  if (soc <= 15)      icon = '🪫';
  else if (soc <= 30) icon = '🔋';
  $('batteryIcon').textContent = icon;
  const pill = $('batteryPill');
  pill.classList.remove('live');
  pill.style.color = '';
  pill.style.borderColor = '';
  if (soc <= 15)      { pill.style.color = '#ff5a5f'; pill.style.borderColor = '#ff5a5f'; }
  else if (soc <= 30) { pill.style.color = '#ffb740'; pill.style.borderColor = '#ffb740'; }
  else                { pill.classList.add('live'); }
}

function initFarmBar() {
  // Persist farmer name and field info across reloads
  const nameInp  = $('farmerName');
  const numInp   = $('fieldNumber');
  const fnameInp = $('fieldNameInput');
  nameInp.value  = localStorage.getItem('aggie.farmer')     || '';
  numInp.value   = localStorage.getItem('aggie.fieldNum')   || '';
  fnameInp.value = localStorage.getItem('aggie.fieldName')  || '';
  updateFieldLabel();
  nameInp.addEventListener('change',
    () => localStorage.setItem('aggie.farmer', nameInp.value.trim()));

  // Field modal open/close
  $('fieldBtn').addEventListener('click',    () => $('fieldModal').classList.add('open'));
  $('fieldCancel').addEventListener('click', () => $('fieldModal').classList.remove('open'));
  $('fieldSave').addEventListener('click',   () => {
    localStorage.setItem('aggie.fieldNum',  numInp.value.trim());
    localStorage.setItem('aggie.fieldName', fnameInp.value.trim());
    updateFieldLabel();
    $('fieldModal').classList.remove('open');
  });

  // Robot network mode dropdown
  const modeSel = $('robotMode');
  const ipInp   = $('robotIp');
  modeSel.value = localStorage.getItem('aggie.robotMode') || 'ap';
  ipInp.value   = localStorage.getItem('aggie.robotIp')   || '';
  ipInp.style.display = (modeSel.value === 'sta') ? '' : 'none';
  modeSel.addEventListener('change', () => {
    localStorage.setItem('aggie.robotMode', modeSel.value);
    ipInp.style.display = (modeSel.value === 'sta') ? '' : 'none';
  });
  ipInp.addEventListener('change',
    () => localStorage.setItem('aggie.robotIp', ipInp.value.trim()));

  // Connect / disconnect buttons
  $('scoutBtn').addEventListener('click',      onScoutClick);
  $('disconnectBtn').addEventListener('click', onDisconnectClick);
  $('startScoutBtn').addEventListener('click',  onStartScoutClick);
  $('cancelScoutBtn').addEventListener('click', onCancelScoutClick);
}

async function onStartScoutClick() {
  setScoutRunning(true);
  const pat = document.getElementById('scoutPattern');
  const mapSel = document.getElementById('scoutMap');
  const pattern = pat ? pat.value : 'column';
  const map = mapSel ? mapSel.value : 'single_row';
  if (pattern === 'field') {
    addBubble('aggie', `Starting field scout (map=${map}.json).`);
  } else {
    addBubble('aggie', `Starting scout (pattern=${pattern}).`);
  }
  try {
    const qs = new URLSearchParams({ pattern });
    if (pattern === 'field') qs.set('map', map);
    const r = await fetch(`/api/robot/scout?${qs.toString()}`, { method: 'POST' });
    const j = await r.json().catch(() => ({}));
    if (j.status === 'ok') {
      if (pattern === 'field') {
        addBubble('aggie',
          `Field scout done · rows ${j.rows_completed}/${j.rows_completed} · ` +
          `plants ${j.plants_seen} (both sides: ${j.summary?.both_sides_done || 0})`);
      } else {
        addBubble('aggie', 'Scout complete.');
      }
    } else if (j.status === 'cancelled') {
      addBubble('system', `Scout cancelled at stage: ${j.stage || 'unknown'}`);
    } else {
      addBubble('system', `Scout failed: ${j.error || 'unknown'}`);
    }
  } catch (e) {
    addBubble('system', `Scout error: ${e.message}`);
  } finally {
    setScoutRunning(false);
  }
}

async function onCancelScoutClick() {
  try {
    await fetch('/api/robot/scout/cancel', { method: 'POST' });
    addBubble('system', 'Cancel requested — stopping at next checkpoint.');
  } catch (e) {
    addBubble('system', `Cancel error: ${e.message}`);
  }
}

function updateFieldLabel() {
  const num  = localStorage.getItem('aggie.fieldNum')  || '';
  const name = localStorage.getItem('aggie.fieldName') || '';
  const lbl  = $('fieldLabel');
  if (num || name) {
    lbl.textContent = (num && name) ? `${num} · ${name}` : (num || name);
  } else {
    lbl.textContent = 'No field set';
  }
}

async function onScoutClick() {
  const btn  = $('scoutBtn');
  const mode = $('robotMode').value;
  const ip   = $('robotIp').value.trim();
  if (mode === 'sta' && !ip) {
    addBubble('system', 'STA mode needs an IP address (see Unitree app).');
    return;
  }
  const qs = new URLSearchParams({ mode });
  if (mode === 'sta') qs.set('ip', ip);
  btn.disabled = true;
  btn.textContent = '⏳ Connecting to Aggie…';
  try {
    const r = await fetch(`/api/robot/connect?${qs.toString()}`, { method: 'POST' });
    const j = await r.json().catch(() => ({}));
    if (j.status === 'connected' || j.status === 'already_connected') {
      setRobotStatus(true);
    } else {
      addBubble('system', `Robot connect failed: ${j.error || 'unknown'}`);
    }
  } catch (e) {
    addBubble('system', `Robot connect error: ${e.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = '🤖 Connect to Aggie for Scouting';
  }
}

async function onDisconnectClick() {
  try { await fetch('/api/robot/disconnect', { method: 'POST' }); }
  catch (e) { console.warn(e); }
  setRobotStatus(false);
}

// On page load, ask the backend whether a robot bridge is already running.
// Useful after a page refresh during an active scouting session.
async function pollRobotStatus() {
  try {
    const r = await fetch('/api/robot/status');
    const j = await r.json();
    if (j && j.connected) {
      setRobotStatus(true);
      if (typeof j.battery_soc === 'number') setBattery(j.battery_soc);
    }
  } catch (e) { /* backend not up yet */ }
}

// ---- Project status (top ticker + left-column panel + capabilities modal) ----
async function refreshProjectStatus() {
  let s;
  try {
    const r = await fetch('/api/project_status');
    s = await r.json();
  } catch (e) {
    document.getElementById('projStatusList').innerHTML =
      '<div style="color:#ff7058">backend unreachable</div>';
    return;
  }

  // Top ticker.
  const tkRobot = document.getElementById('tkRobot');
  if (s.robot.connected) {
    tkRobot.innerHTML = 'Robot: <span style="color:#82d268">online</span>' +
      (s.robot.battery_soc != null ? ` · 🔋 ${s.robot.battery_soc}%` : '');
  } else {
    tkRobot.innerHTML = 'Robot: <span style="color:#ff7058">offline</span>';
  }
  const nModels = Object.values(s.models).filter(v => v > 0).length;
  const totalMB = Object.values(s.models).reduce((a, b) => a + b, 0).toFixed(1);
  document.getElementById('tkModels').textContent =
    `Models: ${nModels} (${totalMB} MB total)`;
  // Active detector (used to tag live bboxes too).
  const detName = s.active_detector || 'none';
  // v5_0_tomato_plant_detector.onnx is the v5.6 seg model — labels
  // come from SAM single mask + foliage-color-constrained dilation,
  // so plant masks include brown/yellow disease portions without
  // bloating into background. v5.5 (multimask+largest) was rolled
  // back because it broke field detection.
  const detShort = detName.startsWith('v6_') ? 'v6.0 seg (multi-prompt)'
                : detName.startsWith('v5_') ? 'v5.6 seg'
                : detName.startsWith('v4_') ? 'v4.0 plant'
                : detName.startsWith('v2_') ? 'v2.0 plant'
                : detName;
  window._activeDetectorTag = detShort;
  // Cache the full status so other UI bits (e.g. test result header) can
  // tag which leaf-seg / classifier are currently deployed.
  window._latestStatus = s;
  const tkDet = document.getElementById('tkDetector');
  if (tkDet) tkDet.textContent = `Stage 1: ${detShort}`;
  const tkPre = document.getElementById('tkPreDetector');
  if (tkPre) {
    const hasPre = s.capabilities && s.capabilities.stage2_pre_detector;
    tkPre.textContent = hasPre
      ? 'Stage 2: pre-detector loaded'
      : 'Stage 2: pre-detector unavailable';
    tkPre.style.color = hasPre ? '#d4ff3a' : '#ff7058';
  }
  const tkLeaf = document.getElementById('tkLeafSeg');
  if (tkLeaf) {
    const hasV4 = s.capabilities && s.capabilities.stage3_leaf_segmenter_v4;
    const hasV3 = s.capabilities && s.capabilities.stage3_leaf_segmenter_v3;
    const hasV2 = s.capabilities && s.capabilities.stage3_leaf_segmenter_v2;
    const hasAny = s.capabilities && s.capabilities.stage2_leaf_segmenter;
    const hasV7 = s.capabilities && s.capabilities.stage3_leaf_segmenter_v7;
    if (hasV7) {
      tkLeaf.textContent = 'Stage 3: v8 leaf/flower/fruit + EfficientNetV2-L v3';
      tkLeaf.style.color = '#82d268';
    } else if (hasV4) {
      tkLeaf.textContent = 'Stage 3: leaf-seg v4 + YOLO11x-cls';
      tkLeaf.style.color = '#82d268';
    } else if (hasV3) {
      tkLeaf.textContent = 'Stage 3: leaf-seg v3';
      tkLeaf.style.color = '#82d268';
    } else if (hasV2) {
      tkLeaf.textContent = 'Stage 3: leaf-seg v2';
      tkLeaf.style.color = '#82d268';
    } else if (hasAny) {
      tkLeaf.textContent = 'Stage 3: leaf-seg v1 (PV-only)';
      tkLeaf.style.color = '#d4ff3a';
    } else {
      tkLeaf.textContent = 'Stage 3: leaf-seg missing';
      tkLeaf.style.color = '#ff7058';
    }
  }
  if (s.sim) {
    document.getElementById('tkSim').textContent =
      `Sim: ${s.sim.n_diag_frames}/${s.sim.n_frames} frames diagnosed (${s.sim.n_leaves_classified} leaves, ${s.sim.viewpoints} viewpoints)`;
  } else {
    document.getElementById('tkSim').textContent = 'Sim: no runs yet';
  }
  const nCaps = Object.values(s.capabilities).filter(Boolean).length;
  const totalCaps = Object.keys(s.capabilities).length;
  document.getElementById('tkCap').textContent =
    `${nCaps}/${totalCaps} capabilities online`;

  // Left-column status panel.
  const panel = document.getElementById('projStatusList');
  const robotLine = s.robot.connected
    ? `🟢 Go2 connected (${s.robot.mode || '?'}) · frames ${s.robot.frames_published}`
    : '🔴 Go2 offline';
  const modelLines = Object.entries(s.models)
    .filter(([_, v]) => v > 0)
    .map(([k, v]) => `  ${k.replace(/_/g, ' ')}: ${v} MB`).join('<br>');
  let simLine = '⚪ no sim runs yet';
  if (s.sim) {
    simLine = `🟢 last sim run: ${s.sim.run}<br>` +
      `   ${s.sim.viewpoints} viewpoints, ${s.sim.n_diag_frames}/${s.sim.n_frames} frames<br>` +
      `   ${s.sim.n_leaves_classified} leaves classified`;
    if (s.sim.n_plants_fused > 0 && s.sim.fused_categories) {
      const c = s.sim.fused_categories;
      simLine += `<br>   <span style="color:var(--accent)">↻ multi-frame fused:</span> ` +
        `${s.sim.n_plants_fused} plants → ` +
        `<span style="color:#82d268">${c.healthy||0} healthy</span>, ` +
        `<span style="color:#ff5a5f">${c.disease||0} diseased</span>, ` +
        `<span style="color:#ff9f6b">${c.pest||0} pest</span>, ` +
        `<span style="color:#d4ff3a">${c.suspect||0} suspicious</span>`;
    }
  }
  // Cascade summary: the deployed model for each pipeline stage.
  const valAccStr = s.disease_classifier_val_acc != null
    ? ` (val ${(s.disease_classifier_val_acc*100).toFixed(1)}%)` : '';
  const stage3aLine = s.capabilities.stage3_leaf_segmenter_v7
    ? 'leaf-seg v8 (YOLO11l-seg, 3 classes: leaf/flower/fruit) trained on ~10K auto-labeled tomato images + PhenoBench sugar-beet ground truth (~165K instances). Native flower/fruit classes replace the old color-heuristic filter. ~50 ms/image on GPU, 222 MB checkpoint.'
    : s.capabilities.stage3_leaf_segmenter_v4
      ? 'leaf-seg v4 (YOLOv8m-seg @ 1280, mAP50 0.93, cap 60 leaves + fruit-filter)'
      : s.capabilities.stage3_leaf_segmenter_v3
      ? 'leaf-seg v3 (PV-segmented + real-world, polygon-filtered)'
      : s.capabilities.stage3_leaf_segmenter_v2
        ? 'leaf-seg v2 (GroundingDINO+SAM-2)'
        : s.capabilities.stage2_leaf_segmenter
          ? 'leaf-seg v1 (PlantVillage only)'
          : '<span style="color:#ff7058">missing</span>';
  const cascadeLines =
    `<div style="color:#3ddcff">▸ Stage 1 (detect)</div>` +
    `<div style="margin-left:14px">${detShort}</div>` +
    `<div style="color:#d4ff3a;margin-top:4px">▸ Stage 2 (pre-detect)</div>` +
    `<div style="margin-left:14px">${s.capabilities.stage2_pre_detector
        ? 'disease_pre_detector (healthy / suspect)'
        : '<span style="color:#ff7058">missing</span>'}</div>` +
    `<div style="color:#82d268;margin-top:4px">▸ Stage 3a (leaf-seg)</div>` +
    `<div style="margin-left:14px">${stage3aLine}</div>` +
    `<div style="color:#ff9f6b;margin-top:4px">▸ Stage 3b (disease class)</div>` +
    `<div style="margin-left:14px">${s.capabilities.stage2_disease_classifier
        ? (() => {
            const a = s.disease_classifier_arch || '';
            const ver = s.disease_classifier_version ? ` (${s.disease_classifier_version})` : '';
            if (a.includes('yolo11x'))      return 'YOLO11x-cls' + ver + ' · 10 classes' + valAccStr + ' · 22 ms CPU';
            if (a.includes('efficientnet')) return 'EfficientNetV2-L' + ver + ' · 10 classes' + valAccStr;
            return 'MobileNetV3-L · 10 classes' + valAccStr;
          })()
        : '<span style="color:#ff7058">missing</span>'}</div>`;
  panel.innerHTML = `
    <div>${robotLine}</div>
    <div style="margin-top:8px;color:var(--ink-dim)">Cascade (best model per stage)</div>
    <div style="font-family:'JetBrains Mono',monospace;font-size:11px;line-height:1.55">${cascadeLines}</div>
    <div style="margin-top:8px;color:var(--ink-dim)">Models on disk (${nModels})</div>
    <div>${modelLines}</div>
    <div style="margin-top:8px;color:var(--ink-dim)">Most recent sim experiment</div>
    <div>${simLine}</div>
    <div style="margin-top:8px;color:var(--ink-dim)">Capabilities</div>
    <div>${nCaps}/${totalCaps} online — click ⚙ Capabilities to view</div>
  `;
  document.getElementById('projStatusMeta').textContent =
    new Date().toLocaleTimeString();

  // Capabilities modal contents.
  const capList = document.getElementById('capList');
  const cap = s.capabilities;
  const leafSegLabel = cap.stage3_leaf_segmenter_v7
    ? 'Stage 3a leaf segmenter — DEFAULT: local GroundingDINO + SAM-2 hiera-large on RTX 4090 (zero-shot foundation model, 5 prompts incl. brown/wilted/dry, no fine-tuning required, ~1 s/image steady state, no network round-trip). FALLBACK: trained v7 YOLO11l-seg (PhenoBench + 11K multi-prompt-labeled natural-scene + 14 PV species; mAP50 0.93). Stage 1 polygon refined with HSV plant-color gating to kill soil/sky bleed before display; 5-tier fruit filter (incl. green-tomato Tier E) catches fruits detected as leaves.'
    : cap.stage3_leaf_segmenter_v4
    ? 'Stage 3 leaf segmenter v4 (YOLOv8m-seg; PhenoBench + PV-segmented + real-world; Box mAP50 0.928 / Mask mAP50 0.922 on 26K-instance val; inference @ imgsz 1280, NMS IoU 0.85, max_det 500, cap 60 leaves/plant; center-or-30%-overlap polygon filter; fruit-as-leaf rejection (red/orange round detections filtered before classifier))'
    : cap.stage3_leaf_segmenter_v3
      ? 'Stage 3 leaf segmenter v3 (PV-segmented ground-truth + real-world, whole-leaf masks incl. diseased portions, polygon-filtered to Stage 1)'
      : cap.stage3_leaf_segmenter_v2
        ? 'Stage 3 leaf segmenter v2 (real-world plant crops, GroundingDINO+SAM-2 trained)'
        : 'Stage 3 leaf segmenter (PlantVillage-trained, isolated leaves only)';
  const items = [
    ['stage1_plant_detection',
      `Stage 1 plant detection (${detShort}, scale-invariant, distant-row capable)`],
    ['stage2_pre_detector',
      'Stage 2 pre-detector (healthy / suspect, YOLOv8n-cls, 224×224, ~10 ms)'],
    ['stage2_leaf_segmenter',     leafSegLabel],
    ['stage2_disease_classifier',
      (() => {
        const arch = s.disease_classifier_arch || '';
        const ver = s.disease_classifier_version || 'v3';
        const acc = s.disease_classifier_val_acc;
        const accStr = acc != null ? ` — val ${(acc*100).toFixed(1)}%` : '';
        if (arch.includes('yolo11x')) {
          return `Stage 3b disease classifier ${ver} (YOLO11x-cls, 10 cls, +TTA flip averaging${accStr}; 22 ms CPU/leaf, 108 MB; trained on v7-extracted leaf crops)`;
        }
        if (arch.includes('efficientnet')) {
          return `Stage 3b disease classifier ${ver} (EfficientNetV2-L, 10 cls, +TTA flip averaging${accStr}; ImageNet preprocessing; receives PlantVillage-style white-background segmented leaf crops at 224×224)`;
        }
        return `Stage 3b disease classifier (MobileNetV3-L, 10 cls, +TTA flip${accStr})`;
      })()],
    ['rl_walking_flat',           'RL walking policy — flat terrain'],
    ['rl_walking_rough',          'RL walking policy — rough terrain'],
    ['lidar_vision_fusion',       'Lidar + camera bearing-fusion'],
    ['go2_lidar_stream',          'Go2 ULIDAR live 3D point cloud'],
    ['perception_driven_scout',   'Perception-driven scout controller (sim)'],
    ['real_go2_audio_bark',       'Real Go2 audio bark via AudioHub'],
    ['multi_frame_fusion',
     'Multi-frame fusion: per-plant verdict combined across 6 scan angles. '
     + 'Suppresses single-frame false alarms; flags angle disagreement as suspicious.'],
    ['stage3b_suspicious_tier',
     'Suspicious tier: classifier top-1 < 0.45 → labeled "suspicious" instead of '
     + 'forcing a likely-wrong specific disease.'],
    ['cascade_fruit_filter',
     'Fruit-as-leaf rejection: red/orange round detections (tomato fruits) filtered '
     + 'out before classification so they aren\'t mislabeled as diseased leaves.'],
  ];
  capList.innerHTML = items.map(([k, label]) =>
    `<div>${cap[k] ? '✅' : '⬜'} ${label}</div>`).join('');
}

// Capabilities modal handlers.
document.getElementById('capBtn')?.addEventListener('click',
  () => document.getElementById('capModal').style.display = 'flex');
document.getElementById('capClose')?.addEventListener('click',
  () => document.getElementById('capModal').style.display = 'none');

// Refresh status on load + every 30 s.
refreshProjectStatus();
setInterval(refreshProjectStatus, 30000);

// ---- Scout completion handler ----
function onScoutFinished(msg) {
  const r = msg.result || {};
  const pattern = msg.pattern || msg.mode || 'column';
  let line;
  if (r.status === 'cancelled') {
    const n = (r.plants_scanned || []).length;
    line = `Scout cancelled${n ? ` after scanning ${n} plant${n === 1 ? '' : 's'}` : ''}.`;
  } else if (r.status === 'error') {
    line = `Scout error: ${r.error || 'unknown'}`;
  } else if (pattern === 'column') {
    const ps = r.plants_scanned || [];
    if (ps.length === 0) {
      line = `Column scout complete — no plants found on either side after ${r.passes_completed || 0} pass${r.passes_completed === 1 ? '' : 'es'}.`;
    } else {
      const sides = ps.reduce((a, p) => ((a[p.side] = (a[p.side] || 0) + 1), a), {});
      const sideStr = Object.entries(sides).map(([s, n]) => `${n} ${s}`).join(', ');
      line = `Column scout complete — scanned ${ps.length} plant${ps.length === 1 ? '' : 's'} (${sideStr}) in ${r.passes_completed || 0} pass${r.passes_completed === 1 ? '' : 'es'}.`;
    }
  } else if (r.status === 'no_plant') {
    line = `Scout complete — no plant found after walking the search budget.`;
  } else if (r.status === 'timeout') {
    line = `Scout timed out (no plant detected within budget).`;
  } else if (r.plant_found) {
    const n = (r.captures && r.captures.length) || 0;
    line = `Found plant — captured ${n} frame${n === 1 ? '' : 's'} during dwell.`;
  } else {
    line = `Scout finished (${r.status || 'ok'}).`;
  }
  addBubble('aggie', line);
  // For column scouts, also list each plant scanned.
  if (pattern === 'column' && (r.plants_scanned || []).length > 0) {
    r.plants_scanned.forEach((p) => {
      addBubble('system',
        `  · pass ${p.pass} · ${(p.side || '?').padEnd(5, ' ')} · range ${p.range} m · ${p.captures ? p.captures.length : 0} frames`);
    });
  }
  // Reset scout button visibility — scout is no longer running.
  const ss = document.getElementById('startScoutBtn');
  const cs = document.getElementById('cancelScoutBtn');
  if (ss) ss.style.display = '';
  if (cs) cs.style.display = 'none';
  const anyScanned = r.plant_found || ((r.plants_scanned || []).length > 0);
  $('aggieState') && ($('aggieState').textContent = anyScanned ? 'SCANNED' : 'IDLE');
  // Auto-refresh the Project Status panel so the sim line / capture count
  // reflects whatever the scout just produced.
  if (typeof refreshProjectStatus === 'function') refreshProjectStatus();
}

// ---- Test image (drop a photo, run cascade, show result) -------------------
(function setupTestImage() {
  const btn   = document.getElementById('testImgBtn');
  const modal = document.getElementById('testImgModal');
  const drop  = document.getElementById('testImgDrop');
  const input = document.getElementById('testImgInput');
  const wrap  = document.getElementById('testImgWrap');
  const img   = document.getElementById('testImgPreview');
  const cnv   = document.getElementById('testImgCanvas');
  const out   = document.getElementById('testImgResult');
  const close = document.getElementById('testImgClose');
  if (!btn || !modal) return;

  // State for re-running when the user switches mode without re-uploading.
  let _lastFile = null;
  // Versioned request token so a slow in-flight request can't stomp on
  // a newer result. Increment on every handleFile() call; the response
  // is only rendered if its token still matches _reqToken.
  let _reqToken = 0;

  btn.addEventListener('click', () => { modal.style.display = 'flex';
    if (!_lastFile) out.innerHTML = '<span style="color:var(--ink-dim)">drop a photo above ↑</span>'; });
  close.addEventListener('click', () => { modal.style.display = 'none'; });
  drop.addEventListener('click', () => input.click());
  drop.addEventListener('dragover', (e) => { e.preventDefault();
    drop.style.background = 'rgba(212,255,58,.06)'; });
  drop.addEventListener('dragleave', () => { drop.style.background = 'transparent'; });
  drop.addEventListener('drop', (e) => {
    e.preventDefault(); drop.style.background = 'transparent';
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) handleFile(f);
  });

  // Re-run on mode-radio change using the last-uploaded file.
  document.querySelectorAll('input[name="testMode"]').forEach((radio) => {
    radio.addEventListener('change', () => {
      if (_lastFile) {
        handleFile(_lastFile);
      }
    });
  });
  input.addEventListener('change', (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) handleFile(f);
  });

  function drawBboxes(stage1, diagnosis) {
    const ctx = cnv.getContext('2d');
    cnv.width  = img.naturalWidth;
    cnv.height = img.naturalHeight;
    cnv.style.width  = img.clientWidth  + 'px';
    cnv.style.height = img.clientHeight + 'px';
    ctx.clearRect(0, 0, cnv.width, cnv.height);
    const W = cnv.width, H = cnv.height;

    // ---- Stage 1: plant detection — drawn in cyan (single big mask) ----
    ctx.lineWidth = Math.max(3, W / 320);
    ctx.font      = `${Math.max(14, W / 55)}px JetBrains Mono, monospace`;
    (stage1 || []).forEach((d) => {
      ctx.strokeStyle = '#3ddcff';
      ctx.fillStyle   = 'rgba(61, 220, 255, 0.15)';
      if (d.polygon && d.polygon.length >= 3) {
        ctx.beginPath();
        ctx.moveTo(d.polygon[0].x * W, d.polygon[0].y * H);
        for (let i = 1; i < d.polygon.length; i++) {
          ctx.lineTo(d.polygon[i].x * W, d.polygon[i].y * H);
        }
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else {
        ctx.strokeRect(d.x1, d.y1, (d.x2-d.x1), (d.y2-d.y1));
      }
      ctx.fillStyle = '#3ddcff';
      ctx.fillText(`Stage 1: plant ${d.conf.toFixed(2)}`,
                   d.x1 + 4, Math.max(20, d.y1 - 6));
    });

    // ---- Stage 3: per-leaf masks — colored by class ---------
    // healthy → chartreuse (pops on green leaves)
    // disease → red,  pest → orange,  suspect (conf<0.50) → warning yellow
    const leafColor = (cat) => cat === 'healthy' ? '#d4ff3a'
                        : cat === 'pest'    ? '#ff9f6b'
                        : cat === 'suspect' ? '#ffeb3b'
                        : '#ff5a5f';
    const leafFill = (cat) => cat === 'healthy' ? 'rgba(212, 255, 58, 0.32)'
                        : cat === 'pest'    ? 'rgba(255, 159, 107, 0.28)'
                        : cat === 'suspect' ? 'rgba(255, 235, 59, 0.30)'
                        : 'rgba(255, 90, 95, 0.28)';
    const leaves = (diagnosis && diagnosis.leaves) || [];
    leaves.forEach((leaf) => {
      const stroke = leafColor(leaf.category);
      ctx.strokeStyle = stroke;
      ctx.fillStyle   = leafFill(leaf.category);
      const poly = leaf.polygon_full_norm;
      if (poly && poly.length >= 3) {
        ctx.beginPath();
        ctx.moveTo(poly[0].x * W, poly[0].y * H);
        for (let i = 1; i < poly.length; i++) {
          ctx.lineTo(poly[i].x * W, poly[i].y * H);
        }
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else if (leaf.bbox_full) {
        const bb = leaf.bbox_full;
        ctx.strokeRect(bb.x1, bb.y1, bb.x2 - bb.x1, bb.y2 - bb.y1);
      }
      // Per-leaf label
      const bb = leaf.bbox_full || {};
      if (bb.x1 != null) {
        ctx.fillStyle = stroke;
        ctx.fillText(`${leaf.label} ${leaf.confidence.toFixed(2)}`,
                     bb.x1 + 4, Math.max(20, bb.y1 - 6));
      }
    });
  }

  function _currentTestMode() {
    const sel = document.querySelector('input[name="testMode"]:checked');
    return sel ? sel.value : 'pipeline';
  }

  // Read the user-selected max-side from the dropdown. 0 = no resize.
  function _selectedTestImgMaxSide() {
    const el = document.getElementById('sel-test-img-size');
    if (!el) return 960;             // sensible default if UI not yet rendered
    const v = parseInt(el.value, 10);
    return Number.isFinite(v) ? v : 960;
  }

  // Downscale large test images BEFORE upload. The cascade resizes
  // internally to 960 px anyway, so anything bigger just wastes upload
  // + decode time. Keeps aspect ratio, encodes as JPEG q=0.85.
  // maxSide=0 disables resizing entirely (sends the original).
  // Falls back to the original file if anything goes wrong.
  async function downsizeImageIfBig(file, maxSide = 960) {
    try {
      if (!file || !file.type || !file.type.startsWith('image/')) return file;
      if (maxSide <= 0) return file;                  // user picked "original"
      const bmp = await createImageBitmap(file);
      const longest = Math.max(bmp.width, bmp.height);
      if (longest <= maxSide) { bmp.close?.(); return file; }
      const scale = maxSide / longest;
      const w = Math.round(bmp.width * scale);
      const h = Math.round(bmp.height * scale);
      const off = (typeof OffscreenCanvas !== 'undefined')
        ? new OffscreenCanvas(w, h)
        : Object.assign(document.createElement('canvas'), { width: w, height: h });
      const ctx = off.getContext('2d');
      ctx.drawImage(bmp, 0, 0, w, h);
      bmp.close?.();
      const blob = off.convertToBlob
        ? await off.convertToBlob({ type: 'image/jpeg', quality: 0.85 })
        : await new Promise(r => off.toBlob(r, 'image/jpeg', 0.85));
      const out = new File([blob], (file.name || 'upload') + '.jpg',
                           { type: 'image/jpeg' });
      console.log(`[test-image] downscaled ${bmp.width}x${bmp.height} `
                + `(${(file.size/1024).toFixed(0)} KB) -> ${w}x${h} `
                + `(${(out.size/1024).toFixed(0)} KB)`);
      return out;
    } catch (e) {
      console.warn('[test-image] downscale failed, using original:', e);
      return file;
    }
  }

  async function handleFile(rawFile) {
    const maxSide = _selectedTestImgMaxSide();
    const file = await downsizeImageIfBig(rawFile, maxSide);
    wrap.style.display = 'block';
    // Save for mode-change re-runs.
    _lastFile = file;
    // Versioned token so stale slow requests can't overwrite newer ones.
    const myToken = ++_reqToken;
    img.src = URL.createObjectURL(file);
    const mode = _currentTestMode();
    const modeLabel = mode === 'classifier' ? 'classifier only'
                    : mode === 'greenmask'  ? 'green-mask only'
                    : mode === 'leafseg'    ? 'leaf segmenter only'
                    : 'full cascade';
    out.innerHTML = `<span style="color:var(--ink-dim)">running ${modeLabel}…</span>`;
    // Clear any prior overlay canvas content immediately so the user sees
    // a clean slate when they switch modes. Pipeline mode redraws the
    // canvas in drawBboxes() later; classifier/leafseg modes don't, so
    // we also hide the canvas in those modes to avoid stale overlays.
    if (cnv) {
      cnv.width = cnv.width;   // self-assignment clears the canvas
      // pipeline + leafseg both show the Stage 1 plant outline; classifier-
      // only mode has nothing to draw, so hide the canvas there.
      cnv.style.display = (mode === 'classifier') ? 'none' : 'block';
    }

    const fd = new FormData();
    fd.append('file', file);
    // Tell the backend the same resize cap the client used. 0 = no resize.
    fd.append('max_side', String(maxSide));
    // Cascade-level toggles for leaf-seg mode. Defaults to "1" if the
    // checkbox isn't on the page yet (e.g. on page hard-reload before
    // the chunk renders).
    if (mode === 'leafseg' || mode === 'pipeline') {
      const cbBbox    = document.getElementById('cb-plant-bbox-tile');
      const cbSam     = document.getElementById('cb-sam2-refine');
      const cbGrn     = document.getElementById('cb-green-completion');
      const cbFilter  = document.getElementById('cb-filter-non-leaf');
      fd.append('enable_plant_bbox_tile', (cbBbox?.checked ?? true) ? '1' : '0');
      fd.append('enable_sam2_refine',     (cbSam?.checked  ?? true) ? '1' : '0');
      fd.append('enable_green_completion',(cbGrn?.checked  ?? true) ? '1' : '0');
      // Inverted semantics: checkbox CHECKED = filter ACTIVE = keep_all_classes false.
      fd.append('keep_all_classes',       (cbFilter?.checked ?? true) ? '0' : '1');
    }
    const endpoint = mode === 'classifier' ? '/api/test_classifier'
                   : mode === 'leafseg'    ? '/api/test_leaf_seg'
                   : mode === 'greenmask'  ? '/api/test_green_mask'
                   : '/api/test_cascade';
    let res;
    // Retry once on transient network failure (e.g., backend mid-restart).
    // FormData is single-use after fetch consumes it; clone for retry.
    async function _doFetch() {
      const fd2 = new FormData();
      for (const [k, v] of fd.entries()) fd2.append(k, v);
      const r = await fetch(endpoint, { method: 'POST', body: fd2 });
      if (!r.ok) throw new Error(`HTTP ${r.status} ${r.statusText}`);
      return await r.json();
    }
    try {
      try {
        res = await _doFetch();
      } catch (firstErr) {
        // Quick probe — is the backend actually reachable?
        try {
          const probe = await fetch('/api/runs', { method: 'GET' });
          if (!probe.ok) throw new Error('probe failed');
        } catch (probeErr) {
          throw new Error(`backend not reachable (${firstErr.message}). `
                       + 'Is the backend running on port 8000?');
        }
        // Backend IS reachable — retry once.
        console.warn('[test-image] first fetch failed, retrying:', firstErr);
        res = await _doFetch();
      }
    } catch (e) {
      if (myToken !== _reqToken) return;
      out.innerHTML = `<span style="color:#ff7058">backend error: ${e.message}</span>`;
      return;
    }
    // Drop stale results — only the latest dispatched request gets rendered.
    if (myToken !== _reqToken) return;
    if (res.status !== 'ok') {
      out.innerHTML = `<span style="color:#ff7058">error: ${res.error || 'unknown'}</span>`;
      return;
    }

    // ---- Green-mask-only mode: Stage 1 polygon + green-pixel highlight ----
    if (mode === 'greenmask') {
      // Don't draw Stage 1 box overlay on top — the composite already
      // outlines the polygon in cyan.
      if (cnv) cnv.width = cnv.width;
      const nGreen = res.green_pixels_in_plant || 0;
      const nPlant = res.plant_pixels || 0;
      const greenFrac = res.green_fraction || 0;
      const nS1 = (res.stage1_detections || []).length;
      let html = `<div><b>Stage 1 (plant detector)</b>: `
        + `<span style="color:#3ddcff">${nS1} plant${nS1!==1?'s':''} detected</span>`
        + ` · <span style="color:var(--ink-dim)">(${res.stage1_latency_ms} ms)</span></div>`
        + `<div style="margin-top:4px"><b>Green mask</b>: `
        + `<span style="color:#82d268">${nGreen.toLocaleString()} green px</span>`
        + ` / ${nPlant.toLocaleString()} polygon px `
        + `(<span style="color:#d4ff3a">${(greenFrac*100).toFixed(1)}%</span>) `
        + `· <span style="color:var(--ink-dim)">(${res.mask_latency_ms} ms)</span></div>`;
      if (res.overlay_jpeg_b64) {
        html += `<div style="margin-top:10px;text-align:center">
                   <img src="data:image/jpeg;base64,${res.overlay_jpeg_b64}"
                        style="max-width:100%;border:1px solid rgba(212,255,58,.15);
                               border-radius:4px"/>
                 </div>`;
      }
      html += `<div style="margin-top:8px;color:var(--ink-2);line-height:1.5;font-size:11px">${res.interpretation}</div>`;
      out.innerHTML = html;
      return;
    }

    // ---- Leaf-seg-only mode: grid of isolated leaves on white bg (PV-style) ----
    if (mode === 'leafseg') {
      // Draw Stage 1 plant polygon onto the canvas (no Stage 3 diagnosis).
      if (img.complete) drawBboxes(res.stage1_detections, null);
      else img.onload = () => drawBboxes(res.stage1_detections, null);

      const n = res.n_leaves || 0;
      const nFruit = res.n_fruit_rejected || 0;
      const nOff   = res.n_outside_plant || 0;
      const nS1    = (res.stage1_detections || []).length;
      const lv     = res.levels_used || {};
      let html = `<div><b>Stage 1 (plant detector)</b>: `
        + `<span style="color:#3ddcff">${nS1} plant${nS1!==1?'s':''} detected</span>`
        + ` · <span style="color:var(--ink-dim)">(${res.stage1_latency_ms} ms)</span></div>`
        + `<div style="margin-top:4px"><b>Stage 3a (leaf segmenter, inside plant)</b>: `
        + `<span style="color:#3ddcff">${n} leaves segmented</span>`
        + (nFruit > 0 ? ` · <span style="color:#ff9f6b">${nFruit} fruit-shaped rejected</span>` : '')
        + (nOff > 0 ? ` · <span style="color:#ff9f6b">${nOff} outside-plant rejected</span>` : '')
        + (res.tiled ? ` · <span style="color:var(--ink-2)">tile-based</span>` : '')
        + ` · <span style="color:var(--ink-dim)">(${res.leaf_seg_latency_ms} ms)</span></div>`;
      // Recall-paths chip row: shows how many candidate leaves each
      // detection path contributed. SAM-2 chip only renders when the
      // Level C fallback actually fired on this image.
      if (lv && (lv.single_pass !== undefined || lv.sam2_grid)) {
        const chip = (label, n, color, title) =>
          `<span title="${title}" style="display:inline-block;padding:1px 6px;`
          + `margin-right:4px;font-size:10px;border-radius:2px;`
          + `font-family:'JetBrains Mono',monospace;`
          + `background:rgba(0,0,0,.4);color:${color};`
          + `border:1px solid ${color}33">${label}:${n}</span>`;
        let chips = '';
        chips += chip('single-pass', lv.single_pass || 0, '#3ddcff',
                       'YOLO at full image, default scales');
        chips += chip('whole-tile',   lv.whole_image_tile || 0, '#3ddcff',
                       'YOLO on 960px sliding-window tiles (Layer A path)');
        chips += chip('plant-tile',   lv.plant_bbox_tile || 0, '#d4ff3a',
                       'Level B: YOLO on 2×2 tiles inside Stage 1 plant bbox');
        if ((lv.edge_enhanced || 0) > 0) {
          chips += chip('edge-enhanced', lv.edge_enhanced, '#a0b8ff',
                         'Level F: YOLO on CLAHE + unsharp-masked image — picks up leaves with blurry/low-contrast edges');
        }
        if ((lv.gamma || 0) > 0) {
          chips += chip('gamma', lv.gamma, '#c896ff',
                         'Level G: YOLO on gamma-corrected variants (brighter + darker) — picks up leaves in shadow / glare');
        }
        if ((lv.rotation_tta || 0) > 0) {
          chips += chip('rotation-TTA', lv.rotation_tta, '#ff96d4',
                         'Level H: YOLO at 90°/180°/270° rotations — picks up leaves at unusual orientations');
        }
        if ((lv.iterative || 0) > 0) {
          chips += chip('iterative', lv.iterative, '#ff6432',
                         'Level I: 2nd cascade pass on uncovered green blobs inside the plant polygon');
        }
        if ((lv.sam2_grid || 0) > 0) {
          chips += chip('SAM-2 grid', lv.sam2_grid, '#ff9f6b',
                         'Level C: SAM-2 8×8 prompt sweep (fired because YOLO under-detected)');
        }
        if ((lv.green_completion || 0) > 0) {
          chips += chip('green-completion', lv.green_completion, '#82d268',
                         'Level E: green pixels inside plant polygon not covered by any detection → recovered as leaves');
        }
        html += `<div style="margin-top:6px">${chips}</div>`;
      }
      if (n === 0) {
        html += `<div style="color:#ff7058;margin-top:6px">No leaves detected. Try a clearer photo or one with a closer-up plant.</div>`;
      } else {
        // Grid of leaf thumbnails (8 columns at 96px each)
        html += `<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(96px,1fr));
                              gap:6px;margin-top:10px;max-height:420px;overflow-y:auto;
                              padding:6px;background:rgba(0,0,0,.25);border-radius:4px">`;
        res.leaves.forEach((leaf, i) => {
          html += `<div style="position:relative;background:#fff;border:1px solid rgba(212,255,58,.15);
                                border-radius:3px;overflow:hidden;cursor:pointer"
                          title="leaf #${i+1} · conf ${leaf.confidence.toFixed(2)}"
                          onclick="window.open(this.querySelector('img').src, '_blank')">
                    <img src="data:image/jpeg;base64,${leaf.jpeg_b64}"
                         style="width:100%;display:block;aspect-ratio:1/1;object-fit:contain"/>
                    <span style="position:absolute;top:2px;left:3px;background:rgba(0,0,0,.6);
                                  color:#fff;font-size:9px;padding:1px 4px;border-radius:2px;
                                  font-family:'JetBrains Mono',monospace">${i+1}</span>
                    <span style="position:absolute;bottom:2px;right:3px;background:rgba(0,0,0,.6);
                                  color:#3ddcff;font-size:9px;padding:1px 4px;border-radius:2px;
                                  font-family:'JetBrains Mono',monospace">${leaf.confidence.toFixed(2)}</span>
                   </div>`;
        });
        html += `</div>`;
      }
      html += `<div style="margin-top:8px;color:var(--ink-2);line-height:1.5;font-size:11px">${res.interpretation}</div>`;
      out.innerHTML = html;
      return;
    }

    // ---- Classifier-only mode: no overlays, just per-class softmax ----
    if (mode === 'classifier') {
      const result = res.result;
      const catColor =
        result.category === 'healthy' ? '#82d268' :
        result.category === 'pest'    ? '#ff9f6b' :
        result.category === 'disease' ? '#ff5a5f' :
        result.category === 'suspect' ? '#d4ff3a' : '#999';
      let html = `<div><b>Stage 3b (classifier)</b>: `
        + `<span style="color:${catColor}">${result.label}</span> · `
        + `conf ${result.confidence.toFixed(2)} · `
        + `<span style="color:var(--ink-dim)">category ${result.category}</span> `
        + `<span style="color:var(--ink-dim)">(${res.classifier_latency_ms} ms)</span></div>`;
      // Per-class probability bars (top 6).
      html += `<div style="margin-top:8px">`;
      const top = result.probs.slice(0, 6);
      const maxP = Math.max(...top.map(r => r.p), 0.001);
      top.forEach(r => {
        const pct = (r.p * 100).toFixed(1);
        const w = Math.max(2, (r.p / maxP) * 100);
        html += `<div style="display:flex;align-items:center;gap:6px;
                              font-size:10px;line-height:1.5;
                              font-family:'JetBrains Mono',monospace">`
              + `<span style="width:140px;color:var(--ink-2)">${r.name}</span>`
              + `<div style="flex:1;height:10px;background:rgba(0,0,0,.4);
                              border:1px solid rgba(212,255,58,.10);
                              border-radius:2px;overflow:hidden">`
              + `<div style="width:${w}%;height:100%;background:${catColor};
                              opacity:.7"></div></div>`
              + `<span style="width:46px;text-align:right;color:var(--ink-dim)">${pct}%</span>`
              + `</div>`;
      });
      html += `</div>`;
      html += `<div style="margin-top:8px;color:var(--ink-2);line-height:1.5">${res.interpretation}</div>`;
      out.innerHTML = html;
      return;
    }

    // ---- Whole-pipeline mode (existing behavior) ----
    // Wait for image to be sized before drawing bboxes.
    if (img.complete) drawBboxes(res.stage1_detections, res.diagnosis);
    else img.onload = () => drawBboxes(res.stage1_detections, res.diagnosis);

    const dets = res.stage1_detections || [];
    const pre  = res.prescreen;
    const diag = res.diagnosis;
    let html = '';
    const detLabel = window._activeDetectorTag || 'stage 1';
    html += `<div><b>Stage 1 (${detLabel})</b>: ${dets.length === 0
      ? '<span style="color:#ff7058">no detections</span>'
      : `${dets.length} detection${dets.length === 1 ? '' : 's'} · best conf ${Math.max(...dets.map(d => d.conf)).toFixed(2)}`}
       <span style="color:var(--ink-dim)">(${res.stage1_latency_ms} ms)</span></div>`;
    // Stage 2 — pre-detector verdict (healthy / suspect).
    html += `<div><b>Stage 2 (pre-detector)</b>: `;
    if (pre) {
      const color = pre.verdict === 'healthy' ? '#82d268' : '#ff7058';
      html += `<span style="color:${color}">${pre.verdict}</span> · conf ${pre.confidence.toFixed(2)}`;
      if (pre.probs) {
        html += ` <span style="color:var(--ink-dim)">[`
             + Object.entries(pre.probs).map(([k,v]) => `${k}:${v.toFixed(2)}`).join(', ')
             + `]</span>`;
      }
      const t = res.prescreen_latency_ms;
      if (t != null) html += ` <span style="color:var(--ink-dim)">(${t} ms)</span>`;
      html += `</div>`;
    } else {
      html += `<span style="color:var(--ink-dim)">model not loaded</span></div>`;
    }
    // Stage 3 — leaf cascade. Now ALWAYS runs (Stage 2 advisory only).
    // Label the active leaf-seg version so each test makes it obvious
    // which Stage 3a model produced the leaves.
    const _caps = (window._latestStatus && window._latestStatus.capabilities) || {};
    const leafSegTag = _caps.stage3_leaf_segmenter_v4 ? 'leaf-seg v4'
                     : _caps.stage3_leaf_segmenter_v3 ? 'leaf-seg v3'
                     : _caps.stage3_leaf_segmenter_v2 ? 'leaf-seg v2'
                     : 'leaf-seg v1';
    html += `<div><b>Stage 3 (${leafSegTag} + classifier)</b>: `;
    if (diag) {
      const t = res.stage3_latency_ms != null ? res.stage3_latency_ms : res.stage2_latency_ms;
      html += `${diag.label} · conf ${diag.confidence.toFixed(2)} · ${diag.n_leaves} leaves <span style="color:var(--ink-dim)">(${t} ms)</span></div>`;
      if (diag.classes && diag.classes.length) {
        html += `<div style="color:var(--ink-dim);margin-top:4px">  classes: ${diag.classes.map(c => `${c.name}×${c.n}`).join(', ')}</div>`;
      }
    } else {
      html += `<span style="color:var(--ink-dim)">no diagnosis (leaf-seg did not find leaves)</span></div>`;
    }
    html += `<div style="margin-top:8px;color:var(--ink-2);line-height:1.5">${res.interpretation}</div>`;
    out.innerHTML = html;
  }
})();

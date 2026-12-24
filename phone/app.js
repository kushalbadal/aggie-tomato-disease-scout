// app.js - Aggie phone application
// =============================================================
// Dumb robot body: camera streamer + speaker + mic.
// All inference happens on the dashboard (laptop).
// Phone receives detection results from backend and updates HUD.
// =============================================================

import { playBark, playBarkAlert, playBeep, playConfirm, playScan, playShutter, playFootstep, setMuted, isMuted } from './audio.js';
import { speak, startListening, stopListening } from './voice.js';

// --- Config -----------------------------------------------------------------
const BACKEND_WS = (() => {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${location.host}/ws/phone`;
})();

const SESSION_ID = 'session-' + Date.now();
const FRAME_STREAM_INTERVAL_MS = 250;   // 4 fps to dashboard
const FRAME_STREAM_QUALITY = 0.5;
const BORDER_FADE_MS = 2000;

// --- DOM refs ---------------------------------------------------------------
const $ = (id) => document.getElementById(id);
const startScreen = $('startScreen');
const startBtn = $('startBtn');
const errBox = $('errBox');
const video = $('video');
const canvas = $('canvas');
const ctx = canvas.getContext('2d');
const connStatus = $('connStatus');
const connText = $('connText');
const detLabel = $('detLabel');
const stateBanner = $('stateBanner');
const sHealthy = $('sHealthy'), sDisease = $('sDisease'), sWeeds = $('sWeeds'), sPests = $('sPests');
const patrolBtn = $('patrolBtn');
const scanBtn = $('scanBtn');
const muteBtn = $('muteBtn');
const listenBtn = $('listenBtn');

// --- State ------------------------------------------------------------------
const state = {
  mode: 'idle',
  ws: null,
  wsRetries: 0,
  stream: null,
  videoTrack: null,
  frameStreamTimer: null,
  walkTimer: null,
  counts: { healthy: 0, disease: 0, weed: 0, pest: 0 },
  plantId: 0,
  isListening: false,
  borderColor: '#7a8c78',
  borderFadeTimer: null,
  cameraCaps: {},
  zoomMin: 1,
  zoomMax: 1,
  zoomStep: 0.1,
  zoomCurrent: 1.0,
  lenses: { wide: null, tele: null, ultra: null },
  activeLens: null,
  // Phone-side detection overlay
  phoneDetections: null,
  phoneDetFrameW: 0,
  phoneDetFrameH: 0,
  // Scan mode
  scanMode: 'free',  // 'free' | 'aim' | 'capture'
  lastResult: null,
  // Motion / stability
  motion: { samples: [], magnitude: 999 },
  steadyMs: 0,
  STEADY_THRESHOLD: 0.4,
  STEADY_REQUIRED_MS: 800,
  aimTimer: null,
  // Auto-report
  autoReport: false,
  autoReportCooldown: false,
  autoReportTimer: null,
};

// --- HUD helpers ------------------------------------------------------------
function showBanner(text, durationMs = 1500) {
  stateBanner.textContent = text;
  stateBanner.classList.add('show');
  clearTimeout(showBanner._t);
  showBanner._t = setTimeout(() => stateBanner.classList.remove('show'), durationMs);
}
function showDetectionLabel(category, label, confidence) {
  detLabel.textContent = `${label.replace(/_/g, ' ').toUpperCase()} · ${(confidence * 100).toFixed(0)}%`;
  detLabel.className = 'det-label show ' + category;
  clearTimeout(showDetectionLabel._t);
  showDetectionLabel._t = setTimeout(() => detLabel.classList.remove('show'), 2500);
}
function bumpCount(category) {
  if (!(category in state.counts)) return;
  state.counts[category]++;
  sHealthy.textContent = state.counts.healthy;
  sDisease.textContent = state.counts.disease;
  sWeeds.textContent = state.counts.weed;
  sPests.textContent = state.counts.pest;
}

// --- Canvas border overlay (controlled by backend detection results) ---------
function setBorderColor(color) {
  state.borderColor = color;
  drawBorder();
  clearTimeout(state.borderFadeTimer);
  state.borderFadeTimer = setTimeout(() => {
    state.borderColor = '#7a8c78';
    drawBorder();
  }, BORDER_FADE_MS);
}

function drawBorder() {
  if (!canvas.width) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = state.borderColor;
  ctx.lineWidth = 6 * (canvas.width / window.innerWidth);
  ctx.strokeRect(0, 0, canvas.width, canvas.height);

  // Redraw detection boxes if present
  if (state.phoneDetections && state.phoneDetections.length > 0) {
    drawPhoneDetections(state.phoneDetections, state.phoneDetFrameW, state.phoneDetFrameH);
  }
}

function drawPhoneDetections(detections, frameW, frameH) {
  if (!canvas.width || !frameW || !frameH) return;
  const scaleX = canvas.width / frameW;
  const scaleY = canvas.height / frameH;
  const lw = Math.max(2, 3 * (canvas.width / window.innerWidth));

  for (const d of detections) {
    const x1 = d.x1 * scaleX;
    const y1 = d.y1 * scaleY;
    const x2 = d.x2 * scaleX;
    const y2 = d.y2 * scaleY;
    const bw = x2 - x1, bh = y2 - y1;
    if (bw < 2 || bh < 2) continue;

    const color = d.category === 'healthy' ? '#4ade80' : '#ff5a5f';
    const fillColor = d.category === 'healthy' ? 'rgba(74,222,128,0.2)' : 'rgba(255,90,95,0.2)';

    if (d.polygon && d.polygon.length > 2) {
      ctx.fillStyle = fillColor;
      ctx.beginPath();
      ctx.moveTo(d.polygon[0].x * frameW * scaleX, d.polygon[0].y * frameH * scaleY);
      for (let i = 1; i < d.polygon.length; i++) {
        ctx.lineTo(d.polygon[i].x * frameW * scaleX, d.polygon[i].y * frameH * scaleY);
      }
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.stroke();
    } else {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.strokeRect(x1, y1, bw, bh);
    }

    const sevText = d.severity != null ? ` ${d.severity}%` : '';
    const label = `${(d.cls || '').replace(/_/g, ' ')} ${((d.clsConf || 0) * 100).toFixed(0)}%${sevText}`;
    const fontSize = Math.max(10, 14 * (canvas.width / window.innerWidth));
    ctx.font = `bold ${fontSize}px monospace`;
    const tm = ctx.measureText(label);
    const lh = fontSize + 6;
    const ly = y1 - lh - 1;

    ctx.fillStyle = color;
    ctx.fillRect(x1, ly, tm.width + 8, lh);
    ctx.fillStyle = d.category === 'healthy' ? '#0a1410' : '#fff';
    ctx.fillText(label, x1 + 4, ly + fontSize);
  }
}

// --- Camera setup -----------------------------------------------------------
function detectLenses(devices) {
  const lenses = { wide: null, tele: null, ultra: null };
  for (const d of devices) {
    const lbl = (d.label || '').toLowerCase();
    if (!lbl.includes('back')) continue;
    if (lbl.includes('tele')) lenses.tele = d.deviceId;
    else if (lbl.includes('ultra')) lenses.ultra = d.deviceId;
    else lenses.wide = d.deviceId;
  }
  return lenses;
}

async function openCameraWithDevice(deviceId) {
  if (state.stream) {
    state.stream.getTracks().forEach(t => t.stop());
    state.stream = null;
  }

  const constraints = {
    video: {
      deviceId: deviceId ? { exact: deviceId } : undefined,
      facingMode: deviceId ? undefined : { ideal: 'environment' },
      width: { ideal: 1920 },
      height: { ideal: 1080 },
      frameRate: { ideal: 30 },
      advanced: [{ zoom: 1.0 }],
    },
    audio: false,
  };
  state.stream = await navigator.mediaDevices.getUserMedia(constraints);
  video.srcObject = state.stream;
  await video.play();
  await new Promise(r => video.videoWidth ? r() : (video.onloadedmetadata = () => r()));
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  const track = state.stream.getVideoTracks()[0];
  state.videoTrack = track;
  const caps = track.getCapabilities ? track.getCapabilities() : {};
  const settings = track.getSettings ? track.getSettings() : {};
  console.log('[camera] capabilities:', caps);
  console.log('[camera] settings:', settings);
  state.cameraCaps = caps;
  state.zoomMin = caps.zoom ? caps.zoom.min : 1;
  state.zoomMax = caps.zoom ? caps.zoom.max : 1;
  state.zoomStep = caps.zoom ? caps.zoom.step : 0.1;
  state.zoomCurrent = settings.zoom || 1.0;

  if (caps.focusMode && caps.focusMode.includes('continuous')) {
    await track.applyConstraints({ advanced: [{ focusMode: 'continuous' }] });
    console.log('[camera] continuous autofocus enabled');
  }

  updateZoomUI();
  updateLensButtons();
}

async function startCamera() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoInputs = devices.filter(d => d.kind === 'videoinput');
    console.log('[camera] devices found:', videoInputs.map(d => d.label));

    state.lenses = detectLenses(videoInputs);
    console.log('[camera] lenses:', state.lenses);

    const saved = localStorage.getItem('aggie-lens');
    let targetId = null;
    if (saved && state.lenses[saved]) {
      targetId = state.lenses[saved];
      state.activeLens = saved;
    } else if (state.lenses.wide) {
      targetId = state.lenses.wide;
      state.activeLens = 'wide';
    }

    await openCameraWithDevice(targetId);
    return true;
  } catch (err) {
    console.error('camera failed', err);
    errBox.textContent = `Camera failed: ${err.message}. Use HTTPS or localhost.`;
    errBox.classList.add('show');
    return false;
  }
}

async function switchLens(lens) {
  const deviceId = state.lenses[lens];
  if (!deviceId) return;
  state.activeLens = lens;
  localStorage.setItem('aggie-lens', lens);
  try {
    await openCameraWithDevice(deviceId);
  } catch (err) {
    console.error('[camera] lens switch failed', err);
  }
}

function applyZoom(z) {
  const target = Math.max(state.zoomMin, Math.min(state.zoomMax, z));
  if (!state.videoTrack) return;
  state.videoTrack.applyConstraints({
    advanced: [{ zoom: target }]
  }).catch(e => console.warn('zoom failed', e));
  state.zoomCurrent = target;
  const readout = document.getElementById('zoomReadout');
  if (readout) readout.textContent = `${target.toFixed(1)}×`;
  updateZoomPresetHighlight();
}

function updateZoomUI() {
  const slider = document.getElementById('zoomSlider');
  const readout = document.getElementById('zoomReadout');
  if (slider) {
    slider.min = state.zoomMin;
    slider.max = state.zoomMax;
    slider.step = state.zoomStep || 0.1;
    slider.value = state.zoomCurrent;
  }
  if (readout) readout.textContent = `${state.zoomCurrent.toFixed(1)}×`;

  const btn05 = document.getElementById('zoom05');
  if (btn05) btn05.disabled = state.zoomMin > 0.6;

  const btnPresets = [
    { id: 'zoom2', val: 2 },
    { id: 'zoom3', val: 3 },
  ];
  for (const p of btnPresets) {
    const el = document.getElementById(p.id);
    if (el) el.disabled = state.zoomMax < p.val;
  }
  updateZoomPresetHighlight();
}

function updateZoomPresetHighlight() {
  const presets = [
    { id: 'zoom05', val: 0.5 },
    { id: 'zoom1', val: 1 },
    { id: 'zoom2', val: 2 },
    { id: 'zoom3', val: 3 },
  ];
  for (const p of presets) {
    const el = document.getElementById(p.id);
    if (!el) continue;
    el.classList.toggle('active', Math.abs(state.zoomCurrent - p.val) < 0.15);
  }
}

function updateLensButtons() {
  const lensBar = document.getElementById('lensBar');
  if (!lensBar) return;
  for (const lens of ['ultra', 'wide', 'tele']) {
    const btn = document.getElementById('lens-' + lens);
    if (!btn) continue;
    btn.style.display = state.lenses[lens] ? '' : 'none';
    btn.classList.toggle('active', state.activeLens === lens);
  }
}

// --- Pinch-to-zoom -----------------------------------------------------------
let pinchStartDistance = 0;
let pinchStartZoom = 1;
video.addEventListener('touchstart', (e) => {
  if (e.touches.length === 2) {
    const dx = e.touches[0].clientX - e.touches[1].clientX;
    const dy = e.touches[0].clientY - e.touches[1].clientY;
    pinchStartDistance = Math.hypot(dx, dy);
    pinchStartZoom = state.zoomCurrent;
  }
});
video.addEventListener('touchmove', (e) => {
  if (e.touches.length === 2 && pinchStartDistance > 0) {
    e.preventDefault();
    const dx = e.touches[0].clientX - e.touches[1].clientX;
    const dy = e.touches[0].clientY - e.touches[1].clientY;
    const dist = Math.hypot(dx, dy);
    const ratio = dist / pinchStartDistance;
    applyZoom(pinchStartZoom * ratio);
    const slider = document.getElementById('zoomSlider');
    if (slider) slider.value = state.zoomCurrent;
  }
}, { passive: false });
video.addEventListener('touchend', () => { pinchStartDistance = 0; });

// --- DeviceMotion / stability detection (Change 5) -------------------------
async function requestMotionPermission() {
  if (typeof DeviceMotionEvent !== 'undefined' &&
      typeof DeviceMotionEvent.requestPermission === 'function') {
    try {
      const p = await DeviceMotionEvent.requestPermission();
      return p === 'granted';
    } catch { return false; }
  }
  return true;
}

function initMotionListener() {
  window.addEventListener('devicemotion', (e) => {
    const a = e.accelerationIncludingGravity;
    if (!a) return;
    state.motion.samples.push({ t: Date.now(), x: a.x, y: a.y, z: a.z });
    const cutoff = Date.now() - 1000;
    while (state.motion.samples.length > 0 && state.motion.samples[0].t < cutoff) {
      state.motion.samples.shift();
    }
    state.motion.magnitude = computeMotionVariance(state.motion.samples);
  });
}

function computeMotionVariance(samples) {
  if (samples.length < 5) return 999;
  let mx = 0, my = 0, mz = 0;
  for (const s of samples) { mx += s.x; my += s.y; mz += s.z; }
  mx /= samples.length; my /= samples.length; mz /= samples.length;
  let v = 0;
  for (const s of samples) {
    v += (s.x - mx) ** 2 + (s.y - my) ** 2 + (s.z - mz) ** 2;
  }
  return Math.sqrt(v / samples.length);
}

function isSteady() {
  return state.motion.magnitude < state.STEADY_THRESHOLD;
}

// --- Scan modes: free / aim / capture (Changes 6-9) ------------------------
function enterFreeMode() {
  state.scanMode = 'free';
  state.steadyMs = 0;
  if (state.aimTimer) { clearTimeout(state.aimTimer); state.aimTimer = null; }
  updateScanModeUI();
  updateAimHUD({ hasLeaf: false, steady: false, progressMs: 0, progressNeeded: state.STEADY_REQUIRED_MS });
}

function enterAimMode() {
  state.scanMode = 'aim';
  state.steadyMs = 0;
  updateScanModeUI();
  aimTick();
}

function updateScanModeUI() {
  const aimBtn = $('aimBtn');
  const freeBtn = $('freeBtn');
  const captureBtn = $('captureBtn');
  const modeBadge = $('modeBadge');

  if (aimBtn) {
    aimBtn.classList.toggle('active-mode', state.scanMode === 'aim');
    aimBtn.textContent = state.scanMode === 'aim' ? '🎯 Aiming' : '🎯 Aim';
  }
  if (freeBtn) {
    freeBtn.classList.toggle('active-mode', state.scanMode === 'free');
    freeBtn.textContent = state.scanMode === 'free' ? '▶ Free Scanning' : '▶ Free Scan';
  }
  if (captureBtn) captureBtn.style.display = state.scanMode === 'aim' ? '' : 'none';
  if (modeBadge) {
    modeBadge.textContent = state.scanMode === 'free' ? 'FREE SCANNING' : state.scanMode === 'aim' ? 'AIM MODE' : 'CAPTURING';
    modeBadge.className = 'mode-badge show ' + state.scanMode;
  }
}

function aimTick() {
  if (state.scanMode !== 'aim') return;

  const steady = isSteady();
  if (steady) {
    state.steadyMs += 200;
  } else {
    state.steadyMs = 0;
  }

  const recent = state.lastResult && (Date.now() - state.lastResult.timestamp < 1500);
  const hasLeaf = recent && state.lastResult.category !== 'uncertain';

  updateAimHUD({
    hasLeaf,
    steady,
    progressMs: state.steadyMs,
    progressNeeded: state.STEADY_REQUIRED_MS,
  });

  if (hasLeaf && state.steadyMs >= state.STEADY_REQUIRED_MS) {
    doCapture('auto');
    return;
  }

  state.aimTimer = setTimeout(aimTick, 200);
}

function updateAimHUD({ hasLeaf, steady, progressMs, progressNeeded }) {
  const reticle = $('aimReticle');
  const reticleLabel = $('aimReticleLabel');
  const progressRing = $('aimProgress');
  if (!reticle) return;

  const isAim = state.scanMode === 'aim';
  reticle.classList.toggle('hidden', !isAim);

  if (!isAim) {
    updateGuidanceBar(false);
    return;
  }

  // Lock reticle onto detected leaf bbox
  if (hasLeaf && state.phoneDetections && state.phoneDetections.length > 0) {
    const d = state.phoneDetections[0];
    const fw = state.phoneDetFrameW || 1;
    const fh = state.phoneDetFrameH || 1;
    const cx = ((d.x1 + d.x2) / 2) / fw * 100;
    const cy = ((d.y1 + d.y2) / 2) / fh * 100;
    const bw = (d.x2 - d.x1) / fw * 100;
    const bh = (d.y2 - d.y1) / fh * 100;
    const sz = Math.max(bw, bh) + 8;
    reticle.style.left = `${cx - sz/2}%`;
    reticle.style.top = `${cy - sz/2}%`;
    reticle.style.width = `${sz}%`;
    reticle.style.height = `${sz}%`;
  } else {
    reticle.style.left = '25%';
    reticle.style.top = '25%';
    reticle.style.width = '50%';
    reticle.style.height = '50%';
  }

  if (!hasLeaf) {
    reticle.className = 'aim-reticle state-looking';
    if (reticleLabel) reticleLabel.textContent = 'LOOKING FOR LEAVES';
  } else if (!steady) {
    reticle.className = 'aim-reticle state-detected';
    if (reticleLabel) reticleLabel.textContent = 'HOLD STEADY';
    state.steadyMs = 0;
  } else {
    reticle.className = 'aim-reticle state-locking';
    const remaining = Math.max(0, (progressNeeded - progressMs) / 1000);
    if (reticleLabel) reticleLabel.textContent = remaining > 0 ? `CAPTURING IN ${remaining.toFixed(1)}s` : 'CAPTURING...';
  }

  if (progressRing) {
    const frac = hasLeaf && steady ? Math.min(progressMs / progressNeeded, 1) : 0;
    progressRing.style.setProperty('--progress', frac);
  }

  updateGuidanceBar(true, hasLeaf, steady);
}

function analyzeFrameQuality() {
  if (!video.videoWidth || !canvas.width) return { dist: 'unknown', light: 'unknown', leafFrac: 0 };
  const dets = state.phoneDetections;
  const fw = state.phoneDetFrameW || 1;
  const fh = state.phoneDetFrameH || 1;

  let leafFrac = 0;
  if (dets && dets.length > 0) {
    const d = dets[0];
    leafFrac = ((d.x2 - d.x1) * (d.y2 - d.y1)) / (fw * fh);
  }

  let dist = 'good';
  if (leafFrac < 0.03) dist = 'far';
  else if (leafFrac > 0.6) dist = 'close';

  const sampleCanvas = document.createElement('canvas');
  sampleCanvas.width = 64;
  sampleCanvas.height = 48;
  const sctx = sampleCanvas.getContext('2d');
  sctx.drawImage(video, 0, 0, 64, 48);
  const px = sctx.getImageData(0, 0, 64, 48).data;
  let lumSum = 0;
  for (let i = 0; i < px.length; i += 4) {
    lumSum += px[i] * 0.299 + px[i+1] * 0.587 + px[i+2] * 0.114;
  }
  const avgLum = lumSum / (64 * 48);
  let light = 'good';
  if (avgLum < 40) light = 'dark';
  else if (avgLum > 220) light = 'bright';

  return { dist, light, leafFrac };
}

let lastSpokenHint = '';
let lastHintTime = 0;
function speakHintOnce(text) {
  if (text === lastSpokenHint && Date.now() - lastHintTime < 5000) return;
  lastSpokenHint = text;
  lastHintTime = Date.now();
  speak(text);
}

function updateGuidanceBar(show, hasLeaf, steady) {
  const bar = $('guidanceBar');
  if (!bar) return;
  bar.classList.toggle('show', show);
  if (!show) return;

  const q = analyzeFrameQuality();
  const gDist = $('gDist');
  const gLight = $('gLight');
  const gSteady = $('gSteady');

  if (gDist) {
    if (!hasLeaf) { gDist.textContent = '--'; gDist.className = 'g-dist'; }
    else if (q.dist === 'far') { gDist.textContent = 'CLOSER'; gDist.className = 'g-dist g-bad'; }
    else if (q.dist === 'close') { gDist.textContent = 'BACK UP'; gDist.className = 'g-dist g-bad'; }
    else { gDist.textContent = 'OK'; gDist.className = 'g-dist g-good'; }
  }
  if (gLight) {
    if (q.light === 'dark') { gLight.textContent = 'LOW'; gLight.className = 'g-light g-bad'; }
    else if (q.light === 'bright') { gLight.textContent = 'BRIGHT'; gLight.className = 'g-light g-bad'; }
    else { gLight.textContent = 'OK'; gLight.className = 'g-light g-good'; }
  }
  if (gSteady) {
    if (!steady) { gSteady.textContent = 'SHAKY'; gSteady.className = 'g-steady g-bad'; }
    else { gSteady.textContent = 'STEADY'; gSteady.className = 'g-steady g-good'; }
  }

  if (hasLeaf && q.dist === 'far') speakHintOnce('Move closer to the leaf');
  else if (hasLeaf && q.dist === 'close') speakHintOnce('Back up a little');
  else if (q.light === 'dark') speakHintOnce('More light needed');
}

async function doCapture(trigger) {
  state.scanMode = 'capture';
  updateScanModeUI();
  playShutter();
  flashAnimation();

  const fullCanvas = document.createElement('canvas');
  fullCanvas.width = video.videoWidth;
  fullCanvas.height = video.videoHeight;
  fullCanvas.getContext('2d').drawImage(video, 0, 0);
  const jpegDataUrl = fullCanvas.toDataURL('image/jpeg', 0.92);

  sendWS({
    type: 'scan',
    data: jpegDataUrl,
    w: fullCanvas.width,
    h: fullCanvas.height,
    trigger: trigger,
    zoom: state.zoomCurrent,
    timestamp: new Date().toISOString(),
  });

  showAnalyzingOverlay();
  setTimeout(() => {
    if (state.scanMode === 'capture') {
      hideAnalyzingOverlay();
      if (trigger === 'auto-report') {
        enterFreeMode();
      } else {
        state.scanMode = 'aim';
        state.steadyMs = 0;
        updateScanModeUI();
        aimTick();
      }
    }
  }, 3000);
}

function flashAnimation() {
  const flash = $('captureFlash');
  if (!flash) return;
  flash.classList.add('fire');
  setTimeout(() => flash.classList.remove('fire'), 200);
}

function showAnalyzingOverlay() {
  const el = $('analyzingOverlay');
  if (el) el.classList.add('show');
}

function hideAnalyzingOverlay() {
  const el = $('analyzingOverlay');
  if (el) el.classList.remove('show');
}

const TREATMENTS = {
  bacterial_spot: 'Remove infected leaves. Apply copper-based bactericide. Avoid overhead watering. Rotate crops next season.',
  early_blight: 'Remove lower infected leaves. Apply chlorothalonil or mancozeb fungicide. Mulch around base to prevent soil splash.',
  late_blight: 'Remove and destroy infected plants immediately. Apply mefenoxam or chlorothalonil. Do not compost — late blight spores survive.',
  leaf_mold: 'Improve air circulation. Reduce humidity below 85%. Remove infected leaves. Apply chlorothalonil fungicide if severe.',
  mosaic_virus: 'No cure — remove and destroy infected plants. Control aphids (virus vectors). Wash tools between plants. Plant resistant varieties.',
  septoria: 'Remove infected lower leaves. Apply mancozeb or chlorothalonil. Stake plants for airflow. Avoid wetting foliage.',
  spider_mites: 'Spray undersides of leaves with strong water jet. Apply neem oil or insecticidal soap. Release predatory mites for biological control.',
  target_spot: 'Remove infected leaves. Improve spacing for airflow. Apply azoxystrobin or chlorothalonil fungicide. Rotate crops.',
  yellow_leaf_curl: 'No cure — remove infected plants. Control whitefly populations (yellow sticky traps, neem oil). Use resistant varieties.',
  healthy: 'Plant looks healthy. Continue regular watering and monitoring. Check weekly for early signs of disease.',
};

function showResultCard(msg) {
  const el = $('resultCard');
  if (!el) return;
  const img = $('resultImg');
  const label = $('resultLabel');
  const conf = $('resultConf');
  const summary = $('resultSummary');
  const sevSection = $('resultSeverity');
  const sevFill = $('sevBarFill');
  const sevLabel = $('sevLabel');
  const treatSection = $('resultTreatment');
  const treatBody = $('treatBody');
  const leavesEl = $('resultLeaves');

  if (img && msg.annotated_image) img.src = msg.annotated_image;
  else if (img) img.src = '';

  const cls = msg.label || msg.category || 'unknown';
  const category = msg.category || 'unknown';
  if (label) {
    label.textContent = cls.replace(/_/g, ' ').toUpperCase();
    label.className = 'result-label ' + category;
  }
  if (conf) conf.textContent = `${((msg.confidence || 0) * 100).toFixed(0)}% confidence · ${msg.n_leaves || 1} leaf${(msg.n_leaves || 1) > 1 ? 'es' : ''}`;

  const sev = msg.severity || 0;
  if (sevSection && category === 'disease' && sev > 0) {
    sevSection.style.display = '';
    if (sevFill) {
      sevFill.style.width = `${sev}%`;
      sevFill.style.background = sev > 50 ? 'var(--danger)' : sev > 25 ? 'var(--warn)' : 'var(--ok)';
    }
    if (sevLabel) sevLabel.textContent = `Severity: ${sev}%`;
  } else if (sevSection) {
    sevSection.style.display = 'none';
  }

  const treatment = TREATMENTS[cls] || TREATMENTS[category] || '';
  if (treatSection && treatment) {
    treatSection.style.display = '';
    if (treatBody) treatBody.textContent = treatment;
  } else if (treatSection) {
    treatSection.style.display = 'none';
  }

  if (leavesEl && msg.n_leaves > 1) {
    const classes = msg.classes || [cls];
    leavesEl.innerHTML = classes.map((c, i) => {
      const cat = c === 'healthy' ? 'healthy' : 'disease';
      return `<span class="leaf-chip ${cat}${i === 0 ? ' active' : ''}">${c.replace(/_/g, ' ')}</span>`;
    }).join('');
    leavesEl.style.display = '';
  } else if (leavesEl) {
    leavesEl.innerHTML = '';
    leavesEl.style.display = 'none';
  }

  if (summary) summary.textContent = msg.summary || '';

  el.classList.add('show');
  el.classList.remove('healthy', 'disease');
  el.classList.add(category);

  if (category === 'healthy') playConfirm();
  else if (category === 'disease') playBeep(440, 0.18, 0.18);

  setTimeout(() => {
    el.classList.remove('show');
    if (state.scanMode === 'capture') {
      if (state.autoReport) {
        enterFreeMode();
      } else {
        state.scanMode = 'aim';
        state.steadyMs = 0;
        updateScanModeUI();
        aimTick();
      }
    }
  }, 6000);
}

function showToast(text) {
  const el = $('toast');
  if (!el) return;
  el.textContent = text;
  el.classList.add('show');
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove('show'), 2500);
}

function startAutoReportCooldown() {
  state.autoReportCooldown = true;
  clearTimeout(state.autoReportTimer);
  state.autoReportTimer = setTimeout(() => {
    state.autoReportCooldown = false;
  }, 5000);
}

// --- Frame streaming to dashboard ------------------------------------------
function startFrameStream() {
  if (state.frameStreamTimer) return;
  const compressCanvas = document.createElement('canvas');
  compressCanvas.width = 480;
  compressCanvas.height = Math.round(480 * (canvas.height / canvas.width));
  const cctx = compressCanvas.getContext('2d');

  state.frameStreamTimer = setInterval(() => {
    if (!video.videoWidth) return;
    cctx.drawImage(video, 0, 0, compressCanvas.width, compressCanvas.height);
    const dataUrl = compressCanvas.toDataURL('image/jpeg', FRAME_STREAM_QUALITY);
    sendWS({ type: 'frame', data: dataUrl, w: compressCanvas.width, h: compressCanvas.height });
  }, FRAME_STREAM_INTERVAL_MS);
}
function stopFrameStream() {
  if (state.frameStreamTimer) {
    clearInterval(state.frameStreamTimer);
    state.frameStreamTimer = null;
  }
}

// --- WebSocket --------------------------------------------------------------
function connectWS() {
  try {
    state.ws = new WebSocket(BACKEND_WS);
  } catch {
    setConnStatus('error', 'Bad URL');
    return;
  }
  state.ws.addEventListener('open', () => {
    state.wsRetries = 0;
    setConnStatus('connected', 'Linked');
    startFrameStream();
  });
  state.ws.addEventListener('close', () => {
    setConnStatus('error', 'Reconnecting…');
    stopFrameStream();
    state.wsRetries++;
    setTimeout(connectWS, Math.min(1000 * 2 ** state.wsRetries, 15000));
  });
  state.ws.addEventListener('error', () => setConnStatus('error', 'No backend'));
  state.ws.addEventListener('message', (ev) => {
    try { handleBackendMessage(JSON.parse(ev.data)); }
    catch (e) { console.warn('bad ws msg', e); }
  });
}

function setConnStatus(cls, text) {
  connStatus.className = 'conn ' + cls;
  connText.textContent = text;
}
function sendWS(obj) {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify(obj));
  }
}

function handleBackendMessage(msg) {
  switch (msg.type) {
    case 'command':
      handleCommand(msg.command);
      break;
    case 'detection_result':
      handleDetectionResult(msg);
      break;
    case 'scan_result':
      hideAnalyzingOverlay();
      showResultCard(msg);
      if (msg.report_id) showToast('Report #' + msg.report_id + ' saved');
      break;
    case 'speak':
      speak(msg.text || '');
      break;
    case 'play_sound':
      handlePlaySound(msg.sound);
      break;
  }
}

// --- Detection results from dashboard (via backend) -------------------------
function handleDetectionResult(msg) {
  const category = msg.category || (msg.label === 'healthy' ? 'healthy' : 'disease');
  const confidence = msg.confidence || 0;
  const label = msg.label || category;

  state.lastResult = { category, label, confidence, timestamp: Date.now() };

  if (category === 'uncertain') {
    state.phoneDetections = null;
    setBorderColor('#7a8c78');
    return;
  }

  // Store detection boxes for canvas overlay
  if (msg.detections && msg.detections.length > 0) {
    state.phoneDetections = msg.detections;
    state.phoneDetFrameW = msg.frameW || 480;
    state.phoneDetFrameH = msg.frameH || 360;
  } else {
    state.phoneDetections = null;
  }

  if (category === 'healthy' && confidence >= 0.6) {
    setBorderColor('#4ade80');
  } else if (category === 'disease' && confidence >= 0.6) {
    setBorderColor('#ff5a5f');
  }

  bumpCount(category);
  showDetectionLabel(category, label, confidence);

  if (category === 'pest') {
    playBarkAlert();
  } else if (category === 'disease') {
    playBeep(440, 0.18, 0.18);
  }

  if (state.autoReport
      && state.scanMode === 'free'
      && !state.autoReportCooldown
      && category !== 'uncertain'
      && confidence >= 0.70
      && msg.detections && msg.detections.length > 0) {
    doCapture('auto-report');
    startAutoReportCooldown();
  }
}

function handlePlaySound(sound) {
  switch (sound) {
    case 'bark': playBark(); break;
    case 'beep': playBeep(440, 0.18, 0.18); break;
    case 'confirm': playConfirm(); break;
    case 'scan': playScan(); break;
  }
}

// --- Commands ---------------------------------------------------------------
function handleCommand(cmd) {
  console.log('[command]', cmd);
  switch (cmd) {
    case 'patrol_start': onStartPatrol(); break;
    case 'stop':         onStop(); break;
    case 'scan_plant':   onScanPlant(); break;
    case 'return':       onReturn(); break;
  }
}

function onStartPatrol() {
  if (state.mode === 'patrol') return;
  state.mode = 'patrol';
  patrolBtn.textContent = '⏸ Stop Patrol';
  patrolBtn.classList.remove('primary');
  patrolBtn.classList.add('danger');
  showBanner('Patrol started', 2000);
  speak("Starting patrol now.");
  playConfirm();
  startWalkSound();
}

function onStop() {
  state.mode = 'idle';
  patrolBtn.textContent = '▶ Start Patrol';
  patrolBtn.classList.add('primary');
  patrolBtn.classList.remove('danger');
  showBanner('Stopped', 1500);
  speak("Stopped.");
  stopWalkSound();
  setBorderColor('#7a8c78');
}

function onScanPlant() {
  state.plantId++;
  showBanner(`Scanning plant ${state.plantId}`, 2000);
  speak("Scanning this plant.");
  playScan();
}

function onReturn() {
  showBanner('Returning to dashboard', 2000);
  speak("Coming back.");
}

function startWalkSound() {
  if (state.walkTimer) return;
  state.walkTimer = setInterval(() => {
    if (state.mode === 'patrol') playFootstep();
  }, 350);
}

function stopWalkSound() {
  if (state.walkTimer) { clearInterval(state.walkTimer); state.walkTimer = null; }
}

// --- Voice -----------------------------------------------------------------
function toggleListen() {
  if (state.isListening) {
    stopListening();
    state.isListening = false;
    listenBtn.textContent = '🎤 Listen';
    return;
  }
  state.isListening = true;
  listenBtn.textContent = '🎤 …';
  startListening({
    onResult: (transcript) => {
      console.log('[heard]', transcript);
      showBanner(`Heard: "${transcript}"`, 2500);
      const t = transcript.toLowerCase();
      if (t.includes('patrol') || t.includes('start') || t.includes('scan')) onStartPatrol();
      else if (t.includes('stop') || t.includes('halt')) onStop();
      else if (t.includes('aggie')) speak("Yes, I'm here.");
    },
    onError: (e) => {
      console.warn('voice error', e);
      showBanner('Voice error', 2000);
    },
    onEnd: () => {
      state.isListening = false;
      listenBtn.textContent = '🎤 Listen';
    },
  });
}

// --- Buttons ----------------------------------------------------------------
patrolBtn.addEventListener('click', () => {
  if (state.mode === 'patrol') onStop(); else onStartPatrol();
});
scanBtn.addEventListener('click', onScanPlant);
muteBtn.addEventListener('click', () => {
  setMuted(!isMuted());
  muteBtn.textContent = isMuted() ? '🔇 Muted' : '🔊 Sound';
});
listenBtn.addEventListener('click', toggleListen);

const resultCard = $('resultCard');
if (resultCard) resultCard.addEventListener('click', () => {
  resultCard.classList.remove('show');
  if (state.scanMode === 'capture') {
    state.scanMode = 'aim';
    state.steadyMs = 0;
    updateScanModeUI();
    aimTick();
  }
});

// --- Boot ------------------------------------------------------------------
startBtn.addEventListener('click', async () => {
  startBtn.disabled = true;
  startBtn.textContent = 'Starting…';
  const ok = await startCamera();
  if (!ok) {
    startBtn.disabled = false;
    startBtn.textContent = '▶ Try Again';
    return;
  }

  // Wire zoom preset buttons
  for (const [id, val] of [['zoom05', 0.5], ['zoom1', 1], ['zoom2', 2], ['zoom3', 3]]) {
    const el = document.getElementById(id);
    if (el) el.addEventListener('click', () => {
      applyZoom(val);
      const slider = document.getElementById('zoomSlider');
      if (slider) slider.value = state.zoomCurrent;
    });
  }
  const slider = document.getElementById('zoomSlider');
  if (slider) slider.addEventListener('input', (e) => applyZoom(parseFloat(e.target.value)));

  // Wire lens buttons
  for (const lens of ['ultra', 'wide', 'tele']) {
    const el = document.getElementById('lens-' + lens);
    if (el) el.addEventListener('click', () => switchLens(lens));
  }

  // Request motion permission (iOS requires user gesture context)
  const motionOk = await requestMotionPermission();
  if (motionOk) initMotionListener();
  else console.warn('[motion] permission denied — aim auto-capture disabled');

  // Wire scan mode buttons
  const aimBtn = $('aimBtn');
  const freeBtn = $('freeBtn');
  const captureBtn = $('captureBtn');
  if (aimBtn) aimBtn.addEventListener('click', () => {
    if (state.scanMode === 'aim') enterFreeMode();
    else enterAimMode();
  });
  if (freeBtn) freeBtn.addEventListener('click', () => enterFreeMode());
  if (captureBtn) captureBtn.addEventListener('click', () => doCapture('manual'));

  const autoReportBtn = $('autoReportBtn');
  if (autoReportBtn) autoReportBtn.addEventListener('click', () => {
    state.autoReport = !state.autoReport;
    autoReportBtn.classList.toggle('active-mode', state.autoReport);
    autoReportBtn.textContent = state.autoReport ? '📋 Auto ON' : '📋 Auto-Report';
    showBanner(state.autoReport ? 'Auto-report enabled' : 'Auto-report disabled', 1500);
  });

  updateScanModeUI();

  connectWS();
  startScreen.classList.add('hidden');
  setTimeout(() => { startScreen.style.display = 'none'; }, 500);
  setTimeout(() => speak("Hi, I'm Aggie. Ready to patrol."), 600);
});

if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('sw.js').catch(e => console.warn('sw failed', e));
  });
}

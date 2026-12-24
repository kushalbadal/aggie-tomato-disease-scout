// Audio synthesis for Aggie - real bark, beeps, scan sounds
// All generated procedurally with Web Audio API. No audio files needed.

let audioCtx = null;
let muted = false;

function ensureCtx() {
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  if (audioCtx.state === 'suspended') {
    audioCtx.resume();
  }
  return audioCtx;
}

export function setMuted(m) { muted = !!m; }
export function isMuted() { return muted; }

/**
 * Realistic dog bark - pitch glide + harmonics + noise transient.
 * Tuned to sound like a small-medium dog.
 */
export function playBark() {
  if (muted) return;
  const ctx = ensureCtx();
  const sr = ctx.sampleRate;
  const duration = 0.35;
  const bufferSize = Math.floor(sr * duration);
  const buffer = ctx.createBuffer(1, bufferSize, sr);
  const data = buffer.getChannelData(0);

  for (let i = 0; i < bufferSize; i++) {
    const t = i / sr;
    const attack = Math.min(t / 0.008, 1);
    const decay = Math.exp(-Math.max(0, t - 0.008) * 8);
    const env = attack * decay;

    const f0 = 380 - Math.min(t * 350, 180);  // 380Hz → 200Hz glide
    const phase = 2 * Math.PI * f0 * t;
    const voice = Math.sin(phase) * 0.5
                + Math.sin(phase * 2) * 0.35
                + Math.sin(phase * 3) * 0.2
                + Math.sin(phase * 4) * 0.12;

    const formant = Math.sin(2 * Math.PI * 850 * t) * 0.15 * Math.exp(-t * 20);
    const noiseBurst = (Math.random() * 2 - 1) * 0.7 * Math.exp(-t * 60);
    const wobble = 1 + Math.sin(t * 2 * Math.PI * 45) * 0.15;

    data[i] = (voice * wobble + formant + noiseBurst) * env * 0.7;
  }

  const src = ctx.createBufferSource();
  src.buffer = buffer;
  const filter = ctx.createBiquadFilter();
  filter.type = 'lowpass';
  filter.frequency.value = 2800;
  filter.Q.value = 2;
  const gain = ctx.createGain();
  gain.gain.value = 0.85;
  src.connect(filter).connect(gain).connect(ctx.destination);
  src.start();
}

/**
 * Two quick barks (pest alert pattern).
 */
export function playBarkAlert() {
  playBark();
  setTimeout(playBark, 450);
}

/**
 * Generic beep - configurable frequency/duration.
 */
export function playBeep(freq = 800, duration = 0.15, volume = 0.2) {
  if (muted) return;
  const ctx = ensureCtx();
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.frequency.value = freq;
  osc.type = 'sine';
  gain.gain.setValueAtTime(0, ctx.currentTime);
  gain.gain.linearRampToValueAtTime(volume, ctx.currentTime + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + duration);
  osc.connect(gain).connect(ctx.destination);
  osc.start();
  osc.stop(ctx.currentTime + duration);
}

/**
 * Two-note rising chime - "command acknowledged".
 */
export function playConfirm() {
  if (muted) return;
  playBeep(880, 0.1, 0.18);
  setTimeout(() => playBeep(1320, 0.15, 0.18), 100);
}

/**
 * Scanning sound - sweeping tone that suggests active sensing.
 */
export function playScan() {
  if (muted) return;
  const ctx = ensureCtx();
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  const t = ctx.currentTime;
  osc.frequency.setValueAtTime(400, t);
  osc.frequency.linearRampToValueAtTime(1200, t + 0.5);
  osc.frequency.linearRampToValueAtTime(400, t + 1.0);
  osc.type = 'sine';
  gain.gain.setValueAtTime(0, t);
  gain.gain.linearRampToValueAtTime(0.08, t + 0.1);
  gain.gain.linearRampToValueAtTime(0.08, t + 0.9);
  gain.gain.exponentialRampToValueAtTime(0.001, t + 1.0);
  osc.connect(gain).connect(ctx.destination);
  osc.start();
  osc.stop(t + 1.0);
}

/**
 * Camera shutter click — short noise burst with bandpass filter.
 */
export function playShutter() {
  if (muted) return;
  const ctx = ensureCtx();
  const buffer = ctx.createBuffer(1, ctx.sampleRate * 0.08, ctx.sampleRate);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < data.length; i++) {
    const t = i / ctx.sampleRate;
    data[i] = (Math.random() * 2 - 1) * Math.exp(-t * 80) * 0.9;
  }
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  const filter = ctx.createBiquadFilter();
  filter.type = 'bandpass';
  filter.frequency.value = 3500;
  filter.Q.value = 2;
  const gain = ctx.createGain();
  gain.gain.value = 0.6;
  src.connect(filter).connect(gain).connect(ctx.destination);
  src.start();
}

/**
 * Soft footstep tap (fires per leg cycle when robot is "walking").
 */
export function playFootstep() {
  if (muted) return;
  const ctx = ensureCtx();
  const buffer = ctx.createBuffer(1, ctx.sampleRate * 0.08, ctx.sampleRate);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < data.length; i++) {
    const t = i / ctx.sampleRate;
    const env = Math.exp(-t * 40);
    data[i] = (Math.random() * 2 - 1) * env * 0.3;
  }
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  const gain = ctx.createGain();
  gain.gain.value = 0.15;
  src.connect(gain).connect(ctx.destination);
  src.start();
}

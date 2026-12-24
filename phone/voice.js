// Voice — wraps the browser's SpeechRecognition and SpeechSynthesis APIs.
// Speech-to-text on mobile browsers can be flaky (especially iOS Safari).
// This wrapper handles the inconsistencies and exposes a clean API.

let recognition = null;
let synthVoice = null;

// --- Speech Synthesis (Aggie talks) -------------------------------------
function pickVoice() {
  const voices = speechSynthesis.getVoices();
  // Prefer a friendly female English voice
  const preferred = [
    'Samantha',          // macOS / iOS default female
    'Karen',             // AU female
    'Tessa',             // ZA female
    'Microsoft Zira',    // Windows female
    'Google US English', // Android
  ];
  for (const name of preferred) {
    const v = voices.find(v => v.name.includes(name));
    if (v) return v;
  }
  // Fall back to any English voice
  return voices.find(v => v.lang.startsWith('en')) || voices[0] || null;
}

// Voices may load async on some browsers
if ('speechSynthesis' in window) {
  speechSynthesis.onvoiceschanged = () => {
    synthVoice = pickVoice();
  };
  synthVoice = pickVoice();
}

export function speak(text, opts = {}) {
  if (!('speechSynthesis' in window)) return;
  speechSynthesis.cancel();  // interrupt anything in progress
  const u = new SpeechSynthesisUtterance(text);
  if (synthVoice) u.voice = synthVoice;
  u.rate = opts.rate ?? 1.05;
  u.pitch = opts.pitch ?? 1.15;   // slightly raised pitch = friendly assistant
  u.volume = opts.volume ?? 1;
  speechSynthesis.speak(u);
}

export function stopSpeaking() {
  if ('speechSynthesis' in window) speechSynthesis.cancel();
}

// --- Speech Recognition (Aggie listens) ---------------------------------
export function startListening({ onResult, onError, onEnd } = {}) {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) {
    onError?.(new Error('SpeechRecognition not supported in this browser'));
    return null;
  }
  if (recognition) recognition.stop();

  recognition = new SR();
  recognition.continuous = false;       // stop after one utterance
  recognition.interimResults = false;   // we only want final result
  recognition.lang = 'en-US';
  recognition.maxAlternatives = 1;

  recognition.onresult = (event) => {
    const transcript = event.results[0][0].transcript.trim();
    onResult?.(transcript);
  };
  recognition.onerror = (event) => onError?.(event.error);
  recognition.onend = () => onEnd?.();

  recognition.start();
  return recognition;
}

export function stopListening() {
  if (recognition) {
    recognition.stop();
    recognition = null;
  }
}

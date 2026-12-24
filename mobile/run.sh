#!/usr/bin/env bash
# ============================================================================
#  Aggie Mobile — Plant Doctor launcher
# ----------------------------------------------------------------------------
#  Starts the mobile diagnosis server and opens an ngrok tunnel so a farmer
#  can use it from a phone, anywhere (field / different network).
#
#  Usage:
#     bash run.sh            # GPU if available, else CPU
#     bash run.sh --cpu      # force CPU (matches a phone-only laptop)
#     bash run.sh --local    # no ngrok, just http://localhost:8010/
#
#  Needs: the project's .venv (../.venv) with the inference deps already
#  installed, and (for a public link) the `ngrok` binary + an authtoken.
# ============================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

PORT="${AGGIE_MOBILE_PORT:-8010}"
VENV="$HERE/../.venv"
# Reserved (permanent) ngrok domain — the public URL never changes between
# launches, so the laptop's AGGIE_REMOTE_DIAGNOSIS_URL can be set once.
# Override with AGGIE_NGROK_DOMAIN=... (empty = let ngrok pick).
NGROK_DOMAIN="${AGGIE_NGROK_DOMAIN-flashback-bartender-wiring.ngrok-free.dev}"
FORCE_CPU=0; USE_NGROK=1
for a in "$@"; do case "$a" in
  --cpu) FORCE_CPU=1 ;;
  --local) USE_NGROK=0 ;;
  *) echo "unknown arg: $a" ;;
esac; done

echo ""
echo "============================================================"
echo "  Aggie Mobile · Plant Doctor"
echo "============================================================"

# ---- python / venv ----
if [ -x "$VENV/bin/python" ]; then
  PY="$VENV/bin/python"
  echo "  venv: $VENV"
else
  echo "  NOTE: project venv not found at $VENV"
  echo "        Falling back to system python3 — install deps first if this fails:"
  echo "        (from repo root)  bash aggie-demo/run.sh --no-run   # or your setup"
  PY="$(command -v python3)"
fi

# GPU vs CPU
if [ "$FORCE_CPU" -eq 1 ] || ! (command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1); then
  export CUDA_VISIBLE_DEVICES=""
  echo "  compute: CPU"
else
  echo "  compute: GPU (NVIDIA detected)"
fi

PIDS=()
cleanup(){ echo ""; echo "  stopping…"; for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null; done; exit 0; }
trap cleanup INT TERM

# ---- start the mobile server ----
echo ""
echo "  starting diagnosis server on :$PORT …"
AGGIE_MOBILE_PORT="$PORT" nohup "$PY" -m uvicorn server:app --host 0.0.0.0 --port "$PORT" \
  > /tmp/aggie-mobile.log 2>&1 &
PIDS+=($!)

# wait until healthy
for i in $(seq 1 60); do
  curl -s -m2 "http://localhost:$PORT/api/health" >/dev/null 2>&1 && break
  kill -0 "${PIDS[0]}" 2>/dev/null || { echo "  server died — see /tmp/aggie-mobile.log"; tail -20 /tmp/aggie-mobile.log; exit 1; }
  sleep 1
done
echo "  ✓ server ready"

LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"; [ -z "${LAN_IP:-}" ] && LAN_IP="YOUR-IP"

# ---- ngrok tunnel ----
PUBLIC=""
if [ "$USE_NGROK" -eq 1 ]; then
  if command -v ngrok >/dev/null 2>&1; then
    if [ -n "$NGROK_DOMAIN" ]; then
      echo "  opening ngrok tunnel on reserved domain $NGROK_DOMAIN …"
      nohup ngrok http "$PORT" --url="https://$NGROK_DOMAIN" --log=stdout > /tmp/aggie-ngrok.log 2>&1 &
    else
      echo "  opening ngrok tunnel …"
      nohup ngrok http "$PORT" --log=stdout > /tmp/aggie-ngrok.log 2>&1 &
    fi
    PIDS+=($!)
    for i in $(seq 1 25); do
      PUBLIC="$(curl -s -m2 http://127.0.0.1:4040/api/tunnels 2>/dev/null \
                | "$PY" -c 'import sys,json;
d=json.load(sys.stdin); ts=[t["public_url"] for t in d.get("tunnels",[]) if t["public_url"].startswith("https")];
print(ts[0] if ts else "")' 2>/dev/null)"
      [ -n "$PUBLIC" ] && break
      sleep 1
    done
    [ -z "$PUBLIC" ] && echo "  (ngrok not ready — check /tmp/aggie-ngrok.log; is your authtoken set?)"
  else
    echo "  ngrok not installed — skipping public tunnel."
    echo "  install:  https://ngrok.com/download   then  ngrok config add-authtoken <token>"
  fi

  # ---- Cloudflare tunnel (works on networks that BLOCK ngrok, e.g. campus/corp) ----
  CFBIN="$(command -v cloudflared || echo "$HOME/.local/bin/cloudflared")"
  if [ -x "$CFBIN" ]; then
    echo "  opening Cloudflare tunnel (works where ngrok is blocked) …"
    nohup "$CFBIN" tunnel --url "http://localhost:$PORT" --no-autoupdate > /tmp/cloudflared.log 2>&1 &
    PIDS+=($!)
    for i in $(seq 1 30); do
      CF="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /tmp/cloudflared.log 2>/dev/null | head -1)"
      [ -n "$CF" ] && break; sleep 1
    done
    [ -z "$CF" ] && echo "  (Cloudflare tunnel not ready — check /tmp/cloudflared.log)"
  else
    echo "  cloudflared not installed — skipping Cloudflare tunnel."
    echo "  install:  curl -fsSL -o ~/.local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x ~/.local/bin/cloudflared"
  fi
fi

echo ""
echo "============================================================"
echo "  📱  OPEN ON YOUR PHONE"
echo "============================================================"
[ -n "${CF:-}" ]     && echo "   Anywhere (Cloudflare, best): $CF/     ← use this if a network blocks ngrok"
[ -n "$PUBLIC" ]     && echo "   Anywhere (ngrok):   $PUBLIC"
echo "   Same Wi-Fi (LAN):   http://$LAN_IP:$PORT/"
echo "   This machine:       http://localhost:$PORT/"
echo ""
echo "   Tip: open the link on the phone, tap 'Take photo', pick"
echo "        'Whole plant' or 'Single leaf', then Diagnose."
echo ""
echo "   Ctrl-C to stop."
echo "============================================================"

# keep running until Ctrl-C
wait

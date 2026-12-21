#!/usr/bin/env bash
# Starts the hardened FastAPI Sidecar (Article Q&A + Sodor-Yar v2 VLM) AND exposes it
# over HTTPS via Cloudflare Quick Tunnel so ANYONE visiting your GitHub Pages website
# can upload images to Sodor-Yar and ask questions about the articles using this laptop's GPU.
#
# Usage:
#   ./scripts/start_public_tunnel.sh
#   ./scripts/start_public_tunnel.sh --demo-key "choose-a-code" --rate-limit 8 --port 8000
#   ./scripts/start_public_tunnel.sh --demo-key ""   # open link (no passcode)
#
# Press Ctrl+C to cleanly shut down both the tunnel and the local FastAPI server.
set -euo pipefail

DEMO_KEY=""
RATE_LIMIT=6
PORT=8000
GITHUB_PAGES_URL="https://shahriyarmoqimi.github.io/Agentic-Insurance-Assistant/"
UPDATE_CONFIG=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demo-key) DEMO_KEY="${2:-}"; shift 2 ;;
    --rate-limit) RATE_LIMIT="${2:-6}"; shift 2 ;;
    --port) PORT="${2:-8000}"; shift 2 ;;
    --pages-url) GITHUB_PAGES_URL="${2:-$GITHUB_PAGES_URL}"; shift 2 ;;
    --update-config) UPDATE_CONFIG=true; shift ;;
    -h|--help)
      echo "Usage: $0 [--demo-key CODE] [--rate-limit N] [--port PORT] [--pages-url URL] [--update-config]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_PY="$REPO_ROOT/.venv/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Error: Python .venv not found at $VENV_PY" >&2
  exit 1
fi

CF_BIN="$(command -v cloudflared || true)"
if [[ -z "$CF_BIN" && -x "$HOME/.local/bin/cloudflared" ]]; then
  CF_BIN="$HOME/.local/bin/cloudflared"
fi
if [[ -z "$CF_BIN" ]]; then
  echo "Error: 'cloudflared' not found." >&2
  echo "Install it cleanly on Linux (amd64) with:" >&2
  echo "  mkdir -p ~/.local/bin && curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o ~/.local/bin/cloudflared && chmod +x ~/.local/bin/cloudflared" >&2
  echo "Or use 'scripts/start_local_sidecar.sh' for local-only mode on http://127.0.0.1:$PORT." >&2
  exit 1
fi

export OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"
export DEMO_ACCESS_KEY="$DEMO_KEY"
export LLM_RATE_LIMIT_PER_MIN="$RATE_LIMIT"
export LLM_MAX_CONCURRENT="1"
export ALLOW_PUBLIC_MEMORY_REVIEW="false"

TMP_DIR="$(mktemp -d)"
CF_LOG="$TMP_DIR/cloudflared.log"
API_PID=""
CF_PID=""

cleanup() {
  echo ""
  echo "Stopping Cloudflare tunnel and local sidecar..."
  [[ -n "$CF_PID" ]] && kill "$CF_PID" 2>/dev/null || true
  [[ -n "$API_PID" ]] && kill "$API_PID" 2>/dev/null || true
  rm -rf "$TMP_DIR"
  echo "Stopped cleanly. Remote visitors will automatically fall back to browser-native mode."
}
trap cleanup EXIT INT TERM

cd "$REPO_ROOT"
echo "[1/3] Starting hardened FastAPI Sidecar on http://127.0.0.1:$PORT..."
"$VENV_PY" -m uvicorn bimeh_ai.api.main:app --host 127.0.0.1 --port "$PORT" &
API_PID=$!

READY=false
for _ in $(seq 1 40); do
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "Error: FastAPI sidecar exited early." >&2
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/api/v1/health" >/dev/null 2>&1; then
    READY=true
    break
  fi
  sleep 0.5
done
if [[ "$READY" != "true" ]]; then
  echo "Error: FastAPI sidecar did not become healthy on port $PORT." >&2
  exit 1
fi

HEALTH_SUMMARY="$(curl -fsS "http://127.0.0.1:$PORT/api/v1/health" | "$VENV_PY" -c "import sys,json; h=json.load(sys.stdin); print(f\"chat={h.get('default_model')} | vision={h.get('vision_model')} (ready={h.get('vision_available')}) | ollama={h.get('ollama_connected')} | auth={h.get('auth_required')}\")")"
echo "  Sidecar OK | $HEALTH_SUMMARY"

echo "[2/3] Opening Cloudflare HTTPS Quick Tunnel..."
"$CF_BIN" tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" >"$CF_LOG" 2>&1 &
CF_PID=$!

TUNNEL_URL=""
for _ in $(seq 1 50); do
  if ! kill -0 "$CF_PID" 2>/dev/null; then
    echo "Error: cloudflared exited early. Log:" >&2
    cat "$CF_LOG" >&2
    exit 1
  fi
  TUNNEL_URL="$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$CF_LOG" | head -n 1 || true)"
  if [[ -n "$TUNNEL_URL" ]]; then
    break
  fi
  sleep 0.5
done

if [[ -z "$TUNNEL_URL" ]]; then
  echo "Error: Could not detect trycloudflare.com URL. Log:" >&2
  cat "$CF_LOG" >&2
  exit 1
fi

SHARE_URL="$("$VENV_PY" - "$GITHUB_PAGES_URL" "$TUNNEL_URL" "$DEMO_KEY" <<'PY'
import sys, urllib.parse
pages, api, key = sys.argv[1], sys.argv[2], sys.argv[3]
qs = f"api={urllib.parse.quote(api, safe='')}"
if key:
    qs += f"&key={urllib.parse.quote(key, safe='')}"
sep = "&" if "?" in pages else "?"
print(f"{pages}{sep}{qs}")
PY
)"

if [[ "$UPDATE_CONFIG" == "true" ]]; then
  "$VENV_PY" - "$REPO_ROOT" "$TUNNEL_URL" "$DEMO_KEY" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
url, key = sys.argv[2], sys.argv[3]
cfg = {"public_api_url": url, "require_key": bool(key)}
for rel in ("frontend/public/runtime_config.json", "docs/runtime_config.json"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
PY
  echo "  Updated docs/runtime_config.json & frontend/public/runtime_config.json"
fi

echo ""
echo "=================================================================="
echo " LIVE LAPTOP GPU TUNNEL READY (Shareable on Phone & Desktop)"
echo "=================================================================="
echo " Tunnel API : $TUNNEL_URL"
echo " Share Link : $SHARE_URL"
echo " Rate Limit : $RATE_LIMIT GPU req/min/IP | Max Concurrent: 1"
echo " Auth Mode  : $( [[ -n "$DEMO_KEY" ]] && echo 'Passcode required (X-Demo-Key)' || echo 'Open link (no passcode)' )"
echo " Keep this laptop awake and plugged in while visitors use the GPU."
echo " Press Ctrl+C to stop both the tunnel and local API cleanly."
echo "=================================================================="

while kill -0 "$API_PID" 2>/dev/null && kill -0 "$CF_PID" 2>/dev/null; do
  sleep 2
done

#!/usr/bin/env bash
# Starts the unified FastAPI Sidecar (Article Q&A + GEO Auditor + Sodor-Yar v2 VLM)
# connected to this laptop's local Ollama GPU server (e.g. RTX 5060 8 GB VRAM).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_PY="$REPO_ROOT/.venv/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Error: Python .venv not found at $VENV_PY" >&2
  echo "Run: python3.12 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu && .venv/bin/pip install -e '.[dev]'" >&2
  exit 1
fi

HOST="${API_HOST:-127.0.0.1}"
PORT="${API_PORT:-8000}"
export OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"

echo "=== Bimeh Sovereign AI + Sodor-Yar v2 Local Sidecar ==="
echo "API URL     : http://$HOST:$PORT"
echo "OpenAPI Docs: http://$HOST:$PORT/docs"
echo "Health      : http://$HOST:$PORT/api/v1/health"
echo "Ollama Host : $OLLAMA_HOST"
echo ""

cd "$REPO_ROOT"
exec "$VENV_PY" -m uvicorn bimeh_ai.api.main:app --host "$HOST" --port "$PORT"

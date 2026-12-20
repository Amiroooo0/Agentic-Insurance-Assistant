# Starts the local Sovereign FastAPI + LangGraph Sidecar on http://127.0.0.1:8000
# Connect to it directly from the GitHub Pages UI using the "اتصال سرور بومی" button!

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    throw "Python .venv not found at $VenvPython. Run pip install -e .[dev] first."
}

$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"

Write-Host "Starting Bimeh.com Sovereign Sidecar on http://127.0.0.1:8000 (docs: /docs)..." -ForegroundColor Cyan
& $VenvPython -m uvicorn bimeh_ai.api.main:app --host 127.0.0.1 --port 8000

# Sovereign Local RTX 4050 (6 GB VRAM) Ollama Setup & Optimization
# Maximizes throughput & context window inside 6141 MiB VRAM with zero model swapping.

$ErrorActionPreference = "Stop"

# Enable Flash Attention & 8-bit KV cache quantization for comfortable num_ctx=8192 inside 6GB VRAM
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
# Allow GitHub Pages (https://amiroooo0.github.io) and Vite dev server to connect directly to local GPU sidecar
[Environment]::SetEnvironmentVariable("OLLAMA_ORIGINS", "https://amiroooo0.github.io,http://localhost:5173,http://127.0.0.1:5173", "User")

$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"
$env:OLLAMA_ORIGINS = "https://amiroooo0.github.io,http://localhost:5173,http://127.0.0.1:5173"

Write-Host "Pulling primary multimodal sovereign model (qwen3.5:4b, ~3.4 GB)..." -ForegroundColor Cyan
ollama pull qwen3.5:4b

Write-Host "Pulling benchmark challenger model (gemma3:4b-it-qat, ~3.4 GB)..." -ForegroundColor Cyan
ollama pull gemma3:4b-it-qat

Write-Host "Warming up qwen3.5:4b in VRAM..." -ForegroundColor Green
ollama run qwen3.5:4b "سلام" --nowordwrap | Out-Null

Write-Host "Done! Run scripts/start_local_sidecar.ps1 to expose http://127.0.0.1:8000 to GitHub Pages." -ForegroundColor Green

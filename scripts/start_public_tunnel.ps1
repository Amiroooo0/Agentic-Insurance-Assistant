# Starts the hardened FastAPI + RTX 4050 Ollama sidecar AND exposes it over HTTPS
# via Cloudflare Quick Tunnel so ANY phone or laptop can test live GPU inference
# directly inside the GitHub Pages Studio.
#
# Usage:
#   .\scripts\start_public_tunnel.ps1
#   .\scripts\start_public_tunnel.ps1 -DemoKey "bimeh2026" -RateLimitPerMin 6
#
# Press Ctrl+C to cleanly shut down both the tunnel and the local FastAPI server.

param(
    [string]$DemoKey = "bimeh2026",
    [int]$RateLimitPerMin = 6,
    [int]$Port = 8000,
    [string]$GitHubPagesUrl = "https://shahriyarmoqimi.github.io/Agentic-Insurance-Assistant/"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    throw "Python .venv not found at $VenvPython. Run pip install -e .[dev] first."
}

$cfCmd = Get-Command cloudflared -ErrorAction SilentlyContinue
$cfExe = if ($cfCmd) { $cfCmd.Source } else { $null }
if (-not $cfExe) {
    $fallbackPaths = @(
        "C:\Program Files (x86)\cloudflared\cloudflared.exe",
        "C:\Program Files\cloudflared\cloudflared.exe",
        (Join-Path $env:LOCALAPPDATA "cloudflared\cloudflared.exe")
    )
    foreach ($p in $fallbackPaths) {
        if (Test-Path $p) { $cfExe = $p; break }
    }
}
if (-not $cfExe) {
    throw "cloudflared not found. Install it with: winget install --source winget Cloudflare.cloudflared"
}

$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"
$env:DEMO_ACCESS_KEY = $DemoKey
$env:LLM_RATE_LIMIT_PER_MIN = "$RateLimitPerMin"
$env:LLM_MAX_CONCURRENT = "1"
$env:ALLOW_PUBLIC_MEMORY_REVIEW = "false"

$tmpDir = Join-Path $env:TEMP ("nhb_cf_tunnel_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
$cfOut = Join-Path $tmpDir "cf_out.log"
$cfErr = Join-Path $tmpDir "cf_err.log"

$apiProc = $null
$cfProc = $null

try {
    Write-Host "[1/3] Starting hardened FastAPI Sidecar on http://127.0.0.1:$Port..." -ForegroundColor Cyan
    $apiProc = Start-Process -FilePath $VenvPython `
        -ArgumentList @("-m", "uvicorn", "bimeh_ai.api.main:app", "--host", "127.0.0.1", "--port", "$Port") `
        -WorkingDirectory $RepoRoot -PassThru -NoNewWindow

    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/v1/health" -TimeoutSec 2
            if ($h.status -eq "ok") {
                $ready = $true
                Write-Host "  Sidecar OK | model=$($h.default_model) | ollama=$($h.ollama_connected) | auth=$($h.auth_required)" -ForegroundColor Green
                break
            }
        } catch {}
    }
    if (-not $ready) {
        throw "FastAPI sidecar did not become healthy on port $Port."
    }

    Write-Host "[2/3] Opening Cloudflare HTTPS Quick Tunnel..." -ForegroundColor Cyan
    $cfProc = Start-Process -FilePath $cfExe `
        -ArgumentList @("tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Port") `
        -RedirectStandardOutput $cfOut -RedirectStandardError $cfErr `
        -PassThru -NoNewWindow

    $tunnelUrl = $null
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 500
        if ($cfProc.HasExited) {
            throw "cloudflared exited early with code $($cfProc.ExitCode). Check $cfErr"
        }
        $logText = ""
        if (Test-Path $cfErr) { $logText += Get-Content $cfErr -Raw -ErrorAction SilentlyContinue }
        if (Test-Path $cfOut) { $logText += Get-Content $cfOut -Raw -ErrorAction SilentlyContinue }
        if ($logText -match "https://[a-z0-9-]+\.trycloudflare\.com") {
            $tunnelUrl = $Matches[0]
            break
        }
    }
    if (-not $tunnelUrl) {
        throw "Could not detect trycloudflare.com URL. Check network/firewall or logs in $cfErr"
    }

    $encodedApi = [Uri]::EscapeDataString($tunnelUrl)
    $shareUrl = "${GitHubPagesUrl}?api=$encodedApi"
    if ($DemoKey) {
        $encodedKey = [Uri]::EscapeDataString($DemoKey)
        $shareUrl += "&key=$encodedKey"
    }

    Write-Host ""
    Write-Host "==================================================================" -ForegroundColor Green
    Write-Host " LIVE RTX 4050 GPU TUNNEL READY (Shareable on Phone & Desktop)" -ForegroundColor Green
    Write-Host "==================================================================" -ForegroundColor Green
    Write-Host " Tunnel API : $tunnelUrl"
    Write-Host " Share Link : $shareUrl" -ForegroundColor Yellow
    Write-Host " Rate Limit : $RateLimitPerMin GPU req/min/IP | Max Concurrent: 1"
    Write-Host " Auth Mode  : $(if ($DemoKey) { 'Passcode required (X-Demo-Key)' } else { 'Open link (no passcode)' })"
    Write-Host " Keep this laptop ON, awake, plugged into AC power while demoing."
    Write-Host " Press Ctrl+C to stop both the tunnel and local API cleanly."
    Write-Host "==================================================================" -ForegroundColor Green

    while (-not $apiProc.HasExited -and -not $cfProc.HasExited) {
        Start-Sleep -Seconds 2
    }
}
finally {
    Write-Host "`nStopping Cloudflare tunnel and local sidecar..." -ForegroundColor Cyan
    if ($cfProc -and -not $cfProc.HasExited) { Stop-Process -Id $cfProc.Id -Force -ErrorAction SilentlyContinue }
    if ($apiProc -and -not $apiProc.HasExited) { Stop-Process -Id $apiProc.Id -Force -ErrorAction SilentlyContinue }
    Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "Stopped cleanly. Remote visitors will automatically fall back to browser-native mode." -ForegroundColor Gray
}

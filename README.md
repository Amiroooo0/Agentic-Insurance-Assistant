# Bimeh.com Sovereign Agentic Ops & GEO Studio (`v1.0.0`)

A sovereign, local-first **Multi-Agent Insurance Operations, Temporal RAG, Autonomous Fact-Graph GEO Auditor, and MCP Sidecar** platform built exclusively from public `bimeh.com/mag` content and **100% synthetic** documents.

> **Interactive GitHub Pages App:** Built to `docs/` using React + Vite + TypeScript with **bundled `Vazirmatn` font** (zero CDN dependency). Works **live in the browser** via client-side PII redaction, BM25 corpus search, deterministic Toman calculators, live draft auditing, and editable Sodour-Yar card validation — and optionally connects directly to a local GPU **Ollama + FastAPI Sidecar** (`http://127.0.0.1:8000`) for live LangGraph inference.

> **Disclaimer & Legal Firewall:** This is an independent Applied AI Lab (NHB) proof-of-concept using public web articles and synthetic test cards only. It contains zero private company data, zero personal contact information, zero external LLM API keys, and strictly excludes used-car valuation, repair pricing, and repair-shop marketplace logic.

## What Changed From `v0.2.1` → `v1.0.0`

| Capability | `v0.2.1` (Legacy Prototype) | `v1.0.0` (Sovereign Studio) |
| :--- | :--- | :--- |
| **Orchestration** | Linear procedural Python script | Stateful **LangGraph** graph + live node trace + retry loop |
| **Local GPU Inference** | `gemma3:4b` (4GB) | **`qwen3.5:4b`** (`100% GPU`, `7.8s` P50, `98.2/100`) + **`qwen3.5-9b-q4_k_m`** (`99.6/100`, `28/28 >= 90`) + **`gemma3:4b-it-qat`** (`93.2/100`) on **RTX 4050 (6 GB VRAM)** |
| **Tool Execution** | None (LLM guessed math) | Real **FastMCP Server** (`8` typed `bimeh.*` tools): exact delay penalty, amnesty verifier, installments, PII, JSON-LD, draft auditor, Sodour-Yar |
| **Escalation & Safety** | Silent `needs_human_escalation=False` override; `cannot_answer_from_context=true` leaked into JSON-LD | Hard **Claim-Span Critic**, prompt-injection guard, Iranian **Mod-11 PII scrubber**, structured **Ticket Handoff Packet** |
| **Retrieval** | Dense-only + hardcoded template sub-queries (`0.9248` skew) & 17 hardcoded post IDs | **Table-preserving HTML→Markdown**, **Hybrid BM25 + Dense E5 + RRF**, YAML-driven taxonomy (zero post IDs), honest raw-query scoring |
| **Content & GEO Auditor** | 8 hardcoded substring checks | **Zero-hardcode Fact-Graph Auditor** (statistical unit outliers, malformed numbers, date/legal polarity clashes, stale prior-year rates, cross-article conflicts) + **Paste Any Draft** + `/llms.txt` + unified diff patches |
| **Memory Governance** | Auto-`verified` with randomized `hash()` IDs (self-poisoning) | **SHA-256 IDs**, strict **`pending_review → verified`** HITL gate, **source content-hash auto-invalidation**, Jalali expiry eviction |
| **Pre-Issuance Mini-Lab** | None | **Sodour-Yar**: 6 crisp 100% synthetic Iranian vehicle cards + VLM extraction + live editable cross-field contradiction critic |
| **Sidecar Packaging** | Standalone scripts only | **FastAPI (OpenAPI 3.1)**, `docker-compose.yml`, typed **`.NET 8` `BimehAiSidecarClient.cs`**, `pytest`, GitHub Actions CI |
| **GitHub Pages UX** | Static non-interactive dark HTML | Full **React + TypeScript RTL Studio** with Role Lens switcher, Policy Drift Time Machine, live playground, SVG conflict graph, and Recharts |

## Quick Start

### 1. Backend & Tests (Python 3.12)
```bash
python -m venv .venv
.venv/Scripts/activate   # Windows
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -v
```

### 2. Local GPU Stack (RTX 4050 6 GB VRAM — Ollama)
```bash
ollama pull qwen3.5:4b          # Primary multimodal agent + OCR (~3.4 GB)
ollama pull gemma3:4b-it-qat    # Optional benchmark challenger (~3.4 GB)

# Sync public corpus, build hybrid index, run zero-hardcode audit & generate /llms.txt
python scripts/sync_corpus.py

# Generate synthetic Sodour-Yar cards
python scripts/generate_synthetic_cards.py

# Run honest ablation, planted-defect F1, Red-Team & RTX 4050 LLM benchmarks
python scripts/run_eval.py qwen3.5:4b gemma3:4b-it-qat

# Export compact GitHub Pages live bundle
python scripts/export_snapshot.py
```

### 3. Run FastAPI Sidecar / FastMCP Server / Public Cloudflare GPU Tunnel
```bash
uvicorn bimeh_ai.api.main:app --host 127.0.0.1 --port 8000
python -m bimeh_ai.mcp_server.server
```

To let **anyone on mobile or desktop** run live RTX 4050 inference straight from GitHub Pages (HTTPS, strict CORS, serial GPU queue, per-IP rate limiting, optional `X-Demo-Key` passcode, automatic fallback when offline):
```powershell
.\scripts\start_public_tunnel.ps1 -DemoKey "choose-a-code"
```
Share the printed `https://kia8506.github.io/Agentic-Insurance-Assistant/?api=...&key=...` link. The UI auto-connects silently and drops back to the browser-native engine whenever your laptop is offline.

### 4. Build GitHub Pages Frontend (`docs/`)
```bash
cd frontend
npm install
npm run build
```

See [integrations/dotnet/INTEGRATION_ONE_PAGER.md](integrations/dotnet/INTEGRATION_ONE_PAGER.md) for the `< 2 person-day` ASP.NET Core integration guide.

## License
MIT License — see `LICENSE`.

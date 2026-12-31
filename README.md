<div align="center">

<img src="docs/assets/social-preview.png" alt="Agentic Insurance Assistant & Sodor-Yar v2 Banner" width="100%" />

# Agentic Insurance Assistant & Sodor-Yar v2

**A sovereign, local-first Multi-Agent Insurance Operations Studio, Temporal Hybrid RAG, Zero-Hardcode Fact-Graph GEO Auditor, FastMCP Sidecar, and Two-Sided Vehicle Card Pre-Issuance Auditor.**

[![Release](https://img.shields.io/badge/release-v1.1.0-FACC15?style=for-the-badge&labelColor=09090B)](https://github.com/Amiroooo0/Agentic-Insurance-Assistant/releases)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-34D399?style=for-the-badge&labelColor=09090B)](https://amiroooo0.github.io/Agentic-Insurance-Assistant/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=09090B)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-Sidecar-009688?style=for-the-badge&logo=fastapi&logoColor=white&labelColor=09090B)](src/bimeh_ai/api/main.py)
[![React](https://img.shields.io/badge/React%20%2B%20Vite-TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=white&labelColor=09090B)](frontend/)
[![License: MIT](https://img.shields.io/badge/License-MIT-E4E4E7?style=for-the-badge&labelColor=09090B)](LICENSE)

[**Try the Live App**](https://amiroooo0.github.io/Agentic-Insurance-Assistant/) · [**Architecture**](#-architecture) · [**Benchmarks**](#-verified-benchmarks) · [**Quick Start**](#-quick-start) · [**REST API**](#-key-rest-endpoints) · [**MCP Tools**](#-fastmcp-tools-11-typed-tools)

</div>

---

## Interactive Demo

The frontend is built with **React + Vite + TypeScript** and bundled **`Vazirmatn`** webfonts (zero external CDN dependencies) and deployed to GitHub Pages from `docs/`. It works **fully offline in the browser** via client-side PII redaction, BM25 search, deterministic Toman calculators, two-sided synthetic card generation, and the exact 9-rule Sodor-Yar validator — and seamlessly connects to a local GPU (**Ollama + FastAPI Sidecar**) for live **`qwen3.5-9b`** Q&A and **`gemma4:12b-it-qat`** two-sided vehicle card OCR.

<div align="center">
  <img src="docs/assets/demo.gif" alt="Agentic Insurance Assistant & Sodor-Yar Interactive Demo" width="900" />
</div>

> **Disclaimer & Legal Firewall:** This is an independent applied-AI proof-of-concept built exclusively from public `bimeh.com/mag` articles and **100% synthetic** vehicle card documents. It contains zero private company data, zero personal contact details, zero external LLM API keys, and strictly excludes used-car valuation, repair pricing, and repair-shop marketplace logic.

---

## Key Highlights

- **Perception / Decision Separation (`Sodor-Yar v2`):** Separates local VLM OCR perception (`gemma4:12b-it-qat` with JSON-schema constrained decoding and `OLLAMA_VLM_THINK=false` fallback) from **9 deterministic Python audit rules** that produce auditable `PASS` / `FLAG_FOR_REVIEW` / `REJECT` verdicts.
- **4-Part Structured Iranian Plate Model (`PlateParts`):** Validates `[2 digits] [Persian letter] [3 digits] [Iran region code]` end-to-end across extraction, normalization, REST API, FastMCP tools, and a color-coded visual plate widget (white personal, yellow taxi/public/agricultural, red government).
- **Stateful Multi-Agent Temporal RAG (`LangGraph`):** Combines PII redaction (Mod-11 National ID, Sheba IBAN, Luhn card, mobile, plate), multi-intent routing, hybrid BM25 + dense `intfloat/multilingual-e5-small` RRF retrieval, deterministic Toman penalty/installment calculators, claim-span critic checks, and Schema.org `FAQPage` JSON-LD validation.
- **Zero-Hardcode Fact-Graph GEO Auditor:** Crawls and parses `bimeh.com/mag` tables and prose into a typed fact graph to surface stale rates, unit outliers, and cross-article contradictions, and auto-generates `/llms.txt` for AI crawlers.
- **Smart VRAM Model Swap (`src/bimeh_ai/core/ollama_utils.py`):** Cleanly unloads competing models on 6–8 GB laptop GPUs when alternating between `qwen3.5-9b` (article Q&A) and `gemma4:12b-it-qat` (Sodor-Yar vision OCR) to prevent OOM and CPU spill.
- **Hardened Sidecar & Enterprise Integration:** Ships with **11 typed FastMCP tools**, unified REST API endpoints with strict CORS, `X-Demo-Key` auth, per-IP rate limiting, serial GPU queueing, Docker Compose setup, and a ready-to-use **ASP.NET Core** client ([`integrations/dotnet/`](integrations/dotnet/INTEGRATION_ONE_PAGER.md)).

---

## Screenshots

| Article Q&A Studio | Temporal RAG Answer & Citations |
| :---: | :---: |
| ![Article Q&A Landing](docs/assets/screenshots/01-qa-home.png) | ![Temporal RAG Answer](docs/assets/screenshots/02-qa-answer.png) |
| **Sodor-Yar v2 — Golden Set Cards** | **Deterministic 9-Rule Verdict & 4-Part Plate** |
| ![Sodor-Yar Two-Sided Cards](docs/assets/screenshots/03-sodour-yar.png) | ![Sodor-Yar Audit Verdict](docs/assets/screenshots/04-sodour-yar-audit.png) |

---

## Architecture

```mermaid
flowchart LR
    UI["React + Vite Studio<br/>(GitHub Pages / docs/)"]
    GW["FastAPI Sidecar :8000<br/>(CORS • Auth • Rate Limit • GPU Queue)"]
    MCP["FastMCP Server<br/>(11 typed bimeh.* tools)"]

    subgraph Core["LangGraph Multi-Agent & Audit Core"]
        PII["PII Guard &<br/>Persian Normalizer"]
        RT["Planner / Router<br/>(Intent + Jalali Clock)"]
        RET["Hybrid Retriever<br/>(Qdrant Dense E5 + BM25 + RRF)"]
        TOOLS["Deterministic Tools<br/>(Penalty • Installment • JSON-LD)"]
        CRITIC["Claim-Span Critic &<br/>Governance Gate"]
    end

    subgraph SodorYar["Sodor-Yar v2 Pre-Issuance Engine"]
        VLM["Local VLM OCR<br/>(gemma4:12b-it-qat + JSON Schema)"]
        RULES["9 Deterministic Rules<br/>(PASS / FLAG / REJECT)"]
    end

    OLLAMA["Local Ollama GPU<br/>(qwen3.5-9b • gemma4:12b-it-qat)"]
    QDRANT[("Qdrant + SQLite<br/>(Corpus • QA Memory)")]

    UI -->|"HTTPS Tunnel / localhost"| GW
    MCP --> Core
    MCP --> SodorYar
    GW --> Core
    GW --> SodorYar
    PII --> RT --> RET --> TOOLS --> CRITIC
    VLM --> RULES
    RET --> QDRANT
    CRITIC --> OLLAMA
    VLM --> OLLAMA
```

### The 9 Sodor-Yar Pre-Issuance Audit Rules

| # | Rule Code | Check |
| :-: | :--- | :--- |
| 1 | `UNREADABLE_IMAGE` | Independent front/back readability gate (`front_unreadable`, `back_unreadable`, `both_unreadable`) |
| 2 | `ERR_PLATE_MISMATCH` / `UNREADABLE_PLATE` / `ERR_DECLARED_PLATE_FORMAT` | 4-part structured Iranian plate matching and format check |
| 3 | `ERR_VIN_CHASSIS_MISMATCH` | Cross-side front VIN vs. back chassis integrity verification |
| 4 | `ERR_PLATE_USAGE_CONFLICT` | Restricted plate-letter vs. declared usage (taxi, public, agricultural, government) |
| 5 | `ERR_VEHICLE_CLASS_CONFLICT` | Vehicle class consistency across card and declaration |
| 6 | `ERR_YEAR_MISMATCH` | Model year cross-check between card and policy form |
| 7 | `ERR_DISCOUNT_EXCEEDS_AGE` / `ERR_DISCOUNT_TRANSFER_VERIFY` | Discount years vs. vehicle age with human-in-the-loop transfer exception |
| 8 | `ERR_DISCOUNT_PERCENT_TABLE` | 5%/year schedule capped at 70% |
| 9 | `ERR_VIN_FORMAT` | ISO 3779 17-character VIN format validation |

---

## Verified Benchmarks

### 1. Multi-Agent RAG Suite (28 Evaluation Cases)

Source: [`data/generated/comprehensive_bench_final.json`](data/generated/comprehensive_bench_final.json)

| Local Model | Hardware | Avg Score | ≥90 Pass | Critic Pass | Action OK | Tools OK | Leak-Free | Valid JSON-LD | Avg / p50 LLM Latency | VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`qwen3.5-9b-q4_k_m`** | RTX 4050 (6 GB) | **99.6** | **28/28** | **100.0%** | **100.0%** | 100.0% | 100.0% | 28/28 | 24.20s / 22.84s | 5.9 GB (CPU/GPU) |
| **`qwen3.5:4b`** | RTX 4050 (6 GB) | **98.2** | 27/28 | 96.4% | **100.0%** | 100.0% | 100.0% | 28/28 | **8.79s / 7.82s** | 3.8 GB (GPU) |
| **`qwen3.5-9b`** | RTX 5060 (8 GB) | **97.5** | 27/28 | 96.4% | 96.4% | 100.0% | 100.0% | 28/28 | 12.48s / 8.07s | 5.5 GB (100% GPU) |
| **`gemma3:4b-it-qat`** | RTX 4050 (6 GB) | **93.2** | 23/28 | 89.3% | 82.1% | 100.0% | 100.0% | 28/28 | 11.38s / 9.43s | 4.9 GB (CPU/GPU) |

### 2. Sodor-Yar v2 Golden Set (8 Two-Sided Synthetic Card Pairs)

Source: [`data/generated/sodour_yar_v2_benchmark.json`](data/generated/sodour_yar_v2_benchmark.json) — **`gemma4:12b-it-qat`** on RTX 5060 Laptop GPU (8 GB VRAM):

- **Accuracy:** **8 / 8 (100.0%)** exact verdict **and** exact error-code match
- **Avg / Median VLM Latency:** **10.65s / 11.06s**

| Case ID | Expected Verdict | Actual Verdict | Error Codes | VLM Latency |
| :--- | :---: | :---: | :--- | :---: |
| `CASE_01_CLEAN` | `PASS` | `PASS` | — | 10.15s |
| `CASE_02_TAXI_USAGE` | `REJECT` | `REJECT` | `ERR_PLATE_USAGE_CONFLICT` | 10.97s |
| `CASE_03_HIDDEN_PUBLIC` | `REJECT` | `REJECT` | `ERR_PLATE_USAGE_CONFLICT` | 11.14s |
| `CASE_04_IMPOSSIBLE_DISCOUNT` | `REJECT` | `REJECT` | `ERR_DISCOUNT_EXCEEDS_AGE` | 11.33s |
| `CASE_05_TRANSFER_HITL` | `FLAG_FOR_REVIEW` | `FLAG_FOR_REVIEW` | `ERR_DISCOUNT_TRANSFER_VERIFY` | 10.92s |
| `CASE_06_PLATE_AND_CLASS` | `REJECT` | `REJECT` | `ERR_PLATE_MISMATCH`, `ERR_VEHICLE_CLASS_CONFLICT` | 11.20s |
| `CASE_07_BLURRY_CARD` | `FLAG_FOR_REVIEW` | `FLAG_FOR_REVIEW` | `UNREADABLE_IMAGE` | 8.28s |
| `CASE_08_VIN_CHASSIS_MISMATCH` | `REJECT` | `REJECT` | `ERR_VIN_CHASSIS_MISMATCH` | 11.20s |

### 3. Zero-Hardcode Fact-Graph Corpus Audit

Source: [`data/corpus/corpus_stats.json`](data/corpus/corpus_stats.json) & [`data/generated/audit_report_v2.json`](data/generated/audit_report_v2.json)

- **Corpus:** 98 crawled articles (78 substantive + 20 branch directories), 7 structured HTML tables, 59 real user comments (`1405/09/29`)
- **Audit Output:** 157 extracted facts → **8 verified findings** (**3 critical**, **5 high**) with zero hardcoded post IDs

---

## Repository Structure

```text
.
├── src/bimeh_ai/
│   ├── api/                 # FastAPI sidecar (CORS, auth, rate limiting, GPU queue)
│   ├── auditor/             # Zero-hardcode Fact-Graph extractor, conflict graph & GEO scorer
│   ├── core/                # Jalali dates, Persian normalization, PII guard, Ollama VRAM utils
│   ├── graph/               # LangGraph stateful multi-agent workflow & state contracts
│   ├── ingestion/           # WordPress crawler, HTML/table parser & taxonomy classifier
│   ├── mcp_server/          # FastMCP stdio server (11 typed bimeh.* tools)
│   ├── memory/              # SQLite verified Q&A memory store with HITL approval gate
│   ├── retrieval/           # Hybrid BM25 + dense E5 + Qdrant RRF index & temporal registry
│   ├── sodour_yar/          # Two-sided VLM OCR, normalizer, card renderer & 9-rule engine
│   └── tools/               # Deterministic penalty, installment & Schema.org JSON-LD builders
├── frontend/                # React + Vite + TypeScript studio (offline-capable + GPU connect)
├── docs/                    # Built GitHub Pages static app, demo GIF, screenshots & social preview
├── data/
│   ├── baselines/           # Archived v0.1.0 & v0.2.1 benchmark snapshots for comparison
│   ├── corpus/              # Public bimeh.com/mag articles, comments & stats
│   ├── fonts/               # Bundled Vazirmatn fonts for synthetic card rendering
│   ├── generated/           # Active audit report, final benchmarks, llms.txt & Sodor-Yar results
│   ├── index/               # Prebuilt chunks and embeddings index
│   ├── sodour_yar_cards/    # 8 synthetic two-sided Golden Set vehicle card pairs
│   ├── synthetic_cards/     # Synthetic card SVGs/PNGs & manifest
│   ├── taxonomy.yaml        # Insurance domain taxonomy
│   └── temporal_rules.yaml  # Jalali rate & amnesty temporal rules
├── integrations/dotnet/     # Typed ASP.NET Core client & < 2 person-day integration blueprint
├── scripts/                 # Benchmarks, snapshot export, card generation & tunnel launchers
├── tests/                   # Unit, API, MCP, Sodor-Yar v2 & audit regression tests
├── docker-compose.yml       # Qdrant + FastAPI sidecar + MCP stack
├── Dockerfile.api           # Production-ready Python 3.12 API container
├── pyproject.toml           # Package metadata, ruff, mypy & pytest config
└── requirements.txt         # Aligned pip-only dependencies
```

---

## Quick Start

### 1. Pull Local Ollama Models (GPU)

Ensure Ollama is running on `http://127.0.0.1:11434`:

```bash
ollama pull qwen3.5-9b           # Article Q&A & Multi-Agent RAG (~5.5 GB VRAM)
ollama pull gemma4:12b-it-qat    # Sodor-Yar Two-Sided Card OCR (~6.7 GB VRAM)
```

### 2. Python Environment & Tests

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -v
ruff check src tests
```

### 3. Run Local Sidecar, Benchmark & MCP Server

```bash
# Start FastAPI sidecar (http://127.0.0.1:8000)
./scripts/start_local_sidecar.sh           # Windows: .\scripts\start_local_sidecar.ps1

# Run the live 8-case two-sided Sodor-Yar Golden Set GPU benchmark
python scripts/benchmark_sodour_yar_v2.py

# Run FastMCP stdio server (11 typed bimeh.* tools)
python -m bimeh_ai.mcp_server.server
```

### 4. Connect Your Local GPU Live to GitHub Pages

```bash
# Linux / macOS
./scripts/start_public_tunnel.sh --demo-key "choose-a-code"

# Windows PowerShell
.\scripts\start_public_tunnel.ps1 -DemoKey "choose-a-code"
```

Open the printed `https://amiroooo0.github.io/Agentic-Insurance-Assistant/?api=...&key=...` link from any laptop or phone to run live GPU inference in the browser. When the tunnel is closed, the app gracefully falls back to its built-in browser-native engine.

### 5. Docker Compose (Sidecar + Qdrant + MCP)

```bash
docker compose up --build
```

### 6. Rebuild Static Snapshot & GitHub Pages Frontend (`docs/`)

```bash
python scripts/export_snapshot.py
cd frontend
npm ci
npm run build
```

For enterprise `.NET Core` deployments, see [`integrations/dotnet/INTEGRATION_ONE_PAGER.md`](integrations/dotnet/INTEGRATION_ONE_PAGER.md) and [`integrations/dotnet/BimehAiSidecarClient.cs`](integrations/dotnet/BimehAiSidecarClient.cs).

---

## Key REST Endpoints

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/api/v1/health` | `GET` | Health status, Ollama model discovery, vision readiness, GPU queue |
| `/api/v1/articles` | `GET` | Substantive crawled articles for targeted Q&A |
| `/api/v1/ask` | `POST` | Stateful LangGraph article Q&A (`use_llm`, optional `article_title`, `model`) |
| `/api/v1/sodour-yar/health` | `GET` | Sodor-Yar VLM readiness and Jalali reference year |
| `/api/v1/sodour-yar/golden-cases` | `GET` | Metadata for the 8 two-sided synthetic Golden Set cases |
| `/api/v1/sodour-yar/generate-card` | `POST` | Render synthetic front + back Iranian smart card JPEGs (`/v1/generate-card` alias) |
| `/api/v1/sodour-yar/extract` | `POST` | Upload `front_image` + `back_image` → normalized 4-part plate & 13-field profile (`/v1/extract`) |
| `/api/v1/sodour-yar/audit` | `POST` | Upload `front_image` + `back_image` + declaration → verdict & bilingual discrepancies (`/v1/audit`) |
| `/api/v1/sodour-yar/evaluate-fields` | `POST` | Zero-GPU deterministic 9-rule re-evaluation of edited fields |
| `/api/v1/audit/corpus`, `/api/v1/audit/draft`, `/api/v1/geo/llms.txt` | `GET`/`POST` | Zero-hardcode Fact-Graph GEO auditor & AI crawler index |
| `/api/v1/tools/penalty`, `/api/v1/tools/installment` | `POST` | Deterministic Toman delay-penalty & installment calculators |
| `/api/v1/memory`, `/api/v1/memory/{memory_id}/review` | `GET`/`POST` | Verified Q&A memory queue with HITL approval gate |

## FastMCP Tools (11 Typed Tools)

| Tool | Purpose |
| :--- | :--- |
| `bimeh.search_mag_hybrid` | Hybrid BM25 + dense E5 temporal search over `bimeh.com/mag` |
| `bimeh.calc_delay_penalty` | Deterministic Toman delay-penalty calculator |
| `bimeh.verify_amnesty_window` | Check active amnesty window against Jalali reference date |
| `bimeh.calc_installment_plan` | Deterministic insurance installment schedule calculator |
| `bimeh.audit_article_draft` | Pre-publish contradiction, stale-rate & GEO audit |
| `bimeh.redact_iranian_pii` | Mod-11 National ID, Sheba, Luhn card, mobile & plate scrubber |
| `bimeh.validate_jsonld` | Schema.org `FAQPage` JSON-LD structural validator |
| `bimeh.sodour_yar_health` | Check Sodor-Yar VLM readiness |
| `bimeh.sodour_yar_validate_card` | Validate structured vehicle card fields against deterministic rules |
| `bimeh.sodour_yar_extract_card` | Extract normalized 4-part plate & vehicle profile from card images |
| `bimeh.sodour_yar_audit_pre_issuance` | Full two-sided card OCR + 9-rule pre-issuance audit |

---

## License

MIT License — Copyright (c) 2026 AmirMohammad. See [LICENSE](LICENSE).

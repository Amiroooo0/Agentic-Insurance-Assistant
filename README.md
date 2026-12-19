# Agentic Insurance Assistant (Bimeh.com PoC)

A sovereign, local-first **Temporal RAG + SEO/GEO** proof of concept built exclusively from publicly available `bimeh.com/mag` articles and user comments. Zero external LLM APIs are required at inference time.

## Repository Contents
| File | Description |
| --- | --- |
| `step1_fetch.py` | Fetches initial 50 public posts via WordPress REST API (`bimeh_mag_articles.json`) |
| `step1b_enrich_and_comments.py` | Enriches archive with targeted queries and scores real user comments (`bimeh_mag_articles_full.json`, `real_comments_candidates.json`) |
| `step2_index_qdrant.py` | Normalizes Persian digits/Jalali dates, filters branch directories, chunks and indexes into Qdrant |
| `step3_rag_generate.py` | Diverse temporal reranking, local Ollama structured generation (`Pydantic`), guardrails, retry loop and `JSON-LD FAQPage` export (`demo_seo_results.json`) |
| `step4_build_demo.py` | Automated content contradiction audit (`audit_report.json`) and standalone RTL dashboard (`demo_dashboard.html`) |
| `test_comments.json` | Starter template for manual target comments |

> `venv/` and `qdrant_db/` are excluded via `.gitignore` and recreated locally from `requirements.txt` and `step2_index_qdrant.py`.

## Snapshot Summary (`v0.1.0`)
- **Articles indexed:** 56 public posts from `bimeh.com/mag` (18 branch-directory posts tagged and excluded from regulatory RAG retrieval)
- **User comments extracted:** 34 scored candidates (5 selected for the structured PoC output)
- **Model tested so far:** `gemma3:4b` via Ollama (intended for upgrade to `gemma3:12b` or `qwen3.5:9b` on higher-VRAM GPU)

## Quick Start
```bash
python -m venv venv
source venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt

# 1. Fetch & enrich public articles and comments
python step1_fetch.py
python step1b_enrich_and_comments.py

# 2. Build local Qdrant index
python step2_index_qdrant.py

# 3. Run local Temporal RAG (requires Ollama running)
export OLLAMA_MODEL=gemma3:4b
python step3_rag_generate.py

# 4. Generate content audit report and offline HTML demo
python step4_build_demo.py
```

## Configuration
Copy `.env.example` to `.env` or export variables (`OLLAMA_HOST`, `OLLAMA_MODEL`, `QDRANT_URL`, `EMBED_MODEL`, `TODAY_ISO`, `TODAY_JALALI`).

## Git Flow
- `main`: tagged releases (`v0.1.0`)
- `develop`: integration branch
- `feature/*` and `release/*`: merged via `--no-ff` following Conventional Commits

## License
Distributed under the MIT License. See `LICENSE` for details.

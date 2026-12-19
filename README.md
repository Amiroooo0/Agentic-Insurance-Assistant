# Agentic Insurance Assistant (Bimeh.com PoC)

A sovereign, local-first **Multi-Agent Temporal RAG + SEO/GEO** proof of concept built exclusively from publicly available `bimeh.com/mag` articles and user comments. Zero external LLM APIs are required at inference time.

## What's New in `v0.2.0` (Multi-Agent Engine)
To eliminate hallucinations and over-escalation on compact local models (`4B–12B`), the monolithic `v0.1.0` pipeline was refactored into a 4-layer **Multi-Agent + Deterministic Guardrails** architecture under `agents/`:

1. **Layer 1 — Query Router (`agents/router_agent.py`):** Classifies `domain_scope` (`motorcycle`, `car_thirdparty`, `car_body`, `health`, `general`), detects intent, expands sub-queries, and computes hard domain exclusion filters (`must_exclude_post_ids`).
2. **Layer 2 — Small-Context Retrieval Kernels (`agents/retrieval_kernel.py` & `agents/qa_memory.py`):**
   - Applies hard Qdrant pre-filtering (zero cross-domain leakage between motorcycle, car, body, and health articles; branch directories excluded).
   - Caps context to tight excerpts to keep small local LLMs focused.
   - Queries an isolated **`verified_qa_memory`** collection with strict status (`verified`) and Jalali expiry filtering (`expires_jalali >= today_jalali`).
3. **Layer 3 — Empirical 3-Zone Thresholds (`agents/calibrate_thresholds.py` & `agents/thresholds.json`):**
   - Calibrated empirically on `intfloat/multilingual-e5-base` using all 34 real user comments, 10 uncovered insurance hard negatives, and 8 OOD queries:
     - **Zone A (Confident Answer):** `score >= 0.8682`
     - **Zone B (Gray Zone):** `0.8130 <= score < 0.8682` (extra caution / abstain if context is insufficient)
     - **Zone C (Hard Abstain):** `score < 0.8130` (zero-LLM escalation with empty references)
4. **Layer 4 — Decision Agent & Deterministic Final Rules Gate (`agents/decision_agent.py`, `agents/rules.py`):**
   - Short-circuits sensitive cases (injury/no-crooki, private account panel) and low-evidence/OOD queries to human support (`021-4372`) with `0.0s` LLM latency.
   - Locks CTA URLs deterministically, blocks stale 1404 rates, prevents dangling table references, and promotes only rule-verified grounded answers to `verified_qa_memory`.

## Benchmark Results (`v0.1.0` Monolithic vs. `v0.2.0` Multi-Agent on `gemma3:4b`)
| Metric | `v0.1.0` (Monolithic) | `v0.2.0` (Multi-Agent) |
| --- | --- | --- |
| Avg Latency (5 Golden Comments) | `46.0s` | **`15.4s`** (-66%) |
| Escalation Rate (5 Golden Comments) | `4/5` (over-escalating) | **`2/5`** (exact target) |
| Out-of-Domain (OOD) Handling | Called LLM | **`0.0s`**, `sources=[]` |
| 10-Comment Dev Set Rule Pass Rate | — | **`10/10` (100%)**, `avg 17.5s` |
| Verified Memory Reuse Hits (Dev Set) | — | **`3` hits** |
| 34-Comment Full Audit Pre-Gate Escalations | — | **`5/34` (14.7%)** |

## Repository Structure
| Path | Description |
| --- | --- |
| `agents/schemas.py` | Pydantic contracts (`QueryAnalysis`, `KernelResult`, `DecisionVerdict`, `MemoryRecord`) |
| `agents/rules.py` | Hard domain filters, CTA locks, stale-1404 blacklist, and final decision gate |
| `agents/router_agent.py` | Layer 1 query analyzer and kernel dispatcher |
| `agents/retrieval_kernel.py` | Domain-scoped small-context Qdrant retrieval kernels |
| `agents/qa_memory.py` | Isolated `verified_qa_memory` Qdrant collection with Jalali expiry filtering |
| `agents/calibrate_thresholds.py` | Empirical 3-zone threshold calibrator (`agents/thresholds.json`) |
| `agents/decision_agent.py` | Small-context generator, retry loop, safe abstain, and memory promotion |
| `agents/eval_all_comments.py` | 34-comment Dev/Eval split benchmark (`--mode audit|dev|all`) |
| `run_multi_agent.py` | End-to-end runner comparing `v0.2.0` against `v0.1.0` |
| `step1_fetch.py` – `step4_build_demo.py` | Data ingestion, Qdrant indexing, `v0.1` baseline, content audit, and RTL HTML dashboard |

## Quick Start
```bash
python -m venv venv
source venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt

# 1. Build local Qdrant index (if qdrant_db/ does not exist)
python step2_index_qdrant.py

# 2. Calibrate 3-zone retrieval thresholds
python -m agents.calibrate_thresholds

# 3. Run v0.2.0 Multi-Agent pipeline (requires Ollama running)
export OLLAMA_MODEL=gemma3:4b        # or gemma3:12b / qwen3.5:9b on RTX 5060 Ti
python run_multi_agent.py

# 4. Run 34-comment benchmark (--mode audit | dev | all)
python -m agents.eval_all_comments --mode dev

# 5. Rebuild standalone offline RTL dashboard
python step4_build_demo.py
```

## Git Flow
- `main`: tagged releases (`v0.1.0`, `v0.2.0`)
- `develop`: integration branch
- `feature/*` and `release/*`: merged via `--no-ff` following Conventional Commits

## License
Distributed under the MIT License. See `LICENSE` for details.

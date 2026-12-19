import json
import os
import sys
from pathlib import Path

import requests
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from agents.decision_agent import decide_and_generate
from agents.retrieval_kernel import run_all_kernels
from agents.router_agent import analyze_query

os.environ.setdefault("HF_HUB_OFFLINE", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EMBED_MODEL = os.environ.get("EMBED_MODEL", "intfloat/multilingual-e5-base")
QDRANT_URL = os.environ.get("QDRANT_URL")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3:4b")
TODAY_ISO = os.environ.get("TODAY_ISO", "2026-12-19")
TODAY_JALALI = os.environ.get("TODAY_JALALI", "1405/09/28")

DEFAULT_COMMENT_IDS = [168420, 151557, 167707, 174013, 165296]
TARGET_COMMENT_IDS = (
    [int(x.strip()) for x in os.environ["COMMENT_IDS"].split(",") if x.strip()]
    if os.environ.get("COMMENT_IDS")
    else DEFAULT_COMMENT_IDS
)


def main():
    print("=== Multi-Agent Temporal RAG Runner (v0.2) ===")
    print(f"Ollama: {OLLAMA_HOST} | Model: {OLLAMA_MODEL} | Today: {TODAY_JALALI} ({TODAY_ISO})")

    # Warmup Ollama
    try:
        requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": "", "keep_alive": "15m"},
            timeout=120,
        )
    except Exception as e:
        raise SystemExit(f"Cannot reach Ollama at {OLLAMA_HOST}: {e}")

    all_comments = {
        c["comment_id"]: c for c in json.loads(Path("real_comments_candidates.json").read_text(encoding="utf-8"))
    }
    selected = [all_comments[cid] for cid in TARGET_COMMENT_IDS if cid in all_comments]

    embedder = SentenceTransformer(EMBED_MODEL)
    client = QdrantClient(url=QDRANT_URL) if QDRANT_URL else QdrantClient(path="./qdrant_db")

    results = []
    try:
        for idx, c in enumerate(selected, 1):
            print(f"\n[{idx}/{len(selected)}] Comment ID={c['comment_id']}...")
            analysis = analyze_query(c["text"], c.get("article_title", ""))
            k_results = run_all_kernels(client, embedder, analysis, today_jalali=TODAY_JALALI)
            res = decide_and_generate(
                analysis=analysis,
                kernel_results=k_results,
                ollama_host=OLLAMA_HOST,
                ollama_model=OLLAMA_MODEL,
                today_iso=TODAY_ISO,
                today_jalali=TODAY_JALALI,
                memory_client=client,
                embedder=embedder,
                promote_to_memory=True,
            )
            record = {
                "comment_id": c["comment_id"],
                "comment_article_title": c.get("article_title", ""),
                "comment_article_url": c.get("article_url", ""),
                "comment_text": c["text"],
                "analysis": analysis.model_dump(),
                **res,
            }
            results.append(record)
            o = res["output"]
            v = res["verdict"]
            print(
                f"  action={v['action']} | latency={res['latency_sec']}s (attempts={res['attempts']}) "
                f"| sources={o['used_source_ids']} | cta={o['recommended_checkout_url']} | mem_saved={res['memory_saved']}"
            )
            print(f"  FAQ Q: {o['faq_question_fa']}")
            print(f"  Answer: {o['answer_fa']}")

        # Extra OOD test to verify zero-LLM empty-reference escalation
        ood_q = "قیمت بلیط هواپیما تهران استانبول و رزرو هتل ۵ ستاره چقدر است؟"
        ood_analysis = analyze_query(ood_q)
        ood_kernels = run_all_kernels(client, embedder, ood_analysis, today_jalali=TODAY_JALALI)
        ood_res = decide_and_generate(
            analysis=ood_analysis,
            kernel_results=ood_kernels,
            ollama_host=OLLAMA_HOST,
            ollama_model=OLLAMA_MODEL,
            today_iso=TODAY_ISO,
            today_jalali=TODAY_JALALI,
            promote_to_memory=False,
        )
        print(
            f"\n[OOD CHECK] action={ood_res['verdict']['action']} | latency={ood_res['latency_sec']}s "
            f"| sources={ood_res['output']['used_source_ids']} (expected [])"
        )
    finally:
        client.close()

    out_path = Path("demo_multi_agent_results.json")
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_path}")

    # Side-by-side summary vs v0.1.0 (demo_seo_results.json)
    v1_path = Path("demo_seo_results.json")
    if v1_path.exists():
        v1 = json.loads(v1_path.read_text(encoding="utf-8"))
        v1_avg = sum(r.get("latency_sec", 0) for r in v1) / max(len(v1), 1)
        v2_avg = sum(r.get("latency_sec", 0) for r in results) / max(len(results), 1)
        v1_esc = sum(1 for r in v1 if r.get("output", {}).get("needs_human_escalation"))
        v2_esc = sum(1 for r in results if r.get("output", {}).get("needs_human_escalation"))
        print("\n=== v0.1.0 (Monolithic) vs v0.2 (Multi-Agent) ===")
        print(f"  Avg Latency:     v0.1={v1_avg:.1f}s  -->  v0.2={v2_avg:.1f}s")
        print(f"  Escalation Rate: v0.1={v1_esc}/{len(v1)}  -->  v0.2={v2_esc}/{len(results)} (expected 2/5)")


if __name__ == "__main__":
    main()

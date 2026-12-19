import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import requests
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from agents.decision_agent import decide_and_generate, load_thresholds
from agents.retrieval_kernel import run_all_kernels
from agents.router_agent import analyze_query
from agents.rules import evaluate_evidence_gate

os.environ.setdefault("HF_HUB_OFFLINE", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EMBED_MODEL = os.environ.get("EMBED_MODEL", "intfloat/multilingual-e5-base")
QDRANT_URL = os.environ.get("QDRANT_URL")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3:4b")
TODAY_ISO = os.environ.get("TODAY_ISO", "2026-12-19")
TODAY_JALALI = os.environ.get("TODAY_JALALI", "1405/09/28")

GOLDEN_IDS = [168420, 151557, 167707, 174013, 165296]


def split_dev_eval(comments: list[dict], dev_size: int = 10) -> tuple[list[dict], list[dict]]:
    by_id = {c["comment_id"]: c for c in comments}
    dev: list[dict] = [by_id[cid] for cid in GOLDEN_IDS if cid in by_id]
    dev_ids = {c["comment_id"] for c in dev}

    remaining = [c for c in comments if c["comment_id"] not in dev_ids]
    seen_domains = set()
    for c in remaining:
        if len(dev) >= dev_size:
            break
        dom = analyze_query(c["text"], c.get("article_title", "")).domain_scope
        if dom not in seen_domains:
            dev.append(c)
            dev_ids.add(c["comment_id"])
            seen_domains.add(dom)
    for c in remaining:
        if len(dev) >= dev_size:
            break
        if c["comment_id"] not in dev_ids:
            dev.append(c)
            dev_ids.add(c["comment_id"])

    eval_set = [c for c in comments if c["comment_id"] not in dev_ids]
    return dev, eval_set


def classify_zone(top_score: float, t_low: float, t_high: float) -> str:
    if top_score >= t_high:
        return "zone_a_confident"
    if top_score >= t_low:
        return "zone_b_gray_zone"
    return "zone_c_abstain"


def run_routing_and_retrieval_audit(
    client: QdrantClient,
    embedder: SentenceTransformer,
    comments: list[dict],
    dev_ids: set[int],
) -> tuple[list[dict], dict]:
    t_low, t_high = load_thresholds()
    rows = []
    domain_counts: Counter = Counter()
    intent_counts: Counter = Counter()
    zone_counts: Counter = Counter()
    pre_gate_escalations = 0

    for c in comments:
        analysis = analyze_query(c["text"], c.get("article_title", ""))
        k_results = run_all_kernels(client, embedder, analysis, today_jalali=TODAY_JALALI)
        top_score = max((kr.top_score for kr in k_results), default=0.0)
        zone = classify_zone(top_score, t_low, t_high)
        should_esc, esc_reason = evaluate_evidence_gate(analysis, k_results)
        if top_score < t_low:
            should_esc = True
            esc_reason = esc_reason or f"score ({top_score}) < T_low ({t_low})"

        domain_counts[analysis.domain_scope] += 1
        intent_counts[analysis.intent] += 1
        zone_counts[zone] += 1
        if should_esc:
            pre_gate_escalations += 1

        rows.append(
            {
                "comment_id": c["comment_id"],
                "split": "dev" if c["comment_id"] in dev_ids else "eval",
                "article_title": c.get("article_title", ""),
                "domain_scope": analysis.domain_scope,
                "intent": analysis.intent,
                "top_score": top_score,
                "zone": zone,
                "pre_gate_escalate": should_esc,
                "pre_gate_reason": esc_reason,
                "retrieved_post_ids": list(
                    dict.fromkeys(ev.post_id for kr in k_results for ev in kr.evidences if ev.post_id > 0)
                ),
            }
        )

    summary = {
        "total_comments": len(comments),
        "dev_count": len(dev_ids),
        "eval_count": len(comments) - len(dev_ids),
        "thresholds_used": {"t_low": t_low, "t_high": t_high},
        "domain_distribution": dict(domain_counts),
        "intent_distribution": dict(intent_counts),
        "zone_distribution": dict(zone_counts),
        "pre_gate_escalation_count": pre_gate_escalations,
        "pre_gate_escalation_rate": round(pre_gate_escalations / max(len(comments), 1), 3),
    }
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate Multi-Agent RAG across all 34 real comments.")
    parser.add_argument("--mode", choices=["audit", "dev", "all"], default="dev")
    args = parser.parse_args()

    comments = json.loads(Path("real_comments_candidates.json").read_text(encoding="utf-8"))
    dev_set, eval_set = split_dev_eval(comments, dev_size=10)
    dev_ids = {c["comment_id"] for c in dev_set}

    embedder = SentenceTransformer(EMBED_MODEL)
    client = QdrantClient(url=QDRANT_URL) if QDRANT_URL else QdrantClient(path="./qdrant_db")

    e2e_results = []
    e2e_summary = {}
    try:
        print(f"=== [A] 34-Comment Full Routing & Retrieval Audit (Today={TODAY_JALALI}) ===")
        audit_rows, audit_summary = run_routing_and_retrieval_audit(client, embedder, comments, dev_ids)
        print(f"  Total={audit_summary['total_comments']} (Dev={audit_summary['dev_count']} / Eval={audit_summary['eval_count']})")
        print(f"  Domains: {audit_summary['domain_distribution']}")
        print(f"  Zones:   {audit_summary['zone_distribution']}")
        print(f"  Pre-Gate Escalations: {audit_summary['pre_gate_escalation_count']}/{audit_summary['total_comments']} ({audit_summary['pre_gate_escalation_rate']*100:.1f}%)")

        if args.mode in ("dev", "all"):
            target_batch = dev_set if args.mode == "dev" else comments
            ollama_ok = False
            try:
                r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=3)
                ollama_ok = r.status_code == 200
            except Exception:
                ollama_ok = False

            if not ollama_ok:
                print(f"\n[WARN] Ollama not reachable at {OLLAMA_HOST}; skipping E2E generation.")
            else:
                print(f"\n=== [B] End-to-End Multi-Agent Eval on {len(target_batch)} Comments ({args.mode.upper()} set, model={OLLAMA_MODEL}) ===")
                requests.post(
                    f"{OLLAMA_HOST}/api/generate",
                    json={"model": OLLAMA_MODEL, "prompt": "", "keep_alive": "15m"},
                    timeout=120,
                )
                action_counts: Counter = Counter()
                mem_hits = 0
                rule_pass = 0
                total_lat = 0.0

                for idx, c in enumerate(target_batch, 1):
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
                    v = res["verdict"]
                    o = res["output"]
                    action_counts[v["action"]] += 1
                    if v.get("used_memory_ids"):
                        mem_hits += 1
                    if v.get("rule_report", {}).get("passed"):
                        rule_pass += 1
                    total_lat += res["latency_sec"]

                    e2e_results.append(
                        {
                            "comment_id": c["comment_id"],
                            "split": "dev" if c["comment_id"] in dev_ids else "eval",
                            "comment_article_title": c.get("article_title", ""),
                            "comment_article_url": c.get("article_url", ""),
                            "comment_text": c["text"],
                            "analysis": analysis.model_dump(),
                            **res,
                        }
                    )
                    print(
                        f"  [{idx:02d}/{len(target_batch)}] ID={c['comment_id']} | dom={analysis.domain_scope:14s} "
                        f"| action={v['action']:23s} | lat={res['latency_sec']:5.1f}s | src={o['used_source_ids']} | mem_used={bool(v.get('used_memory_ids'))}"
                    )

                e2e_summary = {
                    "mode": args.mode,
                    "model": OLLAMA_MODEL,
                    "evaluated_count": len(e2e_results),
                    "actions": dict(action_counts),
                    "rule_pass_count": rule_pass,
                    "rule_pass_rate": round(rule_pass / max(len(e2e_results), 1), 3),
                    "avg_latency_sec": round(total_lat / max(len(e2e_results), 1), 2),
                    "memory_reuse_hits": mem_hits,
                }
                print(
                    f"\nE2E Summary -> actions={e2e_summary['actions']} | rule_pass={rule_pass}/{len(e2e_results)} "
                    f"| avg_latency={e2e_summary['avg_latency_sec']}s | memory_reuse_hits={mem_hits}"
                )
    finally:
        client.close()

    report = {
        "today_jalali": TODAY_JALALI,
        "audit_summary": audit_summary,
        "e2e_summary": e2e_summary,
        "audit_rows": audit_rows,
    }
    Path("eval_34_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if e2e_results:
        Path("eval_dev_results.json").write_text(json.dumps(e2e_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        golden_map = {r["comment_id"]: r for r in e2e_results if r["comment_id"] in GOLDEN_IDS}
        golden_ordered = [golden_map[cid] for cid in GOLDEN_IDS if cid in golden_map]
        if len(golden_ordered) == len(GOLDEN_IDS):
            Path("demo_multi_agent_results.json").write_text(
                json.dumps(golden_ordered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    print("\nSaved -> eval_34_summary.json" + (" & eval_dev_results.json" if e2e_results else ""))


if __name__ == "__main__":
    main()

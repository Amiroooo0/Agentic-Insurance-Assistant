"""Builds the compact, self-contained JSON bundle shipped with GitHub Pages for live browser-native execution + verified GPU trace replay."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from bimeh_ai.auditor.conflict_graph import audit_corpus_zero_hardcode
from bimeh_ai.auditor.geo_scorer import score_article_geo
from bimeh_ai.config import settings
from bimeh_ai.core.jalali import jalali_to_gregorian, today_jalali_pair
from bimeh_ai.core.persian import normalize_digits, tokenize_persian
from bimeh_ai.graph.workflow import run_agent_query
from bimeh_ai.retrieval.hybrid_index import HybridIndex
from bimeh_ai.retrieval.temporal_registry import load_temporal_registry
from bimeh_ai.sodour_yar.golden_set import load_golden_cases
from bimeh_ai.tools.jsonld_builder import generate_llms_txt
from bimeh_ai.tools.sodour_yar import VehicleCardFields, validate_vehicle_card_fields

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


TIME_MACHINE_DATES = [
    ("1405/09/25", "۵ روز مانده به پایان بخشودگی"),
    ("1405/09/29", "۱ روز مانده (امروز)"),
    ("1405/09/30", "روز پایانی بخشودگی"),
    ("1405/10/01", "۱ روز پس از انقضا"),
    ("1406/01/01", "افق ۱۴۰۶ (راننده‌محور)"),
]


def _load_json(path: Path, default: Any):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def main() -> None:
    ref_iso, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    corpus_dir = settings.data_dir / "corpus"
    gen_dir = settings.data_dir / "generated"

    articles = _load_json(corpus_dir / "articles.json", [])
    comments = _load_json(corpus_dir / "comments.json", [])
    corpus_stats = _load_json(corpus_dir / "corpus_stats.json", {})
    audit_report = _load_json(gen_dir / "audit_report_v2.json", None) or audit_corpus_zero_hardcode(articles, reference_jalali=ref_j)
    eval_report = _load_json(gen_dir / "eval_report_v1.json", {})
    comp_final = _load_json(gen_dir / "comprehensive_bench_final.json", {})
    comp_compact = {}
    if comp_final.get("models"):
        comp_compact = {
            "total_cases": comp_final.get("total_cases", 28),
            "models": {
                mk: {sk: sv for sk, sv in mv.items() if sk != "runs"}
                for mk, mv in comp_final["models"].items()
            },
        }
    test_md_raw = _load_json(gen_dir / "test_md_results_final.json", {})
    test_md_compact = {}
    if test_md_raw.get("models"):
        test_md_compact = {
            "embed_model": test_md_raw.get("embed_model", ""),
            "methodology_note": test_md_raw.get("methodology_note", ""),
            "baseline_test_md": test_md_raw.get("baseline_test_md", {}),
            "models": {
                mk: {
                    **{sk: sv for sk, sv in mv.items() if sk != "cases"},
                    "cases": [
                        {
                            "id": c.get("id"),
                            "title": c.get("title"),
                            "score": c.get("score", 0),
                            "passed": bool(c.get("passed")),
                            "fact_hits": c.get("fact_hits", "-"),
                            "target_recall": c.get("target_recall", 0),
                            "top_dense": c.get("top_dense", 0),
                            "latency_s": c.get("latency_s", 0),
                            "action": c.get("action", ""),
                            "critic_passed": bool(c.get("critic_passed")),
                            "memory_proposed_id": c.get("memory_proposed_id"),
                        }
                        for c in mv.get("cases", [])
                    ],
                }
                for mk, mv in test_md_raw["models"].items()
            },
        }
    llms_txt = (gen_dir / "llms.txt").read_text(encoding="utf-8") if (gen_dir / "llms.txt").exists() else generate_llms_txt(articles)

    # Historical baselines for honest v0.1 -> v0.2.1 -> v1.0 comparison
    baselines_dir = settings.data_dir / "baselines"
    v1_raw = _load_json(baselines_dir / "demo_seo_results.json", [])
    v2_raw = _load_json(baselines_dir / "demo_multi_agent_results.json", [])
    v1_summary = {
        "version": "v0.1.0",
        "label_fa": "تک‌مدلی (Monolithic RAG)",
        "model": v1_raw[0].get("model", "gemma3:4b") if v1_raw else "gemma3:4b",
        "llm_avg_latency_sec": round(sum(x.get("latency_sec", 0) for x in v1_raw) / max(len(v1_raw), 1), 2) if v1_raw else 46.0,
        "overall_avg_latency_sec": round(sum(x.get("latency_sec", 0) for x in v1_raw) / max(len(v1_raw), 1), 2) if v1_raw else 46.0,
        "escalation_count": sum(1 for x in v1_raw if x.get("output", {}).get("needs_human_escalation")),
        "evaluated": len(v1_raw),
        "issues_note_fa": "ارجاع اضافی ۴ از ۵، نبود ابزار محاسباتی و نبود نگهبان PII",
    }
    v2_llm_only = [x.get("latency_sec", 0) for x in v2_raw if x.get("attempts", 0) > 0]
    v2_summary = {
        "version": "v0.2.1",
        "label_fa": "نسخه قبلی (شبه مولتی‌ایجنت)",
        "model": v2_raw[0].get("model", "gemma3:4b") if v2_raw else "gemma3:4b",
        "llm_avg_latency_sec": round(sum(v2_llm_only) / max(len(v2_llm_only), 1), 2) if v2_llm_only else 24.7,
        "overall_avg_latency_sec": round(sum(x.get("latency_sec", 0) for x in v2_raw) / max(len(v2_raw), 1), 2) if v2_raw else 14.8,
        "escalation_count": sum(1 for x in v2_raw if x.get("output", {}).get("needs_human_escalation")),
        "evaluated": len(v2_raw),
        "issues_note_fa": "نشت cannot_answer_from_context در Dev Set، بازنویسی خاموش ارجاع به False، ۸ قاعده هاردکد",
    }

    # Build compact search corpus for browser-native live BM25 + Live Draft Auditor
    substantive = [a for a in articles if a.get("content_type") != "branch_directory"]
    issues_per_post: dict[int, int] = {}
    for f in audit_report.get("findings", []):
        for pid in f.get("post_ids", []):
            issues_per_post[int(pid)] = issues_per_post.get(int(pid), 0) + 1

    compact_articles = []
    for a in substantive[:220]:
        aid = int(a["id"])
        geo = score_article_geo(a, issues_count=issues_per_post.get(aid, 0))
        compact_articles.append(
            {
                "id": aid,
                "title": a["title"],
                "url": a["url"],
                "domain_scope": a.get("domain_scope", "general"),
                "effective_year": a.get("effective_year", "unknown"),
                "modified_jalali": a.get("modified_jalali", ""),
                "expires_jalali": a.get("expires_jalali"),
                "snippet": normalize_digits(a.get("content", ""))[:900],
                "has_table": bool(a.get("tables")),
                "issues_count": issues_per_post.get(aid, 0),
                "geo_score": geo["total_score"],
                "geo_grade": geo["grade"],
                "keywords": list(dict.fromkeys(tokenize_persian(f"{a['title']} {a.get('content', '')[:1200]}")))[:36],
            }
        )

    # Time-Machine precomputed traces on 2 iconic queries across all 5 dates
    idx = HybridIndex()
    idx.load()
    tm_queries = [
        {
            "id": "tm_moto_98",
            "label_fa": "موتور بی‌بیمه از سال ۹۸ (سقف ۳۶۵ روز)",
            "query": "موتورم از سال 98 تا الان بیمه نشده جریمه دیرکرد آن چقدر میشه؟",
        },
        {
            "id": "tm_car_garage",
            "label_fa": "خودروی پراید ۲.۵ سال در پارکینگ منزل",
            "query": "ماشین پرایدم دو نیم سال در پارکینگ منزل خراب بود و بیمه‌اش تمام شده؛ جریمه دیرکرد چطور محاسبه میشه؟",
        },
    ]
    time_machine_snapshots = []
    for jdate, lbl in TIME_MACHINE_DATES:
        iso = jalali_to_gregorian(jdate).isoformat()
        entries = {}
        for tq in tm_queries:
            entries[tq["id"]] = run_agent_query(tq["query"], index=idx, reference_iso=iso, use_llm=False)
        amnesty_car = load_temporal_registry().evaluate_amnesty("car_thirdparty", jdate)
        time_machine_snapshots.append(
            {
                "jalali": jdate,
                "iso": iso,
                "label_fa": lbl,
                "amnesty_state": amnesty_car.state if amnesty_car else "none",
                "days_remaining": amnesty_car.days_remaining if amnesty_car else None,
                "results": entries,
            }
        )

    # Sodour-Yar manifest + real VLM results (if generated) + deterministic fallback fields
    cards_manifest = _load_json(settings.data_dir / "synthetic_cards" / "manifest.json", [])
    vlm_cache = _load_json(gen_dir / "sodour_yar_vlm_results.json", {})
    sodour_cases = []
    for case in cards_manifest:
        cid = case["case_id"]
        if cid in vlm_cache:
            verdict = vlm_cache[cid]
        else:
            verdict = validate_vehicle_card_fields(
                cid,
                VehicleCardFields(
                    plate=case["plate"],
                    vin=case["vin"],
                    brand_model=case["brand_model"],
                    production_year_jalali=case["production_year_jalali"],
                    cylinders=case["cylinders"],
                    usage=case["usage"],
                    fuel_type=case["fuel_type"],
                    color=case["color"],
                    prior_policy_expiry_jalali=case["prior_policy_expiry_jalali"],
                    prior_no_claim_discount_pct=case["prior_no_claim_discount_pct"],
                    claimed_usage_on_order=case["claimed_usage_on_order"],
                ),
                reference_jalali=ref_j,
            ).model_dump()
        sodour_cases.append(
            {
                **case,
                "image_url": f"./synthetic_cards/{cid}.svg",
                "verdict": verdict,
            }
        )

    # Inbox triage items: combine live RTX 4050 LLM showcase runs + deterministic triage for extra real comments
    showcase_runs = []
    llm_benches = eval_report.get("llm_benchmarks", {})
    primary_model = settings.ollama_model
    if primary_model in llm_benches:
        showcase_runs = llm_benches[primary_model].get("runs", [])
    elif llm_benches:
        first_k = next(iter(llm_benches.keys()))
        showcase_runs = llm_benches[first_k].get("runs", [])

    # Add 6 more diverse real comments via deterministic engine so inbox feels rich & operational
    seen_cids = {int(r["comment_id"]) for r in showcase_runs}
    extra_runs = []
    for c in comments:
        if len(extra_runs) >= 12:
            break
        cid = int(c["comment_id"])
        if cid in seen_cids:
            continue
        resp = run_agent_query(c["text"], index=idx, article_title=c.get("article_title", ""), reference_iso=ref_iso, use_llm=False)
        extra_runs.append(
            {
                "comment_id": cid,
                "comment_date_jalali": c.get("date_jalali", ""),
                "article_title": c.get("article_title", ""),
                "article_url": c.get("article_url", ""),
                "comment_text": c["text"],
                "response": resp,
            }
        )
        seen_cids.add(cid)

    # Sodor-Yar v2 Golden Set (7 synthetic vehicle cards for live upload + offline 9-rule evaluation)
    sodour_golden_cases = load_golden_cases()
    sodour_bench = _load_json(gen_dir / "sodour_yar_v2_benchmark.json", None)

    bundle = {
        "meta": {
            "studio_name_fa": "سامانه بومی ایجنتیک و ممیزی GEO بیمه",
            "version": "1.1.0",
            "generated_at_iso": ref_iso,
            "generated_at_jalali": ref_j,
            "hardware_label": f"{settings.gpu_label} • 100% Local Ollama",
            "primary_model": primary_model,
            "disclaimer_fa": "پلتفرم پژوهشی مبتنی بر صفحات عمومی bimeh.com/mag و اسناد کاملاً مصنوعی (Synthetic) — بدون دسترسی به داده خصوصی و بدون وابستگی به API خارجی.",
        },
        "corpus_stats": corpus_stats,
        "temporal_rules": load_temporal_registry().raw,
        "compact_articles": compact_articles,
        "audit_report": audit_report,
        "llms_txt": llms_txt,
        "baselines": [v1_summary, v2_summary],
        "eval_report": {
            k: ({mk: {sk: sv for sk, sv in mv.items() if sk != "runs"} for mk, mv in v.items()} if k == "llm_benchmarks" else v)
            for k, v in eval_report.items()
        },
        "comprehensive_bench": comp_compact,
        "test_md_stress": test_md_compact,
        "inbox_runs": showcase_runs + extra_runs,
        "time_machine": {"queries": tm_queries, "snapshots": time_machine_snapshots},
        "sodour_yar_cases": sodour_cases,
        "sodour_yar_golden_cases": sodour_golden_cases,
        **({"sodour_yar_benchmark": sodour_bench} if sodour_bench else {}),
    }

    pub_data = Path("frontend") / "public" / "data"
    pub_data.mkdir(parents=True, exist_ok=True)
    out_file = pub_data / "studio_bundle.json"
    out_file.write_text(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_kb = round(out_file.stat().st_size / 1024, 1)
    print(f"Exported self-contained GitHub Pages bundle -> {out_file} ({size_kb} KB)")


if __name__ == "__main__":
    main()

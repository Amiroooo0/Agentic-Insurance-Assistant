import os
from typing import Optional
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
from sentence_transformers import SentenceTransformer

from agents.qa_memory import is_expired, search_verified_memory
from agents.rules import MIN_RETRIEVAL_SCORE, evaluate_evidence_gate
from agents.schemas import EvidenceItem, KernelResult, QueryAnalysis

ARTICLE_COLLECTION = "bimeh_mag_temporal"
MAX_EXCERPT_CHARS = 550


def _build_hard_filter(analysis: QueryAnalysis, only_temporal_offers: bool = False) -> Filter:
    must_not = [
        FieldCondition(key="content_type", match=MatchValue(value="branch_directory")),
    ]
    if analysis.must_exclude_post_ids:
        must_not.append(
            FieldCondition(key="post_id", match=MatchAny(any=analysis.must_exclude_post_ids))
        )

    must = []
    if only_temporal_offers:
        must.append(FieldCondition(key="post_id", match=MatchAny(any=[44374, 3955, 3781])))

    return Filter(must=must or None, must_not=must_not)


def _domain_scoped_audit_warnings(evidences: list[EvidenceItem], analysis: QueryAnalysis) -> list[str]:
    """Attaches deterministic content-audit warnings ONLY for post_ids present in this kernel's evidences."""
    pids = {ev.post_id for ev in evidences}
    warnings: list[str] = []
    if analysis.domain_scope == "motorcycle" and 3781 in pids and 3955 in pids:
        warnings.append(
            "ممیزی خودکار: در جدول جریمه روزانه موتورسیکلت ۱۴۰۵ بین مقاله ۳۷۸۱ (۵۱۳۵ / ۶۲۷۵ / ۶۸۹۳ / ۷۴۱۳) "
            "و مقاله ۳۹۵۵ (۵۱۳۶ / ۶۲۸۶ / ۶۸۸۳ / ۷۴۱۵) اختلاف جزئی ۱ تا ۱۱ تومانی وجود دارد."
        )
    if 579 in pids:
        warnings.append(
            "ممیزی خودکار: مقاله ۵۷۹ با عنوان «آپدیت ۱۴۰۵» هنوز جدول جریمه قدیمی سال ۱۴۰۴ را در متن دارد؛ "
            "ملاک نرخ ۱۴۰۵ مقالات ۳۹۵۵ و ۴۴۳۷۴ است."
        )
    if 44374 in pids and analysis.is_amnesty_relevant:
        warnings.append(
            "ممیزی خودکار: در مقاله ۴۴۳۷۴ تیتر و جدول بازه بخشودگی را «۱۲ تا ۳۰ آذر ۱۴۰۵» زده‌اند "
            "اما یک پاراگراف میانی به‌اشتباه «۱۳ آذر تا ۲ دی» نوشته است."
        )
    return warnings


def _run_article_kernel(
    client: QdrantClient,
    embedder: SentenceTransformer,
    analysis: QueryAnalysis,
    kernel_name: str,
    today_jalali: str,
    only_temporal_offers: bool = False,
    max_evidences: int = 3,
    max_per_post: int = 2,
    min_score: float = MIN_RETRIEVAL_SCORE,
) -> KernelResult:
    q_filter = _build_hard_filter(analysis, only_temporal_offers=only_temporal_offers)
    queries = (
        ["طرح بخشودگی ۱۰۰ درصدی جریمه دیرکرد بیمه شخص ثالث آذر ۱۴۰۵ و شرط بیمه‌نامه یک‌ساله"]
        if only_temporal_offers
        else analysis.sub_queries[:2]
    )

    preferred_set = set(analysis.preferred_post_ids)
    candidates_by_key: dict[tuple[int, int], tuple[float, float, dict]] = {}

    for q_text in queries:
        q_vec = embedder.encode(f"query: {q_text}", normalize_embeddings=True).tolist()
        res = client.query_points(
            collection_name=ARTICLE_COLLECTION,
            query=q_vec,
            query_filter=q_filter,
            limit=12,
            with_payload=True,
        )
        for pt in res.points:
            p = dict(pt.payload or {})
            raw_score = float(pt.score)
            bonus = 0.0

            if p.get("effective_year") in ("1405", "1406"):
                bonus += 0.025
            if p.get("post_id") in preferred_set:
                bonus += 0.02
            if p.get("post_id") == 579 and p.get("has_stale_year_ref"):
                bonus -= 0.05
            if p.get("modified_jalali", "") >= "1405/09/01":
                bonus += 0.01

            exp = p.get("expires_jalali")
            if exp:
                if is_expired(exp, today_jalali):
                    if only_temporal_offers:
                        continue  # Drop expired offers completely
                    bonus -= 0.15
                elif analysis.is_amnesty_relevant:
                    bonus += 0.03

            rerank_score = raw_score + bonus
            key = (int(p.get("post_id", 0)), int(p.get("chunk_index", 0)))
            prev = candidates_by_key.get(key)
            if prev is None or rerank_score > prev[1]:
                candidates_by_key[key] = (raw_score, rerank_score, p)

    ranked = sorted(candidates_by_key.values(), key=lambda x: x[1], reverse=True)

    evidences: list[EvidenceItem] = []
    per_post: dict[int, int] = {}
    top_raw_score = 0.0

    for raw_score, _rerank, p in ranked:
        if raw_score < min_score:
            continue
        pid = int(p.get("post_id", 0))
        if per_post.get(pid, 0) >= max_per_post:
            continue
        top_raw_score = max(top_raw_score, raw_score)
        excerpt = (p.get("text") or "").strip()
        if len(excerpt) > MAX_EXCERPT_CHARS:
            excerpt = excerpt[:MAX_EXCERPT_CHARS].rstrip() + "..."
        evidences.append(
            EvidenceItem(
                post_id=pid,
                title=p.get("title", ""),
                url=p.get("url", ""),
                modified_jalali=p.get("modified_jalali", ""),
                effective_year=p.get("effective_year", "unknown"),
                score=round(raw_score, 4),
                excerpt=excerpt,
                is_from_verified_memory=False,
            )
        )
        per_post[pid] = per_post.get(pid, 0) + 1
        if len(evidences) >= max_evidences:
            break

    audit_warnings = _domain_scoped_audit_warnings(evidences, analysis)
    return KernelResult(
        kernel_name=kernel_name,
        domain_scope=analysis.domain_scope,
        found_sufficient_evidence=len(evidences) > 0,
        top_score=round(top_raw_score, 4),
        evidences=evidences,
        audit_warnings=audit_warnings,
        abstain_reason=None if evidences else f"هیچ مستند مرتبط با امتیاز بالای {min_score} در دامنه {analysis.domain_scope} یافت نشد.",
    )


def run_all_kernels(
    client: QdrantClient,
    embedder: SentenceTransformer,
    analysis: QueryAnalysis,
    today_jalali: str = "1405/09/28",
) -> list[KernelResult]:
    """Dispatches all kernels requested by the Router Agent and returns small-context evidence bundles."""
    results: list[KernelResult] = []
    for kname in analysis.target_kernels:
        if kname == "kernel_verified_qa_memory":
            results.append(search_verified_memory(client, embedder, analysis, today_jalali=today_jalali))
        elif kname == "kernel_temporal_offers":
            results.append(
                _run_article_kernel(
                    client,
                    embedder,
                    analysis,
                    kernel_name=kname,
                    today_jalali=today_jalali,
                    only_temporal_offers=True,
                    max_evidences=2,
                    max_per_post=1,
                )
            )
        else:
            results.append(
                _run_article_kernel(
                    client,
                    embedder,
                    analysis,
                    kernel_name=kname,
                    today_jalali=today_jalali,
                    only_temporal_offers=False,
                    max_evidences=3,
                    max_per_post=2,
                )
            )
    return results


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    from agents.qa_memory import store_memory_record
    from agents.router_agent import analyze_query
    from agents.schemas import MemoryRecord

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    embed_model = os.environ.get("EMBED_MODEL", "intfloat/multilingual-e5-base")
    today_jalali = os.environ.get("TODAY_JALALI", "1405/09/28")
    qdrant_url = os.environ.get("QDRANT_URL")

    embedder = SentenceTransformer(embed_model)
    client = QdrantClient(url=qdrant_url) if qdrant_url else QdrantClient(path="./qdrant_db")

    try:
        comments = json.loads(Path("real_comments_candidates.json").read_text(encoding="utf-8"))
        target_ids = {168420, 151557, 167707, 174013, 165296}
        samples = [c for c in comments if c["comment_id"] in target_ids]

        print(f"=== Retrieval Kernels Smoke Test (Today={today_jalali}) ===")
        for c in samples:
            analysis = analyze_query(c["text"], c.get("article_title", ""))
            k_results = run_all_kernels(client, embedder, analysis, today_jalali=today_jalali)
            should_esc, esc_reason = evaluate_evidence_gate(analysis, k_results)
            summary = [
                f"{kr.kernel_name}:pids={[e.post_id for e in kr.evidences]}(top={kr.top_score})"
                for kr in k_results
            ]
            print(f"\nID={c['comment_id']} | domain={analysis.domain_scope} | gate_escalate={should_esc}")
            print("  Kernels:", " | ".join(summary))
            if esc_reason:
                print(f"  Gate Reason: {esc_reason}")

        # Out-of-domain smoke test to confirm Abstain + Empty References gate
        ood_analysis = analyze_query("قیمت بلیط هواپیما تهران استانبول و رزرو هتل ۵ ستاره چقدر است؟")
        ood_results = run_all_kernels(client, embedder, ood_analysis, today_jalali=today_jalali)
        ood_esc, ood_reason = evaluate_evidence_gate(ood_analysis, ood_results)
        print(f"\n[OOD TEST] domain={ood_analysis.domain_scope} | gate_escalate={ood_esc} | top={max((r.top_score for r in ood_results), default=0.0)}")
        print(f"  Gate Reason: {ood_reason}")

        # Isolated in-memory test for Verified QA Memory + Expiry Filtering
        mem_client = QdrantClient(":memory:")
        active_rec = MemoryRecord(
            memory_id="test_active_moto",
            question_fa="جریمه دیرکرد بیمه موتورسیکلت تا چه زمانی بخشیده می‌شود؟",
            answer_fa="طرح بخشودگی ۱۰۰ درصدی جریمه دیرکرد موتورسیکلت تا ۳۰ آذر ۱۴۰۵ برای خرید یک‌ساله فعال است.",
            domain_scope="motorcycle",
            intent="delay_penalty_amnesty",
            source_post_ids=[3781, 44374],
            source_max_modified_jalali="1405/09/14",
            expires_jalali="1405/09/30",
            status="verified",
            created_jalali="1405/09/28",
        )
        expired_rec = MemoryRecord(
            memory_id="test_expired_moto",
            question_fa="جریمه دیرکرد بیمه موتورسیکلت تا چه زمانی بخشیده می‌شود؟",
            answer_fa="طرح قدیمی منقضی‌شده.",
            domain_scope="motorcycle",
            intent="delay_penalty_amnesty",
            source_post_ids=[3781],
            source_max_modified_jalali="1405/02/01",
            expires_jalali="1405/02/12",
            status="verified",
            created_jalali="1405/02/01",
        )
        store_memory_record(mem_client, embedder, active_rec)
        store_memory_record(mem_client, embedder, expired_rec)
        mem_analysis = analyze_query("بخشودگی جریمه دیرکرد بیمه موتور سیکلت تا کی هست؟")
        mem_res = search_verified_memory(mem_client, embedder, mem_analysis, today_jalali=today_jalali)
        print(f"\n[MEMORY TEST] hits={len(mem_res.evidences)} (expected 1 active, 0 expired) | urls={[e.url for e in mem_res.evidences]} | top={mem_res.top_score}")
        mem_client.close()
    finally:
        client.close()

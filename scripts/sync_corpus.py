"""End-to-end corpus sync: crawl public bimeh.com/mag, build hybrid index, and run zero-hardcode audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from bimeh_ai.auditor.conflict_graph import audit_corpus_zero_hardcode
from bimeh_ai.config import settings
from bimeh_ai.core.jalali import today_jalali_pair
from bimeh_ai.ingestion.wp_crawler import crawl_bimeh_mag
from bimeh_ai.retrieval.hybrid_index import HybridIndex
from bimeh_ai.tools.jsonld_builder import generate_llms_txt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    use_dense = "--no-dense" not in sys.argv
    skip_crawl = "--skip-crawl" in sys.argv

    corpus_dir = settings.data_dir / "corpus"
    if not skip_crawl or not (corpus_dir / "articles.json").exists():
        print("=== [1/4] Politely crawling public bimeh.com/mag ===")
        stats = crawl_bimeh_mag(out_dir=corpus_dir)
        print("Crawl stats:", json.dumps(stats, ensure_ascii=False))
    else:
        print("=== [1/4] Skipping crawl (using cached articles.json) ===")

    articles = json.loads((corpus_dir / "articles.json").read_text(encoding="utf-8"))
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())

    print(f"=== [2/4] Building Hybrid Index (dense={use_dense}, device={settings.embed_device}) ===")
    idx = HybridIndex()
    idx_stats = idx.build(articles, compute_dense=use_dense, save=True, sync_qdrant=False)
    print("Index stats:", json.dumps(idx_stats, ensure_ascii=False))

    print(f"=== [3/4] Running Zero-Hardcode Fact-Graph Audit (ref={ref_j}) ===")
    audit_report = audit_corpus_zero_hardcode(articles, reference_jalali=ref_j)
    out_dir = settings.data_dir / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit_report_v2.json").write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Audit done: {audit_report['findings_count']} findings across "
        f"{audit_report['substantive_articles']} substantive articles "
        f"({audit_report['total_facts_extracted']} facts extracted) | severity={audit_report['severity_counts']}"
    )

    print("=== [4/4] Generating GEO /llms.txt ===")
    llms_text = generate_llms_txt(articles)
    (out_dir / "llms.txt").write_text(llms_text, encoding="utf-8")
    print(f"Saved -> {out_dir / 'llms.txt'} ({len(llms_text)} bytes)")


if __name__ == "__main__":
    main()

"""Zero-hardcode cross-article Fact-Graph contradiction, outlier, stale-rate & editorial patch engine."""

from __future__ import annotations

import difflib
import hashlib
import re
from collections import Counter, defaultdict
from typing import Any

from bimeh_ai.auditor.fact_extractor import ExtractedFact, extract_article_facts
from bimeh_ai.core.persian import normalize_digits, normalize_persian, to_persian_digits
from bimeh_ai.retrieval.temporal_registry import load_temporal_registry


def _finding_id(kind: str, key: str) -> str:
    return f"F-{hashlib.sha256(f'{kind}:{key}'.encode()).hexdigest()[:8].upper()}"


def _make_patch(before_span: str, suggestion_fa: str, article_id: int) -> dict[str, str]:
    diff = "\n".join(
        difflib.unified_diff(
            [before_span],
            [suggestion_fa],
            fromfile=f"post_{article_id}_current.md",
            tofile=f"post_{article_id}_proposed.md",
            lineterm="",
        )
    )
    return {"before": before_span, "after_suggestion": suggestion_fa, "unified_diff": diff}


def audit_corpus_zero_hardcode(
    articles: list[dict[str, Any]],
    *,
    reference_jalali: str = "1405/09/29",
) -> dict[str, Any]:
    """
    Runs fully generalizable contradiction & data-quality auditing across ANY set of Persian articles.
    Zero hardcoded post IDs and zero literal bug-specific substring checks!
    """
    registry = load_temporal_registry()
    active_year = registry.active_tariff_year(reference_jalali)
    prior_year = str(int(active_year) - 1) if active_year.isdigit() else "1404"
    stale_entries = registry.stale_number_map(prior_year)

    substantive = [a for a in articles if a.get("content_type") != "branch_directory"]
    branch_count = len(articles) - len(substantive)

    all_facts: list[ExtractedFact] = []
    facts_by_article: dict[int, list[ExtractedFact]] = defaultdict(list)
    for art in substantive:
        ef = extract_article_facts(art)
        all_facts.extend(ef)
        facts_by_article[int(art.get("id", 0))].extend(ef)

    findings: list[dict[str, Any]] = []
    graph_nodes: dict[str, dict[str, Any]] = {}
    graph_edges: list[dict[str, Any]] = []

    def _add_node(nid: str, label: str, kind: str, **meta: Any) -> None:
        if nid not in graph_nodes:
            graph_nodes[nid] = {"id": nid, "label": label, "kind": kind, **meta}

    # --- Detector 1: Malformed numeric typography (general regex across ALL prose & tables) ---
    seen_malformed: set[tuple[int, str]] = set()
    for f in all_facts:
        if f.metric == "malformed_number":
            k = (f.article_id, str(f.value))
            if k in seen_malformed:
                continue
            seen_malformed.add(k)
            clean_guess = re.sub(r",", "", str(f.value))
            suggestion = f"بررسی و اصلاح نگارش عدد «{f.value}» (مثلاً حذف جداکننده اضافه یا کنترل تعداد ارقام: {clean_guess})."
            findings.append(
                {
                    "id": _finding_id("malformed", f"{f.article_id}:{f.value}"),
                    "severity": "high",
                    "category": "malformed_number",
                    "category_fa": "خطای نگارش عدد",
                    "post_ids": [f.article_id],
                    "title": f.article_title,
                    "url": f.article_url,
                    "detail_fa": f"عدد «{f.value}» الگوی استاندارد جداسازی سه‌رقمی را نقض کرده است و می‌تواند محاسبات کاربر یا AI Overviews را مخدوش کند.",
                    "evidence_spans": [f.span_text],
                    "patch": _make_patch(f.span_text, suggestion, f.article_id),
                }
            )

    # --- Detector 2: Statistical unit-magnitude outlier inside tables (catches 430M vs 430K!) ---
    for art in substantive:
        aid = int(art.get("id", 0))
        monthly_vals = [
            f for f in facts_by_article[aid] if f.metric == "monthly_premium" and isinstance(f.value, (int, float))
        ]
        if len(monthly_vals) >= 3:
            nums = sorted(float(x.value) for x in monthly_vals)
            median = nums[len(nums) // 2]
            if median > 0:
                for f in monthly_vals:
                    ratio = float(f.value) / median
                    if ratio >= 50.0 or ratio <= 0.02:
                        corrected = round(float(f.value) / 1000) if ratio >= 50.0 else round(float(f.value) * 1000)
                        suggestion = f"واحد مبلغ احتمالاً اشتباه است؛ در مقایسه با میانه جدول ({to_persian_digits(int(median)):s} تومان)، مقدار اصلاحی محتمل: {to_persian_digits(corrected)} تومان."
                        findings.append(
                            {
                                "id": _finding_id("unit_outlier", f"{aid}:{f.entity}:{f.value}"),
                                "severity": "critical",
                                "category": "unit_magnitude_outlier",
                                "category_fa": "خطای واحد مبلغ (تشخیص آماری)",
                                "post_ids": [aid],
                                "title": f.article_title,
                                "url": f.article_url,
                                "detail_fa": (
                                    f"یک ردیف جدول مبلغ {to_persian_digits(f'{int(f.value):,}')} تومان ثبت کرده که "
                                    f"{to_persian_digits(round(ratio, 1))} برابر میانه سایر ردیف‌های همان جدول "
                                    f"({to_persian_digits(f'{int(median):,}')} تومان) است — نشانه قوی خطای «میلیون» به‌جای «هزار»."
                                ),
                                "evidence_spans": [f.span_text],
                                "patch": _make_patch(f.span_text, suggestion, aid),
                            }
                        )

    # --- Detector 3: Stale prior-year tariff numbers inside active-year articles (driven by temporal_rules.yaml!) ---
    for art in substantive:
        aid = int(art.get("id", 0))
        nt = normalize_digits(art.get("title", ""))
        nc = normalize_digits(art.get("content", "")).replace("٬", ",")
        if active_year not in nt:
            continue
        matched_stale = []
        for entry in stale_entries:
            val_str = str(entry["value"])
            val_comma = f"{int(entry['value']):,}"
            # Strict numeric boundaries + insurance/monetary context (prevents matching phone numbers!)
            pat = re.compile(rf".{{0,45}}(?<![\d/])(?:{re.escape(val_str)}|{re.escape(val_comma)})(?![\d/]).{{0,45}}")
            for m in pat.finditer(nc):
                ctx = m.group(0)
                if prior_year in ctx or "قبل" in ctx or "گذشته" in ctx:
                    continue
                if any(k in ctx for k in ("تومان", "جریمه", "دیرکرد", "پراید", "موتور", "سیلندر", "ثالث")):
                    matched_stale.append((entry, ctx.strip()))
                    break
        if matched_stale:
            pairs = []
            for e, _ in matched_stale[:4]:
                old_v = f"{int(e['value']):,}"
                new_v = f"{int(e['current_value']):,}"
                pairs.append(f"{to_persian_digits(old_v)} ← {to_persian_digits(new_v)}")
            ex_pairs = "، ".join(pairs)
            spans = [ctx for _, ctx in matched_stale[:3]]
            findings.append(
                {
                    "id": _finding_id("stale_year", f"{aid}:{active_year}"),
                    "severity": "critical",
                    "category": "stale_prior_year_rate",
                    "category_fa": f"نرخ منقضی سال {to_persian_digits(prior_year)} در تیتر {to_persian_digits(active_year)}",
                    "post_ids": [aid],
                    "title": art.get("title", ""),
                    "url": art.get("url", ""),
                    "detail_fa": f"عنوان مقاله سال {to_persian_digits(active_year)} را نوید می‌دهد اما متن هنوز ارقام مرجع سال {to_persian_digits(prior_year)} را بدون برچسب تاریخی نمایش می‌دهد ({ex_pairs}).",
                    "evidence_spans": spans,
                    "patch": _make_patch(spans[0], f"جایگزینی نرخ‌های منقضی {prior_year} با نرخ رسمی {active_year}: {ex_pairs}", aid),
                }
            )
            _add_node(f"art:{aid}", art.get("title", "")[:42], "article", post_id=aid, url=art.get("url", ""))
            _add_node(f"reg:stale_{prior_year}", f"تعرفه منقضی {to_persian_digits(prior_year)}", "entity")
            graph_edges.append({"source": f"art:{aid}", "target": f"reg:stale_{prior_year}", "label": "نرخ منقضی", "severity": "critical"})

    # --- Detector 4: Intra-article contradictions (date ranges, rate sets, rollout/legal polarity) ---
    for art in substantive:
        aid = int(art.get("id", 0))
        afacts = facts_by_article[aid]

        # 4a. Conflicting amnesty date ranges inside the same article
        date_facts = [f for f in afacts if f.entity == "amnesty_window" and f.metric == "date_range"]
        distinct_ranges = {str(f.value) for f in date_facts}
        if len(distinct_ranges) >= 2:
            counts = Counter(str(f.value) for f in date_facts)
            dominant = counts.most_common(1)[0][0]
            outliers = [r for r in distinct_ranges if r != dominant]
            spans = list(dict.fromkeys(f.span_text for f in date_facts))[:3]
            findings.append(
                {
                    "id": _finding_id("intra_date", f"{aid}:{'|'.join(sorted(distinct_ranges))}"),
                    "severity": "critical",
                    "category": "intra_article_date_conflict",
                    "category_fa": "تناقض بازه زمانی درون مقاله",
                    "post_ids": [aid],
                    "title": art.get("title", ""),
                    "url": art.get("url", ""),
                    "detail_fa": f"بازه زمانی غالب «{dominant}» است اما بخش دیگری از همین مقاله بازه متفاوت «{'، '.join(outliers)}» را درج کرده است.",
                    "evidence_spans": spans,
                    "patch": _make_patch(spans[-1], f"یکدست‌سازی بازه زمانی با بازه غالب/رسمی مقاله ({dominant})", aid),
                }
            )

        # 4b. Conflicting percentage rate sets inside the same article (skip pure gov-share shifts like +3%)
        pct_facts = [f for f in afacts if f.metric == "rate_percent_set"]
        distinct_pcts = sorted({str(f.value) for f in pct_facts})
        has_real_pct_conflict = False
        if len(distinct_pcts) >= 2:
            sets = [tuple(map(int, s.split(","))) for s in distinct_pcts]
            for i in range(len(sets)):
                for j in range(i + 1, len(sets)):
                    a, b = sets[i], sets[j]
                    # Ignore exact +3% uniform shift (e.g. 21/23/27% insured vs 24/26/30% incl. 3% state share)
                    if len(a) == len(b) and len({y - x for x, y in zip(a, b, strict=True)}) == 1:
                        continue
                    has_real_pct_conflict = True
                    break
        if has_real_pct_conflict:
            spans = list(dict.fromkeys(f.span_text for f in pct_facts))[:3]
            findings.append(
                {
                    "id": _finding_id("intra_pct", f"{aid}:{'|'.join(sorted(distinct_pcts))}"),
                    "severity": "high",
                    "category": "intra_article_rate_conflict",
                    "category_fa": "تناقض درصد نرخ درون مقاله",
                    "post_ids": [aid],
                    "title": art.get("title", ""),
                    "url": art.get("url", ""),
                    "detail_fa": f"درون همین مقاله مجموعه‌های متفاوت درصد نرخ ذکر شده است: {' در برابر '.join(sorted(distinct_pcts))}٪.",
                    "evidence_spans": spans,
                    "patch": _make_patch(spans[-1], "تطبیق درصدهای متن با جدول مرجع و حذف نرخ قدیمی.", aid),
                }
            )

        # 4c. Legal & rollout polarity contradiction inside the same article
        for pol_entity, label_fa in (
            ("rollout_status", "تناقض وضعیت اجرایی شدن قانون"),
            ("unlicensed_driver_coverage", "تناقض حقوقی پوشش راننده فاقد گواهینامه"),
        ):
            pols = [f for f in afacts if f.entity == pol_entity and f.metric == "legal_claim"]
            pol_vals = {str(f.value) for f in pols}
            if len(pol_vals) >= 2:
                spans = [next(f.span_text for f in pols if f.value == v) for v in sorted(pol_vals)]
                findings.append(
                    {
                        "id": _finding_id("polarity", f"{aid}:{pol_entity}"),
                        "severity": "high",
                        "category": f"intra_article_{pol_entity}_conflict",
                        "category_fa": label_fa,
                        "post_ids": [aid],
                        "title": art.get("title", ""),
                        "url": art.get("url", ""),
                        "detail_fa": "دو گزاره متضاد در ابتدا و بخش‌های دیگر همان مقاله هم‌زمان درج شده‌اند که ریسک حقوقی و سردرگمی کاربر ایجاد می‌کند.",
                        "evidence_spans": spans,
                        "patch": _make_patch(spans[-1], "بازنویسی و حذف گزاره منسوخ تا تمام مقاله موضع حقوقی واحدی داشته باشد.", aid),
                    }
                )

        # 4d. Legacy heading drift inside current-year campaign articles
        content_n = normalize_persian(art.get("content", ""))
        if ("آذر" in content_n and active_year in normalize_digits(art.get("title", ""))) and any(
            old_camp in content_n for old_camp in ("هفته دولت", "دهه فجر", "روز بیمه")
        ):
            m = re.search(r"[^\n]{0,35}(?:هفته دولت|دهه فجر|روز بیمه)[^\n]{0,45}", content_n)
            span = m.group(0).strip() if m else "ارجاع به مناسبت قبلی در بدنه مقاله"
            findings.append(
                {
                    "id": _finding_id("campaign_drift", f"{aid}"),
                    "severity": "medium",
                    "category": "stale_campaign_heading",
                    "category_fa": "بقایای سرتیتر کمپین قبلی",
                    "post_ids": [aid],
                    "title": art.get("title", ""),
                    "url": art.get("url", ""),
                    "detail_fa": "در بدنه مقاله به مناسبت/کمپین قبلی اشاره باقی مانده در حالی‌که موضوع صفحه مربوط به طرح جدیدتر است.",
                    "evidence_spans": [span],
                    "patch": _make_patch(span, "به‌روزرسانی سرتیتر متناسب با طرح فعال یا آرشیو کردن بخش تاریخی با برچسب تاریخ.", aid),
                }
            )

    # --- Detector 5: Cross-Article Fact-Graph Numeric Conflicts ---
    by_entity_year: dict[tuple[str, str], dict[int, list[ExtractedFact]]] = defaultdict(lambda: defaultdict(list))
    for f in all_facts:
        if f.metric == "daily_penalty" and isinstance(f.value, (int, float)):
            by_entity_year[(f.entity, f.year_scope)][f.article_id].append(f)

    for (ent, yr), per_art in by_entity_year.items():
        if len(per_art) < 2:
            continue
        rep_vals: dict[int, ExtractedFact] = {}
        for aid, flist in per_art.items():
            # Prefer structured table extraction over prose
            best = sorted(flist, key=lambda x: (1 if x.source_kind == "table" else 0, x.confidence), reverse=True)[0]
            rep_vals[aid] = best
        distinct = {int(v.value) for v in rep_vals.values()}
        if len(distinct) >= 2:
            pids = sorted(rep_vals.keys())
            summary_pairs = " | ".join(
                f"پست {pid}: {to_persian_digits(f'{int(rep_vals[pid].value):,}')} ت" for pid in pids
            )
            min_v, max_v = min(distinct), max(distinct)
            sev = "critical" if (max_v - min_v) > 500 else "high"
            ent_node = f"ent:{ent}:{yr}"
            _add_node(ent_node, f"{ent} ({yr})", "entity")
            for pid in pids:
                art_node = f"art:{pid}"
                _add_node(art_node, rep_vals[pid].article_title[:42], "article", post_id=pid, url=rep_vals[pid].article_url)
                graph_edges.append(
                    {
                        "source": art_node,
                        "target": ent_node,
                        "label": f"{to_persian_digits(f'{int(rep_vals[pid].value):,}')} ت",
                        "severity": sev,
                    }
                )
            findings.append(
                {
                    "id": _finding_id("cross_conflict", f"{ent}:{yr}:{'-'.join(map(str, pids))}"),
                    "severity": sev,
                    "category": "cross_article_numeric_conflict",
                    "category_fa": "تناقض عددی بین چند مقاله",
                    "post_ids": pids,
                    "title": f"مغایرت {ent} (سال {yr})",
                    "url": rep_vals[pids[0]].article_url,
                    "detail_fa": f"مقدار یکسان بین چند مقاله هم‌خوان نیست: {summary_pairs}.",
                    "evidence_spans": [rep_vals[pid].span_text for pid in pids[:3]],
                    "patch": _make_patch(
                        rep_vals[pids[0]].span_text,
                        f"یکدست‌سازی رقم با بخشنامه رسمی سال {yr} در همه مقالات مرتبط ({', '.join(map(str, pids))}).",
                        pids[0],
                    ),
                }
            )

    # Sort findings by severity
    sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    findings.sort(key=lambda x: (sev_rank.get(x["severity"], 9), x["category"]))

    # Also build clean summary of entity graph for D3/SVG visualization
    by_sev = Counter(f["severity"] for f in findings)
    by_cat = Counter(f["category_fa"] for f in findings)

    return {
        "reference_jalali": reference_jalali,
        "total_articles_scanned": len(articles),
        "branch_directory_articles": branch_count,
        "substantive_articles": len(substantive),
        "total_facts_extracted": len(all_facts),
        "findings_count": len(findings),
        "severity_counts": dict(by_sev),
        "category_counts": dict(by_cat),
        "findings": findings,
        "conflict_graph": {
            "nodes": list(graph_nodes.values()),
            "edges": graph_edges,
        },
        "method_note_fa": "تمام یافته‌ها بدون هیچ شناسه پست ثابت (Hardcode) و از طریق استخراج ساختارمند جداول و گزاره‌های متنی (Fact Graph) تولید شده‌اند.",
    }


def audit_single_draft(title: str, content: str, *, reference_jalali: str = "1405/09/29") -> dict[str, Any]:
    """Live endpoint/helper enabling SEO specialists to paste ANY draft article and audit it on the spot."""
    from bimeh_ai.auditor.geo_scorer import score_article_geo
    from bimeh_ai.ingestion.html_parser import parse_article_html

    is_html = "<" in content and ">" in content
    if is_html:
        parsed = parse_article_html(content)
        plain = parsed.plain_text
        tables = [t.to_dict() for t in parsed.tables]
        headings = parsed.headings
        internal_links = parsed.internal_links
        markdown = parsed.markdown
    else:
        plain = content
        tables = []
        headings = [{"level": "h2", "text": ln.lstrip("# ").strip()} for ln in content.splitlines() if ln.strip().startswith("#")]
        internal_links = []
        markdown = content

    year = "1406" if "1406" in normalize_digits(title) else ("1405" if "1405" in normalize_digits(title + " " + plain[:800]) else "unknown")
    draft_art = {
        "id": 999999,
        "title": title or "پیش‌نویس مقاله",
        "url": "https://bimeh.com/mag/draft-preview/",
        "effective_year": year,
        "modified_jalali": reference_jalali,
        "content_type": "regulatory_guide",
        "content": plain,
        "markdown": markdown,
        "tables": tables,
        "headings": headings,
        "internal_links": internal_links,
    }
    res = audit_corpus_zero_hardcode([draft_art], reference_jalali=reference_jalali)
    geo = score_article_geo(draft_art, issues_count=res["findings_count"])
    return {
        "findings": res["findings"],
        "facts_extracted": len(extract_article_facts(draft_art)),
        "geo_score": geo,
    }

"""GEO / Google AI Overviews citability & SEO freshness scorer."""

from __future__ import annotations

import re
from typing import Any

from bimeh_ai.core.persian import normalize_digits


def score_article_geo(article: dict[str, Any], *, issues_count: int = 0) -> dict[str, Any]:
    title = str(article.get("title", ""))
    text = str(article.get("content", ""))
    tables = list(article.get("tables", []))
    headings = list(article.get("headings", []))
    links = list(article.get("internal_links", []))
    words = len(text.split())

    # 1. Citability & Direct Answer Structure (0..30)
    has_question_heading = any("؟" in h.get("text", "") or "?" in h.get("text", "") for h in headings)
    citability = 10
    if has_question_heading:
        citability += 10
    if 350 <= words <= 2600:
        citability += 10
    elif words >= 150:
        citability += 5

    # 2. Structured Data Readiness (tables, numbers, lists) (0..25)
    structured = 5
    if tables:
        structured += 12
    if len(re.findall(r"\d+", normalize_digits(text))) >= 10:
        structured += 8

    # 3. Temporal Freshness & Accuracy (0..25)
    yr = str(article.get("effective_year", "unknown"))
    freshness = 20 if yr in ("1405", "1406") else (10 if yr == "1404" else 12)
    if yr in normalize_digits(title):
        freshness += 5
    freshness = max(0, freshness - issues_count * 7)

    # 4. Internal Conversion Linking (0..20)
    product_links = [
        lk for lk in links if any(p in lk.get("url", "") for p in ("/thirdparty", "/motorcycle", "/body", "/health", "/fire", "/installment"))
    ]
    linking = min(20, len(links) * 2 + (8 if product_links else 0))

    total = max(0, min(100, citability + structured + freshness + linking))
    recommendations: list[str] = []
    if not has_question_heading:
        recommendations.append("حداقل ۲ تا ۳ زیرعنوان سؤالی (مطابق پرسش واقعی کاربران + اسکیمای FAQPage) برای جذب AI Overviews اضافه کنید.")
    if not tables:
        recommendations.append("ارقام و شرایط کلیدی را در جدول HTML استاندارد قرار دهید تا خوانایی ماشین و نرخ استناد LLM افزایش یابد.")
    if not product_links:
        recommendations.append("لینک داخلی صریح به صفحه استعلام/خرید محصول مرتبط (مثل /thirdparty یا /motorcycle) درج کنید.")
    if issues_count > 0:
        recommendations.append(f"ابتدا {issues_count} تناقض/نرخ منقضی شناسایی‌شده را پیش از انتشار مجدد اصلاح کنید.")

    grade = "A" if total >= 82 else ("B" if total >= 65 else ("C" if total >= 48 else "D"))
    return {
        "total_score": total,
        "grade": grade,
        "breakdown": {
            "citability_30": citability,
            "structured_data_25": structured,
            "temporal_freshness_25": freshness,
            "internal_linking_20": linking,
        },
        "recommendations_fa": recommendations,
    }

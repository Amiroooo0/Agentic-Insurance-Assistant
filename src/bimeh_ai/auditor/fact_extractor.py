"""Zero-hardcode structured fact extractor over arbitrary Persian insurance articles (tables + prose)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from bimeh_ai.core.jalali import month_name_to_number
from bimeh_ai.core.persian import normalize_digits, normalize_persian


@dataclass
class ExtractedFact:
    article_id: int
    article_title: str
    article_url: str
    entity: str          # Canonical entity bucket (e.g. "car_pride_daily_penalty", "amnesty_window", "dana_plan_5")
    metric: str          # "daily_penalty" | "monthly_premium" | "rate_percent" | "date_range" | "malformed_number" | "legal_claim"
    value: float | str
    unit: str            # "toman" | "percent" | "jalali_range" | "bool" | "raw"
    year_scope: str      # "1404" | "1405" | "1406" | "unknown"
    span_text: str       # Exact excerpt for UI diff highlighting
    source_kind: str     # "table" | "prose" | "heading"
    confidence: float = 0.85

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_id": self.article_id,
            "article_title": self.article_title,
            "article_url": self.article_url,
            "entity": self.entity,
            "metric": self.metric,
            "value": self.value,
            "unit": self.unit,
            "year_scope": self.year_scope,
            "span_text": self.span_text,
            "source_kind": self.source_kind,
            "confidence": self.confidence,
        }


_MONTHS_PAT = "فروردین|اردیبهشت|خرداد|تیر|مرداد|شهریور|مهر|آبان|آذر|دی|بهمن|اسفند"
_DATE_RANGE_RE = re.compile(
    rf"(?P<d1>\d{{1,2}})\s*(?P<m1>{_MONTHS_PAT})?\s*(?:تا|الی)\s*(?:پایان\s*)?(?P<d2>\d{{1,2}})\s*(?P<m2>{_MONTHS_PAT})(?:\s*(?P<yr>14\d{{2}}))?"
)
_MALFORMED_COMMA_RE = re.compile(r"\d{1,3}(?:,\d{1,3}){2,}")
_PCT_LIST_RE = re.compile(r"(?<![\d/])(?P<list>\d{1,2}(?:\s*[،,ویا]+\s*\d{1,2}){1,3})\s*(?:درصد|%)")
_TOMAN_VAL_RE = re.compile(r"(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?P<scale>میلیارد|میلیون|هزار)?\s*تومان")


def _parse_toman(num_str: str, scale: str) -> float:
    val = float(num_str.replace(",", ""))
    if scale == "میلیارد":
        val *= 1_000_000_000
    elif scale == "میلیون":
        val *= 1_000_000
    elif scale == "هزار":
        val *= 1_000
    return val


def _canonical_year(text_norm: str, fallback_year: str) -> str:
    if "1406" in text_norm:
        return "1406"
    if "1405" in text_norm:
        return "1405"
    if "1404" in text_norm:
        return "1404"
    return fallback_year if fallback_year in ("1404", "1405", "1406") else "unknown"


def _classify_vehicle_entity(context_norm: str) -> str | None:
    if "موتور" in context_norm or "سایدکار" in context_norm or "گازی" in context_norm:
        if "گازی" in context_norm:
            return "moto_moped_daily_penalty"
        if "تک سیلندر" in context_norm or "تک‌سیلندر" in context_norm:
            return "moto_single_cyl_daily_penalty"
        if "دو سیلندر" in context_norm or "دنده‌ای دو" in context_norm or "دنده ای دو" in context_norm:
            return "moto_multi_cyl_daily_penalty"
        if "سه چرخ" in context_norm or "سه‌چرخ" in context_norm or "سایدکار" in context_norm:
            return "moto_three_wheel_daily_penalty"
    if "کمتر از 4 سیلندر" in context_norm or "کمتر از چهار سیلندر" in context_norm:
        return "car_lt4_daily_penalty"
    if "پراید" in context_norm or "پیکان" in context_norm or "سپند" in context_norm:
        return "car_pride_daily_penalty"
    if "بیش از 4 سیلندر" in context_norm or "بیش از چهار سیلندر" in context_norm:
        return "car_gt4_daily_penalty"
    if "سایر" in context_norm and ("4 سیلندر" in context_norm or "چهار سیلندر" in context_norm):
        return "car_other4_daily_penalty"
    return None


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!؟\n])\s+", text or "")
    return [p.strip() for p in parts if len(p.strip()) >= 12]


def extract_article_facts(article: dict[str, Any]) -> list[ExtractedFact]:
    """Generalizable extractor producing typed facts from ANY unseen Persian insurance article."""
    aid = int(article.get("id", 0))
    title = str(article.get("title", ""))
    url = str(article.get("url", ""))
    eff_year = str(article.get("effective_year", "unknown"))
    plain = str(article.get("content", ""))
    tables = list(article.get("tables", []))
    facts: list[ExtractedFact] = []

    title_n = normalize_persian(title)
    plain_n = normalize_persian(plain)
    mentions_unlicensed_topic = ("بدون گواهینامه" in plain_n) or ("فاقد گواهینامه" in plain_n)

    # 1. Scan all structured tables (entity-metric-value-unit with exact row context!)
    for tbl in tables:
        headers = [str(h) for h in tbl.get("headers", [])]
        hdr_n = normalize_persian(" ".join(headers))
        for row in tbl.get("rows", []):
            row_str = " | ".join(str(c) for c in row)
            row_n = normalize_persian(row_str)
            row_digits = normalize_digits(row_str).replace("٬", ",")

            # Malformed comma-grouped digits anywhere in tables
            for mm in _MALFORMED_COMMA_RE.finditer(row_digits):
                parts = mm.group(0).split(",")
                if any(len(p) != 3 for p in parts[1:]):
                    facts.append(
                        ExtractedFact(
                            aid, title, url,
                            entity=f"table_cell:{row[0][:28] if row else 'unknown'}",
                            metric="malformed_number",
                            value=mm.group(0),
                            unit="raw",
                            year_scope=_canonical_year(row_n + " " + title_n, eff_year),
                            span_text=row_str[:220],
                            source_kind="table",
                            confidence=0.98,
                        )
                    )

            # Daily penalty tariff rows (car or motorcycle)
            is_penalty_tbl = "جریمه" in hdr_n or "جریمه" in title_n or "روزانه" in hdr_n or "روزانه" in row_n
            if is_penalty_tbl:
                ent = _classify_vehicle_entity(row_n + " " + hdr_n + " " + title_n)
                if ent:
                    for tm in _TOMAN_VAL_RE.finditer(row_digits):
                        val = _parse_toman(tm.group("num"), tm.group("scale") or "")
                        if 2000 <= val <= 150000:  # Realistic daily penalty range in Toman
                            facts.append(
                                ExtractedFact(
                                    aid, title, url,
                                    entity=ent,
                                    metric="daily_penalty",
                                    value=round(val),
                                    unit="toman",
                                    year_scope=_canonical_year(row_n + " " + hdr_n + " " + title_n, eff_year),
                                    span_text=row_str[:220],
                                    source_kind="table",
                                    confidence=0.94,
                                )
                            )
                            break

            # Generic monthly premium / tariff outlier check inside ANY table
            if any(k in hdr_n or k in row_n for k in ("حق بیمه", "حق‌بیمه", "ماهانه", "طرح", "تعهدات")):
                for tm in _TOMAN_VAL_RE.finditer(row_digits):
                    val = _parse_toman(tm.group("num"), tm.group("scale") or "")
                    if val >= 1000:
                        label = re.sub(r"\s+", "_", normalize_persian(row[0])[:24]) if row else "row"
                        is_monthly = "ماهانه" in hdr_n or "ماهانه" in row_n
                        facts.append(
                            ExtractedFact(
                                aid, title, url,
                                entity=f"premium_row:{label}" if is_monthly else f"table_amount:{label}",
                                metric="monthly_premium" if is_monthly else "table_amount",
                                value=round(val),
                                unit="toman",
                                year_scope=_canonical_year(row_n + " " + hdr_n + " " + title_n, eff_year),
                                span_text=row_str[:220],
                                source_kind="table",
                                confidence=0.86,
                            )
                        )

    # 2. Scan prose sentences for malformed numbers, date ranges, percentage lists, and legal polarities
    for sent in _sentences(plain):
        sent_n = normalize_persian(sent)
        sent_d = normalize_digits(sent).replace("٬", ",")

        for mm in _MALFORMED_COMMA_RE.finditer(sent_d):
            parts = mm.group(0).split(",")
            # Filter out legitimate lists like "12,14,18" (where all chunks <= 2 digits)
            if any(len(p) == 3 for p in parts[1:]) and any(len(p) != 3 for p in parts[1:]):
                facts.append(
                    ExtractedFact(
                        aid, title, url,
                        entity="prose_number",
                        metric="malformed_number",
                        value=mm.group(0),
                        unit="raw",
                        year_scope=_canonical_year(sent_n, eff_year),
                        span_text=sent[:240],
                        source_kind="prose",
                        confidence=0.96,
                    )
                )

        # Campaign / amnesty date ranges (skip explicitly historical mentions like "اولین طرح")
        if any(k in sent_n for k in ("بخشودگی", "طرح", "مهلت", "فرصت", "از")) and not any(
            h in sent_n for h in ("اولین طرح", "طرح قبلی", "مرحله اول", "سال گذشته", "در سال 1404")
        ):
            for dm in _DATE_RANGE_RE.finditer(normalize_digits(sent)):
                m2_name = dm.group("m2")
                m1_name = dm.group("m1") or m2_name
                m1 = month_name_to_number(m1_name)
                m2 = month_name_to_number(m2_name)
                if m1 and m2:
                    yr = dm.group("yr") or eff_year
                    d1 = int(dm.group("d1"))
                    d2 = int(dm.group("d2"))
                    if 1 <= d1 <= 31 and 1 <= d2 <= 31:
                        rng = f"{m1:02d}/{d1:02d}..{m2:02d}/{d2:02d}"
                        ent = "amnesty_window" if "بخشودگی" in sent_n or "بخشودگی" in title_n or "جریمه" in title_n else "general_date_window"
                        facts.append(
                            ExtractedFact(
                                aid, title, url,
                                entity=ent,
                                metric="date_range",
                                value=rng,
                                unit="jalali_range",
                                year_scope=yr if yr in ("1404", "1405", "1406") else eff_year,
                                span_text=sent[:240],
                                source_kind="prose",
                                confidence=0.88,
                            )
                        )

        # Percentage rate tuples (generalized — ignore subsets & year tails!)
        for pm in _PCT_LIST_RE.finditer(sent_d):
            if "سهم دولت" in sent_n or "با احتساب سهم" in sent_n:
                continue
            nums = sorted({int(x) for x in re.findall(r"(?<!\d)\d{1,2}(?!\d)", pm.group("list")) if 1 <= int(x) <= 99})
            if len(nums) >= 3 and any(k in sent_n for k in ("نرخ", "حق بیمه", "فرانشیز")):
                facts.append(
                    ExtractedFact(
                        aid, title, url,
                        entity="stated_rate_set",
                        metric="rate_percent_set",
                        value=",".join(map(str, nums)),
                        unit="percent_set",
                        year_scope=_canonical_year(sent_n, eff_year),
                        span_text=sent[:240],
                        source_kind="prose",
                        confidence=0.85,
                    )
                )

        # Daily penalty numbers in prose too (if table missing or article embeds rates in text)
        if "جریمه" in sent_n or "روزانه" in sent_n:
            ent = _classify_vehicle_entity(sent_n + " " + title_n)
            if ent:
                for tm in _TOMAN_VAL_RE.finditer(sent_d):
                    val = _parse_toman(tm.group("num"), tm.group("scale") or "")
                    if 2000 <= val <= 150000:
                        facts.append(
                            ExtractedFact(
                                aid, title, url,
                                entity=ent,
                                metric="daily_penalty",
                                value=round(val),
                                unit="toman",
                                year_scope=_canonical_year(sent_n + " " + title_n, eff_year),
                                span_text=sent[:240],
                                source_kind="prose",
                                confidence=0.80,
                            )
                        )
                        break

        # Generalized legal / implementation polarity claims (exclude appraiser finality "نظر ارزیاب ... لازم الاجرا")
        if (
            any(k in sent_n for k in ("اجرایی شده", "آغاز شده", "لازم الاجرا"))
            and "نظر ارزیاب" not in sent_n
            and "اقامه دعوی" not in sent_n
            and not any(neg in sent_n for neg in ("نشده", "نبوده", "آغاز نشده", "اجرایی نشده"))
            and any(subj in sent_n for subj in ("قانون", "مصوبه", "بخشنامه", "ثبت نام", "صدور", "گواهینامه"))
        ):
            facts.append(
                ExtractedFact(
                    aid, title, url,
                    entity="rollout_status",
                    metric="legal_claim",
                    value="active",
                    unit="polarity",
                    year_scope=_canonical_year(sent_n, eff_year),
                    span_text=sent[:240],
                    source_kind="prose",
                    confidence=0.80,
                )
            )
        if any(k in sent_n for k in ("آغاز نشده", "اجرایی نشده", "هنوز فرایند رسمی", "هنوز فرآیند رسمی", "به‌طور عمومی آغاز نشده")):
            facts.append(
                ExtractedFact(
                    aid, title, url,
                    entity="rollout_status",
                    metric="legal_claim",
                    value="not_started",
                    unit="polarity",
                    year_scope=_canonical_year(sent_n, eff_year),
                    span_text=sent[:240],
                    source_kind="prose",
                    confidence=0.82,
                )
            )

        if "بدون گواهینامه" in sent_n or "فاقد گواهینامه" in sent_n:
            if any(p in sent_n for p in ("هیچ خسارتی", "جبران نمی شود", "پرداخت نمی شود")):
                facts.append(
                    ExtractedFact(
                        aid, title, url,
                        entity="unlicensed_driver_coverage",
                        metric="legal_claim",
                        value="no_payout",
                        unit="polarity",
                        year_scope=_canonical_year(sent_n, eff_year),
                        span_text=sent[:240],
                        source_kind="prose",
                        confidence=0.86,
                    )
                )
            elif any(p in sent_n for p in ("پرداخت", "بازیافت", "پس می گیرد")):
                facts.append(
                    ExtractedFact(
                        aid, title, url,
                        entity="unlicensed_driver_coverage",
                        metric="legal_claim",
                        value="pay_and_recourse",
                        unit="polarity",
                        year_scope=_canonical_year(sent_n, eff_year),
                        span_text=sent[:240],
                        source_kind="prose",
                        confidence=0.84,
                    )
                )
        elif mentions_unlicensed_topic and any(p in sent_n for p in ("پرداخت", "بازیافت", "پس می گیرد")) and "زیان دیده" in sent_n:
            facts.append(
                ExtractedFact(
                    aid, title, url,
                    entity="unlicensed_driver_coverage",
                    metric="legal_claim",
                    value="pay_and_recourse",
                    unit="polarity",
                    year_scope=_canonical_year(sent_n, eff_year),
                    span_text=sent[:240],
                    source_kind="prose",
                    confidence=0.80,
                )
            )

    return facts


@dataclass
class ArticleAuditInput:
    title: str
    content: str
    url: str = ""
    tables: list[dict[str, Any]] = field(default_factory=list)
    effective_year: str = "1405"
    id: int = 0

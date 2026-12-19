import re
from typing import Optional
from agents.schemas import DomainScope, KernelResult, QueryAnalysis, RuleCheckReport

DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک")

# Minimum cosine similarity required to trust retrieval without human escalation
MIN_RETRIEVAL_SCORE = 0.80

# Known post groups to prevent cross-domain contamination (e.g. motorcycle vs car)
MOTORCYCLE_POST_IDS = {3781, 11609, 28369, 38144, 38174, 24443}
CAR_ONLY_PENALTY_POST_IDS = {3955}
BODY_INSURANCE_POST_IDS = {5207, 3343}
HEALTH_POST_IDS = {5316, 23453, 3522}

ALLOWED_URLS = {
    "https://bimeh.com/thirdparty": "استعلام و خرید بیمه شخص ثالث",
    "https://bimeh.com/motorcycle": "استعلام و خرید بیمه شخص ثالث موتورسیکلت",
    "https://bimeh.com/body": "استعلام و خرید آنلاین بیمه بدنه",
    "https://bimeh.com/health": "مقایسه و خرید بیمه درمان تکمیلی",
    "https://bimeh.com/installment/thirdparty": "خرید اقساطی بیمه شخص ثالث",
    "https://bimeh.com/fire": "استعلام و خرید بیمه آتش‌سوزی",
    "https://bimeh.com/sanhab-inquiry": "استعلام اصالت بیمه‌نامه از سنهاب",
    "https://bimeh.com/contact": "تماس با پشتیبانی شبانه‌روزی (۰۲۱-۴۳۷۲)",
}

# Stale 1404 daily penalty numbers that must NEVER be presented as 1405 rates
STALE_1404_NUMBERS = ("18355", "18,355", "21495", "21,495", "3833", "3,833", "4692", "4,692")


def norm(text: str) -> str:
    return (text or "").translate(DIGIT_MAP).replace("\u200c", " ").strip()


def resolve_locked_cta(analysis: QueryAnalysis, force_escalate: bool) -> tuple[str, str]:
    """Deterministically locks the CTA URL so small LLMs cannot hallucinate wrong product links."""
    if force_escalate or analysis.is_injury_or_no_crooki or analysis.is_private_panel_support:
        url = "https://bimeh.com/contact"
        return url, ALLOWED_URLS[url]

    if analysis.domain_scope == "motorcycle":
        url = "https://bimeh.com/motorcycle"
        return url, ALLOWED_URLS[url]
    if analysis.domain_scope == "car_body":
        url = "https://bimeh.com/body"
        return url, ALLOWED_URLS[url]
    if analysis.domain_scope == "health":
        url = "https://bimeh.com/health"
        return url, ALLOWED_URLS[url]
    if "قسط" in analysis.normalized_query or "اقساط" in analysis.normalized_query:
        url = "https://bimeh.com/installment/thirdparty"
        return url, ALLOWED_URLS[url]

    url = "https://bimeh.com/thirdparty"
    return url, ALLOWED_URLS[url]


def get_domain_post_filters(domain_scope: DomainScope) -> tuple[list[int], list[int]]:
    """Returns (must_exclude_post_ids, preferred_post_ids) for hard pre-filtering in Qdrant."""
    if domain_scope == "motorcycle":
        return sorted(CAR_ONLY_PENALTY_POST_IDS | BODY_INSURANCE_POST_IDS | HEALTH_POST_IDS), [3781, 11609, 44374]
    if domain_scope == "car_thirdparty":
        return sorted(MOTORCYCLE_POST_IDS | HEALTH_POST_IDS), [3955, 44374, 3925, 37255, 11629]
    if domain_scope == "car_body":
        return sorted(MOTORCYCLE_POST_IDS | HEALTH_POST_IDS), [5207, 3343]
    if domain_scope == "health":
        return sorted(MOTORCYCLE_POST_IDS | BODY_INSURANCE_POST_IDS), [5316, 23453, 3522]
    return [], []


def evaluate_evidence_gate(analysis: QueryAnalysis, kernel_results: list[KernelResult]) -> tuple[bool, Optional[str]]:
    """
    Hard pre-generation gate:
    If no kernel found grounded evidence above threshold, or the case is sensitive/private,
    short-circuit to human escalation with empty references instead of letting the LLM guess.
    """
    if analysis.is_private_panel_support:
        return True, "جزئیات پنل خصوصی کاربری در مقالات عمومی مجله مستند نیست و نیازمند پیگیری پشتیبانی ۰۲۱-۴۳۷۲ است."
    if analysis.is_injury_or_no_crooki:
        return True, "پرونده خسارت جانی یا نبود کروکی نیازمند بررسی کارشناس خسارت و مستندات رسمی (پلیس/اورژانس/پزشکی قانونی) است."

    all_evidences = [ev for kr in kernel_results for ev in kr.evidences]
    best_score = max((kr.top_score for kr in kernel_results), default=0.0)
    if not all_evidences or best_score < MIN_RETRIEVAL_SCORE:
        return True, "مستند کافی با تطابق بالا در پایگاه دانش عمومی یافت نشد؛ برای جلوگیری از پاسخ غیردقیق به کارشناس ارجاع شد."

    return False, None


def evaluate_final_answer_rules(
    analysis: QueryAnalysis,
    faq_question_fa: str,
    answer_fa: str,
    effective_date_note_fa: str,
    used_source_ids: list[int],
    available_post_ids: set[int],
    confidence: str,
    needs_human_escalation: bool,
) -> RuleCheckReport:
    """Final deterministic Decision Gate applied before accepting any generated answer."""
    critical: list[str] = []
    minor: list[str] = []
    ans_n = norm(answer_fa)
    note_n = norm(effective_date_note_fa)
    q = (faq_question_fa or "").strip()

    # 1. Grounding & Citation Rules
    if not needs_human_escalation and not used_source_ids:
        critical.append("missing_citation: پاسخ غیراَرجاعی باید حداقل یک منبع معتبر (post_id) داشته باشد.")
    invalid_ids = [pid for pid in used_source_ids if pid not in available_post_ids]
    if invalid_ids:
        critical.append(f"invalid_citation: شناسه‌های ناموجود در شواهد بازیابی‌شده: {invalid_ids}")
    forbidden_cited = [pid for pid in used_source_ids if pid in set(analysis.must_exclude_post_ids)]
    if forbidden_cited:
        critical.append(f"cross_domain_leak: استناد به مقالات خارج از دامنه ({analysis.domain_scope}): {forbidden_cited}")

    # 2. Anti-Hallucination & Prompt-Leak Rules
    if re.search(r"سند\s*[0-9]+", ans_n):
        critical.append("prompt_leak: عبارت «سند ۱/۲» در متن پاسخ عمومی مجاز نیست.")
    if "جدول زیر" in ans_n or "مطابق جدول" in ans_n:
        critical.append("dangling_table_ref: ارجاع ناقص به «جدول زیر» در پاسخ مستقل مجاز نیست.")
    if "بخشودگی بیمه بدنه" in ans_n or "بخشودگی بیمه بدنه" in note_n:
        critical.append("body_amnesty_hallucination: بیمه بدنه جریمه دیرکرد و بخشودگی ندارد.")
    if not analysis.is_amnesty_relevant and ("بخشودگی" in ans_n or "بخشودگی" in note_n):
        critical.append("amnesty_overtrigger: این پرسش درباره بخشودگی دیرکرد نیست؛ اشاره به بخشودگی باید حذف شود.")

    ans_digits = ans_n.replace(",", "").replace("٬", "")
    if analysis.domain_scope == "car_thirdparty" and ("چهار سیلندر" in ans_n or "4 سیلندر" in ans_n):
        if ("20539" in ans_digits or "32240" in ans_digits) and "کمتر از" not in ans_n and "بیش از" not in ans_n:
            critical.append(
                "misread_4cyl_rate: ارقام ۲۰٬۵۳۹ (کمتر از ۴ سیلندر) و ۳۲٬۲۴۰ (بیش از ۴ سیلندر) را به‌جای نرخ خودروی ۴ سیلندر (پراید ۲۴٬۵۹۵ و سایر ۴ سیلندر ۲۸٬۷۹۴ تومان) ننویس."
            )

    for stale in STALE_1404_NUMBERS:
        if stale in ans_n and "1404" not in ans_n and "قدیم" not in ans_n:
            critical.append(f"stale_1404_rate: نرخ قدیمی سال ۱۴۰۴ ({stale}) وارد پاسخ شده است.")

    # 3. FAQ / SEO Formatting Rules
    if ("؟" not in q and "?" not in q) or q.startswith("سلام") or len(q) > 155:
        critical.append("invalid_faq_question: صورت سؤال FAQ باید کوتاه، بدون سلام و دارای علامت سؤال باشد.")

    # 4. Escalation & Confidence Consistency
    if needs_human_escalation and confidence == "high":
        critical.append("confidence_mismatch: در حالت ارجاع به کارشناس، سطح اطمینان نباید high باشد.")

    if not (effective_date_note_fa or "").strip():
        minor.append("empty_date_note: یادداشت تاریخ اعتبار خالی است.")

    force_escalate = analysis.is_injury_or_no_crooki or analysis.is_private_panel_support or (
        not used_source_ids and len(available_post_ids) == 0
    )
    locked_url, locked_label = resolve_locked_cta(analysis, force_escalate or needs_human_escalation)

    return RuleCheckReport(
        passed=(len(critical) == 0),
        force_escalate=force_escalate,
        critical_violations=critical,
        minor_warnings=minor,
        locked_cta_url=locked_url,
        locked_cta_label_fa=locked_label,
    )

import json
from pathlib import Path
from agents.rules import get_domain_post_filters, norm
from agents.schemas import DomainScope, IntentType, QueryAnalysis

MOTO_KW = ("موتور", "متور", "موتورسیکلت", "راکب")
BODY_KW = ("بیمه بدنه", "بازدید بدنه", "بازدید مشتری", "بازدید آنلاین", "عکس های که آنلاین", "عکس‌های")
HEALTH_KW = ("تکمیلی", "عمل چشم", "لیزیک", "لازک", "دندانپزشکی", "بیمارستان", "لنز", "icl", "دیوپتر")
CAR_KW = ("ماشین", "خودرو", "سواری", "پراید", "پژو", "شخص ثالث", "ثالث", "کامیون")

AMNESTY_KW = ("بخشودگی", "بخشوده", "بخشش", "دیرکرد", "جریمه", "تمدید", "پارکینگ")
INJURY_KW = ("شکستگی", "مهره", "خسارت جانی", "جرحی", "بینی", "دیه", "فوت", "اورژانس")
SUPPORT_KW = ("عکس های که آنلاین", "مشاهده کنم", "پنل کاربری", "کد پیگیری", "اپلود")


def detect_domain(text_n: str, article_title_n: str = "") -> DomainScope:
    # Prioritize explicit mentions in the user's comment before falling back to article title
    if any(k in text_n for k in MOTO_KW):
        return "motorcycle"
    if any(k in text_n for k in HEALTH_KW):
        return "health"
    if any(k in text_n for k in BODY_KW):
        return "car_body"
    if any(k in text_n for k in CAR_KW):
        return "car_thirdparty"

    # Fallback to article title context if user comment omitted the noun
    if any(k in article_title_n for k in MOTO_KW):
        return "motorcycle"
    if any(k in article_title_n for k in HEALTH_KW):
        return "health"
    if any(k in article_title_n for k in BODY_KW):
        return "car_body"
    if any(k in article_title_n for k in CAR_KW):
        return "car_thirdparty"
    return "general"


def detect_intent(text_n: str, domain: DomainScope) -> tuple[IntentType, bool, bool, bool]:
    is_support = any(k in text_n for k in SUPPORT_KW)
    is_injury_no_crooki = any(k in text_n for k in INJURY_KW) and (
        "کروکی" in text_n or "ندارم" in text_n or "فوت" in text_n or "گواهی" in text_n
    )
    is_amnesty = any(k in text_n for k in AMNESTY_KW) and domain != "car_body"

    if is_support:
        return "inspection_panel_support", False, False, True
    if is_injury_no_crooki:
        return "accident_injury_claim", False, True, False
    if is_amnesty:
        return "delay_penalty_amnesty", True, False, False
    if "تصادف" in text_n or "خسارت" in text_n:
        return "accident_property_claim", False, False, False
    if any(k in text_n for k in ("هزینه", "قیمت", "پوشش", "تعهدات", "سقف", "پرداخت")):
        return "coverage_and_tariff", False, False, False
    return "general_inquiry", False, False, False


def build_sub_queries(raw_query: str, domain: DomainScope, intent: IntentType) -> list[str]:
    sub_queries = [raw_query.strip()]
    if intent == "delay_penalty_amnesty":
        if domain == "motorcycle":
            sub_queries.append("جریمه دیرکرد روزانه و سالانه بیمه شخص ثالث موتورسیکلت ۱۴۰۵ و شرایط بخشودگی")
        else:
            sub_queries.append("نحوه محاسبه جریمه دیرکرد بیمه شخص ثالث خودرو ۱۴۰۵ سقف ۳۶۵ روز و بخشودگی")
    elif intent == "accident_injury_claim":
        sub_queries.append("پوشش حوادث راننده مقصر بیمه شخص ثالث ۱۴۰۵ و دریافت خسارت جانی بدون کروکی")
    elif intent == "inspection_panel_support":
        sub_queries.append("روش بازدید آنلاین بیمه بدنه توسط مشتری و پشتیبانی بیمه‌دات‌کام")
    return sub_queries


def select_kernels(domain: DomainScope, intent: IntentType) -> list[str]:
    kernels = [f"kernel_{domain}"]
    if intent == "delay_penalty_amnesty":
        kernels.append("kernel_temporal_offers")
    kernels.append("kernel_verified_qa_memory")
    return list(dict.fromkeys(kernels))


def analyze_query(raw_query: str, article_title: str = "") -> QueryAnalysis:
    text_n = norm(raw_query)
    title_n = norm(article_title)
    domain = detect_domain(text_n, title_n)
    intent, is_amnesty, is_injury, is_support = detect_intent(text_n, domain)
    exclude_ids, prefer_ids = get_domain_post_filters(domain)
    sub_queries = build_sub_queries(raw_query, domain, intent)
    kernels = select_kernels(domain, intent)

    return QueryAnalysis(
        raw_query=raw_query,
        normalized_query=text_n,
        domain_scope=domain,
        intent=intent,
        sub_queries=sub_queries,
        target_kernels=kernels,
        is_amnesty_relevant=is_amnesty,
        is_injury_or_no_crooki=is_injury,
        is_private_panel_support=is_support,
        must_exclude_post_ids=exclude_ids,
        preferred_post_ids=prefer_ids,
    )


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    comments_path = Path("real_comments_candidates.json")
    if not comments_path.exists():
        raise SystemExit("real_comments_candidates.json not found in repo root.")

    comments = json.loads(comments_path.read_text(encoding="utf-8"))
    target_ids = {168420, 151557, 167707, 174013, 165296}
    samples = [c for c in comments if c["comment_id"] in target_ids]

    print(f"=== Router Agent Smoke Test ({len(samples)} golden comments) ===")
    for c in samples:
        res = analyze_query(c["text"], c.get("article_title", ""))
        print(
            f"ID={c['comment_id']} | domain={res.domain_scope:14s} | intent={res.intent:24s} "
            f"| exclude={res.must_exclude_post_ids} | kernels={res.target_kernels}"
        )

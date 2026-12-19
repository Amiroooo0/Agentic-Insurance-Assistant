import json
import os
import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ARTICLES_FILE = "bimeh_mag_articles_full.json" if os.path.exists("bimeh_mag_articles_full.json") else "bimeh_mag_articles.json"
RESULTS_FILE = "demo_seo_results.json"

DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک")


def norm(s: str) -> str:
    return (s or "").translate(DIGIT_MAP).replace("\u200c", " ").replace("٬", ",")


def is_branch_dir(art: dict) -> bool:
    u = (art.get("url") or "").lower()
    t = art.get("title") or ""
    if ("/claim-iran-" in u and "mobile" not in u and "tracking" not in u) or "/agent-iran-" in u:
        return True
    return any(k in t for k in ("مراکز پرداخت خسارت", "شعب پرداخت خسارت", "شعب و نمایندگی", "جدول کامل شعب"))


def run_content_audit(articles: list[dict]) -> dict:
    by_id = {a["id"]: a for a in articles}
    findings = []

    # 1. جدول جریمه قدیمی ۱۴۰۴ داخل مقاله با عنوان آپدیت ۱۴۰۵ (post 579)
    for a in articles:
        nt, nc = norm(a["title"]), norm(a["content"])
        if "1405" in nt and "18355" in nc and "21495" in nc:
            findings.append({
                "severity": "critical",
                "category": "نرخ منقضی سال ۱۴۰۴",
                "post_id": a["id"],
                "title": a["title"],
                "url": a["url"],
                "detail": "تیتر مقاله «آپدیت ۱۴۰۵» است و متن اصلی دیه ۲.۸ میلیارد تومانی ۱۴۰۵ را دارد، اما جدول جریمه روزانه داخل همان صفحه هنوز ارقام ۱۴۰۴ (پراید ۱۸٬۳۵۵ و سایر ۴ سیلندر ۲۱٬۴۹۵ تومان) را نمایش می‌دهد.",
            })

    # 2. اختلاف نرخ جریمه روزانه موتور بین 3781 و 3955
    if 3781 in by_id and 3955 in by_id:
        c1, c2 = norm(by_id[3781]["content"]), norm(by_id[3955]["content"])
        if "5135" in c1 and "6275" in c1 and "5136" in c2 and "6286" in c2:
            findings.append({
                "severity": "high",
                "category": "تناقض عددی بین دو مقاله",
                "post_id": "3781 ↔ 3955",
                "title": "مقایسه نرخ جریمه روزانه موتورسیکلت ۱۴۰۵",
                "url": by_id[3781]["url"],
                "detail": "مقاله ۳۷۸۱ ارقام (۵٬۱۳۵ / ۶٬۲۷۵ / ۶٬۸۹۳ / ۷٬۴۱۳ تومان) را ثبت کرده، اما مقاله ۳۹۵۵ ارقام (۵٬۱۳۶ / ۶٬۲۸۶ / ۶٬۸۸۳ / ۷٬۴۱۵ تومان) را آورده است.",
            })

    # 3. تیتر کهنه «هفته دولت» در مقاله 3781
    if 3781 in by_id and "هفته دولت" in by_id[3781]["content"] and "12 تا 30 آذر" in norm(by_id[3781]["content"]):
        findings.append({
            "severity": "medium",
            "category": "سرتیتر تاریخ‌گذشته",
            "post_id": 3781,
            "title": by_id[3781]["title"],
            "url": by_id[3781]["url"],
            "detail": "متن مقاله درباره طرح بخشودگی ۱۲ تا ۳۰ آذر ۱۴۰۵ است، اما یکی از سرتیترهای داخلی هنوز «بخشودگی به مناسبت هفته دولت» باقی مانده است.",
        })

    
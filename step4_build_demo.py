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

    # 4. خطای واحد «۴۳۰ میلیون تومان» در طرح ۵ تکمیلی دانا (23453)
    for a in articles:
        if "430 میلیون تومان" in norm(a["content"]):
            findings.append({
                "severity": "critical",
                "category": "خطای واحد مبلغ",
                "post_id": a["id"],
                "title": a["title"],
                "url": a["url"],
                "detail": "حق‌بیمه ماهانه طرح ۵ بیمه تکمیلی دانا در جدول به‌اشتباه «۴۳۰ میلیون تومان» (به‌جای ۴۳۰ هزار تومان) ثبت شده است.",
            })

    # 5. تناقض تاریخ شروع و پایان بخشودگی در 44374
    for a in articles:
        nc = norm(a["content"])
        if "12 آذر تا پایان 30 آذر" in nc and "13 آذر تا 2 دی" in nc:
            findings.append({
                "severity": "critical",
                "category": "تناقض بازه زمانی درون مقاله",
                "post_id": a["id"],
                "title": a["title"],
                "url": a["url"],
                "detail": "تیتر، خلاصه و جدول بازه طرح را «۱۲ تا ۳۰ آذر ۱۴۰۵» نوشته‌اند، اما در یک مثال داخل متن به‌اشتباه «۱۳ آذر تا ۲ دی» درج شده است.",
            })

    # 6. خطاهای تایپی و متناقض در مقاله مشاغل آزاد 5037
    if 5037 in by_id:
        nc = norm(by_id[5037]["content"])
        issues = []
        if re.search(r"2,061,5,682", nc):
            issues.append("رقم جدول نرخ ۱۲٪ به‌اشتباه «۲٬۰۶۱٬۵٬۶۸۲ تومان» تایپ شده")
        if "14، 16 یا 18 درصد" in nc and "12، 14 و 18 درصد" in nc:
            issues.append("در یک پاراگراف نرخ‌ها «۱۴، ۱۶ یا ۱۸٪» و در جدول/خلاصه «۱۲، ۱۴ و ۱۸٪» آمده")
        if "246 هزار تومان" in nc and "932 هزار تومان" in nc:
            issues.append("یک پاراگراف هنوز بازه قدیمی ۱.۲۴ تا ۱.۹۳ میلیون تومان را نمایش می‌دهد")
        if issues:
            findings.append({
                "severity": "high",
                "category": "تناقض و خطای تایپی چندگانه",
                "post_id": 5037,
                "title": by_id[5037]["title"],
                "url": by_id[5037]["url"],
                "detail": "؛ ".join(issues) + ".",
            })

    # 7. تناقض اجرای قانون گواهینامه موتور بانوان (38174)
    if 38174 in by_id:
        nc = norm(by_id[38174]["content"])
        if "15 آذر 1405 اجرایی شده" in nc and "هنوز فرایند رسمی ثبت نام" in nc:
            findings.append({
                "severity": "high",
                "category": "تناقض آغاز و پایان مقاله",
                "post_id": 38174,
                "title": by_id[38174]["title"],
                "url": by_id[38174]["url"],
                "detail": "ابتدای مقاله می‌گوید قانون از ۱۵ آذر ۱۴۰۵ اجرایی شده، اما بخش پایانی همان صفحه هنوز می‌نویسد ثبت‌نام و صدور به‌طور عمومی آغاز نشده است.",
            })

    # 8. تناقض راننده فاقد گواهینامه در 3925
    if 3925 in by_id:
        nc = norm(by_id[3925]["content"])
        if "هیچ خساراتی را جبران نمی کند" in nc and "خسارت مالی و جانی فرد زیان دیده از سمت بیمه پرداخت خواهد شد" in nc:
            findings.append({
                "severity": "high",
                "category": "تناقض حقوقی درون صفحه",
                "post_id": 3925,
                "title": by_id[3925]["title"],
                "url": by_id[3925]["url"],
                "detail": "در یک بخش صریحاً نوشته شده بیمه خسارت زیان‌دیده را پرداخت و از مقصر پس می‌گیرد، اما دو بخش دیگر می‌نویسند برای افراد فاقد گواهینامه «هیچ خسارتی جبران نمی‌شود».",
            })

    branch_count = sum(1 for a in articles if is_branch_dir(a))
    return {
        "total_articles_scanned": len(articles),
        "branch_directory_articles": branch_count,
        "substantive_articles": len(articles) - branch_count,
        "findings_count": len(findings),
        "findings": findings,
    }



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



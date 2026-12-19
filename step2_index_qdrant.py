import json
import os
import re
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

INPUT_FILE = "bimeh_mag_articles_full.json" if os.path.exists("bimeh_mag_articles_full.json") else "bimeh_mag_articles.json"
COLLECTION_NAME = "bimeh_mag_temporal"
EMBED_MODEL = os.environ.get("EMBED_MODEL", "intfloat/multilingual-e5-base")
QDRANT_URL = os.environ.get("QDRANT_URL")

DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک")

def norm(s: str) -> str:
    return (s or "").translate(DIGIT_MAP)

def gregorian_to_jalali(iso_date: str) -> str:
    try:
        gy, gm, gd = map(int, iso_date[:10].split("-"))
    except Exception:
        return ""
    g_d_m = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    gy2 = gy + 1 if gm > 2 else gy
    days = 355666 + (365 * gy) + ((gy2 + 3) // 4) - ((gy2 + 99) // 100) + ((gy2 + 399) // 400) + gd + g_d_m[gm - 1]
    jy = -1595 + (33 * (days // 12053))
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    if days < 186:
        jm = 1 + (days // 31)
        jd = 1 + (days % 31)
    else:
        jm = 7 + ((days - 186) // 30)
        jd = 1 + ((days - 186) % 30)
    return f"{jy:04d}/{jm:02d}/{jd:02d}"

def classify_article(title: str, url: str) -> str:
    u = url.lower()
    if ("/claim-iran-" in u and "mobile" not in u and "tracking" not in u) or "/agent-iran-" in u:
        return "branch_directory"
    if any(k in title for k in ("مراکز پرداخت خسارت", "شعب پرداخت خسارت", "شعب و نمایندگی", "جدول کامل شعب")):
        return "branch_directory"
    if any(k in title for k in ("قانون", "بخشنامه", "دستور جدید", "دیه", "کروکی", "بخشودگی", "دیرکرد", "راننده‌محور", "گواهینامه", "تعهدات", "تکمیلی", "مشاغل آزاد", "بازدید", "انتقال", "عواقب")):
        return "regulatory_guide"
    return "service_guide"

def map_checkout_cta(title: str, url: str) -> tuple[str, str]:
    t = title
    if "بدنه" in t and ("بازدید" in t or "بیمه بدنه" in t):
        return "https://bimeh.com/body", "استعلام و خرید آنلاین بیمه بدنه"
    if "موتور" in t:
        return "https://bimeh.com/motorcycle", "استعلام و خرید بیمه شخص ثالث موتورسیکلت"
    if any(k in t for k in ("تکمیلی", "درمان", "چشم", "دانا")):
        return "https://bimeh.com/health", "مقایسه و خرید بیمه درمان تکمیلی"
    if "اقساط" in t or "قسط" in t:
        return "https://bimeh.com/installment/thirdparty", "خرید اقساطی بیمه شخص ثالث"
    if "آتش" in t:
        return "https://bimeh.com/fire", "استعلام و خرید بیمه آتش‌سوزی"
    if "استعلام" in t and "کروکی" not in t and "مالیات" not in t:
        return "https://bimeh.com/sanhab-inquiry", "استعلام اصالت بیمه‌نامه از سنهاب"
    return "https://bimeh.com/thirdparty", "استعلام و خرید آنلاین بیمه شخص ثالث"

def detect_effective_year(title: str, text: str, modified_jalali: str) -> str:
    nt = norm(title)
    if "1406" in nt:
        return "1406"
    if "1405" in nt or "1405" in norm(text[:1200]):
        return "1405"
    if modified_jalali.startswith("1405"):
        return "1405"
    return "unknown"

def detect_expiry_jalali(title: str, text: str) -> str | None:
    head = norm(title + " " + text[:1500])
    if "بخشودگی" in head and "30 آذر" in head and "1405" in head:
        return "1405/09/30"
    return None

def clean_and_chunk(content: str, max_chars: int = 850, overlap_lines: int = 2) -> list[str]:
    drop_exact = {"فهرست مطالب", "Toggle"}
    lines = [ln.strip() for ln in (content or "").splitlines() if ln.strip() and ln.strip() not in drop_exact]
    chunks, buf, buf_len = [], [], 0
    for ln in lines:
        if buf_len + len(ln) > max_chars and buf:
            chunks.append("\n".join(buf))
            tail = buf[-overlap_lines:] if overlap_lines > 0 else []
            buf = list(tail)
            buf_len = sum(len(x) for x in buf)
        buf.append(ln)
        buf_len += len(ln)
    if buf:
        chunks.append("\n".join(buf))
    return chunks


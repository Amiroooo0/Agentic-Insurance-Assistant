import datetime
import json
import os
import re
import sys
from typing import Literal, Optional

os.environ.setdefault("HF_HUB_OFFLINE", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import requests
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "bimeh_mag_temporal"
EMBED_MODEL = os.environ.get("EMBED_MODEL", "intfloat/multilingual-e5-base")
QDRANT_URL = os.environ.get("QDRANT_URL")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3:4b")

TODAY_ISO = os.environ.get("TODAY_ISO", "2026-12-19")
TODAY_JALALI = os.environ.get("TODAY_JALALI", "1405/09/28")

DEFAULT_COMMENT_IDS = [168420, 151557, 167707, 174013, 165296]
TARGET_COMMENT_IDS = (
    [int(x.strip()) for x in os.environ["COMMENT_IDS"].split(",") if x.strip()]
    if os.environ.get("COMMENT_IDS")
    else DEFAULT_COMMENT_IDS
)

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

AMNESTY_KEYWORDS = ("بخشودگی", "بخشوده", "بخشش", "دیرکرد", "جریمه", "تمدید", "پارکینگ")
INJURY_KEYWORDS = ("شکستگی", "مهره", "خسارت جانی", "جرحی", "بیمارستان", "بینی", "دیه", "فوت", "اورژانس")
SUPPORT_KEYWORDS = ("عکس های که آنلاین", "عکس‌های", "پنل کاربری", "مشاهده کنم", "کد پیگیری", "اپلود")

DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک")


def norm(s: str) -> str:
    return (s or "").translate(DIGIT_MAP).replace("\u200c", " ")


def is_amnesty_topic(comment_text: str) -> bool:
    t = norm(comment_text)
    return any(k in t for k in AMNESTY_KEYWORDS)


def is_injury_no_crooki_topic(comment_text: str) -> bool:
    t = norm(comment_text)
    return any(k in t for k in INJURY_KEYWORDS) and ("کروکی" in t or "ندارم" in t)


def is_private_support_topic(comment_text: str) -> bool:
    t = norm(comment_text)
    return any(k in t for k in SUPPORT_KEYWORDS)



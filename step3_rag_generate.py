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


def gregorian_to_jalali(iso_date: str) -> str:
    try:
        gy, gm, gd = map(int, iso_date[:10].split("-"))
    except Exception:
        return ""
    g_d_m = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    gy2 = gy + 1 if gm > 2 else gy
    days = (
        355666 + (365 * gy) + ((gy2 + 3) // 4) - ((gy2 + 99) // 100)
        + ((gy2 + 399) // 400) + gd + g_d_m[gm - 1]
    )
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


def jalali_days_diff(target_jalali: str, base_jalali: str) -> Optional[int]:
    try:
        ty, tm, td = map(int, target_jalali.split("/"))
        by, bm, bd = map(int, base_jalali.split("/"))
        if ty != by:
            return None
        doy = lambda m, d: (m - 1) * 31 + d if m <= 6 else 186 + (m - 7) * 30 + d
        return doy(tm, td) - doy(bm, bd)
    except Exception:
        return None


class CommentAnswer(BaseModel):
    faq_question_fa: str = Field(
        ...,
        description="یک سؤال کوتاه، تمیز و بازنویسی‌شده فارسی (زیر ۱۳۰ کاراکتر، بدون سلام و پایان با علامت ؟) مناسب Schema.org FAQPage",
    )
    answer_fa: str = Field(
        ...,
        description="پاسخ فارسی دقیق، تاریخ‌دار و کاربردی (۳ تا ۵ جمله) صرفاً بر اساس متن اسناد و بدون ارجاع به عبارت 'سند 1' یا 'سند 2'",
    )
    temporal_status: Literal[
        "time_sensitive_active_offer",
        "current_1405",
        "mixed_with_historical",
        "needs_human_followup",
    ]
    effective_date_note_fa: str = Field(
        ...,
        description="یادداشت دقیق درباره اعتبار زمانی همین موضوع (اگر مربوط به بخشودگی نیست، هرگز از بخشودگی اسم نبر)",
    )
    recommended_cta_label_fa: str = Field(
        ...,
        description="برچسب کوتاه دکمه فارسی (حداکثر ۶ کلمه؛ هرگز لینک/URL نباشد)",
    )
    recommended_checkout_url: str
    confidence: Literal["high", "medium", "low"]
    needs_human_escalation: bool
    data_quality_warning_fa: Optional[str] = Field(
        default=None,
        description="اگر در اسناد خطای عددی، نرخ قدیمی ۱۴۰۴ یا تناقض وجود دارد بنویس؛ وگرنه null",
    )
    used_source_ids: list[int] = Field(
        ...,
        description="فهرست غیرتکراری post_id اسنادی که دقیقاً در پاسخ استفاده شده‌اند (حداقل ۱ مورد)",
    )


def retrieve_diverse_temporal(
    client: QdrantClient,
    embedder: SentenceTransformer,
    query: str,
    amnesty_flag: bool,
    candidate_limit: int = 24,
    top_k: int = 6,
    max_per_post: int = 2,
) -> list[dict]:
    q_vec = embedder.encode("query: " + query, normalize_embeddings=True).tolist()
    q_filter = Filter(must_not=[FieldCondition(key="content_type", match=MatchValue(value="branch_directory"))])
    res = client.query_points(
        collection_name=COLLECTION_NAME,
        query=q_vec,
        query_filter=q_filter,
        limit=candidate_limit,
        with_payload=True,
    )

    scored = []
    for pt in res.points:
        p = dict(pt.payload)
        bonus = 0.0
        if p.get("effective_year") in ("1405", "1406"):
            bonus += 0.03
        if p.get("post_id") == 579 and p.get("has_stale_year_ref"):
            bonus -= 0.045
        if p.get("modified_jalali", "") >= "1405/09/01":
            bonus += 0.015
        if p.get("expires_jalali") and amnesty_flag:
            diff = jalali_days_diff(p["expires_jalali"], TODAY_JALALI)
            if diff is not None and diff < 0:
                bonus -= 0.15
            elif diff is not None and diff >= 0:
                bonus += 0.03
        elif p.get("post_id") == 44374 and not amnesty_flag:
            bonus -= 0.10  # جلوگیری از آلوده شدن سوالات غیربخشودگی
        p["raw_score"] = round(float(pt.score), 4)
        p["rerank_score"] = round(float(pt.score) + bonus, 4)
        scored.append(p)

    scored.sort(key=lambda x: x["rerank_score"], reverse=True)

    selected = []
    per_post_count: dict[int, int] = {}
    for p in scored:
        pid = p["post_id"]
        if per_post_count.get(pid, 0) >= max_per_post:
            continue
        selected.append(p)
        per_post_count[pid] = per_post_count.get(pid, 0) + 1
        if len(selected) >= top_k:
            break
    return selected


def deterministic_audit_notes(chunks: list[dict]) -> list[str]:
    pids = {c["post_id"] for c in chunks}
    notes = []
    if 3781 in pids and 3955 in pids:
        notes.append(
            "ممیزی خودکار: در جدول جریمه روزانه موتورسیکلت ۱۴۰۵ بین مقاله ۳۷۸۱ (۵۱۳۵ / ۶۲۷۵ / ۶۸۹۳ / ۷۴۱۳ تومان) "
            "و مقاله ۳۹۵۵ (۵۱۳۶ / ۶۲۸۶ / ۶۸۸۳ / ۷۴۱۵ تومان) اختلاف جزئی ۱ تا ۱۱ تومانی وجود دارد."
        )
    if 579 in pids and any(c["post_id"] == 579 and c.get("has_stale_year_ref") for c in chunks):
        notes.append(
            "ممیزی خودکار: مقاله ۵۷۹ با عنوان «آپدیت ۱۴۰۵» هنوز جدول جریمه قدیمی سال ۱۴۰۴ "
            "(پراید ۱۸٬۳۵۵ / سایر ۴ سیلندر ۲۱٬۴۹۵ تومان) را داخل متن دارد؛ مرجع جدیدتر ۱۴۰۵ مقاله ۳۹۵۵ و ۴۴۳۷۴ است."
        )
    if 44374 in pids:
        notes.append(
            "ممیزی خودکار: در مقاله ۴۴۳۷۴، تیتر/خلاصه/جدول بازه بخشودگی را «۱۲ تا ۳۰ آذر ۱۴۰۵» زده "
            "اما یک پاراگراف میانی به‌اشتباه «۱۳ آذر تا ۲ دی» نوشته است."
        )
    return notes


def build_context_block(chunks: list[dict], amnesty_flag: bool) -> str:
    blocks = []
    for idx, ch in enumerate(chunks, 1):
        exp = ch.get("expires_jalali")
        exp_note = ""
        if exp and amnesty_flag:
            diff = jalali_days_diff(exp, TODAY_JALALI)
            if diff is not None and diff >= 0:
                exp_note = f" | وضعیت طرح: فعال تا {exp} ({diff} روز مانده تا پایان مهلت)"
            elif diff is not None and diff < 0:
                exp_note = f" | وضعیت طرح: منقضی‌شده در {exp}"
        stale_flag = " | [هشدار: حاوی ارجاع تاریخی ۱۴۰۲-۱۴۰۴]" if ch.get("has_stale_year_ref") else ""
        header = (
            f"=== منبع با شناسه post_id={ch['post_id']} | عنوان: {ch['title']} "
            f"| بروزرسانی: {ch['modified_jalali']} | سال اعتبار: {ch['effective_year']}"
            f"{exp_note}{stale_flag} | cta_url={ch['checkout_url']} ==="
        )
        blocks.append(f"{header}\n{ch['text']}")
    return "\n\n".join(blocks)


def extract_json_object(raw: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    return cleaned[start : end + 1] if (start != -1 and end != -1 and end > start) else cleaned


def call_ollama_messages(messages: list[dict]) -> CommentAnswer:
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "format": CommentAnswer.model_json_schema(),
        "keep_alive": "15m",
        "options": {"temperature": 0.05, "num_ctx": 8192},
        "messages": messages,
    }
    resp = requests.post(f"{OLLAMA_HOST}/api/chat", json=payload, timeout=240)
    if resp.status_code != 200:
        raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:300]}")
    raw = resp.json().get("message", {}).get("content", "")
    return CommentAnswer.model_validate_json(extract_json_object(raw))


def validate_result(
    parsed: CommentAnswer,
    chunks: list[dict],
    amnesty_flag: bool,
    injury_flag: bool,
    support_flag: bool,
    raw_comment: str,
) -> tuple[list[str], list[str]]:
    critical, minor = [], []
    available_ids = {c["post_id"] for c in chunks}

    if not parsed.used_source_ids:
        critical.append("empty_used_source_ids: حداقل یک post_id معتبر از منابع بازیابی‌شده باید درج شود.")
    bad_ids = [pid for pid in parsed.used_source_ids if pid not in available_ids]
    if bad_ids:
        critical.append(f"invalid_used_source_ids: شناسه‌های نامعتبر {bad_ids}")

    q = parsed.faq_question_fa.strip()
    if ("؟" not in q and "?" not in q) or q.startswith("سلام") or len(q) > 155 or q[:35] == raw_comment.strip()[:35]:
        critical.append("bad_faq_question: faq_question_fa باید یک سؤال کوتاه، بازنویسی‌شده و بدون سلام با علامت ؟ باشد.")

    ans_n = norm(parsed.answer_fa)
    note_n = norm(parsed.effective_date_note_fa)

    if re.search(r"سند\s*[0-9]+", ans_n):
        critical.append("prompt_leak_doc_label: عبارت «سند 1/2» را از answer_fa حذف کن.")

    if ("بخشودگی بیمه بدنه" in ans_n) or ("بخشودگی بیمه بدنه" in note_n):
        critical.append("hallucination_body_amnesty: بیمه بدنه جریمه دیرکرد و بخشودگی ندارد! این جمله را کاملاً حذف کن.")

    if not amnesty_flag and ("بخشودگی" in ans_n or "بخشودگی" in note_n):
        critical.append("amnesty_overtrigger: این سؤال ربطی به طرح بخشودگی دیرکرد ندارد؛ اشاره به بخشودگی را حذف کن.")

    if amnesty_flag and ("12 تا 30 آذر" in ans_n or "30 آذر" in ans_n) and "یک ساله" not in ans_n and "یک‌ساله" not in parsed.answer_fa:
        minor.append("missing_one_year_condition: در طرح بخشودگی تا ۳۰ آذر شرط خرید بیمه‌نامه یک‌ساله ذکر نشده.")

    if parsed.recommended_cta_label_fa.strip().lower().startswith("http"):
        critical.append("url_in_cta_label: در recommended_cta_label_fa یک برچسب فارسی کوتاه بنویس، نه URL.")

    if parsed.recommended_checkout_url not in ALLOWED_URLS:
        minor.append(f"unexpected_checkout_url: {parsed.recommended_checkout_url}")

    if parsed.needs_human_escalation and parsed.confidence == "high":
        critical.append("confidence_mismatch: وقتی needs_human_escalation=true است confidence نباید high باشد (low یا medium بگذار).")

    if injury_flag and not parsed.needs_human_escalation:
        critical.append("missing_injury_escalation: پرونده خسارت جانی/شکستگی بدون کروکی نیازمند بررسی انسانی و needs_human_escalation=true است.")

    if injury_flag and ("پوشش مالی" in ans_n and "حوادث راننده" not in ans_n):
        critical.append("wrong_coverage_metric: کاربر آسیب جانی به راننده مقصر دارد؛ پوشش مالی نامربوط است، از پوشش حوادث راننده (۲.۱ میلیارد تومان در ۱۴۰۵) بگو.")

    if support_flag and ("وجود ندارد" in ans_n and "مقاله" not in ans_n and "مستند" not in ans_n):
        minor.append("overclaim_missing_feature: به‌جای قاطعیت «وجود ندارد»، بگو در راهنمای عمومی مجله روش آن درج نشده.")

    for stale_num in ("18355", "18,355", "21495", "21,495", "3833", "3,833", "4692", "4,692"):
        if stale_num in ans_n and "1404" not in ans_n and "قدیم" not in ans_n:
            critical.append(f"stale_1404_rate_leaked: عدد قدیمی ۱۴۰۴ ({stale_num}) به‌جای نرخ ۱۴۰۵ آمده.")

    return critical, minor


def build_json_ld_faq(parsed: CommentAnswer, primary_source: dict) -> dict:
    cta_line = f"\nلینک مرتبط: {parsed.recommended_checkout_url}" if parsed.recommended_checkout_url else ""
    source_line = f" (آخرین بروزرسانی مرجع: {primary_source['modified_jalali']})"
    return {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": parsed.faq_question_fa,
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": f"{parsed.answer_fa}{source_line}{cta_line}",
                    "dateModified": TODAY_ISO,
                    "url": primary_source["url"],
                },
            }
        ],
    }


def main():
    print("=== Bimeh.com Temporal RAG + SEO/GEO PoC (v2) ===")
    print(f"Ollama: {OLLAMA_HOST} | Model: {OLLAMA_MODEL} | Today: {TODAY_JALALI} ({TODAY_ISO})")

    try:
        tags = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5).json()
        installed = [m["name"] for m in tags.get("models", [])]
        print(f"Installed models: {installed}")
        # Warmup کوتاه تا زمان لود سرد در latency_sec نیفتد
        requests.post(f"{OLLAMA_HOST}/api/generate", json={"model": OLLAMA_MODEL, "prompt": "", "keep_alive": "15m"}, timeout=120)
    except Exception as e:
        raise SystemExit(f"Cannot reach Ollama at {OLLAMA_HOST}: {e}")

    with open("real_comments_candidates.json", "r", encoding="utf-8") as f:
        all_comments = {c["comment_id"]: c for c in json.load(f)}
    selected_comments = [all_comments[cid] for cid in TARGET_COMMENT_IDS if cid in all_comments]
    if not selected_comments:
        raise SystemExit("None of TARGET_COMMENT_IDS found in real_comments_candidates.json")

    embedder = SentenceTransformer(EMBED_MODEL)
    client = QdrantClient(url=QDRANT_URL) if QDRANT_URL else QdrantClient(path="./qdrant_db")

    base_system = (
        "تو دستیار رسمی، دقیق و ضدتوهم مجله بیمه‌دات‌کام (bimeh.com/mag) هستی.\n"
        f"تاریخ امروز {TODAY_JALALI} ({TODAY_ISO}) است.\n"
        "قوانین الزامی:\n"
        "1. فقط بر اساس متن منابع بازیابی‌شده پاسخ بده و هرگز عدد، دکمه یا شرط جدید اختراع نکن.\n"
        "2. در answer_fa هیچ‌گاه ننویس «سند ۱» یا «سند ۲»؛ روان، رسمی، دقیق و مناسب AI Overviews / FAQ بنویس.\n"
        "3. faq_question_fa باید یک سؤال کوتاه و استاندارد بازنویسی‌شده باشد (حداکثر ۱۲۰ کاراکتر، بدون سلام و همراه با ؟).\n"
        "4. در used_source_ids حداقل یک و حداکثر سه post_id غیرتکراری را درج کن که واقعاً در پاسخ استفاده شده‌اند.\n"
        "5. اگر پرونده شامل آسیب جانی/شکستگی/فوت یا نبود کروکی است یا جزئیات خصوصی پنل کاربری در منابع عمومی نیامده، "
        "needs_human_escalation=true و confidence='low' بگذار و به پشتیبانی شبانه‌روزی ۰۲۱-۴۳۷۲ (یا سامانه رسمی خسارت) ارجاع بده.\n"
        "6. اگر یک عدد مربوط به سال ۱۴۰۴ یا متناقض است، نرخ معتبر ۱۴۰۵ را بیان کن و اختلاف را در data_quality_warning_fa ثبت کن.\n"
        "7. برای recommended_checkout_url فقط یکی از آدرس‌های مجاز را انتخاب کن و در recommended_cta_label_fa فقط برچسب کوتاه فارسی (بدون URL) بگذار:\n"
        + "\n".join(f"   - {u} ({lbl})" for u, lbl in ALLOWED_URLS.items())
        + "\n8. فقط JSON معتبر منطبق بر اسکیما برگردان."
    )

    results = []
    for idx, c in enumerate(selected_comments, 1):
        raw_text = c["text"]
        c_jalali = gregorian_to_jalali(c.get("date", ""))
        amnesty_flag = is_amnesty_topic(raw_text)
        injury_flag = is_injury_no_crooki_topic(raw_text)
        support_flag = is_private_support_topic(raw_text)

        query_text = f"{c.get('article_title', '')} — {raw_text}"
        chunks = retrieve_diverse_temporal(client, embedder, query_text, amnesty_flag=amnesty_flag, top_k=6, max_per_post=2)
        context_block = build_context_block(chunks, amnesty_flag=amnesty_flag)
        audit_notes = deterministic_audit_notes(chunks)

        task_notes = []
        if amnesty_flag:
            task_notes.append(
                f"راهنمای زمانی ویژه این سؤال: کامنت در تاریخ {c_jalali} پرسیده شده اما امروز {TODAY_JALALI} است. "
                "طرح بخشودگی ۱۰۰٪ جریمه دیرکرد شخص ثالث از ۱۲ تا ۳۰ آذر ۱۴۰۵ فعال است (مشروط به خرید بیمه‌نامه یک‌ساله؛ "
                "و پارکینگ منزل یا خرابی خودرو معافیت نمی‌آورد). سقف جریمه دیرکرد حداکثر ۳۶۵ روز است. "
                "temporal_status را 'time_sensitive_active_offer' بگذار."
            )
        else:
            task_notes.append(
                "توجه حیاتی: این سؤال درباره طرح بخشودگی دیرکرد نیست! در پاسخ و effective_date_note_fa مطلقاً نامی از بخشودگی نبر. "
                "بیمه بدنه اصلاً جریمه دیرکرد و بخشودگی ندارد."
            )
        if injury_flag:
            task_notes.append(
                "توجه حقوقی: سؤال درباره آسیب جانی/شکستگی راننده مقصر در تصادف تک‌خودرویی و بدون کروکی است. "
                "از پوشش مالی نامربوط حرف نزن؛ اگر در اسناد بود از پوشش حوادث راننده (۲.۱ میلیارد تومان ۱۴۰۵)، "
                "الزام گزارش پلیس/اورژانس/پزشکی قانونی و پیگیری قضایی/کارشناسی در نبود کروکی و گذشت بیش از ۵ روز بگو. "
                "حتماً needs_human_escalation=true و temporal_status='needs_human_followup' بگذار."
            )
        if support_flag:
            task_notes.append(
                "توجه: در منابع عمومی نحوه مشاهده مجدد تصاویر خصوصی آپلودشده در پنل کاربری مستند نشده است؛ "
                "با فروتنی بنویس «در راهنمای عمومی مجله ذکر نشده» (نگو وجود ندارد)، به ۰۲۱-۴۳۷۲ ارجاع بده، "
                "recommended_checkout_url='https://bimeh.com/contact' و needs_human_escalation=true و confidence='low' بگذار."
            )

        user_prompt = (
            f"تاریخ ثبت کامنت کاربر: {c_jalali}\n"
            f"عنوان مقاله: {c.get('article_title', '')}\n"
            f"کامنت واقعی کاربر:\n{raw_text}\n\n"
            + "\n".join(task_notes)
            + ("\n\nممیزی خودکار منابع:\n" + "\n".join(audit_notes) if audit_notes else "")
            + f"\n\nمتن منابع بازیابی‌شده از bimeh.com/mag:\n{context_block}"
        )

        messages = [
            {"role": "system", "content": base_system},
            {"role": "user", "content": user_prompt},
        ]

        print(f"\n[{idx}/{len(selected_comments)}] Comment ID={c['comment_id']} ({c_jalali}) | amnesty={amnesty_flag} injury={injury_flag} support={support_flag}")
        t0 = datetime.datetime.now()
        parsed = None
        crit, minor = [], []
        attempts = 0
        for attempt in range(1, 3):
            attempts = attempt
            parsed = call_ollama_messages(messages)
            # پاک‌سازی خودکار تکرار آیدی‌ها و فیلتر به منابع موجود
            avail_ids = {ch["post_id"] for ch in chunks}
            parsed.used_source_ids = [pid for pid in dict.fromkeys(parsed.used_source_ids) if pid in avail_ids]
            crit, minor = validate_result(parsed, chunks, amnesty_flag, injury_flag, support_flag, raw_text)
            if not crit:
                break
            print(f"  [Retry {attempt}] Guardrail caught: {crit}")
            messages.append({"role": "assistant", "content": parsed.model_dump_json()})
            messages.append({
                "role": "user",
                "content": "خروجی قبلی این خطاهای بحرانی را داشت. دقیقاً همان JSON را اصلاح و دوباره برگردان:\n- " + "\n- ".join(crit),
            })

        elapsed = (datetime.datetime.now() - t0).total_seconds()

        # تضمین نگهداری هشدارهای ممیزی قطعی حتی اگر مدل جا انداخت
        if audit_notes:
            existing = (parsed.data_quality_warning_fa or "").strip()
            merged_notes = [n for n in audit_notes if n[:30] not in existing]
            if merged_notes:
                parsed.data_quality_warning_fa = (existing + " | " if existing else "") + " | ".join(merged_notes)

        if parsed.recommended_checkout_url not in ALLOWED_URLS:
            fb = "https://bimeh.com/contact" if parsed.needs_human_escalation else chunks[0]["checkout_url"]
            parsed.recommended_checkout_url = fb
            parsed.recommended_cta_label_fa = ALLOWED_URLS[fb]
        elif parsed.recommended_cta_label_fa.strip().lower().startswith("http"):
            parsed.recommended_cta_label_fa = ALLOWED_URLS[parsed.recommended_checkout_url]

        chunk_by_post = {}
        for ch in chunks:
            chunk_by_post.setdefault(ch["post_id"], ch)

        used_meta = [
            {
                "post_id": chunk_by_post[pid]["post_id"],
                "title": chunk_by_post[pid]["title"],
                "url": chunk_by_post[pid]["url"],
                "modified_jalali": chunk_by_post[pid]["modified_jalali"],
                "effective_year": chunk_by_post[pid]["effective_year"],
            }
            for pid in parsed.used_source_ids
            if pid in chunk_by_post
        ]
        primary_source = used_meta[0] if used_meta else {
            "post_id": chunks[0]["post_id"],
            "title": chunks[0]["title"],
            "url": chunks[0]["url"],
            "modified_jalali": chunks[0]["modified_jalali"],
        }

        json_ld = build_json_ld_faq(parsed, primary_source)
        all_warnings = crit + minor

        item = {
            "comment_id": c["comment_id"],
            "comment_date_jalali": c_jalali,
            "comment_article_title": c.get("article_title", ""),
            "comment_article_url": c.get("article_url", ""),
            "comment_text": raw_text,
            "latency_sec": round(elapsed, 2),
            "attempts": attempts,
            "model": OLLAMA_MODEL,
            "retrieved_post_ids": list(dict.fromkeys(ch["post_id"] for ch in chunks)),
            "output": parsed.model_dump(),
            "sources": used_meta,
            "json_ld_faq": json_ld,
            "validation_warnings": all_warnings,
        }
        results.append(item)

        print(f"  Done in {elapsed:.1f}s (attempts={attempts}) | status={parsed.temporal_status} | conf={parsed.confidence} | esc={parsed.needs_human_escalation}")
        print(f"  Sources: {[s['post_id'] for s in used_meta]} | FAQ Q: {parsed.faq_question_fa}")
        print(f"  Answer: {parsed.answer_fa}")
        if parsed.data_quality_warning_fa:
            print(f"  [AUDIT] {parsed.data_quality_warning_fa}")
        if all_warnings:
            print(f"  [REMAINING WARNINGS] {all_warnings}")

    with open("demo_seo_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nSaved -> demo_seo_results.json")


if __name__ == "__main__":
    main()

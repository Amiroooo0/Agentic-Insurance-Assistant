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

def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        articles = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loaded {len(articles)} articles from {INPUT_FILE} | Device: {device} | Model: {EMBED_MODEL}")

    model = SentenceTransformer(EMBED_MODEL, device=device)
    dim = model.get_sentence_embedding_dimension()

    points_meta = []
    passages = []

    for art in articles:
        art_id = art["id"]
        title = art["title"]
        author = art.get("author", "unknown")
        url = art["url"]
        mod_iso = art.get("modified", art.get("date", ""))
        pub_jalali = gregorian_to_jalali(art.get("date", ""))
        mod_jalali = gregorian_to_jalali(mod_iso)
        content_type = classify_article(title, url)
        eff_year = detect_effective_year(title, art.get("content", ""), mod_jalali)
        expires = detect_expiry_jalali(title, art.get("content", ""))
        checkout_url, cta_label = map_checkout_cta(title, url)

        chunks = clean_and_chunk(art.get("content", ""))
        for c_idx, body in enumerate(chunks):
            if len(body) < 60:
                continue
            has_stale = bool(re.search(r"\b(1402|1403|1404)\b", norm(body)))
            header = f"[{title} | نویسنده: {author} | بروزرسانی: {mod_jalali} | اعتبار: {eff_year}]"
            full_text = f"{header}\n{body}"
            passages.append("passage: " + full_text)
            points_meta.append({
                "post_id": art_id,
                "chunk_index": c_idx,
                "title": title,
                "author": author,
                "url": url,
                "publish_jalali": pub_jalali,
                "modified_iso": mod_iso,
                "modified_jalali": mod_jalali,
                "effective_year": eff_year,
                "expires_jalali": expires,
                "content_type": content_type,
                "has_stale_year_ref": has_stale,
                "checkout_url": checkout_url,
                "cta_label": cta_label,
                "text": body,
            })

    print(f"Prepared {len(points_meta)} chunks. Encoding embeddings...")
    vectors = model.encode(passages, batch_size=8, show_progress_bar=True, normalize_embeddings=True)

    client = QdrantClient(url=QDRANT_URL) if QDRANT_URL else QdrantClient(path="./qdrant_db")
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    points = [
        PointStruct(id=i + 1, vector=vectors[i].tolist(), payload=points_meta[i])
        for i in range(len(points_meta))
    ]
    for start in range(0, len(points), 128):
        client.upsert(collection_name=COLLECTION_NAME, points=points[start:start + 128])

    by_type = {}
    for m in points_meta:
        by_type[m["content_type"]] = by_type.get(m["content_type"], 0) + 1
    print(f"\nIndexed {len(points)} chunks into '{COLLECTION_NAME}'. Breakdown: {by_type}")

    # تست بازیابی زمان‌مند (حذف دایرکتوری شعب)
    test_queries = [
        "سقف خسارت بدون کروکی بیمه شخص ثالث در سال ۱۴۰۵ چقدر است؟",
        "آیا طرح بخشودگی جریمه دیرکرد بیمه ثالث شامل بیمه کوتاه‌مدت می‌شود و تا کی اعتبار دارد؟",
    ]
    q_filter = Filter(must_not=[FieldCondition(key="content_type", match=MatchValue(value="branch_directory"))])

    for q in test_queries:
        q_vec = model.encode("query: " + q, normalize_embeddings=True).tolist()
        res = client.query_points(
            collection_name=COLLECTION_NAME,
            query=q_vec,
            query_filter=q_filter,
            limit=3,
            with_payload=True,
        )
        print(f"\n=== TEST QUERY: {q} ===")
        for h in res.points:
            p = h.payload
            print(f"  score={h.score:.3f} | post={p['post_id']} | upd={p['modified_jalali']} | yr={p['effective_year']} | exp={p['expires_jalali']} | stale_ref={p['has_stale_year_ref']} | {p['title']}")

if __name__ == "__main__":
    main()

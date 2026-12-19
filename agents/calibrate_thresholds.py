import json
import os
import sys
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import SentenceTransformer

from agents.router_agent import analyze_query

os.environ.setdefault("HF_HUB_OFFLINE", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ARTICLE_COLLECTION = "bimeh_mag_temporal"
THRESHOLDS_PATH = Path("agents/thresholds.json")

# Hard negatives: insurance/account questions NOT covered by the 56 public mag articles
HARD_NEGATIVE_QUERIES = [
    "رمز عبور پنل کاربری بیمه دات کام را فراموش کرده‌ام و پیامک تایید نمی‌آید",
    "چرا مبلغ بازگشت وجه به کیف پول پلاس بیمه بعد از ۷۲ ساعت هنوز واریز نشده است؟",
    "سقف پوشش بیمه مسافرتی شنگن برای سفر ۳۰ روزه اروپا چقدر است؟",
    "فرانشیز بیمه آتش‌سوزی برای پوشش زلزله و سیل در ساختمان‌های بالای ۲۰ سال چقدر است؟",
    "شرایط خرید بیمه عمر و سرمایه‌گذاری پاسارگاد با سود تضمینی چقدر است؟",
    "چطور می‌توانم وضعیت پرونده خسارت با کد رهگیری ۹۸۷۶۵۴ را در بیمه دات کام ببینم؟",
    "تخفیف بیمه مسئولیت پزشکان برای متخصصان بیهوشی در سال ۱۴۰۵ چقدر است؟",
    "مبلغ کارمزد بازاریابی فروش بیمه آتش‌سوزی در سامانه پلاس بیمه چند درصد است؟",
    "آیا بیمه موبایل سرقت بدون شکست حرز گوشی آیفون را پوشش می‌دهد؟",
    "نحوه ثبت چک صیادی برای خرید اقساطی بیمه بدنه در شهر مشهد چگونه است؟",
]

# Easy negatives: completely out-of-domain Persian queries
OOD_QUERIES = [
    "قیمت بلیط هواپیما تهران استانبول و رزرو هتل ۵ ستاره چقدر است؟",
    "طرز تهیه قورمه سبزی مجلسی با سبزی تازه و لوبیا قرمز چگونه است؟",
    "نتیجه بازی دیشب لیگ قهرمانان اروپا و جدول رده‌بندی چیست؟",
    "قیمت لحظه‌ای بیت‌کوین و اتریوم در صرافی‌های ارز دیجیتال چقدر شد؟",
    "بهترین لپ‌تاپ گیمینگ با کارت گرافیک RTX 5060 در بازار ایران کدام است؟",
    "برنامه تمرینی بدنسازی سه روز در هفته برای افزایش حجم عضلات چیست؟",
    "زمان ثبت‌نام کنکور کارشناسی ارشد سال ۱۴۰۶ چه تاریخی اعلام می‌شود؟",
    "آب و هوای تهران و وضعیت شاخص آلودگی هوا در آخر هفته چطور است؟",
]


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return round(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f), 4)


def _stats(vals: list[float]) -> dict:
    s = sorted(vals)
    return {
        "count": len(s),
        "min": round(s[0], 4) if s else 0.0,
        "p10": _percentile(s, 0.10),
        "median": _percentile(s, 0.50),
        "p90": _percentile(s, 0.90),
        "max": round(s[-1], 4) if s else 0.0,
    }


def _top_article_score(client: QdrantClient, embedder: SentenceTransformer, query: str) -> float:
    q_vec = embedder.encode(f"query: {query}", normalize_embeddings=True).tolist()
    q_filter = Filter(must_not=[FieldCondition(key="content_type", match=MatchValue(value="branch_directory"))])
    res = client.query_points(
        collection_name=ARTICLE_COLLECTION,
        query=q_vec,
        query_filter=q_filter,
        limit=1,
        with_payload=False,
    )
    return round(float(res.points[0].score), 4) if res.points else 0.0


def run_calibration() -> dict:
    embed_model = os.environ.get("EMBED_MODEL", "intfloat/multilingual-e5-base")
    qdrant_url = os.environ.get("QDRANT_URL")

    embedder = SentenceTransformer(embed_model)
    client = QdrantClient(url=qdrant_url) if qdrant_url else QdrantClient(path="./qdrant_db")

    try:
        comments = json.loads(Path("real_comments_candidates.json").read_text(encoding="utf-8"))
        pos_scores = []
        for c in comments:
            analysis = analyze_query(c["text"], c.get("article_title", ""))
            # Use raw comment score to measure real user phrasing similarity
            pos_scores.append(_top_article_score(client, embedder, c["text"]))

        hard_neg_scores = [_top_article_score(client, embedder, q) for q in HARD_NEGATIVE_QUERIES]
        ood_scores = [_top_article_score(client, embedder, q) for q in OOD_QUERIES]
    finally:
        client.close()

    pos_st = _stats(pos_scores)
    hn_st = _stats(hard_neg_scores)
    ood_st = _stats(ood_scores)

    # Empirical 3-zone thresholds:
    # - T_low (Hard Abstain): above OOD P90 and safely separating non-insurance queries
    # - T_high (High Confidence): separates real in-domain comments from hard negatives
    t_low = round(max(0.80, min(ood_st["max"] + 0.015, pos_st["p10"] - 0.01)), 4)
    t_high = round(max(t_low + 0.03, min(0.90, max(hn_st["median"] + 0.02, pos_st["p10"]))), 4)

    report = {
        "embed_model": embed_model,
        "distributions": {
            "real_comments_in_domain": pos_st,
            "hard_negatives_uncovered_insurance": hn_st,
            "out_of_domain_non_insurance": ood_st,
        },
        "thresholds": {
            "t_low_hard_abstain": t_low,
            "t_high_confident_answer": t_high,
            "memory_min_score": 0.86,
        },
        "zone_policy": {
            "zone_a_confident": f"score >= {t_high}: پاسخ خودکار با بررسی قوانین نهایی",
            "zone_b_gray_zone": f"{t_low} <= score < {t_high}: نیاز به بررسی تطابق کلیدواژه/تأیید تصمیم‌گیرنده؛ در صورت ابهام ارجاع به کارشناس",
            "zone_c_abstain": f"score < {t_low}: قطع فوری، رفرنس خالی و ارجاع به کارشناس بدون تماس با LLM",
        },
    }

    THRESHOLDS_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_calibration()
    print("=== Empirical Retrieval Threshold Calibration (multilingual-e5-base) ===")
    for k, st in rep["distributions"].items():
        print(f"  {k:36s}: min={st['min']:.4f} | p10={st['p10']:.4f} | med={st['median']:.4f} | p90={st['p90']:.4f} | max={st['max']:.4f}")
    th = rep["thresholds"]
    print(f"\nComputed 3-Zone Thresholds -> T_low (Abstain)={th['t_low_hard_abstain']} | T_high (Confident)={th['t_high_confident_answer']}")
    print(f"Saved -> {THRESHOLDS_PATH}")

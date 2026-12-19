import json
import re
import time
import requests
from bs4 import BeautifulSoup

POSTS_API = "https://bimeh.com/mag/wp-json/wp/v2/posts"
COMMENTS_API = "https://bimeh.com/mag/wp-json/wp/v2/comments"
HEADERS = {"User-Agent": "Mozilla/5.0"}

def clean_html(html: str) -> str:
    return BeautifulSoup(html or "", "html.parser").get_text(separator="\n", strip=True)

def parse_post(p: dict) -> dict:
    author = p.get("_embedded", {}).get("author", [{}])[0].get("name", "unknown")
    return {
        "id": p["id"],
        "title": clean_html(p["title"]["rendered"]),
        "date": p["date"],
        "modified": p["modified"],
        "author": author,
        "url": p["link"],
        "content": clean_html(p["content"]["rendered"]),
    }

# 1. بارگذاری ۵۰ مقاله قبلی و ادغام با صفحه ۲ + سرچ‌های کلیدی
with open("bimeh_mag_articles.json", "r", encoding="utf-8") as f:
    articles = {a["id"]: a for a in json.load(f)}

fetch_batches = [
    {"per_page": 50, "page": 2, "_embed": 1},
    {"search": "دیه 1405", "per_page": 10, "_embed": 1},
    {"search": "دیه ۱۴۰۵", "per_page": 10, "_embed": 1},
    {"search": "اقساط بیمه", "per_page": 10, "_embed": 1},
    {"search": "بیمه بدنه 1405", "per_page": 10, "_embed": 1},
]

for params in fetch_batches:
    try:
        r = requests.get(POSTS_API, params=params, headers=HEADERS, timeout=20)
        if r.status_code == 200 and isinstance(r.json(), list):
            added = 0
            for p in r.json():
                if p["id"] not in articles:
                    articles[p["id"]] = parse_post(p)
                    added += 1
            print(f"Batch {params}: +{added} new (total: {len(articles)})")
        else:
            print(f"Batch {params} skipped, status={r.status_code}")
    except Exception as e:
        print(f"Batch {params} error: {e}")
    time.sleep(0.3)

all_articles = sorted(articles.values(), key=lambda x: x["date"], reverse=True)
with open("bimeh_mag_articles_full.json", "w", encoding="utf-8") as f:
    json.dump(all_articles, f, ensure_ascii=False, indent=2)
print(f"Saved {len(all_articles)} unique articles -> bimeh_mag_articles_full.json")

# 2. استخراج کامنت‌های واقعی کاربران از مقالات هدف + آخرین کامنت‌های کل مجله
priority_ids = [44001, 36119, 11629, 44374, 3925, 3955, 3781, 5207, 44113, 579, 38174, 5316, 23453, 5037]
staff_keywords = ("بیمه", "کارشناس", "پشتیبانی", "سیرجانی", "ناطقیان", "فرجی", "ادمین", "نویسنده")
q_keywords = ("؟", "?", "چقدر", "چطور", "چگونه", "میشه", "آیا", "ایا", "کدام", "چرا", "هزینه", "سقف", "تخفیف", "قسط", "خسارت", "دیه", "کروکی", "بخشودگی")

raw_comments = {}
comment_queries = [{"post": pid, "per_page": 20} for pid in priority_ids] + [{"per_page": 100, "orderby": "date", "order": "desc"}]

for params in comment_queries:
    try:
        r = requests.get(COMMENTS_API, params=params, headers=HEADERS, timeout=20)
        if r.status_code == 200 and isinstance(r.json(), list):
            for c in r.json():
                if c["id"] in raw_comments:
                    continue
                if c.get("parent", 0) != 0:
                    continue
                author_name = (c.get("author_name") or "").strip()
                if any(k in author_name for k in staff_keywords):
                    continue
                text = clean_html(c.get("content", {}).get("rendered", ""))
                if len(text) < 20:
                    continue
                post_id = c.get("post")
                post_meta = articles.get(post_id, {})
                score = sum(1 for k in q_keywords if k in text) + (3 if post_id in priority_ids else 0)
                raw_comments[c["id"]] = {
                    "comment_id": c["id"],
                    "post_id": post_id,
                    "article_title": post_meta.get("title", ""),
                    "article_url": post_meta.get("url", c.get("link", "")),
                    "author_name": author_name,
                    "date": c.get("date"),
                    "text": text,
                    "score": score,
                }
        else:
            print(f"Comments {params}: status={r.status_code}")
    except Exception as e:
        print(f"Comments {params} error: {e}")
    time.sleep(0.25)

candidates = sorted(raw_comments.values(), key=lambda x: (x["score"], x["date"] or ""), reverse=True)
with open("real_comments_candidates.json", "w", encoding="utf-8") as f:
    json.dump(candidates, f, ensure_ascii=False, indent=2)

print(f"\nSaved {len(candidates)} real user comment candidates -> real_comments_candidates.json")
print("\n--- TOP 12 CANDIDATE COMMENTS ---")
for i, c in enumerate(candidates[:12], 1):
    print(f"\n[{i}] ID={c['comment_id']} | Post={c['post_id']} ({c['article_title'][:45]}) | Date={c['date'][:10]} | Score={c['score']}")
    print(f"    {c['text'][:240].replace(chr(10), ' ')}")

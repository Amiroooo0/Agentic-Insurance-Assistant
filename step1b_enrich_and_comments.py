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


"""Polite public WordPress REST API crawler for bimeh.com/mag with table preservation and parent-post backfill."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

from bimeh_ai.config import settings
from bimeh_ai.core.jalali import gregorian_to_jalali
from bimeh_ai.core.persian import normalize_digits, normalize_persian
from bimeh_ai.ingestion.html_parser import parse_article_html
from bimeh_ai.ingestion.taxonomy import load_taxonomy

POSTS_API = "https://bimeh.com/mag/wp-json/wp/v2/posts"
COMMENTS_API = "https://bimeh.com/mag/wp-json/wp/v2/comments"

STAFF_KEYWORDS = ("بیمه", "کارشناس", "پشتیبانی", "سیرجانی", "ناطقیان", "فرجی", "ادمین", "نویسنده")
QUESTION_INDICATORS = (
    "؟",
    "?",
    "چقدر",
    "چطور",
    "چگونه",
    "میشه",
    "آیا",
    "ایا",
    "کدام",
    "چرا",
    "هزینه",
    "سقف",
    "تخفیف",
    "قسط",
    "خسارت",
    "دیه",
    "کروکی",
    "بخشودگی",
    "میتونم",
    "می توانم",
)


def _strip_title(rendered: str) -> str:
    return BeautifulSoup(rendered or "", "lxml").get_text(" ", strip=True)


def _detect_effective_year(title: str, plain_text: str, modified_jalali: str) -> str:
    nt = normalize_digits(title)
    if "1406" in nt:
        return "1406"
    if "1405" in nt or "1405" in normalize_digits(plain_text[:1500]):
        return "1405"
    if "1404" in nt:
        return "1404"
    if modified_jalali.startswith("1405"):
        return "1405"
    if modified_jalali.startswith("1404"):
        return "1404"
    return "unknown"


def _detect_expiry_jalali(title: str, plain_text: str) -> str | None:
    head = normalize_persian(title + " " + plain_text[:2000])
    if "بخشودگی" in head and "30 آذر" in head and "1405" in head:
        return "1405/09/30"
    return None


def _is_non_question_feedback(text: str) -> bool:
    t = normalize_persian(text)
    if "؟" in t or "?" in t:
        return False
    editorial_markers = ("نوشتارتون", "اشتباه نوشتید", "غلط املایی", "ویرایش کنید", "در متن اشتباه", "تایپ اشتباه")
    return any(m in t for m in editorial_markers)


def _parse_wp_post(p: dict[str, Any]) -> dict[str, Any]:
    tax = load_taxonomy()
    title = _strip_title(p.get("title", {}).get("rendered", ""))
    url = str(p.get("link", ""))
    raw_html = str(p.get("content", {}).get("rendered", ""))
    parsed = parse_article_html(raw_html)
    author = (p.get("_embedded", {}).get("author", [{}])[0] or {}).get("name", "unknown")
    date_iso = str(p.get("date", ""))
    mod_iso = str(p.get("modified", date_iso))
    pub_j = gregorian_to_jalali(date_iso)
    mod_j = gregorian_to_jalali(mod_iso)
    content_hash = hashlib.sha256(parsed.markdown.encode("utf-8")).hexdigest()[:16]
    domain_scope, dom_conf = tax.classify_domain(f"{title}\n{parsed.plain_text[:900]}")
    content_type = tax.classify_content_type(title, url)
    eff_year = _detect_effective_year(title, parsed.plain_text, mod_j)
    expires_j = _detect_expiry_jalali(title, parsed.plain_text)

    return {
        "id": int(p["id"]),
        "title": title,
        "slug": str(p.get("slug", "")),
        "url": url,
        "author": author,
        "date": date_iso,
        "modified": mod_iso,
        "publish_jalali": pub_j,
        "modified_jalali": mod_j,
        "content_hash": content_hash,
        "content_type": content_type,
        "domain_scope": domain_scope,
        "domain_confidence": dom_conf,
        "effective_year": eff_year,
        "expires_jalali": expires_j,
        "markdown": parsed.markdown,
        "content": parsed.plain_text,
        "tables": [t.to_dict() for t in parsed.tables],
        "headings": parsed.headings,
        "internal_links": parsed.internal_links,
        "word_count": len(parsed.plain_text.split()),
        "source_mode": "wp_rest_public",
    }


def crawl_bimeh_mag(
    *,
    max_articles: int | None = None,
    max_comments: int | None = None,
    delay_sec: float | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Politely crawls public bimeh.com/mag posts & user question comments with zero private data."""
    max_articles = max_articles or settings.crawler_max_articles
    max_comments = max_comments or settings.crawler_max_comments
    delay_sec = settings.crawler_delay_sec if delay_sec is None else delay_sec
    target_dir = out_dir or (settings.data_dir / "corpus")
    target_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": settings.crawler_user_agent, "Accept": "application/json"})

    articles: dict[int, dict[str, Any]] = {}

    def _fetch_posts(params: dict[str, Any], label: str) -> int:
        try:
            r = session.get(POSTS_API, params=params, timeout=25)
            if r.status_code != 200:
                print(f"[crawl] {label}: HTTP {r.status_code}")
                return 0
            data = r.json()
            if not isinstance(data, list):
                return 0
            added = 0
            for raw in data:
                pid = int(raw["id"])
                if pid not in articles:
                    articles[pid] = _parse_wp_post(raw)
                    added += 1
            print(f"[crawl] {label}: +{added} posts (total={len(articles)})")
            return len(data)
        except Exception as exc:
            print(f"[crawl] {label}: error={exc}")
            return 0
        finally:
            time.sleep(delay_sec)

    # 1. Paginate latest posts politely
    per_page = 50
    page = 1
    while len(articles) < max_articles and page <= 8:
        count = _fetch_posts({"per_page": per_page, "page": page, "_embed": 1}, f"latest_page_{page}")
        if count < per_page:
            break
        page += 1

    # 2. Targeted topical sweeps so critical public domains are well represented
    topic_queries = [
        "دیه 1405",
        "خسارت الکترونیکی",
        "کاغذزدایی خسارت",
        "بیمه بدنه 1405",
        "اقساط بیمه",
        "درمان تکمیلی 1405",
        "آتش سوزی",
        "مسافرتی",
        "موتورسیکلت",
        "سنهاب",
        "مشاغل آزاد",
    ]
    for q in topic_queries:
        if len(articles) >= max_articles + 80:
            break
        _fetch_posts({"search": q, "per_page": 15, "_embed": 1}, f"search:{q}")

    # 3. Fetch real public user comments (top-level only, non-staff, genuine questions)
    raw_comments: dict[int, dict[str, Any]] = {}
    substantive_ids = [
        a["id"]
        for a in sorted(articles.values(), key=lambda x: x["modified"], reverse=True)
        if a["content_type"] != "branch_directory"
    ][:25]

    comment_queries: list[dict[str, Any]] = [
        {"per_page": 100, "page": 1, "orderby": "date", "order": "desc"},
        {"per_page": 100, "page": 2, "orderby": "date", "order": "desc"},
        {"per_page": 100, "page": 3, "orderby": "date", "order": "desc"},
    ] + [{"post": pid, "per_page": 20} for pid in substantive_ids[:18]]

    missing_parent_ids: set[int] = set()
    for params in comment_queries:
        try:
            r = session.get(COMMENTS_API, params=params, timeout=25)
            if r.status_code != 200:
                continue
            batch = r.json()
            if not isinstance(batch, list):
                continue
            for c in batch:
                cid = int(c["id"])
                if cid in raw_comments or c.get("parent", 0) != 0:
                    continue
                author_name = str(c.get("author_name") or "").strip()
                if any(k in author_name for k in STAFF_KEYWORDS):
                    continue
                text = BeautifulSoup(c.get("content", {}).get("rendered", ""), "lxml").get_text(
                    separator="\n", strip=True
                )
                if len(text) < 22 or _is_non_question_feedback(text):
                    continue
                q_score = sum(1 for k in QUESTION_INDICATORS if k in text)
                if q_score == 0 and len(text) < 50:
                    continue
                pid = int(c.get("post") or 0)
                if pid > 0 and pid not in articles:
                    missing_parent_ids.add(pid)
                raw_comments[cid] = {
                    "comment_id": cid,
                    "post_id": pid,
                    "article_url": str(c.get("link", "")).split("#")[0],
                    "author_label": "کاربر عمومی",  # Strip individual names for privacy hygiene
                    "date": str(c.get("date", "")),
                    "date_jalali": gregorian_to_jalali(str(c.get("date", ""))),
                    "text": text,
                    "score": q_score + (2 if pid in substantive_ids else 0),
                }
        except Exception as exc:
            print(f"[crawl] comments {params}: error={exc}")
        finally:
            time.sleep(delay_sec)

    # 4. Backfill parent articles for orphaned comments (fixes empty article_title bug!)
    if missing_parent_ids:
        id_list = sorted(missing_parent_ids)[:60]
        for i in range(0, len(id_list), 20):
            chunk = id_list[i : i + 20]
            _fetch_posts({"include": ",".join(map(str, chunk)), "per_page": 20, "_embed": 1}, f"backfill_{i}")

    # Attach authoritative parent metadata and keep top max_comments unique question comments
    seen_norm_texts: set[str] = set()
    comments_final: list[dict[str, Any]] = []
    for c in sorted(raw_comments.values(), key=lambda x: (x["score"], x["date"]), reverse=True):
        norm_key = normalize_persian(c["text"])[:100]
        if norm_key in seen_norm_texts:
            continue
        seen_norm_texts.add(norm_key)
        meta = articles.get(c["post_id"])
        c["article_title"] = meta["title"] if meta else ""
        c["article_url"] = meta["url"] if meta else c["article_url"]
        c["domain_scope"] = meta["domain_scope"] if meta else "general"
        comments_final.append(c)
        if len(comments_final) >= max_comments:
            break

    articles_sorted = sorted(articles.values(), key=lambda x: x["modified"], reverse=True)
    branch_count = sum(1 for a in articles_sorted if a["content_type"] == "branch_directory")

    (target_dir / "articles.json").write_text(
        json.dumps(articles_sorted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (target_dir / "comments.json").write_text(
        json.dumps(comments_final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    stats = {
        "total_articles": len(articles_sorted),
        "branch_directory_articles": branch_count,
        "substantive_articles": len(articles_sorted) - branch_count,
        "total_tables_parsed": sum(len(a["tables"]) for a in articles_sorted),
        "total_comments": len(comments_final),
        "orphaned_comments": sum(1 for c in comments_final if not c["article_title"]),
        "latest_modified_iso": articles_sorted[0]["modified"] if articles_sorted else "",
        "latest_modified_jalali": articles_sorted[0]["modified_jalali"] if articles_sorted else "",
    }
    (target_dir / "corpus_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats

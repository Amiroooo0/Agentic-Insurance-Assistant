import json
import requests
from bs4 import BeautifulSoup

BASE_API = "https://bimeh.com/mag/wp-json/wp/v2/posts"
params = {"per_page": 50, "page": 1, "_embed": 1}
headers = {"User-Agent": "Mozilla/5.0"}

resp = requests.get(BASE_API, params=params, headers=headers, timeout=20)
print("Status Code:", resp.status_code)

if resp.status_code == 200:
    posts = resp.json()
    cleaned = []
    for p in posts:
        soup = BeautifulSoup(p["content"]["rendered"], "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        author = p.get("_embedded", {}).get("author", [{}])[0].get("name", "unknown")
        cleaned.append({
            "id": p["id"],
            "title": BeautifulSoup(p["title"]["rendered"], "html.parser").get_text(strip=True),
            "date": p["date"],
            "modified": p["modified"],
            "author": author,
            "url": p["link"],
            "content": text
        })
    with open("bimeh_mag_articles.json", "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(cleaned)} articles to bimeh_mag_articles.json")
else:
    print("WP API blocked or unavailable. We will switch to Sitemap/HTML scraping.")

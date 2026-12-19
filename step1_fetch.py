import json
import requests
from bs4 import BeautifulSoup

BASE_API = "https://bimeh.com/mag/wp-json/wp/v2/posts"
params = {"per_page": 50, "page": 1, "_embed": 1}
headers = {"User-Agent": "Mozilla/5.0"}

resp = requests.get(BASE_API, params=params, headers=headers, timeout=20)
print("Status Code:", resp.status_code)


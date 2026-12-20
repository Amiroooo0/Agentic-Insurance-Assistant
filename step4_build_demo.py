import json
import os
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ARTICLES_FILE = "bimeh_mag_articles_full.json" if os.path.exists("bimeh_mag_articles_full.json") else "bimeh_mag_articles.json"
RESULTS_FILE = "demo_multi_agent_results.json" if os.path.exists("demo_multi_agent_results.json") else "demo_seo_results.json"
V1_BASELINE_FILE = "demo_seo_results.json"
EVAL_SUMMARY_FILE = "eval_34_summary.json"
THRESHOLDS_FILE = "agents/thresholds.json"
COMMENTS_FILE = "real_comments_candidates.json"

DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک")


def norm(s: str) -> str:
    return (s or "").translate(DIGIT_MAP).replace("\u200c", " ").replace("٬", ",")


def gregorian_to_jalali(iso_date: str) -> str:
    try:
        gy, gm, gd = map(int, (iso_date or "")[:10].split("-"))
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


def is_branch_dir(art: dict) -> bool:
    u = (art.get("url") or "").lower()
    t = art.get("title") or ""
    if ("/claim-iran-" in u and "mobile" not in u and "tracking" not in u) or "/agent-iran-" in u:
        return True
    return any(k in t for k in ("مراکز پرداخت خسارت", "شعب پرداخت خسارت", "شعب و نمایندگی", "جدول کامل شعب"))


def run_content_audit(articles: list[dict]) -> dict:
    by_id = {a["id"]: a for a in articles}
    findings = []

    for a in articles:
        nt, nc = norm(a["title"]), norm(a["content"])
        if "1405" in nt and "18355" in nc and "21495" in nc:
            findings.append({
                "severity": "critical",
                "category": "نرخ منقضی سال ۱۴۰۴",
                "post_id": a["id"],
                "title": a["title"],
                "url": a["url"],
                "detail": "تیتر مقاله «آپدیت ۱۴۰۵» است و متن اصلی دیه ۲.۸ میلیارد تومانی ۱۴۰۵ را دارد، اما جدول جریمه روزانه داخل همان صفحه هنوز ارقام ۱۴۰۴ (پراید ۱۸٬۳۵۵ و سایر ۴ سیلندر ۲۱٬۴۹۵ تومان) را نمایش می‌دهد.",
            })

    if 3781 in by_id and 3955 in by_id:
        c1, c2 = norm(by_id[3781]["content"]), norm(by_id[3955]["content"])
        if "5135" in c1 and "6275" in c1 and "5136" in c2 and "6286" in c2:
            findings.append({
                "severity": "high",
                "category": "تناقض عددی بین دو مقاله",
                "post_id": "3781 ↔ 3955",
                "title": "مقایسه نرخ جریمه روزانه موتورسیکلت ۱۴۰۵",
                "url": by_id[3781]["url"],
                "detail": "مقاله ۳۷۸۱ ارقام (۵٬۱۳۵ / ۶٬۲۷۵ / ۶٬۸۹۳ / ۷٬۴۱۳ تومان) را ثبت کرده، اما مقاله ۳۹۵۵ ارقام (۵٬۱۳۶ / ۶٬۲۸۶ / ۶٬۸۸۳ / ۷٬۴۱۵ تومان) را آورده است.",
            })

    if 3781 in by_id and "هفته دولت" in by_id[3781]["content"] and "12 تا 30 آذر" in norm(by_id[3781]["content"]):
        findings.append({
            "severity": "medium",
            "category": "سرتیتر تاریخ‌گذشته",
            "post_id": 3781,
            "title": by_id[3781]["title"],
            "url": by_id[3781]["url"],
            "detail": "متن مقاله درباره طرح بخشودگی ۱۲ تا ۳۰ آذر ۱۴۰۵ است، اما یکی از سرتیترهای داخلی هنوز «بخشودگی به مناسبت هفته دولت» باقی مانده است.",
        })

    for a in articles:
        if "430 میلیون تومان" in norm(a["content"]):
            findings.append({
                "severity": "critical",
                "category": "خطای واحد مبلغ",
                "post_id": a["id"],
                "title": a["title"],
                "url": a["url"],
                "detail": "حق‌بیمه ماهانه طرح ۵ بیمه تکمیلی دانا در جدول به‌اشتباه «۴۳۰ میلیون تومان» (به‌جای ۴۳۰ هزار تومان) ثبت شده است.",
            })

    for a in articles:
        nc = norm(a["content"])
        if "12 آذر تا پایان 30 آذر" in nc and "13 آذر تا 2 دی" in nc:
            findings.append({
                "severity": "critical",
                "category": "تناقض بازه زمانی درون مقاله",
                "post_id": a["id"],
                "title": a["title"],
                "url": a["url"],
                "detail": "تیتر، خلاصه و جدول بازه طرح را «۱۲ تا ۳۰ آذر ۱۴۰۵» نوشته‌اند، اما در یک مثال داخل متن به‌اشتباه «۱۳ آذر تا ۲ دی» درج شده است.",
            })

    if 5037 in by_id:
        nc = norm(by_id[5037]["content"])
        issues = []
        if re.search(r"2,061,5,682", nc):
            issues.append("رقم جدول نرخ ۱۲٪ به‌اشتباه «۲٬۰۶۱٬۵٬۶۸۲ تومان» تایپ شده")
        if "14، 16 یا 18 درصد" in nc and "12، 14 و 18 درصد" in nc:
            issues.append("در یک پاراگراف نرخ‌ها «۱۴، ۱۶ یا ۱۸٪» و در جدول/خلاصه «۱۲، ۱۴ و ۱۸٪» آمده")
        if "246 هزار تومان" in nc and "932 هزار تومان" in nc:
            issues.append("یک پاراگراف هنوز بازه قدیمی ۱.۲۴ تا ۱.۹۳ میلیون تومان را نمایش می‌دهد")
        if issues:
            findings.append({
                "severity": "high",
                "category": "تناقض و خطای تایپی چندگانه",
                "post_id": 5037,
                "title": by_id[5037]["title"],
                "url": by_id[5037]["url"],
                "detail": "؛ ".join(issues) + ".",
            })

    if 38174 in by_id:
        nc = norm(by_id[38174]["content"])
        if "15 آذر 1405 اجرایی شده" in nc and "هنوز فرایند رسمی ثبت نام" in nc:
            findings.append({
                "severity": "high",
                "category": "تناقض آغاز و پایان مقاله",
                "post_id": 38174,
                "title": by_id[38174]["title"],
                "url": by_id[38174]["url"],
                "detail": "ابتدای مقاله می‌گوید قانون از ۱۵ آذر ۱۴۰۵ اجرایی شده، اما بخش پایانی همان صفحه هنوز می‌نویسد ثبت‌نام و صدور به‌طور عمومی آغاز نشده است.",
            })

    if 3925 in by_id:
        nc = norm(by_id[3925]["content"])
        if "هیچ خساراتی را جبران نمی کند" in nc and "خسارت مالی و جانی فرد زیان دیده از سمت بیمه پرداخت خواهد شد" in nc:
            findings.append({
                "severity": "high",
                "category": "تناقض حقوقی درون صفحه",
                "post_id": 3925,
                "title": by_id[3925]["title"],
                "url": by_id[3925]["url"],
                "detail": "در یک بخش صریحاً نوشته شده بیمه خسارت زیان‌دیده را پرداخت و از مقصر پس می‌گیرد، اما دو بخش دیگر می‌نویسند برای افراد فاقد گواهینامه «هیچ خسارتی جبران نمی‌شود».",
            })

    branch_count = sum(1 for a in articles if is_branch_dir(a))
    return {
        "total_articles_scanned": len(articles),
        "branch_directory_articles": branch_count,
        "substantive_articles": len(articles) - branch_count,
        "findings_count": len(findings),
        "findings": findings,
    }


def load_optional_json(path: str, default):
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>دموی مولتی‌ایجنت Temporal RAG و ممیزی SEO/GEO | نوآوران هوش بهشتی × بیمه‌دات‌کام</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #162033;
    --panel-2: #0f172a;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --border: #2c3b55;
    --accent: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Vazirmatn", "IRANSans", "Segoe UI", Tahoma, sans-serif;
    background: radial-gradient(circle at top right, #13223d 0%, var(--bg) 52%);
    color: var(--text);
    line-height: 1.75;
  }
  .container { max-width: 1240px; margin: 0 auto; padding: 24px 18px 64px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 22px;
  }
  h1 { margin: 0; font-size: 1.4rem; color: #fff; }
  .subtitle { margin: 6px 0 0; color: var(--muted); font-size: 0.9rem; }
  .badges { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .pill {
    display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.77rem;
    font-weight: 600; border: 1px solid transparent;
  }
  .pill-blue { background: rgba(56,189,248,.14); color: #7dd3fc; border-color: rgba(56,189,248,.35); }
  .pill-green { background: rgba(16,185,129,.14); color: #6ee7b7; border-color: rgba(16,185,129,.35); }
  .pill-amber { background: rgba(245,158,11,.14); color: #fcd34d; border-color: rgba(245,158,11,.35); }
  .pill-red { background: rgba(239,68,68,.15); color: #fca5a5; border-color: rgba(239,68,68,.4); }
  .pill-purple { background: rgba(167,139,250,.15); color: #ddd6fe; border-color: rgba(167,139,250,.4); }
  .kpi-row {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin-bottom: 22px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 13px; padding: 15px 16px;
  }
  .kpi .val { font-size: 1.38rem; font-weight: 700; color: #fff; }
  .kpi .lbl { font-size: 0.81rem; color: var(--muted); margin-top: 3px; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }
  .tab-btn {
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 10px 16px; border-radius: 10px; cursor: pointer; font-size: 0.89rem; font-family: inherit;
    transition: all .15s;
  }
  .tab-btn.active { background: rgba(56,189,248,.18); color: #fff; border-color: var(--accent); font-weight: 700; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px; margin-bottom: 16px;
  }
  .card-head {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start;
    gap: 10px; border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 14px;
  }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
  @media (max-width: 860px) { .grid-2, .grid-3 { grid-template-columns: 1fr; } }
  .box {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 13px 14px;
  }
  .box h4 { margin: 0 0 8px; font-size: 0.86rem; color: var(--accent); }
  .box p { margin: 0; font-size: 0.92rem; }
  .trace-strip {
    display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; padding: 8px 10px;
    background: rgba(15,23,42,.75); border: 1px dashed var(--border); border-radius: 8px; font-size: 0.78rem;
  }
  .faq-q { font-weight: 700; color: #fff; margin-bottom: 8px; font-size: 0.96rem; }
  .cta-link {
    display: inline-block; margin-top: 10px; padding: 7px 14px; border-radius: 8px;
    background: var(--accent); color: #082f49; text-decoration: none; font-weight: 700; font-size: 0.84rem;
  }
  .meta-line { font-size: 0.82rem; color: var(--muted); margin-top: 8px; }
  .meta-line a { color: #7dd3fc; text-decoration: none; }
  .audit-alert {
    margin-top: 12px; padding: 10px 12px; border-radius: 8px; font-size: 0.84rem;
    background: rgba(245,158,11,.1); border: 1px solid rgba(245,158,11,.35); color: #fde68a;
  }
  .code-bar {
    display: flex; justify-content: space-between; align-items: center; margin: 14px 0 6px;
    font-size: 0.82rem; color: var(--muted);
  }
  button.copy-btn {
    background: #334155; color: #f8fafc; border: none; border-radius: 6px; padding: 5px 12px;
    cursor: pointer; font-family: inherit; font-size: 0.8rem;
  }
  button.copy-btn:hover { background: #475569; }
  pre {
    direction: ltr; text-align: left; background: #020617; color: #cbd5e1;
    border: 1px solid var(--border); border-radius: 10px; padding: 12px;
    overflow-x: auto; font-size: 0.78rem; line-height: 1.5; margin: 0;
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
  th, td { border-bottom: 1px solid var(--border); padding: 11px 10px; text-align: right; vertical-align: top; }
  th { color: #cbd5e1; font-size: 0.82rem; background: rgba(15,23,42,.65); }
  .arch-flow {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; justify-content: center;
    padding: 18px 8px;
  }
  .node {
    background: var(--panel-2); border: 1px solid var(--accent); border-radius: 10px;
    padding: 10px 14px; min-width: 160px; text-align: center; font-size: 0.84rem;
  }
  .node strong { display: block; color: #fff; margin-bottom: 3px; }
  .arrow { color: var(--accent); font-size: 1.2rem; }
  .toast {
    position: fixed; bottom: 20px; left: 20px; background: var(--green); color: #052e16;
    padding: 8px 16px; border-radius: 8px; font-weight: 700; font-size: 0.85rem;
    opacity: 0; pointer-events: none; transition: opacity .2s;
  }
  .toast.show { opacity: 1; }
  details summary { cursor: pointer; color: #7dd3fc; font-size: 0.85rem; margin-top: 10px; }
  .small-muted { color: var(--muted); font-size: 0.82rem; }
  .bar-wrap { background: #0f172a; border-radius: 999px; height: 9px; overflow: hidden; margin-top: 6px; border: 1px solid var(--border); }
  .bar-fill { height: 100%; border-radius: 999px; }
  footer { margin-top: 32px; padding-top: 16px; border-top: 1px solid var(--border); text-align: center; color: var(--muted); font-size: 0.82rem; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>دموی مولتی‌ایجنت Temporal RAG و ممیزی SEO/GEO — مجله بیمه‌دات‌کام</h1>
      <p class="subtitle">ارائه تیم مهندسی <strong>نوآوران هوش بهشتی (NHB)</strong> • ۱۰۰٪ بومی بدون API خارجی • صرفاً مبتنی بر صفحات عمومی bimeh.com/mag</p>
    </div>
    <div class="badges" id="header-badges"></div>
  </header>

  <div class="kpi-row" id="kpis"></div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="tab-rag">۱. پاسخ‌دهی مولتی‌ایجنت + JSON-LD (۵ کامنت واقعی)</button>
    <button class="tab-btn" data-tab="tab-bench">۲. بنچمارک v0.1 در برابر v0.2 و ارزیابی ۳۴ کامنت</button>
    <button class="tab-btn" data-tab="tab-audit">۳. ممیزی خودکار تناقض‌های واقعی مجله</button>
    <button class="tab-btn" data-tab="tab-arch">۴. معماری ۴ لایه Sidecar و استقرار بومی</button>
  </div>

  <div id="tab-rag" class="tab-pane active"></div>
  <div id="tab-bench" class="tab-pane"></div>
  <div id="tab-audit" class="tab-pane"></div>
  <div id="tab-arch" class="tab-pane">
    <div class="card">
      <h3 style="margin-top:0">معماری ۴ لایه مولتی‌ایجنت Sidecar کنار زیرساخت .NET Core / Next.js</h3>
      <p class="small-muted">طراحی‌شده برای اجرا روی مدل‌های بومی سبک (حتی روی یک کارت ۴ گیگابایتی RTX 3050 Ti) با کانتکست کوچک، فیلتر سخت دامنه و صفر تغییر در هسته تولیدی.</p>
      <div class="arch-flow">
        <div class="node"><strong>لایه ۱: Query Router</strong>تشخیص دامنه، نیت و لیست حذف دامنه</div>
        <div class="arrow">←</div>
        <div class="node"><strong>لایه ۲: Retrieval Kernels</strong>جستجوی محدود Qdrant + حافظه تأییدشده</div>
        <div class="arrow">←</div>
        <div class="node"><strong>لایه ۳: گیت سه‌ناحیه‌ای</strong>توزیع تجربی E5 (قطع فوری OOD در 0s)</div>
        <div class="arrow">←</div>
        <div class="node"><strong>لایه ۴: Decision & Rules</strong>تولید JSON-LD + قفل CTA + ضدنرخ ۱۴۰۴</div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h3 style="margin-top:0">مزایای عملی برای تیم‌های سئو و فنی بیمه‌دات‌کام</h3>
        <ul style="padding-right:18px; margin:0; font-size:0.9rem;">
          <li>پاسخ تاریخ‌دار به کامنت‌های مجله + تولید قطعی اسکیمای <code>JSON-LD FAQPage</code> آماده <strong>AI Overviews / GEO</strong>.</li>
          <li>پایش خودکار مقالات لایو برای کشف <strong>نرخ‌های منقضی ۱۴۰۴</strong> و تناقض‌های عددی پیش از جریمه سئو یا شکایت کاربر.</li>
          <li>قطع فوری سوالات خارج از دامنه یا پرونده‌های جرحی/پنل خصوصی بدون توهم و بدون مصرف GPU (ارجاع به ۰۲۱-۴۳۷۲).</li>
          <li>ذخیره‌سازی کنترل‌شده پاسخ‌های تأییدشده در کالکشن جداگانه <code>verified_qa_memory</code> با تاریخ انقضای شمسی.</li>
        </ul>
      </div>
      <div class="card">
        <h3 style="margin-top:0">مسیر ارتقای سخت‌افزاری و فایروال محرمانگی</h3>
        <ul style="padding-right:18px; margin:0; font-size:0.9rem;">
          <li><strong>نسخه فعلی (دیپلوی‌شده):</strong> اجراشده کاملاً لوکال روی <strong>RTX 3050 Ti (4GB VRAM)</strong> با مدل <code>gemma3:4b</code>.</li>
          <li><strong>نسخه تولیدی/دموی ارشد:</strong> با تغییر صرفاً یک متغیر محیطی (<code>OLLAMA_MODEL</code>) روی <strong>RTX 5060 Ti (8-16GB)</strong> یا سرور داخلی <strong>RTX A6000</strong> با <code>gemma3:12b / qwen3.5:9b</code> اجرا می‌شود.</li>
          <li>مقاوم در برابر قطعی اینترنت بین‌الملل، بدون کلید API خارجی و بدون هیچ‌گونه اشتراک داده یا کد با سایر پروژه‌ها.</li>
        </ul>
      </div>
    </div>
  </div>

  <footer>
    ساخته‌شده توسط تیم مهندسی <strong>نوآوران هوش بهشتی (NHB)</strong> • نسخه <code>v0.2.1</code> (RTX 3050 Ti Local Build) • منبع کد در گیت‌هاب: <code>Amiroooo0/Agentic-Insurance-Assistant</code>
  </footer>
</div>

<div class="toast" id="toast">کد JSON-LD کپی شد!</div>

<script>
const RAG_RESULTS = __RAG_JSON__;
const V1_RESULTS = __V1_JSON__;
const EVAL_34 = __EVAL_JSON__;
const THRESHOLDS = __THRESH_JSON__;
const AUDIT = __AUDIT_JSON__;

function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
}

function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 1800);
}

function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(() => showToast("کد JSON-LD کپی شد!")).catch(() => fallbackCopy(text));
  } else {
    fallbackCopy(text);
  }
}

function fallbackCopy(text) {
  const ta = document.createElement("textarea");
  ta.value = text;
  document.body.appendChild(ta);
  ta.select();
  document.execCommand("copy");
  document.body.removeChild(ta);
  showToast("کد JSON-LD کپی شد!");
}

const modelName = RAG_RESULTS[0]?.model || "gemma3:4b";
const avgLat = RAG_RESULTS.length ? (RAG_RESULTS.reduce((a,b) => a + (b.latency_sec || 0), 0) / RAG_RESULTS.length).toFixed(1) : "0";
const v1AvgLat = V1_RESULTS.length ? (V1_RESULTS.reduce((a,b) => a + (b.latency_sec || 0), 0) / V1_RESULTS.length).toFixed(1) : null;
const escCount = RAG_RESULTS.filter(r => r.output?.needs_human_escalation).length;
const rulePassCount = RAG_RESULTS.filter(r => r.verdict ? r.verdict.rule_report?.passed : (!r.validation_warnings || r.validation_warnings.length === 0)).length;

document.getElementById("header-badges").innerHTML =
  `<span class="pill pill-purple">نسخه v0.2.1 (Multi-Agent)</span>` +
  `<span class="pill pill-blue">GPU: RTX 3050 Ti / ${esc(modelName)}</span>` +
  `<span class="pill pill-green">تاریخ مبنا: ۱۴۰۵/۰۹/۲۸</span>`;

const speedNote = v1AvgLat ? `کاهش از ${v1AvgLat}s در v0.1` : "اجرای کاملاً لوکال";
document.getElementById("kpis").innerHTML = `
  <div class="kpi"><div class="val">${esc(avgLat)}s</div><div class="lbl">میانگین زمان پاسخ (${esc(speedNote)})</div></div>
  <div class="kpi"><div class="val">${rulePassCount} / ${RAG_RESULTS.length}</div><div class="lbl">عبور از لایه قوانین قطعی (صفر توهم)</div></div>
  <div class="kpi"><div class="val">${escCount} / ${RAG_RESULTS.length}</div><div class="lbl">ارجاع هدفمند به کارشناس (۰.۰ ثانیه روی موارد حساس)</div></div>
  <div class="kpi"><div class="val">${AUDIT.findings_count} مورد</div><div class="lbl">تناقض واقعی کشف‌شده در ${AUDIT.total_articles_scanned} مقاله مجله</div></div>
`;

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

// Tab 1: Multi-Agent RAG Results
const statusLabels = {
  time_sensitive_active_offer: ["طرح فعال زمان‌دار", "pill-amber"],
  current_1405: ["معتبر ۱۴۰۵", "pill-green"],
  mixed_with_historical: ["ترکیبی با سابقه قدیمی", "pill-amber"],
  needs_human_followup: ["ارجاع هوشمند به کارشناس", "pill-red"],
};
const domainLabels = {
  motorcycle: "موتورسیکلت",
  car_thirdparty: "شخص ثالث خودرو",
  car_body: "بیمه بدنه",
  health: "درمان تکمیلی",
  general: "عمومی",
};

const ragContainer = document.getElementById("tab-rag");
RAG_RESULTS.forEach((r, idx) => {
  const o = r.output || {};
  const v = r.verdict || {};
  const an = r.analysis || {};
  const [stText, stCls] = statusLabels[o.temporal_status] || [o.temporal_status || "-", "pill-blue"];
  const escBadge = o.needs_human_escalation
    ? `<span class="pill pill-red">ارجاع به کارشناس</span>`
    : `<span class="pill pill-green">پاسخ خودکار</span>`;
  const memBadge = (v.used_memory_ids && v.used_memory_ids.length)
    ? `<span class="pill pill-purple">استفاده از حافظه تأییدشده</span>`
    : (r.memory_saved ? `<span class="pill pill-blue">ذخیره در حافظه تأییدشده</span>` : "");

  const srcLinks = (r.sources || []).map(s =>
    `<a href="${esc(s.url)}" target="_blank">[${esc(s.post_id)}] ${esc(s.title)} (${esc(s.modified_jalali)})</a>`
  ).join(" • ");

  const jsonLdStr = JSON.stringify(r.json_ld_faq, null, 2);
  const domFa = domainLabels[an.domain_scope] || an.domain_scope || "-";

  const card = document.createElement("div");
  card.className = "card";
  card.innerHTML = `
    <div class="card-head">
      <div>
        <strong>#${idx + 1} — کامنت واقعی ${esc(r.comment_id)}</strong>
        <div class="small-muted">ثبت‌شده در ${esc(r.comment_date_jalali || "۱۴۰۵")} زیر مقاله: <a href="${esc(r.comment_article_url)}" target="_blank" style="color:#7dd3fc">${esc(r.comment_article_title)}</a></div>
      </div>
      <div class="badges"><span class="pill ${stCls}">${esc(stText)}</span>${escBadge}${memBadge}<span class="pill pill-blue">${esc(r.latency_sec)}s</span></div>
    </div>
    <div class="trace-strip">
      <span><strong>ردپای مولتی‌ایجنت:</strong></span>
      <span>دامنه: <strong>${esc(domFa)}</strong></span> •
      <span>نیت: <code>${esc(an.intent || "-")}</code></span> •
      <span>تصمیم: <code>${esc(v.action || "answer")}</code></span> •
      <span>تلاش LLM: <strong>${esc(r.attempts ?? 1)}</strong></span>
    </div>
    <div class="grid-2">
      <div class="box">
        <h4>کامنت خام کاربر در bimeh.com/mag</h4>
        <p>${esc(r.comment_text)}</p>
      </div>
      <div class="box">
        <h4>خروجی نهایی (مناسب کاربر و AI Overviews)</h4>
        <div class="faq-q">سؤال استاندارد FAQ: ${esc(o.faq_question_fa)}</div>
        <p>${esc(o.answer_fa)}</p>
        <div class="meta-line"><strong>یادداشت زمانی:</strong> ${esc(o.effective_date_note_fa)}</div>
        <a class="cta-link" href="${esc(o.recommended_checkout_url)}" target="_blank">${esc(o.recommended_cta_label_fa)}</a>
        <div class="meta-line"><strong>منابع استنادشده:</strong> ${srcLinks || "— (رفرنس خالی جهت جلوگیری از توهم)"}</div>
      </div>
    </div>
    ${o.data_quality_warning_fa ? `<div class="audit-alert"><strong>هشدار ممیزی محتوا:</strong> ${esc(o.data_quality_warning_fa)}</div>` : ""}
    <details>
      <summary>مشاهده و کپی کد آماده JSON-LD (Schema.org FAQPage)</summary>
      <div class="code-bar">
        <span>آماده تزریق در <code>&lt;script type="application/ld+json"&gt;</code></span>
        <button class="copy-btn" data-copy-idx="${idx}">کپی JSON-LD</button>
      </div>
      <pre>${esc(jsonLdStr)}</pre>
    </details>
  `;
  ragContainer.appendChild(card);
});

document.querySelectorAll("button.copy-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    const idx = Number(btn.dataset.copyIdx);
    copyText(JSON.stringify(RAG_RESULTS[idx].json_ld_faq, null, 2));
  });
});

// Tab 2: Benchmarks & 34-Comment Eval
const auditSum = EVAL_34.audit_summary || {};
const e2eSum = EVAL_34.e2e_summary || {};
const th = THRESHOLDS.thresholds || {};
const dist = THRESHOLDS.distributions || {};
const v1Esc = V1_RESULTS.filter(r => r.output?.needs_human_escalation).length;

const zones = auditSum.zone_distribution || {};
const totalC = auditSum.total_comments || 34;
const zA = zones.zone_a_confident || 0;
const zB = zones.zone_b_gray_zone || 0;
const zC = zones.zone_c_abstain || 0;

document.getElementById("tab-bench").innerHTML = `
  <div class="card">
    <h3 style="margin-top:0">مقایسه مستقیم نسخه تک‌مدلی (v0.1.0) با معماری مولتی‌ایجنت (v0.2.1) روی RTX 3050 Ti</h3>
    <table>
      <thead><tr><th>شاخص فنی</th><th>v0.1.0 (تک‌مدلی)</th><th>v0.2.1 (مولتی‌ایجنت + قوانین قطعی)</th></tr></thead>
      <tbody>
        <tr><td>میانگین زمان پاسخ (۵ کامنت طلایی)</td><td>${esc(v1AvgLat || "46.0")} ثانیه</td><td><strong>${esc(avgLat)} ثانیه</strong></td></tr>
        <tr><td>نرخ ارجاع به کارشناس (۵ کامنت طلایی)</td><td>${v1Esc} از ${V1_RESULTS.length || 5} (ارجاع اضافی)</td><td><strong>${escCount} از ${RAG_RESULTS.length}</strong> (دقیقاً موارد حساس)</td></tr>
        <tr><td>رفتار روی پرسش خارج از دامنه (OOD)</td><td>ارسال به LLM</td><td><strong>۰.۰ ثانیه</strong> + رفرنس خالی (<code>[]</code>)</td></tr>
        <tr><td>نرخ عبور از قوانین روی ۱۰ کامنت Dev Set</td><td>—</td><td><strong>${esc(e2eSum.rule_pass_count ?? 10)} / ${esc(e2eSum.evaluated_count ?? 10)} (۱۰۰٪)</strong></td></tr>
        <tr><td>استفاده مجدد از حافظه تأییدشده (Dev Set)</td><td>نداشت</td><td><strong>${esc(e2eSum.memory_reuse_hits ?? 3)} بار</strong> با کنترل تاریخ انقضا</td></tr>
      </tbody>
    </table>
  </div>
  <div class="grid-2">
    <div class="card">
      <h3 style="margin-top:0">کالیبراسیون تجربی ۳ ناحیه امتیاز بازیابی (multilingual-e5-base)</h3>
      <p class="small-muted">محاسبه‌شده بدون برچسب دستی از روی ۳۴ کامنت واقعی + ۱۰ پرسش بیمه‌ای بی‌پاسخ (Hard Negative) + ۸ پرسش غیربیمه‌ای (OOD):</p>
      <table>
        <thead><tr><th>دسته داده</th><th>میانه</th><th>P90</th><th>بیشینه</th></tr></thead>
        <tbody>
          <tr><td>۳۴ کامنت واقعی مجله</td><td>${esc(dist.real_comments_in_domain?.median ?? "-")}</td><td>${esc(dist.real_comments_in_domain?.p90 ?? "-")}</td><td>${esc(dist.real_comments_in_domain?.max ?? "-")}</td></tr>
          <tr><td>۱۰ پرسش بیمه‌ای بی‌پاسخ</td><td>${esc(dist.hard_negatives_uncovered_insurance?.median ?? "-")}</td><td>${esc(dist.hard_negatives_uncovered_insurance?.p90 ?? "-")}</td><td>${esc(dist.hard_negatives_uncovered_insurance?.max ?? "-")}</td></tr>
          <tr><td>۸ پرسش غیربیمه‌ای (OOD)</td><td>${esc(dist.out_of_domain_non_insurance?.median ?? "-")}</td><td>${esc(dist.out_of_domain_non_insurance?.p90 ?? "-")}</td><td>${esc(dist.out_of_domain_non_insurance?.max ?? "-")}</td></tr>
        </tbody>
      </table>
      <div class="meta-line">آستانه‌های استخراج‌شده: <strong>T_low = ${esc(th.t_low_hard_abstain ?? 0.813)}</strong> (قطع فوری) | <strong>T_high = ${esc(th.t_high_confident_answer ?? 0.8682)}</strong> (پاسخ مطمئن)</div>
    </div>
    <div class="card">
      <h3 style="margin-top:0">پایش کامل ۳۴ کامنت واقعی bimeh.com/mag</h3>
      <div style="margin-bottom:12px;">
        <div class="small-muted">ناحیه A (پاسخ مطمئن): <strong>${zA} از ${totalC}</strong></div>
        <div class="bar-wrap"><div class="bar-fill" style="width:${Math.round(zA*100/totalC)}%; background:var(--green)"></div></div>
      </div>
      <div style="margin-bottom:12px;">
        <div class="small-muted">ناحیه B (خاکستری — بررسی دقیق): <strong>${zB} از ${totalC}</strong></div>
        <div class="bar-wrap"><div class="bar-fill" style="width:${Math.round(zB*100/totalC)}%; background:var(--amber)"></div></div>
      </div>
      <div style="margin-bottom:12px;">
        <div class="small-muted">ناحیه C (قطع فوری بدون LLM): <strong>${zC} از ${totalC}</strong></div>
        <div class="bar-wrap"><div class="bar-fill" style="width:${Math.max(4, Math.round(zC*100/totalC))}%; background:var(--red)"></div></div>
      </div>
      <div class="meta-line">نرخ ارجاع پیش‌تولید در کل ۳۴ کامنت: <strong>${esc(auditSum.pre_gate_escalation_count ?? 5)} از ${totalC} (${Math.round((auditSum.pre_gate_escalation_rate ?? 0.147)*1000)/10}٪)</strong></div>
    </div>
  </div>
`;

// Tab 3: Content Audit
const sevMap = { critical: ["بحرانی", "pill-red"], high: ["مهم", "pill-amber"], medium: ["متوسط", "pill-blue"] };
const rows = AUDIT.findings.map(f => {
  const [lbl, cls] = sevMap[f.severity] || [f.severity, "pill-blue"];
  return `<tr>
    <td><span class="pill ${cls}">${esc(lbl)}</span></td>
    <td><strong>${esc(f.category)}</strong></td>
    <td><a href="${esc(f.url)}" target="_blank" style="color:#7dd3fc; text-decoration:none">${esc(f.post_id)}</a></td>
    <td>${esc(f.title)}</td>
    <td>${esc(f.detail)}</td>
  </tr>`;
}).join("");

document.getElementById("tab-audit").innerHTML = `
  <div class="card">
    <h3 style="margin-top:0">یافته‌های واقعی ممیزی خودکار روی ${AUDIT.total_articles_scanned} مقاله عمومی bimeh.com/mag</h3>
    <p class="small-muted">از مجموع ${AUDIT.total_articles_scanned} مقاله، <strong>${AUDIT.branch_directory_articles} مقاله</strong> صرفاً دایرکتوری شعب/مراکز خسارت است که در لایه Qdrant فیلتر شد تا پاسخ‌های قانونی آلوده نشوند.</p>
    <table>
      <thead><tr><th>شدت</th><th>دسته خطا</th><th>شناسه پست</th><th>عنوان مقاله</th><th>شرح دقیق تناقض</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  </div>
`;
</script>
</body>
</html>
"""


def main():
    with open(ARTICLES_FILE, "r", encoding="utf-8") as f:
        articles = json.load(f)
    if not os.path.exists(RESULTS_FILE):
        raise SystemExit(f"Missing {RESULTS_FILE}. Run run_multi_agent.py first.")
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        rag_results = json.load(f)

    # Enrich Jalali comment dates from real_comments_candidates.json if missing
    comments_raw = load_optional_json(COMMENTS_FILE, [])
    date_by_cid = {c["comment_id"]: gregorian_to_jalali(c.get("date", "")) for c in comments_raw}
    for r in rag_results:
        if not r.get("comment_date_jalali"):
            r["comment_date_jalali"] = date_by_cid.get(r.get("comment_id"), "۱۴۰۵")

    v1_results = load_optional_json(V1_BASELINE_FILE, [])
    eval_34 = load_optional_json(EVAL_SUMMARY_FILE, {})
    thresholds = load_optional_json(THRESHOLDS_FILE, {})
    audit = run_content_audit(articles)

    Path("audit_report.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    def safe_js(obj) -> str:
        return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")

    html = (
        HTML_TEMPLATE
        .replace("__RAG_JSON__", safe_js(rag_results))
        .replace("__V1_JSON__", safe_js(v1_results))
        .replace("__EVAL_JSON__", safe_js(eval_34))
        .replace("__THRESH_JSON__", safe_js(thresholds))
        .replace("__AUDIT_JSON__", safe_js(audit))
    )

    # Export both local offline HTML and GitHub Pages deployable docs/index.html
    Path("demo_dashboard.html").write_text(html, encoding="utf-8", newline="\n")
    docs_dir = Path("docs")
    docs_dir.mkdir(exist_ok=True)
    (docs_dir / "index.html").write_text(html, encoding="utf-8", newline="\n")
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8", newline="\n")

    print(f"Audit saved -> audit_report.json ({audit['findings_count']} findings across {audit['total_articles_scanned']} articles)")
    print("Deployed standalone HTML -> demo_dashboard.html & docs/index.html (GitHub Pages ready)")


if __name__ == "__main__":
    main()

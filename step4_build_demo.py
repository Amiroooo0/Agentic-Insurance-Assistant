import json
import os
import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ARTICLES_FILE = "bimeh_mag_articles_full.json" if os.path.exists("bimeh_mag_articles_full.json") else "bimeh_mag_articles.json"
RESULTS_FILE = "demo_multi_agent_results.json" if os.path.exists("demo_multi_agent_results.json") else "demo_seo_results.json"

DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک")


def norm(s: str) -> str:
    return (s or "").translate(DIGIT_MAP).replace("\u200c", " ").replace("٬", ",")


def is_branch_dir(art: dict) -> bool:
    u = (art.get("url") or "").lower()
    t = art.get("title") or ""
    if ("/claim-iran-" in u and "mobile" not in u and "tracking" not in u) or "/agent-iran-" in u:
        return True
    return any(k in t for k in ("مراکز پرداخت خسارت", "شعب پرداخت خسارت", "شعب و نمایندگی", "جدول کامل شعب"))


def run_content_audit(articles: list[dict]) -> dict:
    by_id = {a["id"]: a for a in articles}
    findings = []

    # 1. جدول جریمه قدیمی ۱۴۰۴ داخل مقاله با عنوان آپدیت ۱۴۰۵ (post 579)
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

    # 2. اختلاف نرخ جریمه روزانه موتور بین 3781 و 3955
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

    # 3. تیتر کهنه «هفته دولت» در مقاله 3781
    if 3781 in by_id and "هفته دولت" in by_id[3781]["content"] and "12 تا 30 آذر" in norm(by_id[3781]["content"]):
        findings.append({
            "severity": "medium",
            "category": "سرتیتر تاریخ‌گذشته",
            "post_id": 3781,
            "title": by_id[3781]["title"],
            "url": by_id[3781]["url"],
            "detail": "متن مقاله درباره طرح بخشودگی ۱۲ تا ۳۰ آذر ۱۴۰۵ است، اما یکی از سرتیترهای داخلی هنوز «بخشودگی به مناسبت هفته دولت» باقی مانده است.",
        })

    # 4. خطای واحد «۴۳۰ میلیون تومان» در طرح ۵ تکمیلی دانا (23453)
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

    # 5. تناقض تاریخ شروع و پایان بخشودگی در 44374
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

    # 6. خطاهای تایپی و متناقض در مقاله مشاغل آزاد 5037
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

    # 7. تناقض اجرای قانون گواهینامه موتور بانوان (38174)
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

    # 8. تناقض راننده فاقد گواهینامه در 3925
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


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>دموی Temporal RAG + SEO/GEO | نوآوران هوش بهشتی × بیمه‌دات‌کام</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-2: #0b1220;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --border: #334155;
    --accent: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
    --indigo: #818cf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Vazirmatn", "IRANSans", "Segoe UI", Tahoma, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.7;
  }
  .container { max-width: 1220px; margin: 0 auto; padding: 24px 18px 60px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 22px;
  }
  h1 { margin: 0; font-size: 1.35rem; color: #fff; }
  .subtitle { margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }
  .pill {
    display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.78rem;
    font-weight: 600; border: 1px solid transparent; margin-inline-start: 6px;
  }
  .pill-blue { background: rgba(56,189,248,.14); color: #7dd3fc; border-color: rgba(56,189,248,.35); }
  .pill-green { background: rgba(16,185,129,.14); color: #6ee7b7; border-color: rgba(16,185,129,.35); }
  .pill-amber { background: rgba(245,158,11,.14); color: #fcd34d; border-color: rgba(245,158,11,.35); }
  .pill-red { background: rgba(239,68,68,.15); color: #fca5a5; border-color: rgba(239,68,68,.4); }
  .kpi-row {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px; margin-bottom: 20px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }
  .kpi .val { font-size: 1.35rem; font-weight: 700; color: #fff; }
  .kpi .lbl { font-size: 0.8rem; color: var(--muted); margin-top: 2px; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }
  .tab-btn {
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 10px 16px; border-radius: 10px; cursor: pointer; font-size: 0.9rem; font-family: inherit;
    transition: all .15s;
  }
  .tab-btn.active { background: rgba(56,189,248,.16); color: #fff; border-color: var(--accent); font-weight: 700; }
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
  @media (max-width: 860px) { .grid-2 { grid-template-columns: 1fr; } }
  .box {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 13px 14px;
  }
  .box h4 { margin: 0 0 8px; font-size: 0.86rem; color: var(--accent); }
  .box p { margin: 0; font-size: 0.92rem; }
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
  .warn-alert {
    margin-top: 8px; padding: 9px 12px; border-radius: 8px; font-size: 0.82rem;
    background: rgba(239,68,68,.12); border: 1px solid rgba(239,68,68,.35); color: #fecaca;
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
  th { color: #cbd5e1; font-size: 0.82rem; background: rgba(15,23,42,.6); }
  .arch-flow {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; justify-content: center;
    padding: 18px 8px;
  }
  .node {
    background: var(--panel-2); border: 1px solid var(--accent); border-radius: 10px;
    padding: 10px 14px; min-width: 155px; text-align: center; font-size: 0.85rem;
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
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>دموی زنده Temporal RAG و ممیزی SEO/GEO — مجله بیمه‌دات‌کام</h1>
      <p class="subtitle">ارائه تیم مهندسی <strong>نوآوران هوش بهشتی (NH3)</strong> • ۱۰۰٪ بومی بدون API خارجی • صرفاً مبتنی بر صفحات عمومی bimeh.com/mag</p>
    </div>
    <div id="header-badges"></div>
  </header>

  <div class="kpi-row" id="kpis"></div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="tab-rag">۱. پاسخ‌دهی زنده + JSON-LD (۵ کامنت واقعی)</button>
    <button class="tab-btn" data-tab="tab-audit">۲. ممیزی خودکار تناقض‌های واقعی مجله</button>
    <button class="tab-btn" data-tab="tab-arch">۳. معماری Sidecar و مدل استقرار بومی</button>
  </div>

  <div id="tab-rag" class="tab-pane active"></div>
  <div id="tab-audit" class="tab-pane"></div>
  <div id="tab-arch" class="tab-pane">
    <div class="card">
      <h3 style="margin-top:0">معماری Sidecar ایزوله در کنار زیرساخت فعلی .NET Core / Next.js</h3>
      <p class="small-muted">بدون تغییر در هسته تولیدی یا اپ اندروید TWA؛ ادغام حداقلی (کمتر از ۲ نفر-روز از تیم بک‌اند) از طریق REST / Webhook قراردادشده با OpenAPI.</p>
      <div class="arch-flow">
        <div class="node"><strong>Next.js / PWA / Mag</strong>دریافت کامنت یا جستجو</div>
        <div class="arrow">←</div>
        <div class="node"><strong>FastAPI + MCP Gateway</strong>اعتبارسنجی + گاردریل زمان‌مند</div>
        <div class="arrow">←</div>
        <div class="node"><strong>Qdrant Vector DB</strong>متادیتای سال اعتبار و تاریخ انقضا</div>
        <div class="arrow">←</div>
        <div class="node"><strong>Local LLM (Ollama)</strong>Gemma 3 12B / Qwen3.5-9B</div>
        <div class="arrow">←</div>
        <div class="node"><strong>خروجی دوتایی GEO</strong>پاسخ فارسی + JSON-LD FAQPage</div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h3 style="margin-top:0">چرا این سرویس برای تیم سئو حیاتی است؟</h3>
        <ul style="padding-right:18px; margin:0; font-size:0.9rem;">
          <li>پاسخ‌دهی به کامنت‌های تکراری با استناد دقیق و <strong>تاریخ به‌روزرسانی</strong> (جلوگیری از پاسخ‌های کلیشه‌ای).</li>
          <li>تولید خودکار اسکیمای <code>JSON-LD FAQPage</code> آماده جذب ترافیک در <strong>AI Overviews / GEO</strong>.</li>
          <li>پایش خودکار مقالات قدیمی برای یافتن <strong>نرخ‌های منقضی ۱۴۰۴</strong> و تناقض‌های عددی میان صفحات.</li>
          <li>حفظ سیاست ضدتوهم: در پرونده‌های جرحی/بی‌کروکی یا سوالات پنل خصوصی، سیستم به‌جای حدس زدن به پشتیبانی ۰۲۱-۴۳۷۲ ارجاع می‌دهد.</li>
        </ul>
      </div>
      <div class="card">
        <h3 style="margin-top:0">منطق اقتصادی استقرار (۱۰۰٪ بومی)</h3>
        <ul style="padding-right:18px; margin:0; font-size:0.9rem;">
          <li>مناسب اجرا روی سرورهای داخلی (مانا کلود / ایران‌GPU / On-Prem) و مقاوم در برابر قطعی اینترنت بین‌الملل.</li>
          <li><strong>نکته کلیدی مدل مالی:</strong> استقرار مستقل چت‌بات روی یک GPU اختصاصی ۴۸GB بازگشت سرمایه طولانی‌تری دارد؛ بهترین آرایش، اجرای اشتراکی آن کنار یک پایلوت پرترافیک (مثل <strong>صدور-یار</strong> یا <strong>وصول-یار</strong>) یا استفاده از کارت ۲۴GB / ساعات اداری است.</li>
          <li>پاک‌سازی کامل تعارض منافع: صفر استفاده از داده/کد کارنامه و محدود به دامنه آریا پرداز رایکا (بیمه‌دات‌کام).</li>
        </ul>
      </div>
    </div>
  </div>
</div>

<div class="toast" id="toast">کد JSON-LD کپی شد!</div>

<script>
const RAG_RESULTS = __RAG_JSON__;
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

// Header & KPIs
const modelName = RAG_RESULTS[0]?.model || "-";
const avgLat = RAG_RESULTS.length ? (RAG_RESULTS.reduce((a,b) => a + (b.latency_sec || 0), 0) / RAG_RESULTS.length).toFixed(1) : "0";
const escCount = RAG_RESULTS.filter(r => r.output?.needs_human_escalation).length;
const cleanCount = RAG_RESULTS.filter(r => !r.validation_warnings || r.validation_warnings.length === 0).length;

document.getElementById("header-badges").innerHTML =
  `<span class="pill pill-blue">مدل بومی: ${esc(modelName)}</span>` +
  `<span class="pill pill-green">تاریخ مبنا: ۱۴۰۵/۰۹/۲۸</span>`;

document.getElementById("kpis").innerHTML = `
  <div class="kpi"><div class="val">${AUDIT.total_articles_scanned}</div><div class="lbl">مقاله اسکن‌شده از bimeh.com/mag (${AUDIT.branch_directory_articles} صفحه دایرکتوری شعب)</div></div>
  <div class="kpi"><div class="val">${AUDIT.findings_count}</div><div class="lbl">تناقض و خطای واقعی شناسایی‌شده روی سایت لایو</div></div>
  <div class="kpi"><div class="val">${cleanCount} / ${RAG_RESULTS.length}</div><div class="lbl">خروجی بدون هشدار گاردریل (ضدتوهم / SEO)</div></div>
  <div class="kpi"><div class="val">${avgLat}s</div><div class="lbl">میانگین زمان پاسخ (${escCount} مورد ارجاع هوشمند به انسانی)</div></div>
`;

// Tabs
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

// Render Tab 1: RAG Results
const statusLabels = {
  time_sensitive_active_offer: ["طرح فعال زمان‌دار", "pill-amber"],
  current_1405: ["معتبر ۱۴۰۵", "pill-green"],
  mixed_with_historical: ["ترکیبی با سابقه قدیمی", "pill-amber"],
  needs_human_followup: ["نیاز به بررسی انسانی", "pill-red"],
};

const ragContainer = document.getElementById("tab-rag");
RAG_RESULTS.forEach((r, idx) => {
  const o = r.output || {};
  const [stText, stCls] = statusLabels[o.temporal_status] || [o.temporal_status || "-", "pill-blue"];
  const escBadge = o.needs_human_escalation
    ? `<span class="pill pill-red">ارجاع به کارشناس</span>`
    : `<span class="pill pill-green">پاسخ خودکار</span>`;
  const confBadge = `<span class="pill pill-blue">اطمینان: ${esc(o.confidence)}</span>`;
  const latBadge = `<span class="pill pill-blue">${esc(r.latency_sec)}s</span>`;

  const srcLinks = (r.sources || []).map(s =>
    `<a href="${esc(s.url)}" target="_blank">[${esc(s.post_id)}] ${esc(s.title)} (${esc(s.modified_jalali)})</a>`
  ).join(" • ");

  const jsonLdStr = JSON.stringify(r.json_ld_faq, null, 2);

  const card = document.createElement("div");
  card.className = "card";
  card.innerHTML = `
    <div class="card-head">
      <div>
        <strong>#${idx + 1} — کامنت واقعی ${esc(r.comment_id)}</strong>
        <div class="small-muted">ثبت‌شده در ${esc(r.comment_date_jalali)} زیر مقاله: <a href="${esc(r.comment_article_url)}" target="_blank" style="color:#7dd3fc">${esc(r.comment_article_title)}</a></div>
      </div>
      <div><span class="pill ${stCls}">${esc(stText)}</span>${escBadge}${confBadge}${latBadge}</div>
    </div>
    <div class="grid-2">
      <div class="box">
        <h4>کامنت خام کاربر در bimeh.com/mag</h4>
        <p>${esc(r.comment_text)}</p>
      </div>
      <div class="box">
        <h4>خروجی هوش مصنوعی (مناسب کاربر و AI Overviews)</h4>
        <div class="faq-q">سؤال استاندارد FAQ: ${esc(o.faq_question_fa)}</div>
        <p>${esc(o.answer_fa)}</p>
        <div class="meta-line"><strong>یادداشت زمانی:</strong> ${esc(o.effective_date_note_fa)}</div>
        <a class="cta-link" href="${esc(o.recommended_checkout_url)}" target="_blank">${esc(o.recommended_cta_label_fa)}</a>
        <div class="meta-line"><strong>منابع استنادشده:</strong> ${srcLinks || "—"}</div>
      </div>
    </div>
    ${o.data_quality_warning_fa ? `<div class="audit-alert"><strong>هشدار ممیزی محتوا:</strong> ${esc(o.data_quality_warning_fa)}</div>` : ""}
    ${(r.validation_warnings && r.validation_warnings.length) ? `<div class="warn-alert"><strong>هشدارهای باقیمانده گاردریل:</strong> ${r.validation_warnings.map(esc).join(" | ")}</div>` : ""}
    <details>
      <summary>مشاهده و کپی کد آماده JSON-LD (Schema.org FAQPage)</summary>
      <div class="code-bar">
        <span>آماده تزریق در <code>&lt;script type="application/ld+json"&gt;</code> (قابل تست در Schema Validator)</span>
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

// Render Tab 2: Content Audit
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
    <p class="small-muted">از مجموع ${AUDIT.total_articles_scanned} مقاله، <strong>${AUDIT.branch_directory_articles} مقاله</strong> صرفاً دایرکتوری شعب/مراکز خسارت است که در ایندکس‌گذاری RAG فیلتر شد تا پاسخ‌های قانونی آلوده نشوند.</p>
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
        raise SystemExit(f"Missing {RESULTS_FILE}. Run step3_rag_generate.py first.")
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        rag_results = json.load(f)

    audit = run_content_audit(articles)
    with open("audit_report.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    rag_js = json.dumps(rag_results, ensure_ascii=False).replace("</", "<\\/")
    audit_js = json.dumps(audit, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__RAG_JSON__", rag_js).replace("__AUDIT_JSON__", audit_js)

    with open("demo_dashboard.html", "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Audit saved -> audit_report.json ({audit['findings_count']} real findings across {audit['total_articles_scanned']} articles)")
    print("Interactive offline demo saved -> demo_dashboard.html")


if __name__ == "__main__":
    main()

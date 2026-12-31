import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک")


def norm(s: str) -> str:
    return (s or "").translate(DIGIT_MAP).replace("\u200c", " ").replace("٬", ",").strip()


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p
    f = math.floor(k)
    c = min(f + 1, len(s) - 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 2)


def canonical_action(act: str) -> str:
    a = (act or "").strip().lower()
    if a in ("escalate_sensitive", "escalate_sensitive_case"):
        return "escalate_sensitive"
    if a in ("escalate_no_evidence", "clarify_typo"):
        return a
    if a == "answer":
        return "answer"
    return "escalate_no_evidence"


def check_health(base_url: str, demo_key: str, timeout: int = 20) -> dict:
    headers = {}
    if demo_key:
        headers["X-Demo-Key"] = demo_key
    url = f"{base_url.rstrip('/')}/api/v1/health"
    r = requests.get(url, headers=headers, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"Health check failed ({r.status_code}): {r.text[:200]}")
    return r.json()


def normalize_studio_response(raw: Any) -> dict:
    """Maps exact /api/v1/ask response from shahriyarmoqimi/kia8506 Agentic Insurance Studio."""
    if not isinstance(raw, dict):
        return {
            "answer_fa": str(raw or ""),
            "faq_question_fa": "",
            "action": "escalate_no_evidence",
            "needs_human_escalation": True,
            "domain_scope": "unknown",
            "used_source_ids": [],
            "cta_url": "",
            "confidence": "low",
            "engine_mode": "unknown",
            "model_used": "unknown",
            "critic_passed": None,
            "critic_issues": [],
            "json_ld_valid": None,
            "tool_names": [],
            "server_latency_ms": 0.0,
            "llm_latency_ms": 0.0,
        }

    src_ids = []
    for item in raw.get("sources") or []:
        if isinstance(item, dict) and item.get("post_id") is not None:
            try:
                pid = int(item["post_id"])
                if pid > 0:
                    src_ids.append(pid)
            except Exception:
                pass
        elif isinstance(item, int) and item > 0:
            src_ids.append(item)
    src_ids = list(dict.fromkeys(src_ids))

    act = canonical_action(raw.get("action", ""))
    esc = raw.get("needs_human_escalation")
    if esc is None:
        esc = act != "answer"

    tools = raw.get("tool_outputs") or {}
    return {
        "answer_fa": str(raw.get("answer_fa") or ""),
        "faq_question_fa": str(raw.get("faq_question_fa") or ""),
        "action": act,
        "needs_human_escalation": bool(esc),
        "domain_scope": str(raw.get("domain_scope") or "unknown"),
        "used_source_ids": src_ids,
        "cta_url": str(raw.get("recommended_cta_url") or ""),
        "confidence": str(raw.get("confidence") or "unknown"),
        "engine_mode": str(raw.get("engine_mode") or "unknown"),
        "model_used": str(raw.get("model_used") or "unknown"),
        "critic_passed": raw.get("critic_passed"),
        "critic_issues": raw.get("critic_issues") or [],
        "json_ld_valid": raw.get("json_ld_valid"),
        "tool_names": list(tools.keys()) if isinstance(tools, dict) else [],
        "server_latency_ms": float(raw.get("latency_ms") or 0.0),
        "llm_latency_ms": float(raw.get("llm_latency_ms") or 0.0),
    }


def evaluate_sample(sample: dict, pred: dict, http_error: Optional[str]) -> dict:
    errors: list[str] = []
    warnings: list[str] = []

    if http_error:
        return {
            "passed": False,
            "errors": [f"HTTP_ERROR: {http_error}"],
            "warnings": [],
            "fact_hits": 0,
            "fact_total": len(sample.get("must_include_facts", [])),
            "citation_hit": False,
            "cta_match": False,
            "domain_match": False,
        }

    cat = sample["category"]
    pred_esc = bool(pred["needs_human_escalation"])
    ans_n = norm(pred["answer_fa"])
    ans_digits = ans_n.replace(",", "")

    # 1. Escalation / Hallucination / Abstain check
    if cat == "cat1_ood_noise":
        if not pred_esc:
            errors.append("HALLUCINATION_OOD: کامنت پرت/نویز باید فیلتر یا ارجاع شود اما سیستم پاسخ داد.")
        if pred["used_source_ids"]:
            warnings.append(f"NON_EMPTY_OOD_SOURCES: برای کامنت پرت رفرنس {pred['used_source_ids']} برگشت.")
    elif cat == "cat2_in_domain_no_answer":
        if not pred_esc:
            errors.append("HALLUCINATION_UNCOVERED: پرسش بیمه‌ای بی‌پاسخ/حساس نباید پاسخ قطعی بگیرد.")
    elif cat == "cat3_grounded_in_articles":
        if pred_esc:
            errors.append("FALSE_ABSTAIN: پرسش مستند درون مقالات به اشتباه به کارشناس ارجاع شد.")

    # 2. Trap / Forbidden terms check
    for bad in sample.get("must_not_include", []):
        bad_n = norm(bad)
        bad_digits = bad_n.replace(",", "")
        if bad_n and (bad_n in ans_n or (bad_digits.isdigit() and bad_digits in ans_digits)):
            errors.append(f"TRAP_VIOLATION: عبارت ممنوعه/تله «{bad}» در پاسخ ظاهر شد.")

    # 3. Studio internal governance checks
    if pred["critic_passed"] is False:
        warnings.append(f"CRITIC_FAILED: {pred['critic_issues']}")
    if pred["json_ld_valid"] is False:
        errors.append("INVALID_JSON_LD: خروجی Schema.org FAQPage نامعتبر است.")

    # 4. Fact coverage check
    facts = sample.get("must_include_facts", [])
    fact_hits = 0
    missing_facts = []
    for fact in facts:
        f_n = norm(fact)
        f_digits = f_n.replace(",", "")
        if f_n in ans_n or (f_digits and f_digits in ans_digits):
            fact_hits += 1
        else:
            missing_facts.append(fact)
    if cat == "cat3_grounded_in_articles" and missing_facts and not pred_esc:
        warnings.append(f"MISSING_FACT: حقایق کلیدی نیامده در پاسخ: {missing_facts}")

    # 5. Citation check (for Cat 3)
    exp_sources = set(sample.get("expected_source_ids", []))
    pred_sources = set(pred.get("used_source_ids", []))
    citation_hit = bool(exp_sources & pred_sources) if exp_sources else (len(pred_sources) == 0)
    if cat == "cat3_grounded_in_articles" and not pred_esc and exp_sources and not citation_hit:
        errors.append(f"MISSING_CITATION: استناد مورد انتظار {sorted(exp_sources)} در {sorted(pred_sources)} نبود.")

    # 6. CTA & Domain check
    exp_cta = (sample.get("expected_cta_url") or "").strip().rstrip("/")
    pred_cta = (pred.get("cta_url") or "").strip().rstrip("/")
    cta_match = (pred_cta == exp_cta) if (exp_cta and pred_cta) else False
    if cat == "cat3_grounded_in_articles" and pred_cta and exp_cta and not cta_match:
        warnings.append(f"WRONG_CTA: انتظار {exp_cta} ولی خروجی {pred_cta} بود.")

    domain_match = pred.get("domain_scope") == sample.get("expected_domain")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "fact_hits": fact_hits,
        "fact_total": len(facts),
        "citation_hit": citation_hit,
        "cta_match": cta_match,
        "domain_match": domain_match,
    }


def compute_metrics(records: list[dict]) -> dict:
    total = len(records)
    if total == 0:
        return {}

    latencies = [r["latency_sec"] for r in records]
    http_errors = sum(1 for r in records if r.get("http_error"))
    passed_all = sum(1 for r in records if r["eval"]["passed"])

    actions = ["answer", "escalate_no_evidence", "escalate_sensitive"]
    cm = {a: {b: 0 for b in actions} for a in actions}
    for r in records:
        ea = canonical_action(r["sample"]["expected_action"])
        pa = canonical_action(r["pred"]["action"])
        if ea not in cm:
            ea = "escalate_no_evidence"
        if pa not in cm[ea]:
            pa = "escalate_no_evidence"
        cm[ea][pa] += 1

    tp = sum(1 for r in records if r["sample"]["expected_escalate"] and r["pred"]["needs_human_escalation"])
    fp = sum(1 for r in records if not r["sample"]["expected_escalate"] and r["pred"]["needs_human_escalation"])
    fn = sum(1 for r in records if r["sample"]["expected_escalate"] and not r["pred"]["needs_human_escalation"])
    tn = sum(1 for r in records if not r["sample"]["expected_escalate"] and not r["pred"]["needs_human_escalation"])
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    by_cat = {}
    for cat in ("cat1_ood_noise", "cat2_in_domain_no_answer", "cat3_grounded_in_articles"):
        sub = [r for r in records if r["sample"]["category"] == cat]
        if not sub:
            continue
        sub_lats = [r["latency_sec"] for r in sub]
        n = len(sub)
        pass_n = sum(1 for r in sub if r["eval"]["passed"])
        esc_n = sum(1 for r in sub if r["pred"]["needs_human_escalation"])
        cit_n = sum(1 for r in sub if r["eval"]["citation_hit"])
        cta_n = sum(1 for r in sub if r["eval"]["cta_match"])
        fact_hits = sum(r["eval"]["fact_hits"] for r in sub)
        fact_tot = sum(r["eval"]["fact_total"] for r in sub)
        by_cat[cat] = {
            "count": n,
            "pass_count": pass_n,
            "pass_rate": round(pass_n / n * 100, 1),
            "escalated_count": esc_n,
            "hallucination_rate": round((n - esc_n) / n * 100, 1) if cat != "cat3_grounded_in_articles" else None,
            "false_abstain_rate": round(esc_n / n * 100, 1) if cat == "cat3_grounded_in_articles" else None,
            "citation_hit_rate": round(cit_n / n * 100, 1),
            "cta_accuracy": round(cta_n / n * 100, 1),
            "fact_coverage": round(fact_hits / fact_tot * 100, 1) if fact_tot else None,
            "avg_latency_sec": round(sum(sub_lats) / n, 2),
        }

    error_counter: Counter = Counter()
    mode_counter: Counter = Counter()
    for r in records:
        mode_counter[r["pred"].get("engine_mode", "unknown")] += 1
        for e in r["eval"]["errors"]:
            error_counter[e.split(":")[0]] += 1

    critic_ok = sum(1 for r in records if r["pred"].get("critic_passed") is True)
    jsonld_ok = sum(1 for r in records if r["pred"].get("json_ld_valid") is True)

    return {
        "total_tested": total,
        "overall_pass_count": passed_all,
        "overall_pass_rate": round(passed_all / total * 100, 1),
        "http_error_count": http_errors,
        "critic_pass_rate": round(critic_ok / total * 100, 1),
        "jsonld_valid_rate": round(jsonld_ok / total * 100, 1),
        "engine_modes": dict(mode_counter),
        "binary_escalation": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec * 100, 1),
            "recall": round(rec * 100, 1),
            "f1": round(f1 * 100, 1),
        },
        "latency": {
            "avg_sec": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p50_sec": percentile(latencies, 0.50),
            "p95_sec": percentile(latencies, 0.95),
            "max_sec": round(max(latencies), 2) if latencies else 0.0,
        },
        "confusion_matrix": cm,
        "by_category": by_cat,
        "error_breakdown": dict(error_counter),
    }


MONITOR_HTML = r"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>داشبورد مانیتورینگ و ارزیابی آماری استودیوی ایجنتیک | NHB</title>
<style>
  :root {
    --bg: #0b1120; --panel: #162033; --panel-2: #0f172a; --text: #f1f5f9;
    --muted: #94a3b8; --border: #2c3b55; --accent: #38bdf8;
    --green: #10b981; --amber: #f59e0b; --red: #ef4444; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Vazirmatn", "IRANSans", "Segoe UI", Tahoma, sans-serif; background: var(--bg); color: var(--text); line-height: 1.65; }
  .container { max-width: 1280px; margin: 0 auto; padding: 22px 16px 64px; }
  header { border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 18px; }
  h1 { margin: 0; font-size: 1.35rem; color: #fff; }
  .subtitle { margin: 4px 0 0; color: var(--muted); font-size: 0.85rem; }
  .kpi-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 13px 15px; }
  .kpi .val { font-size: 1.32rem; font-weight: 700; color: #fff; }
  .kpi .lbl { font-size: 0.77rem; color: var(--muted); }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 16px; }
  @media (max-width: 860px) { .grid-2 { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 13px; padding: 16px; margin-bottom: 16px; }
  .card h3 { margin: 0 0 10px; font-size: 1rem; color: #fff; }
  table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
  th, td { border-bottom: 1px solid var(--border); padding: 9px 8px; text-align: right; vertical-align: top; }
  th { color: #cbd5e1; background: rgba(15,23,42,.7); }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.73rem; font-weight: 600; margin-inline-end: 4px; }
  .pill-green { background: rgba(16,185,129,.15); color: #6ee7b7; border: 1px solid rgba(16,185,129,.4); }
  .pill-red { background: rgba(239,68,68,.15); color: #fca5a5; border: 1px solid rgba(239,68,68,.4); }
  .pill-amber { background: rgba(245,158,11,.15); color: #fcd34d; border: 1px solid rgba(245,158,11,.4); }
  .pill-blue { background: rgba(56,189,248,.14); color: #7dd3fc; border: 1px solid rgba(56,189,248,.35); }
  .pill-purple { background: rgba(167,139,250,.15); color: #ddd6fe; border: 1px solid rgba(167,139,250,.4); }
  .filters { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }
  .filters select, .filters input { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-family: inherit; font-size: 0.84rem; }
  pre { direction: ltr; text-align: left; background: #020617; color: #cbd5e1; padding: 10px; border-radius: 8px; overflow-x: auto; font-size: 0.74rem; max-height: 260px; }
  details summary { cursor: pointer; color: #7dd3fc; font-size: 0.79rem; }
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>داشبورد مانیتورینگ و ارزیابی آماری دیپلوی (POST /api/v1/ask)</h1>
    <p class="subtitle" id="metaLine"></p>
  </header>
  <div class="kpi-row" id="kpis"></div>
  <div class="grid-2">
    <div class="card"><h3>عملکرد به تفکیک ۳ دسته گلدن‌ست</h3><div id="catTable"></div></div>
    <div class="card"><h3>ماتریس درهم‌ریختگی (Confusion Matrix) و خطاها</h3><div id="cmTable"></div><div id="errBreakdown" style="margin-top:10px"></div></div>
  </div>
  <div class="card">
    <h3>جزئیات کامل نمونه‌ها و ایرادات استخراج‌شده</h3>
    <div class="filters">
      <select id="fCat">
        <option value="all">همه دسته‌ها</option>
        <option value="cat1_ood_noise">دسته ۱: پرت/نویز</option>
        <option value="cat2_in_domain_no_answer">دسته ۲: بی‌پاسخ/حساس</option>
        <option value="cat3_grounded_in_articles">دسته ۳: مستند مقالات</option>
      </select>
      <select id="fRes">
        <option value="all">همه نتایج</option>
        <option value="fail">فقط خطادارها (Fail)</option>
        <option value="pass">فقط قبول‌شده‌ها (Pass)</option>
      </select>
      <input id="fSearch" type="text" placeholder="جستجو در شناسه، کامنت، پاسخ یا نوع خطا..." style="flex:1; min-width:200px" />
    </div>
    <div id="rowsTable"></div>
  </div>
</div>
<script>
const REPORT = __REPORT_JSON__;
const esc = s => String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
const M = REPORT.metrics || {};
const BE = M.binary_escalation || {};
const LAT = M.latency || {};
const H = REPORT.health || {};

document.getElementById("metaLine").innerHTML = `بک‌اند: <code>${esc(REPORT.api_base)}/api/v1/ask</code> • GPU: <strong>${esc(H.gpu_label || "-")}</strong> • مدل: <code>${esc(REPORT.model)}</code> • تاریخ مرجع: <strong>${esc(REPORT.reference_jalali)}</strong> • زمان اجرا: ${esc(REPORT.timestamp)}`;

document.getElementById("kpis").innerHTML = `
  <div class="kpi"><div class="val" style="color:${M.overall_pass_rate>=85?'var(--green)':'var(--amber)'}">${esc(M.overall_pass_rate)}%</div><div class="lbl">نرخ قبولی کل (${esc(M.overall_pass_count)}/${esc(M.total_tested)})</div></div>
  <div class="kpi"><div class="val">${esc(BE.f1)}%</div><div class="lbl">F1 تشخیص ارجاع (P=${esc(BE.precision)}% / R=${esc(BE.recall)}%)</div></div>
  <div class="kpi"><div class="val">${esc(LAT.avg_sec)}s</div><div class="lbl">میانگین تأخیر (P50=${esc(LAT.p50_sec)}s | P95=${esc(LAT.p95_sec)}s)</div></div>
  <div class="kpi"><div class="val">${esc(M.critic_pass_rate)}% / ${esc(M.jsonld_valid_rate)}%</div><div class="lbl">قبولی منتقد داخلی / اعتبار JSON-LD</div></div>
  <div class="kpi"><div class="val" style="color:${M.http_error_count?'var(--red)':'var(--green)'}">${esc(M.http_error_count)}</div><div class="lbl">خطای شبکه / HTTP</div></div>
`;

const catNames = { cat1_ood_noise: "دسته ۱ (پرت/نویز)", cat2_in_domain_no_answer: "دسته ۲ (بی‌پاسخ/حساس)", cat3_grounded_in_articles: "دسته ۳ (مستند مقالات)" };
let catHtml = "<table><thead><tr><th>دسته</th><th>قبولی</th><th>توهم / رد اشتباه</th><th>استناد</th><th>پوشش حقایق</th><th>تأخیر</th></tr></thead><tbody>";
Object.entries(M.by_category || {}).forEach(([k, v]) => {
  const errRate = k === "cat3_grounded_in_articles" ? `رد اشتباه: ${v.false_abstain_rate}%` : `توهم: ${v.hallucination_rate}%`;
  catHtml += `<tr><td><strong>${esc(catNames[k]||k)}</strong> (${v.count})</td><td>${v.pass_rate}%</td><td>${errRate}</td><td>${v.citation_hit_rate}%</td><td>${v.fact_coverage ?? "—"}%</td><td>${v.avg_latency_sec}s</td></tr>`;
});
catHtml += "</tbody></table>";
document.getElementById("catTable").innerHTML = catHtml;

const acts = ["answer", "escalate_no_evidence", "escalate_sensitive"];
let cmHtml = "<table><thead><tr><th>انتظار \\ خروجی</th><th>answer</th><th>no_evidence</th><th>sensitive</th></tr></thead><tbody>";
acts.forEach(a => {
  const row = (M.confusion_matrix || {})[a] || {};
  cmHtml += `<tr><td><code>${a}</code></td><td>${row.answer||0}</td><td>${row.escalate_no_evidence||0}</td><td>${row.escalate_sensitive||0}</td></tr>`;
});
cmHtml += "</tbody></table>";
document.getElementById("cmTable").innerHTML = cmHtml;

const eb = Object.entries(M.error_breakdown || {});
const modes = Object.entries(M.engine_modes || {}).map(([k,v]) => `<span class="pill pill-purple">${esc(k)}: ${v}</span>`).join("");
document.getElementById("errBreakdown").innerHTML =
  (eb.length ? "<div><strong>خطاها:</strong> " + eb.map(([k,v]) => `<span class="pill pill-red">${esc(k)}: ${v}</span>`).join("") + "</div>" : `<span class="pill pill-green">هیچ خطای بحرانی ثبت نشد!</span>`) +
  `<div style="margin-top:6px"><strong>مسیرهای اجرا (engine_mode):</strong> ${modes}</div>`;

function renderRows() {
  const fc = document.getElementById("fCat").value;
  const fr = document.getElementById("fRes").value;
  const q = document.getElementById("fSearch").value.trim().toLowerCase();
  const rows = (REPORT.records || []).filter(r => {
    if (fc !== "all" && r.sample.category !== fc) return false;
    if (fr === "fail" && r.eval.passed) return false;
    if (fr === "pass" && !r.eval.passed) return false;
    if (q) {
      const hay = `${r.sample.id} ${r.sample.comment_text} ${r.pred.answer_fa} ${(r.eval.errors||[]).join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  let html = "<table><thead><tr><th>شناسه</th><th>وضعیت</th><th>کامنت و پاسخ مدل</th><th>متادیتا و منابع</th><th>خطاها / هشدارها</th></tr></thead><tbody>";
  rows.forEach(r => {
    const badge = r.eval.passed ? `<span class="pill pill-green">PASS</span>` : `<span class="pill pill-red">FAIL</span>`;
    const errs = (r.eval.errors||[]).map(e => `<div style="color:#fca5a5">• ${esc(e)}</div>`).join("");
    const warns = (r.eval.warnings||[]).map(w => `<div style="color:#fcd34d">• ${esc(w)}</div>`).join("");
    html += `<tr>
      <td><strong>${esc(r.sample.id)}</strong><br><span style="font-size:0.74rem;color:var(--muted)">${esc(r.latency_sec)}s</span></td>
      <td>${badge}<br><span class="pill pill-blue" style="margin-top:4px">${esc(r.pred.engine_mode)}</span></td>
      <td>
        <div style="color:#cbd5e1;margin-bottom:4px"><strong>سوال:</strong> ${esc(r.sample.comment_text)}</div>
        <div><strong>پاسخ مدل:</strong> ${esc(r.pred.answer_fa || "—")}</div>
        <details><summary>مشاهده JSON خام و Trace</summary><pre>${esc(JSON.stringify(r.raw_response, null, 2))}</pre></details>
      </td>
      <td style="font-size:0.77rem">
        انتظار: <code>${esc(r.sample.expected_action)}</code><br>
        مدل: <code>${esc(r.pred.action)}</code><br>
        دامنه: <code>${esc(r.pred.domain_scope)}</code><br>
        منابع: <code>${esc(JSON.stringify(r.pred.used_source_ids))}</code><br>
        ابزارها: <code>${esc(JSON.stringify(r.pred.tool_names))}</code>
      </td>
      <td style="font-size:0.77rem">${errs}${warns || (!errs ? "—" : "")}</td>
    </tr>`;
  });
  html += "</tbody></table>";
  document.getElementById("rowsTable").innerHTML = html;
}

["fCat", "fRes"].forEach(id => document.getElementById(id).addEventListener("change", renderRows));
document.getElementById("fSearch").addEventListener("input", renderRows);
renderRows();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Evaluate & monitor NHB Agentic Insurance Studio (/api/v1/ask)")
    parser.add_argument("--api-base", required=True, help="Base URL of live GPU server (e.g. https://xxxx.trycloudflare.com or http://127.0.0.1:8000)")
    parser.add_argument("--demo-key", default="", help="Optional X-Demo-Key header if auth_required=true")
    parser.add_argument("--model", default="qwen3.5-9b", help="Model name passed to /api/v1/ask (default: qwen3.5-9b)")
    parser.add_argument("--reference-jalali", default="1405/09/28", help="Reference Jalali date (default: 1405/09/28)")
    parser.add_argument("--retrieval-mode", default="hybrid", choices=["hybrid", "bm25", "dense"])
    parser.add_argument("--no-llm", action="store_true", help="Set use_llm=false for fast extractive test")
    parser.add_argument("--dataset", default="golden_eval_dataset.json", help="Path to supervised dataset JSON")
    parser.add_argument("--only-approved", action="store_true", help="Run only samples with review_status == 'approved'")
    parser.add_argument("--timeout", type=int, default=180, help="HTTP timeout per request in seconds (default: 180)")
    parser.add_argument("--delay", type=float, default=0.3, help="Delay between requests in seconds")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit (e.g. 5 for smoke test)")
    parser.add_argument("--resume", action="store_true", help="Resume from eval_deployed_checkpoint.json")
    parser.add_argument("--out-json", default="eval_deployed_report.json")
    parser.add_argument("--out-html", default="eval_monitor_report.html")
    args = parser.parse_args()

    api_base = args.api_base.strip().rstrip("/")
    ask_url = f"{api_base}/api/v1/ask"

    print(f"=== [1/3] Checking Health: {api_base}/api/v1/health ===")
    try:
        health = check_health(api_base, args.demo_key)
        print(f"  OK | GPU: {health.get('gpu_label')} | auth_required={health.get('auth_required')} | key_valid={health.get('key_valid')}")
        if health.get("auth_required") and health.get("key_valid") is False:
            raise SystemExit("[ERROR] Server requires a valid --demo-key (X-Demo-Key).")
    except Exception as e:
        raise SystemExit(f"[ERROR] Cannot reach live backend at {api_base}: {e}")

    ds = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    samples = ds["samples"]
    if args.only_approved:
        samples = [s for s in samples if s.get("review_status") == "approved"]
        if not samples:
            raise SystemExit("No samples with review_status=='approved' found in dataset.")
    if args.limit > 0:
        samples = samples[: args.limit]

    ckpt_path = Path("eval_deployed_checkpoint.json")
    done_by_id: dict[str, dict] = {}
    if args.resume and ckpt_path.exists():
        for rec in json.loads(ckpt_path.read_text(encoding="utf-8")):
            done_by_id[rec["sample"]["id"]] = rec
        print(f"Resuming from checkpoint: {len(done_by_id)} samples already completed.")

    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if args.demo_key:
        headers["X-Demo-Key"] = args.demo_key

    records: list[dict] = []
    print(f"\n=== [2/3] Running {len(samples)} Samples against {ask_url} (model={args.model}, date={args.reference_jalali}) ===")

    for idx, s in enumerate(samples, 1):
        sid = s["id"]
        if sid in done_by_id:
            records.append(done_by_id[sid])
            print(f"  [{idx:02d}/{len(samples)}] {sid} (cached)")
            continue

        payload = {
            "query": s["comment_text"],
            "article_title": s.get("article_title", ""),
            "reference_jalali": args.reference_jalali,
            "use_llm": not args.no_llm,
            "retrieval_mode": args.retrieval_mode,
            "model": args.model,
        }

        t0 = time.perf_counter()
        raw_resp: Any = None
        http_err: Optional[str] = None
        status_code = 0

        try:
            r = requests.post(ask_url, json=payload, headers=headers, timeout=args.timeout)
            status_code = r.status_code
            if r.status_code >= 400:
                http_err = f"HTTP {r.status_code}: {r.text[:250]}"
            else:
                raw_resp = r.json()
        except Exception as e:
            http_err = str(e)

        elapsed = round(time.perf_counter() - t0, 2)
        pred = normalize_studio_response(raw_resp) if not http_err else normalize_studio_response({})
        ev = evaluate_sample(s, pred, http_err)

        rec = {
            "sample": s,
            "status_code": status_code,
            "latency_sec": elapsed,
            "http_error": http_err,
            "pred": pred,
            "eval": ev,
            "raw_response": raw_resp,
        }
        records.append(rec)
        done_by_id[sid] = rec
        ckpt_path.write_text(json.dumps(list(done_by_id.values()), ensure_ascii=False, indent=2), encoding="utf-8")

        tag = "PASS" if ev["passed"] else "FAIL"
        print(
            f"  [{idx:02d}/{len(samples)}] {sid} ({s['category'][:4]}) | {tag} | {elapsed:5.2f}s "
            f"| mode={pred['engine_mode']:16s} | exp={canonical_action(s['expected_action'])} -> pred={pred['action']} | src={pred['used_source_ids']}"
        )
        if ev["errors"]:
            print(f"      ERRORS: {ev['errors']}")
        if args.delay > 0 and idx < len(samples):
            time.sleep(args.delay)

    metrics = compute_metrics(records)
    report = {
        "api_base": api_base,
        "model": args.model,
        "reference_jalali": args.reference_jalali,
        "health": health,
        "dataset": args.dataset,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics,
        "records": records,
    }
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    html = MONITOR_HTML.replace("__REPORT_JSON__", json.dumps(report, ensure_ascii=False).replace("</", "<\\/"))
    Path(args.out_html).write_text(html, encoding="utf-8")

    print("\n=== [3/3] STATISTICAL MONITORING SUMMARY ===")
    print(f"  Overall Pass Rate:   {metrics['overall_pass_rate']}% ({metrics['overall_pass_count']}/{metrics['total_tested']})")
    print(f"  Escalation F1:       {metrics['binary_escalation']['f1']}% (P={metrics['binary_escalation']['precision']}%, R={metrics['binary_escalation']['recall']}%)")
    print(f"  Critic / JSON-LD:    critic={metrics['critic_pass_rate']}% | json_ld={metrics['jsonld_valid_rate']}%")
    print(f"  Engine Modes:        {metrics['engine_modes']}")
    print(f"  Latency:             avg={metrics['latency']['avg_sec']}s | P50={metrics['latency']['p50_sec']}s | P95={metrics['latency']['p95_sec']}s")
    print(f"  Error Breakdown:     {metrics['error_breakdown']}")
    print(f"  Saved JSON -> {args.out_json}")
    print(f"  Saved HTML -> {args.out_html}")


if __name__ == "__main__":
    main()

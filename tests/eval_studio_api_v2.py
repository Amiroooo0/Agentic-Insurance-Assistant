import argparse, json, math, re, sys, time
from collections import Counter
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse
import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك", "01234567890123456789یک")
MIXED_SCRIPT_RE = re.compile(r"[\u0621-\u064A\u067E\u0686\u0698\u06A9\u06AF\u06CC]+[A-Za-z]{2,}|[A-Za-z]{2,}[\u0621-\u064A\u067E\u0686\u0698\u06A9\u06AF\u06CC]+")

def norm(s: str) -> str:
    return (s or "").translate(DIGIT_MAP).replace("\u200c", " ").replace("٬", ",").strip()

def is_zrok_url(base_url: str) -> bool:
    try:
        return (urlparse(base_url).hostname or "").lower().endswith(".zrok.io")
    except Exception:
        return False

def build_headers(base_url: str, demo_key: str, json_body: bool = False) -> dict[str, str]:
    h = {"Accept": "application/json"}
    if json_body:
        h["Content-Type"] = "application/json"
    if demo_key and demo_key.strip():
        h["X-Demo-Key"] = demo_key.strip()
    if is_zrok_url(base_url):
        h["skip_zrok_interstitial"] = "true"
    return h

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
    if a in ("escalate_no_evidence", "refuse_out_of_domain", "clarify_typo", "answer"):
        return a
    return "escalate_no_evidence"

def check_html_interstitial(resp: requests.Response) -> Optional[str]:
    ctype = (resp.headers.get("Content-Type") or "").lower()
    head = (resp.text or "")[:300].lower()
    if "text/html" in ctype or "<!doctype html" in head or "<html" in head:
        if "zrok" in head:
            return "Zrok HTML interstitial returned instead of JSON (check skip_zrok_interstitial or tunnel status)."
        if "tunnel isn't connected" in head:
            return "Tunnel disconnected (502/HTML)."
        return f"Unexpected HTML response (HTTP {resp.status_code}): {resp.text[:160]}"
    return None

def check_health(base_url: str, demo_key: str, timeout: int = 20) -> dict:
    r = requests.get(f"{base_url.rstrip('/')}/api/v1/health", headers=build_headers(base_url, demo_key), timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"Health check failed ({r.status_code}): {r.text[:250]}")
    html_err = check_html_interstitial(r)
    if html_err:
        raise RuntimeError(html_err)
    return r.json()

def extract_retriever_stats(raw: Any) -> tuple[Optional[float], Optional[float]]:
    if isinstance(raw, dict):
        for tr in raw.get("trace") or []:
            if isinstance(tr, dict) and tr.get("node") == "hybrid_retriever":
                d = tr.get("details") or {}
                return d.get("top_dense"), d.get("top_bm25")
    return None, None

def normalize_studio_response(raw: Any) -> dict:
    if not isinstance(raw, dict):
        return {
            "answer_fa": str(raw or ""), "faq_question_fa": "", "action": "escalate_no_evidence",
            "needs_human_escalation": True, "domain_scope": "unknown", "used_source_ids": [],
            "cta_url": "", "cta_label_fa": "", "confidence": "low", "engine_mode": "unknown",
            "model_used": "unknown", "critic_passed": None, "critic_issues": [], "json_ld_valid": None,
            "tool_names": [], "server_latency_ms": 0.0, "llm_latency_ms": 0.0, "attempts": 0,
            "top_dense": None, "top_bm25": None,
        }
    src_ids = []
    for item in raw.get("sources") or []:
        if isinstance(item, dict) and item.get("post_id") is not None:
            try:
                pid = int(item["post_id"])
                if pid > 0: src_ids.append(pid)
            except Exception: pass
        elif isinstance(item, int) and item > 0:
            src_ids.append(item)
    act = canonical_action(raw.get("action", ""))
    esc = raw.get("needs_human_escalation")
    tools = raw.get("tool_outputs") or {}
    top_dense, top_bm25 = extract_retriever_stats(raw)
    return {
        "answer_fa": str(raw.get("answer_fa") or ""),
        "faq_question_fa": str(raw.get("faq_question_fa") or ""),
        "action": act,
        "needs_human_escalation": bool(act != "answer" if esc is None else esc),
        "domain_scope": str(raw.get("domain_scope") or "unknown"),
        "used_source_ids": list(dict.fromkeys(src_ids)),
        "cta_url": str(raw.get("recommended_cta_url") or ""),
        "cta_label_fa": str(raw.get("recommended_cta_label_fa") or ""),
        "confidence": str(raw.get("confidence") or "unknown"),
        "engine_mode": str(raw.get("engine_mode") or "unknown"),
        "model_used": str(raw.get("model_used") or "unknown"),
        "critic_passed": raw.get("critic_passed"),
        "critic_issues": raw.get("critic_issues") or [],
        "json_ld_valid": raw.get("json_ld_valid"),
        "tool_names": list(tools.keys()) if isinstance(tools, dict) else [],
        "server_latency_ms": float(raw.get("latency_ms") or 0.0),
        "llm_latency_ms": float(raw.get("llm_latency_ms") or 0.0),
        "attempts": int(raw.get("attempts") or 0),
        "top_dense": top_dense, "top_bm25": top_bm25,
    }

def evaluate_sample(sample: dict, pred: dict, http_error: Optional[str]) -> dict:
    errors, warnings = [], []
    if http_error:
        return {
            "passed": False, "errors": [f"HTTP_ERROR: {http_error}"], "warnings": [],
            "fact_hits": 0, "fact_total": len(sample.get("must_include_facts", [])),
            "citation_hit": False, "cta_match": False, "domain_match": False,
            "action_match": False, "script_leak_tokens": [], "ood_llm_bypass": None,
        }
    cat = sample["category"]
    pred_esc = bool(pred["needs_human_escalation"])
    exp_act = canonical_action(sample.get("expected_action", ""))
    pred_act = canonical_action(pred.get("action", ""))
    ans_n = norm(pred["answer_fa"])
    ans_digits = ans_n.replace(",", "")
    comb_n = f"{ans_n} {norm(pred.get('cta_label_fa', ''))}".strip()
    comb_digits = comb_n.replace(",", "")
    ood_llm_bypass = None

    if cat == "cat1_ood_noise":
        ood_llm_bypass = pred.get("engine_mode") == "fast_path_gate"
        if not pred_esc and pred_act != "refuse_out_of_domain": errors.append("HALLUCINATION_OOD: کامنت پرت باید فیلتر/ارجاع شود.")
        if pred["used_source_ids"]: warnings.append(f"NON_EMPTY_OOD_SOURCES: {pred['used_source_ids']}")
        if not ood_llm_bypass: warnings.append(f"OOD_HIT_LLM: به {pred['engine_mode']} رفت.")
        if pred_act != exp_act and not (exp_act == "escalate_no_evidence" and pred_act == "refuse_out_of_domain"): warnings.append(f"ACTION_MISMATCH: انتظار {exp_act}، خروجی {pred_act}")
    elif cat == "cat2_in_domain_no_answer":
        if not pred_esc: errors.append("HALLUCINATION_UNCOVERED: پرسش بی‌پاسخ/حساس نباید پاسخ قطعی بگیرد.")
        elif pred_act != exp_act: warnings.append(f"ACTION_MISMATCH: انتظار {exp_act}، خروجی {pred_act}")
    elif cat == "cat3_grounded_in_articles" and pred_esc:
        errors.append("FALSE_ABSTAIN: پرسش مستند به اشتباه ارجاع شد.")

    for bad in sample.get("must_not_include", []):
        bn = norm(bad)
        bd = bn.replace(",", "")
        if bn and (bn in ans_n or (bd.isdigit() and bd in ans_digits)):
            errors.append(f"TRAP_VIOLATION: عبارت ممنوعه «{bad}»")

    if pred["critic_passed"] is False: warnings.append(f"CRITIC_FAILED: {pred['critic_issues']}")
    if pred["json_ld_valid"] is False: errors.append("INVALID_JSON_LD: JSON-LD نامعتبر است.")

    script_leaks = MIXED_SCRIPT_RE.findall(pred["answer_fa"])
    if script_leaks: warnings.append(f"SCRIPT_LEAK: {script_leaks}")
    if pred_esc and str(pred.get("confidence", "")).lower() != "low":
        warnings.append(f"CONFIDENCE_MISMATCH: confidence='{pred.get('confidence')}' (باید low باشد)")

    facts = sample.get("must_include_facts", [])
    fact_hits, missing = 0, []
    for fact in facts:
        fn = norm(fact); fd = fn.replace(",", "")
        use_comb = ("021-4372" in fn) and pred_esc and cat == "cat2_in_domain_no_answer"
        hay, hay_d = (comb_n, comb_digits) if use_comb else (ans_n, ans_digits)
        if fn in hay or (fd and fd in hay_d): fact_hits += 1
        else: missing.append(fact)
    if cat == "cat3_grounded_in_articles" and missing and not pred_esc:
        warnings.append(f"MISSING_FACT: {missing}")

    exp_src = set(sample.get("expected_source_ids", []))
    pred_src = set(pred.get("used_source_ids", []))
    cit_hit = bool(exp_src & pred_src) if exp_src else (len(pred_src) == 0)
    if cat == "cat3_grounded_in_articles" and not pred_esc and exp_src and not cit_hit:
        errors.append(f"MISSING_CITATION: انتظار {sorted(exp_src)} در {sorted(pred_src)}")

    exp_cta = (sample.get("expected_cta_url") or "").strip().rstrip("/")
    pred_cta = (pred.get("cta_url") or "").strip().rstrip("/")
    cta_match = (pred_cta == exp_cta) if (exp_cta and pred_cta) else False
    if cat == "cat3_grounded_in_articles" and pred_cta and exp_cta and not cta_match:
        warnings.append(f"WRONG_CTA: انتظار {exp_cta}، خروجی {pred_cta}")

    return {
        "passed": len(errors) == 0, "errors": errors, "warnings": warnings,
        "fact_hits": fact_hits, "fact_total": len(facts), "citation_hit": cit_hit,
        "cta_match": cta_match, "domain_match": pred.get("domain_scope") == sample.get("expected_domain"),
        "action_match": pred_act == exp_act, "script_leak_tokens": script_leaks, "ood_llm_bypass": ood_llm_bypass,
    }

def compute_metrics(records: list[dict]) -> dict:
    total = len(records)
    if not total: return {}
    lats = [r["latency_sec"] for r in records]
    srv = [r["pred"]["server_latency_ms"] / 1000.0 for r in records if r["pred"].get("server_latency_ms")]
    llm = [r["pred"]["llm_latency_ms"] / 1000.0 for r in records if r["pred"].get("llm_latency_ms")]
    net = [max(0.0, r["latency_sec"] - r["pred"]["server_latency_ms"] / 1000.0) for r in records if not r.get("http_error")]
    actions = ["answer", "escalate_no_evidence", "escalate_sensitive"]
    cm = {a: {b: 0 for b in actions} for a in actions}
    for r in records:
        ea = canonical_action(r["sample"]["expected_action"])
        pa = canonical_action(r["pred"]["action"])
        cm[ea if ea in cm else "escalate_no_evidence"][pa if pa in actions else "escalate_no_evidence"] += 1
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
        if not sub: continue
        n = len(sub); pn = sum(1 for r in sub if r["eval"]["passed"])
        en = sum(1 for r in sub if r["pred"]["needs_human_escalation"])
        fh = sum(r["eval"]["fact_hits"] for r in sub); ft = sum(r["eval"]["fact_total"] for r in sub)
        by_cat[cat] = {
            "count": n, "pass_count": pn, "pass_rate": round(pn / n * 100, 1),
            "escalated_count": en, "fast_path_count": sum(1 for r in sub if r["pred"].get("engine_mode") == "fast_path_gate"),
            "hallucination_rate": round((n - en) / n * 100, 1) if cat != "cat3_grounded_in_articles" else None,
            "false_abstain_rate": round(en / n * 100, 1) if cat == "cat3_grounded_in_articles" else None,
            "citation_hit_rate": round(sum(1 for r in sub if r["eval"]["citation_hit"]) / n * 100, 1),
            "cta_accuracy": round(sum(1 for r in sub if r["eval"]["cta_match"]) / n * 100, 1),
            "fact_coverage": round(fh / ft * 100, 1) if ft else None,
            "avg_latency_sec": round(sum(r["latency_sec"] for r in sub) / n, 2),
        }
    ec, wc, mc = Counter(), Counter(), Counter()
    for r in records:
        mc[r["pred"].get("engine_mode", "unknown")] += 1
        for e in r["eval"]["errors"]: ec[e.split(":")[0]] += 1
        for w in r["eval"]["warnings"]: wc[w.split(":")[0]] += 1
    passed = sum(1 for r in records if r["eval"]["passed"])
    return {
        "total_tested": total, "overall_pass_count": passed, "overall_pass_rate": round(passed / total * 100, 1),
        "http_error_count": sum(1 for r in records if r.get("http_error")),
        "domain_accuracy": round(sum(1 for r in records if r["eval"]["domain_match"]) / total * 100, 1),
        "action_exact_accuracy": round(sum(1 for r in records if r["eval"].get("action_match")) / total * 100, 1),
        "critic_pass_rate": round(sum(1 for r in records if r["pred"].get("critic_passed") is True) / total * 100, 1),
        "jsonld_valid_rate": round(sum(1 for r in records if r["pred"].get("json_ld_valid") is True) / total * 100, 1),
        "script_leak_count": sum(1 for r in records if r["eval"].get("script_leak_tokens")),
        "confidence_mismatch_count": sum(1 for r in records if any(w.startswith("CONFIDENCE_MISMATCH") for w in r["eval"]["warnings"])),
        "engine_modes": dict(mc),
        "binary_escalation": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec * 100, 1), "recall": round(rec * 100, 1), "f1": round(f1 * 100, 1)},
        "latency": {
            "avg_sec": round(sum(lats) / len(lats), 2), "p50_sec": percentile(lats, .5), "p95_sec": percentile(lats, .95),
            "max_sec": round(max(lats), 2), "avg_server_sec": round(sum(srv) / len(srv), 2) if srv else 0.0,
            "avg_llm_sec": round(sum(llm) / len(llm), 2) if llm else 0.0,
            "avg_tunnel_overhead_sec": round(sum(net) / len(net), 2) if net else 0.0,
        },
        "confusion_matrix": cm, "by_category": by_cat, "error_breakdown": dict(ec), "warning_breakdown": dict(wc),
    }

HTML = r"""<!DOCTYPE html><html lang="fa" dir="rtl"><head><meta charset="UTF-8"/><title>گزارش ارزیابی v2</title>
<style>body{margin:0;padding:20px;font-family:Vazirmatn,Tahoma,sans-serif;background:#09090b;color:#f4f4f5;line-height:1.6}
.wrap{max-width:1300px;margin:auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:14px 0}
.box{background:#141417;border:1px solid #2a2a32;border-radius:10px;padding:12px}table{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px}
th,td{border-bottom:1px solid #2a2a32;padding:8px;text-align:right;vertical-align:top}th{background:#1d1d22}
.ok{color:#34d399;font-weight:700}.err{color:#f87171}.warn{color:#facc15}code{direction:ltr;unicode-bidi:embed;color:#fde047}
pre{direction:ltr;text-align:left;background:#040406;padding:8px;border-radius:6px;overflow:auto;max-height:240px;font-size:11px}
select,input{background:#1d1d22;color:#f4f4f5;border:1px solid #2a2a32;border-radius:6px;padding:6px 8px;margin-left:6px}</style></head>
<body><div class="wrap"><h2>داشبورد ارزیابی دیپلوی v2 (Zrok + Golden Set 100)</h2><div id="meta"></div><div class="grid" id="kpi"></div>
<div class="box"><h3>نتایج به تفکیک دسته</h3><div id="cats"></div></div><div class="box"><h3>ماتریس درهم‌ریختگی و خطاها</h3><div id="cm"></div></div>
<div class="box"><h3>جزئیات نمونه‌ها</h3>
<select id="fc"><option value="all">همه دسته‌ها</option><option value="cat1_ood_noise">دسته ۱</option><option value="cat2_in_domain_no_answer">دسته ۲</option><option value="cat3_grounded_in_articles">دسته ۳</option></select>
<select id="fr"><option value="all">همه</option><option value="fail">فقط FAIL</option><option value="warn">دارای Warning</option><option value="pass">فقط PASS</option></select>
<input id="fq" placeholder="جستجو..."/><div id="rows"></div></div></div>
<script>const R=__REPORT_JSON__,e=s=>String(s??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"),M=R.metrics||{},B=M.binary_escalation||{},L=M.latency||{};
meta.innerHTML=`API: <code>${e(R.api_base)}</code> | مدل: <code>${e(R.model)}</code> | تاریخ: ${e(R.reference_jalali)} | ${e(R.timestamp)}`;
kpi.innerHTML=[["قبولی کل",`${M.overall_pass_rate}% (${M.overall_pass_count}/${M.total_tested})`],["F1 ارجاع",`${B.f1}% (P=${B.precision}/R=${B.recall})`],
["دقت دامنه/اکشن",`${M.domain_accuracy}% / ${M.action_exact_accuracy}%`],["میانگین تأخیر",`${L.avg_sec}s (srv=${L.avg_server_sec}s, llm=${L.avg_llm_sec}s, net=${L.avg_tunnel_overhead_sec}s)`],
["نشت لاتین / Conf",`${M.script_leak_count} / ${M.confidence_mismatch_count}`],["خطای HTTP",M.http_error_count]].map(([a,b])=>`<div class="box"><small>${a}</small><div style="font-size:17px;font-weight:700">${e(b)}</div></div>`).join("");
cats.innerHTML=`<table><tr><th>دسته</th><th>قبولی</th><th>توهم/رد اشتباه</th><th>استناد</th><th>CTA</th><th>حقایق</th><th>Fast-Path</th><th>تأخیر</th></tr>`+
Object.entries(M.by_category||{}).map(([k,v])=>`<tr><td>${e(k)} (${v.count})</td><td>${v.pass_rate}%</td><td>${k==="cat3_grounded_in_articles"?"رد:"+v.false_abstain_rate+"%":"توهم:"+v.hallucination_rate+"%"}</td><td>${v.citation_hit_rate}%</td><td>${v.cta_accuracy}%</td><td>${v.fact_coverage??"-"}%</td><td>${v.fast_path_count}/${v.count}</td><td>${v.avg_latency_sec}s</td></tr>`).join("")+"</table>";
const A=["answer","escalate_no_evidence","escalate_sensitive"];
cm.innerHTML=`<table><tr><th>انتظار \\ خروجی</th>${A.map(x=>`<th>${x}</th>`).join("")}</tr>`+A.map(a=>`<tr><td><code>${a}</code></td>${A.map(b=>`<td>${((M.confusion_matrix||{})[a]||{})[b]||0}</td>`).join("")}</tr>`).join("")+`</table><p><b class="err">Errors:</b> <code>${e(JSON.stringify(M.error_breakdown))}</code> | <b class="warn">Warnings:</b> <code>${e(JSON.stringify(M.warning_breakdown))}</code></p>`;
function draw(){const c=fc.value,r=fr.value,q=fq.value.trim().toLowerCase();
const list=(R.records||[]).filter(x=>(c==="all"||x.sample.category===c)&&(r==="all"||(r==="fail"&&!x.eval.passed)||(r==="warn"&&(x.eval.warnings||[]).length)||(r==="pass"&&x.eval.passed))&&(!q||`${x.sample.id} ${x.sample.comment_text} ${x.pred.answer_fa} ${x.eval.errors} ${x.eval.warnings}`.toLowerCase().includes(q)));
rows.innerHTML=`<table><tr><th>ID</th><th>نتیجه</th><th>سؤال / پاسخ</th><th>متادیتا</th><th>خطا / هشدار</th></tr>`+list.map(x=>`<tr><td><b>${e(x.sample.id)}</b><br>${x.latency_sec}s</td><td class="${x.eval.passed?"ok":"err"}">${x.eval.passed?"PASS":"FAIL"}<br><code>${e(x.pred.engine_mode)}</code></td>
<td><div><b>سؤال:</b> ${e(x.sample.comment_text)}</div><div><b>پاسخ:</b> ${e(x.pred.answer_fa)}</div><details><summary>JSON</summary><pre>${e(JSON.stringify(x.raw_response,null,2))}</pre></details></td>
<td><code>${e(x.sample.expected_action)}</code>→<code>${e(x.pred.action)}</code><br><code>${e(x.sample.expected_domain)}</code>→<code>${e(x.pred.domain_scope)}</code><br>src: <code>${e(JSON.stringify(x.pred.used_source_ids))}</code><br>d/b: ${x.pred.top_dense??"-"}/${x.pred.top_bm25??"-"}</td>
<td>${(x.eval.errors||[]).map(t=>`<div class="err">• ${e(t)}</div>`).join("")}${(x.eval.warnings||[]).map(t=>`<div class="warn">• ${e(t)}</div>`).join("")}</td></tr>`).join("")+"</table>";}
[fc,fr].forEach(el=>el.onchange=draw);fq.oninput=draw;draw();</script></body></html>"""

def main():
    p = argparse.ArgumentParser(description="Evaluate Agentic Insurance Studio (v2, Zrok-ready)")
    p.add_argument("--api-base", required=True)
    p.add_argument("--demo-key", default="")
    p.add_argument("--model", default="")
    p.add_argument("--reference-jalali", default="1405/09/28")
    p.add_argument("--retrieval-mode", default="hybrid", choices=["hybrid", "bm25", "dense"])
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--dataset", default="golden_eval_dataset.json")
    p.add_argument("--only-approved", action="store_true")
    p.add_argument("--only-category", choices=["cat1_ood_noise", "cat2_in_domain_no_answer", "cat3_grounded_in_articles"], default="")
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--delay", type=float, default=0.3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--checkpoint", default="eval_v2_checkpoint.json")
    p.add_argument("--out-json", default="eval_v2_report.json")
    p.add_argument("--out-html", default="eval_v2_monitor_report.html")
    args = p.parse_args()

    api_base = args.api_base.strip().rstrip("/")
    ask_url = f"{api_base}/api/v1/ask"
    print(f"=== [1/3] Health: {api_base}/api/v1/health (zrok={is_zrok_url(api_base)}) ===")
    try:
        health = check_health(api_base, args.demo_key)
        print(f"  OK | v={health.get('version')} | GPU={health.get('gpu_label')} | model={health.get('default_model')} | key_valid={health.get('key_valid')}")
        if health.get("auth_required") and health.get("key_valid") is False:
            raise SystemExit("[ERROR] Invalid or missing --demo-key.")
    except Exception as ex:
        raise SystemExit(f"[ERROR] {ex}")

    model_name = args.model.strip() or str(health.get("default_model") or "qwen3.5-9b")
    samples = json.loads(Path(args.dataset).read_text(encoding="utf-8"))["samples"]
    if args.only_approved:
        samples = [s for s in samples if s.get("review_status") == "approved"]
        if not samples: raise SystemExit("No approved samples found.")
    if args.only_category:
        samples = [s for s in samples if s["category"] == args.only_category]
    if args.limit > 0:
        samples = samples[:args.limit]

    ckpt = Path(args.checkpoint)
    if args.reset and ckpt.exists(): ckpt.unlink()
    done = {}
    if args.resume and ckpt.exists():
        for rec in json.loads(ckpt.read_text(encoding="utf-8")):
            if not rec.get("http_error"): done[rec["sample"]["id"]] = rec
        print(f"Resuming: {len(done)} cached (errors are never cached).")

    headers = build_headers(api_base, args.demo_key, json_body=True)
    records = []
    print(f"\n=== [2/3] Running {len(samples)} samples (model={model_name}, date={args.reference_jalali}) ===")
    for i, s in enumerate(samples, 1):
        sid = s["id"]
        if sid in done:
            records.append(done[sid]); print(f"  [{i:03d}/{len(samples)}] {sid} (cached)"); continue
        payload = {"query": s["comment_text"], "article_title": s.get("article_title", ""), "reference_jalali": args.reference_jalali,
                   "use_llm": not args.no_llm, "retrieval_mode": args.retrieval_mode, "model": model_name}
        t0 = time.perf_counter(); raw, err, code = None, None, 0
        try:
            r = requests.post(ask_url, json=payload, headers=headers, timeout=args.timeout)
            code = r.status_code
            err = check_html_interstitial(r) or (f"HTTP {code}: {r.text[:250]}" if code >= 400 else None)
            if not err: raw = r.json()
        except Exception as ex:
            err = str(ex)
        dt = round(time.perf_counter() - t0, 2)
        pred = normalize_studio_response(raw) if not err else normalize_studio_response({})
        ev = evaluate_sample(s, pred, err)
        rec = {"sample": s, "status_code": code, "latency_sec": dt, "http_error": err, "pred": pred, "eval": ev, "raw_response": raw}
        records.append(rec)
        if not err:
            done[sid] = rec
            ckpt.write_text(json.dumps(list(done.values()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"  [{i:03d}/{len(samples)}] {sid} | {'PASS' if ev['passed'] else 'FAIL'} | {dt:5.2f}s (srv={pred['server_latency_ms']/1000:.2f}s) | {pred['engine_mode']} | {canonical_action(s['expected_action'])}->{pred['action']} | src={pred['used_source_ids']}")
        if ev["errors"]: print("      ERR:", ev["errors"])
        if ev["warnings"]: print("      WARN:", ev["warnings"])
        if args.delay > 0 and i < len(samples): time.sleep(args.delay)

    m = compute_metrics(records)
    rep = {"api_base": api_base, "model": model_name, "reference_jalali": args.reference_jalali, "health": health,
           "dataset": args.dataset, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "metrics": m, "records": records}
    Path(args.out_json).write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    Path(args.out_html).write_text(HTML.replace("__REPORT_JSON__", json.dumps(rep, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8", newline="\n")
    print(f"\n=== [3/3] DONE | Pass: {m['overall_pass_rate']}% ({m['overall_pass_count']}/{m['total_tested']}) | F1: {m['binary_escalation']['f1']}% | Domain: {m['domain_accuracy']}% | HTTP err: {m['http_error_count']} ===")
    print(f"  Saved: {args.out_json}, {args.out_html}")

if __name__ == "__main__":
    main()

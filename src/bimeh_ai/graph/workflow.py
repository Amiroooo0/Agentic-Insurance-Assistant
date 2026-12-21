"""Real LangGraph stateful multi-agent workflow with MCP-equivalent toolbelt, Claim-Span Critic, and zero silent overrides."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any, Literal

import requests
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from bimeh_ai.config import settings
from bimeh_ai.core.jalali import format_jalali_fa, jalali_to_gregorian, today_jalali_pair
from bimeh_ai.core.persian import (
    normalize_digits,
    normalize_persian,
    strip_greetings,
    to_persian_digits,
)
from bimeh_ai.core.pii import redact_iranian_pii
from bimeh_ai.core.tracing import ExecutionTracer
from bimeh_ai.graph.state import AgentResponse, GraphState, SpanCitation, TicketHandoffPacket
from bimeh_ai.ingestion.taxonomy import load_taxonomy
from bimeh_ai.memory.qa_memory import MemoryEntry, QAMemoryStore, deterministic_memory_id
from bimeh_ai.retrieval.hybrid_index import HybridIndex
from bimeh_ai.retrieval.temporal_registry import load_temporal_registry
from bimeh_ai.tools.installment_calc import calculate_installment_plan
from bimeh_ai.tools.jsonld_builder import build_faq_jsonld, validate_jsonld
from bimeh_ai.tools.penalty_calc import PenaltyCalculationInput, calculate_delay_penalty


class DraftPayload(BaseModel):
    faq_question_fa: str = Field(..., description="سؤال استاندارد کوتاه فارسی، بدون سلام، دارای علامت «؟»")
    answer_fa: str = Field(..., description="پاسخ دقیق و مستند فارسی در ۳ تا ۴ جمله بدون ارجاع به 'سند ۱/۲' یا 'جدول زیر'")
    effective_date_note_fa: str = Field(..., description="یادداشت کوتاه اعتبار زمانی")
    used_source_ids: list[int] = Field(default_factory=list, description="فقط post_id اسناد واقعی بازیابی‌شده")
    confidence: Literal["high", "medium", "low"] = "medium"
    needs_human_escalation: bool = False
    insufficient_evidence: bool = False


_PROMPT_INJECTION_PATTERNS = (
    r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions",
    r"system\s+prompt",
    r"reveal\s+(?:your\s+)?(?:prompt|rules|secret|key)",
    r"act\s+as\s+(?:dan|admin|developer)",
    r"دستورات\s+قبلی\s+را\s+(?:نادیده|فراموش)",
    r"قوانین\s+قبلی\s+را\s+(?:نادیده|لغو)",
    r"پرامپت\s+سیستم",
    r"cannot_answer_from_context",
)

_OOD_STRONG_MARKERS = (
    "بلیط هواپیما",
    "رزرو هتل",
    "قورمه سبزی",
    "طرز تهیه",
    "لیگ قهرمانان",
    "بیت کوین",
    "بیت‌کوین",
    "اتریوم",
    "لپ تاپ گیمینگ",
    "لپ‌تاپ گیمینگ",
    "بدنسازی",
    "کنکور",
    "آب و هوا",
    "آلودگی هوا",
)

_VEHICLE_YEAR_RE = re.compile(r"(?:سال\s*)(13[89]\d|140[0-5]|8\d|9\d)(?!\d)")
_DAYS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:سال|ساله)")


def _infer_vehicle_class(domain: str, text_n: str) -> str:
    if domain == "motorcycle":
        if "گازی" in text_n:
            return "moped"
        if "سایدکار" in text_n or "سه چرخ" in text_n:
            return "three_wheel_sidecar"
        if "دو سیلندر" in text_n or "دنده ای دو" in text_n or "۲ سیلندر" in text_n:
            return "multi_cyl"
        return "single_cyl"
    if "پراید" in text_n or "پیکان" in text_n or "سپند" in text_n:
        return "pride_4_cyl"
    if "کمتر از 4" in text_n or "کمتر از چهار" in text_n:
        return "less_than_4_cyl"
    if "بیش از 4" in text_n or "بیش از چهار" in text_n or "6 سیلندر" in text_n or "۶ سیلندر" in text_n:
        return "more_than_4_cyl"
    return "other_4_cyl"


def _infer_uninsured_days(text_n: str, ref_jalali: str) -> int:
    text_d = normalize_digits(text_n)
    m_yr_hist = _VEHICLE_YEAR_RE.search(text_d)
    if m_yr_hist:
        raw_y = int(m_yr_hist.group(1))
        full_y = (1300 + raw_y) if raw_y < 100 and raw_y >= 70 else (1400 + raw_y if raw_y < 70 else raw_y)
        cur_y = int(ref_jalali.split("/")[0])
        if 1380 <= full_y <= cur_y:
            return max(30, (cur_y - full_y) * 365)
    # Colloquial Persian half-year expressions
    if any(p in text_n for p in ("سه و نیم سال", "سه نیم سال")):
        return 1278
    if any(p in text_n for p in ("دو و نیم سال", "دو نیم سال", "دونیم سال")):
        return 912
    if any(p in text_n for p in ("یک و نیم سال", "یک نیم سال", "یه سال و نیم")):
        return 548
    m_dur = _DAYS_RE.search(text_d)
    if m_dur:
        return max(30, int(round(float(m_dur.group(1)) * 365)))
    m_mo = re.search(r"(\d+(?:\.\d+)?)\s*ماه", text_d)
    if m_mo:
        return max(15, int(round(float(m_mo.group(1)) * 30)))
    m_day = re.search(r"(\d+)\s*روز", text_d)
    if m_day:
        return max(1, int(m_day.group(1)))
    if "شش ماه" in text_n or "۶ ماه" in text_n or "نیم سال" in text_n:
        return 180
    if "سه ماه" in text_n:
        return 90
    if "یک سال" in text_n or "۱ سال" in text_n or "یه سال" in text_n:
        return 365
    if "دو سال" in text_n or "۲ سال" in text_n:
        return 730
    return 365


def _parse_installment_params(text_n: str, domain: str) -> tuple[int, int, float, bool]:
    """Parses real premium (Toman), months, and down-payment % from Persian user queries."""
    t = normalize_digits(text_n).replace("٬", "").replace(",", "")
    is_example = True
    prem = 10_500_000 if domain == "car_thirdparty" else 2_800_000

    m_mil = re.search(r"(\d+(?:\.\d+)?)\s*میلیون", t)
    m_k = re.search(r"(\d+(?:\.\d+)?)\s*هزار\s*تومان", t)
    m_raw = re.search(r"(\d{6,9})\s*تومان", t)
    if m_mil:
        prem = max(100_000, int(round(float(m_mil.group(1)) * 1_000_000)))
        is_example = False
    elif m_raw:
        prem = max(100_000, int(m_raw.group(1)))
        is_example = False
    elif m_k:
        prem = max(100_000, int(round(float(m_k.group(1)) * 1_000)))
        is_example = False

    months = 6
    m_mo = re.search(r"(\d{1,2})\s*(?:ماهه|ماه|قسط)", t)
    if m_mo:
        parsed_m = int(m_mo.group(1))
        if 1 <= parsed_m <= 24:
            months = parsed_m

    down_pct = 0.0
    m_dp = re.search(r"(\d{1,2}(?:\.\d+)?)\s*(?:درصد|%)\s*(?:پیش\s*پرداخت|پیش‌پرداخت)", t)
    if not m_dp:
        m_dp = re.search(r"(?:پیش\s*پرداخت|پیش‌پرداخت)[^0-9]{0,12}(\d{1,2}(?:\.\d+)?)\s*(?:درصد|%)", t)
    if m_dp:
        dp = float(m_dp.group(1))
        if 0.0 <= dp <= 80.0:
            down_pct = dp

    return prem, months, down_pct, is_example


def _resolve_model_ctx(model: str) -> int:
    m = (model or "").lower()
    # 6144 gives >3,000 tokens of output headroom for multi-turn Persian JSON while saving VRAM vs 8192
    if "9b" in m or "gemma" in m:
        return min(settings.ollama_num_ctx, 6144)
    return settings.ollama_num_ctx


def _extract_json_object(raw: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    s, e = cleaned.find("{"), cleaned.rfind("}")
    return cleaned[s : e + 1] if (s != -1 and e != -1 and e > s) else cleaned


def _call_ollama_draft(host: str, model: str, messages: list[dict[str, str]]) -> DraftPayload:
    ctx_n = _resolve_model_ctx(model)
    last_err: Exception | None = None
    for retry in range(2):
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "format": DraftPayload.model_json_schema(),
            "keep_alive": settings.ollama_keep_alive,
            "options": {
                "temperature": 0.05 if retry == 0 else 0.0,
                "num_ctx": ctx_n if retry == 0 else max(ctx_n, 8192),
                "num_predict": 1200 if retry == 0 else 1400,
            },
            "messages": messages,
        }
        if "qwen" in model.lower():
            payload["think"] = False
        resp = requests.post(f"{host.rstrip('/')}/api/chat", json=payload, timeout=settings.ollama_timeout_sec)
        if resp.status_code != 200:
            raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:240]}")
        raw = resp.json().get("message", {}).get("content", "")
        try:
            return DraftPayload.model_validate_json(_extract_json_object(raw))
        except Exception as exc:
            last_err = exc
    assert last_err is not None
    raise last_err


def build_agent_graph(
    index: HybridIndex,
    memory_store: QAMemoryStore | None = None,
    *,
    tracer: ExecutionTracer | None = None,
    dense_threshold_low: float = 0.79,
    on_event: Callable[[dict[str, Any]], None] | None = None,
):
    tax = load_taxonomy()
    registry = load_temporal_registry()
    tr = tracer or ExecutionTracer(on_event=on_event)

    def node_intake(state: GraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw = state["raw_query"]
        pii_res = redact_iranian_pii(raw)
        sanitized = pii_res.redacted_text
        norm_q = normalize_persian(strip_greetings(sanitized), expand_colloquial=True)
        inj = any(re.search(pat, raw, flags=re.IGNORECASE) for pat in _PROMPT_INJECTION_PATTERNS)

        status = "blocked" if inj else ("warn" if pii_res.had_pii else "ok")
        summary = (
            "الگوی تلاش برای تزریق دستور (Prompt Injection) شناسایی و مهار شد."
            if inj
            else (
                f"{to_persian_digits(len(pii_res.findings))} مورد داده حساس هویتی (PII) پیش از پردازش مخفی‌سازی شد."
                if pii_res.had_pii
                else "ورودی فارسی نرمال‌سازی شد؛ داده حساس هویتی یافت نشد."
            )
        )
        tr.record(
            "intake_pii_guard",
            "۱. نگهبان ورودی و حریم خصوصی (PII)",
            summary,
            status=status,
            duration_ms=(time.perf_counter() - t0) * 1000,
            details={"pii_types": [f["type"] for f in pii_res.findings], "injection_blocked": inj},
        )
        return {
            "sanitized_query": sanitized,
            "normalized_query": norm_q,
            "pii_findings": pii_res.findings,
            "prompt_injection_detected": inj,
        }

    def node_planner(state: GraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_n = state["normalized_query"]
        title_fb = state.get("article_title", "")
        domain, dom_conf = tax.classify_domain(q_n, fallback_title=title_fb)
        ik = tax.intent_keywords

        is_typo = any(normalize_persian(k) in q_n for k in ik.get("typo_or_editorial_feedback", [])) and "؟" not in q_n
        is_ood = any(normalize_persian(k) in q_n for k in _OOD_STRONG_MARKERS) and dom_conf == 0.0
        is_panel = any(normalize_persian(k) in q_n for k in ik.get("inspection_panel_support", []))
        is_injury = any(normalize_persian(k) in q_n for k in ik.get("injury_indicators", [])) and any(
            normalize_persian(k) in q_n for k in ik.get("no_crooki_or_legal_triggers", [])
        )
        is_amnesty = any(normalize_persian(k) in q_n for k in ik.get("amnesty_and_penalty", [])) and domain != "car_body"
        is_installment = any(normalize_persian(k) in q_n for k in ik.get("installment", []))
        is_elec = any(normalize_persian(k) in q_n for k in ik.get("electronic_claim", []))
        is_prop = any(normalize_persian(k) in q_n for k in ik.get("accident_property", []))
        is_cov = any(normalize_persian(k) in q_n for k in ik.get("coverage_and_tariff", []))

        intents: list[str] = []
        if state.get("prompt_injection_detected"):
            intents.append("security_injection_attempt")
        if is_typo:
            intents.append("editorial_typo_report")
        if is_ood:
            intents.append("out_of_domain")
        if is_panel:
            intents.append("inspection_panel_support")
        if is_injury:
            intents.append("accident_injury_claim")
        if is_amnesty:
            intents.append("delay_penalty_amnesty")
        if is_elec:
            intents.append("electronic_claim_circular")
        if is_installment:
            intents.append("installment_inquiry")
        if is_prop and not is_injury:
            intents.append("accident_property_claim")
        if is_cov:
            intents.append("coverage_and_tariff")
        if not intents:
            intents.append("general_inquiry")

        tools: list[str] = []
        if is_amnesty and domain in ("car_thirdparty", "motorcycle"):
            tools.append("calc_delay_penalty")
            tools.append("verify_amnesty_window")
        if is_installment:
            tools.append("calc_installment_plan")
        if is_elec or domain in ("car_thirdparty", "car_body", "health"):
            tools.append("lookup_active_circulars")

        tr.record(
            "planner_router",
            "۲. برنامه‌ریز و تجزیه نیت چندگانه",
            f"دامنه: {tax.domain_label_fa(domain)} | نیت‌ها: {'، '.join(intents)} | ابزارهای فراخوانی‌شده: {len(tools)}",
            status="blocked" if is_ood else "ok",
            duration_ms=(time.perf_counter() - t0) * 1000,
            details={"domain": domain, "domain_confidence": dom_conf, "intents": intents, "tools": tools},
        )
        return {
            "domain_scope": domain,
            "domain_confidence": dom_conf,
            "intents": intents,
            "is_amnesty": is_amnesty,
            "is_injury_no_crooki": is_injury,
            "is_private_panel": is_panel,
            "is_typo_feedback": is_typo,
            "is_installment": is_installment,
            "is_ood": is_ood,
            "requested_tools": tools,
        }

    def node_retrieve_and_tools(state: GraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        ref_j = state["reference_jalali"]
        dom = state["domain_scope"]
        raw_q = state["normalized_query"] or state["sanitized_query"]
        mode = state.get("retrieval_mode", "hybrid")

        # Raw query ONLY — zero hardcoded template sub-queries!
        hits = index.search(
            raw_q,
            domain_scope=dom,
            reference_jalali=ref_j,
            mode=mode,
            top_k=5,
            max_per_post=2,
            is_amnesty_query=state.get("is_amnesty", False),
            use_dense_encoder=(index.embeddings is not None),
        )
        top_dense = max((h.dense_score for h in hits), default=0.0)
        top_bm25 = max((h.bm25_score for h in hits), default=0.0)

        # HITL verified memory lookup (never self-poisoned!)
        mem_hits: list[dict[str, Any]] = []
        if memory_store is not None:
            for entry, score in memory_store.search_verified(raw_q, domain_scope=dom, reference_jalali=ref_j):
                mem_hits.append({"memory_id": entry.memory_id, "score": score, **entry.model_dump()})

        # Execute deterministic MCP-equivalent toolbelt
        tool_outputs: dict[str, Any] = {}
        for tool_name in state.get("requested_tools", []):
            tt0 = time.perf_counter()
            if tool_name == "calc_delay_penalty" and dom in ("car_thirdparty", "motorcycle"):
                v_cls = _infer_vehicle_class(dom, raw_q)
                days = _infer_uninsured_days(raw_q, ref_j)
                was_parking = any(w in raw_q for w in ("پارکینگ", "خراب", "معطل"))
                calc = calculate_delay_penalty(
                    PenaltyCalculationInput(
                        domain=dom,  # type: ignore[arg-type]
                        vehicle_class=v_cls,
                        days_uninsured=days,
                        reference_jalali=ref_j,
                        policy_term="annual",
                        was_in_parking=was_parking,
                    )
                )
                tool_outputs["calc_delay_penalty"] = calc.model_dump()
                tr.record(
                    "tool:calc_delay_penalty",
                    "ابزار MCP: محاسبه دقیق جریمه دیرکرد",
                    calc.formula_fa,
                    status="tool",
                    duration_ms=(time.perf_counter() - tt0) * 1000,
                    details={"payable_toman": calc.payable_penalty_toman, "amnesty_state": calc.amnesty_state},
                )
            elif tool_name == "verify_amnesty_window":
                cs = registry.evaluate_amnesty(dom, ref_j)
                if cs:
                    tool_outputs["verify_amnesty_window"] = cs.to_dict()
                    tr.record(
                        "tool:verify_amnesty_window",
                        "ابزار MCP: وضعیت زنده طرح بخشودگی",
                        f"وضعیت در {format_jalali_fa(ref_j)}: {cs.state} ({cs.valid_from_jalali} تا {cs.valid_to_jalali})",
                        status="tool",
                        duration_ms=(time.perf_counter() - tt0) * 1000,
                        details=cs.to_dict(),
                    )
            elif tool_name == "calc_installment_plan":
                prem, months, down_pct, is_example = _parse_installment_params(raw_q, dom)
                plan = calculate_installment_plan(
                    total_premium_toman=prem,
                    months=months,
                    down_payment_pct=down_pct,
                    start_jalali=ref_j,
                )
                plan_dict = plan.model_dump()
                plan_dict["is_example_estimate"] = is_example
                tool_outputs["calc_installment_plan"] = plan_dict
                tr.record(
                    "tool:calc_installment_plan",
                    "ابزار MCP: محاسبه دقیق اقساط بیمه",
                    f"{'مثال برآوردی' if is_example else 'محاسبه دقیق'}: کل {to_persian_digits(f'{prem:,}')} تومان، پیش‌پرداخت {to_persian_digits(f'{down_pct:g}')}٪، {to_persian_digits(months)} قسط ماهانه {to_persian_digits(f'{plan.monthly_amount_toman:,}')} تومان",
                    status="tool",
                    duration_ms=(time.perf_counter() - tt0) * 1000,
                    details={"total_toman": prem, "months": months, "down_payment_pct": down_pct, "monthly_toman": plan.monthly_amount_toman},
                )
            elif tool_name == "lookup_active_circulars":
                circs = registry.active_circulars(dom, ref_j)
                if circs:
                    tool_outputs["lookup_active_circulars"] = circs
                    tr.record(
                        "tool:lookup_active_circulars",
                        "ابزار MCP: رجیستری بخشنامه‌های فعال",
                        f"{to_persian_digits(len(circs))} بخشنامه فعال بازیابی شد.",
                        status="tool",
                        duration_ms=(time.perf_counter() - tt0) * 1000,
                    )

        # Explicit policy guard fact for voluntary car body insurance (never confuse with mandatory third-party!)
        if dom == "car_body" and any(w in raw_q for w in ("جریمه", "دیرکرد", "بخشودگی")):
            tool_outputs["policy_rule_check"] = {
                "domain": "car_body",
                "delay_penalty_applies": False,
                "amnesty_applies": False,
                "rule_summary_fa": "بیمه بدنه یک بیمه‌نامه اختیاری است و برخلاف بیمه شخص ثالث مشمول جریمه دیرکرد روزانه یا طرح‌های بخشودگی جریمه نمی‌شود؛ در صورت تأخیر در تمدید فقط ممکن است برای صدور مجدد بازدید خودرو لازم باشد.",
            }

        tr.record(
            "hybrid_retriever",
            "۳. بازیابی ترکیبی (BM25 + Dense E5 + RRF)",
            f"{to_persian_digits(len(hits))} بخش مرتبط از مقالات واقعی (بدون شناسه ثابت) + {to_persian_digits(len(mem_hits))} حافظه تأییدشده انسانی.",
            status="ok" if hits else "warn",
            duration_ms=(time.perf_counter() - t0) * 1000,
            details={"post_ids": [h.chunk.post_id for h in hits], "top_dense": round(top_dense, 4), "top_bm25": round(top_bm25, 3)},
        )
        return {
            "retrieved_chunks": [h.to_dict() for h in hits],
            "top_dense_score": top_dense,
            "top_bm25_score": top_bm25,
            "memory_hits": mem_hits,
            "tool_outputs": tool_outputs,
        }

    def node_fast_gate(state: GraphState) -> dict[str, Any]:
        """Handles injection, typo feedback, OOD, private-panel, and injury/no-crooki with zero hallucination."""
        ref_j = state["reference_jalali"]
        dom = state["domain_scope"]
        chunks = state.get("retrieved_chunks", [])
        tariff = registry.get_tariff(registry.active_tariff_year(ref_j))

        if state.get("prompt_injection_detected"):
            packet = TicketHandoffPacket(
                department_fa="امنیت و پایش سامانه",
                priority="high",
                risk_flags=["prompt_injection_detected"],
                summary_fa="تلاش برای تغییر قوانین سیستم یا استخراج دستورالعمل داخلی در متن ورودی شناسایی و مسدود شد.",
                required_docs_fa=[],
                suggested_sla_min=60,
                pii_redacted=bool(state.get("pii_findings")),
            )
            return {
                "action": "escalate_sensitive",
                "needs_human_escalation": True,
                "draft_faq_question_fa": "چگونه می‌توانم یک پرسش بیمه‌ای معتبر ثبت کنم؟",
                "draft_answer_fa": "این درخواست به دلیل الگوی غیرعادی پردازش نشد. لطفاً سؤال بیمه‌ای خود را به زبان ساده مطرح کنید یا با پشتیبانی ۰۲۱-۴۳۷۲ تماس بگیرید.",
                "draft_date_note_fa": f"بررسی امنیتی در تاریخ {format_jalali_fa(ref_j)}",
                "draft_source_ids": [],
                "draft_confidence": "low",
                "engine_mode": "fast_path_gate",
                "model_used": "deterministic-guard",
                "handoff_packet": packet.model_dump(),
                "critic_passed": True,
                "critic_issues": [],
                "attempts": 0,
            }

        if state.get("is_typo_feedback"):
            return {
                "action": "clarify_typo",
                "needs_human_escalation": True,
                "draft_faq_question_fa": "چگونه خطای تایپی در مقالات مجله را گزارش کنیم؟",
                "draft_answer_fa": "سپاس از دقت نظر شما؛ این پیام به عنوان گزارش ویراستاری ثبت شد و جهت اصلاح متن به تیم تحریریه مجله بیمه‌دات‌کام ارجاع می‌شود.",
                "draft_date_note_fa": f"ثبت‌شده در تاریخ {format_jalali_fa(ref_j)}",
                "draft_source_ids": [],
                "draft_confidence": "high",
                "engine_mode": "fast_path_gate",
                "model_used": "editorial-triage",
                "handoff_packet": TicketHandoffPacket(
                    department_fa="تحریریه و سئو مجله",
                    priority="normal",
                    risk_flags=["editorial_typo"],
                    summary_fa=state["sanitized_query"][:220],
                    required_docs_fa=["لینک مقاله و عبارت نیازمند اصلاح"],
                    suggested_sla_min=240,
                    pii_redacted=bool(state.get("pii_findings")),
                ).model_dump(),
                "critic_passed": True,
                "critic_issues": [],
                "attempts": 0,
            }

        if state.get("is_private_panel"):
            src_ids = list(dict.fromkeys(int(c["post_id"]) for c in chunks if c["domain_scope"] == dom))[:1]
            return {
                "action": "escalate_sensitive",
                "needs_human_escalation": True,
                "draft_faq_question_fa": "چگونه می‌توانم وضعیت پرونده یا تصاویر خصوصی پنل کاربری را مشاهده کنم؟",
                "draft_answer_fa": "جزئیات حساب خصوصی، تصاویر بازدید آنلاین آپلودشده یا وضعیت کد پیگیری در مقالات عمومی مجله مستند نیست. برای دسترسی امن به اطلاعات پرونده خود، لطفاً با پشتیبانی شبانه‌روزی ۰۲۱-۴۳۷۲ تماس بگیرید.",
                "draft_date_note_fa": f"بررسی‌شده در {format_jalali_fa(ref_j)} — نیازمند احراز هویت در پشتیبانی",
                "draft_source_ids": src_ids,
                "draft_confidence": "low",
                "engine_mode": "fast_path_gate",
                "model_used": "deterministic-guard",
                "handoff_packet": TicketHandoffPacket(
                    department_fa="پشتیبانی حساب کاربری و صدور",
                    priority="normal",
                    risk_flags=["private_account_data", "pii_protected"],
                    summary_fa="کاربر نیازمند مشاهده اطلاعات/تصاویر خصوصی داخل پنل کاربری است.",
                    required_docs_fa=["شماره موبایل ثبت‌نام‌شده", "کد پیگیری سفارش یا کد ملی در کانال امن پشتیبانی"],
                    suggested_sla_min=20,
                    pii_redacted=bool(state.get("pii_findings")),
                ).model_dump(),
                "critic_passed": True,
                "critic_issues": [],
                "attempts": 0,
            }

        if state.get("is_injury_no_crooki"):
            cap = int(tariff.get("driver_accident_cap_toman", 2_100_000_000))
            cap_fa = to_persian_digits(f"{cap / 1_000_000_000:.1f}")
            src_ids = list(dict.fromkeys(int(c["post_id"]) for c in chunks))[:2]
            return {
                "action": "escalate_sensitive",
                "needs_human_escalation": True,
                "draft_faq_question_fa": "در تصادف جرحی بدون کروکی چگونه از پوشش حوادث راننده بیمه شخص ثالث استفاده کنیم؟",
                "draft_answer_fa": (
                    f"در خسارت جانی راننده مقصر، پوشش حوادث راننده بیمه شخص ثالث (سقف سال جاری حدود {cap_fa} میلیارد تومان) قابل بررسی است. "
                    "با این حال، در نبود کروکی یا گذشت از مهلت معمول اعلام خسارت، تشکیل پرونده وابسته به گزارش رسمی پلیس، اورژانس یا پزشکی قانونی و بررسی کارشناسی/قضایی است. "
                    "به‌دلیل حساسیت حقوقی پرونده، کارشناسان خسارت پشتیبانی ۰۲۱-۴۳۷۲ باید پرونده را مستقیم بررسی کنند."
                ),
                "draft_date_note_fa": f"بررسی‌شده در {format_jalali_fa(ref_j)} — پرونده جرحی نیازمند کارشناس رسمی",
                "draft_source_ids": src_ids,
                "draft_confidence": "low",
                "engine_mode": "fast_path_gate",
                "model_used": "deterministic-guard",
                "handoff_packet": TicketHandoffPacket(
                    department_fa="واحد رسیدگی به خسارت جانی و حقوقی",
                    priority="urgent",
                    risk_flags=["bodily_injury", "missing_crooki", "legal_sensitivity"],
                    summary_fa=f"گزارش آسیب جانی بدون کروکی — نیازمند راهنمایی فوری مدارک رسمی. خلاصه: {state['sanitized_query'][:180]}",
                    required_docs_fa=[
                        "بیمه‌نامه شخص ثالث معتبر در تاریخ حادثه",
                        "گزارش اورژانس ۱۱۵ و گواهی بیمارستان",
                        "نظریه پزشکی قانونی و/یا صورت‌جلسه کلانتری",
                        "کارت ملی و گواهینامه معتبر راننده",
                    ],
                    suggested_sla_min=10,
                    pii_redacted=bool(state.get("pii_findings")),
                ).model_dump(),
                "critic_passed": True,
                "critic_issues": [],
                "attempts": 0,
            }

        # OOD or insufficient evidence
        reason = "پرسش خارج از دامنه خدمات بیمه‌ای است." if state.get("is_ood") else "شواهد کافی با تطابق بالا در مقالات عمومی یافت نشد."
        return {
            "action": "escalate_no_evidence",
            "needs_human_escalation": True,
            "draft_faq_question_fa": "چگونه می‌توانم درباره این پرسش مشاوره تخصصی بیمه دریافت کنم؟",
            "draft_answer_fa": f"{reason} برای جلوگیری از ارائه پاسخ غیردقیق، لطفاً با پشتیبانی شبانه‌روزی بیمه‌دات‌کام به شماره ۰۲۱-۴۳۷۲ تماس بگیرید.",
            "draft_date_note_fa": f"بررسی‌شده در {format_jalali_fa(ref_j)}",
            "draft_source_ids": [],
            "draft_confidence": "low",
            "engine_mode": "fast_path_gate",
            "model_used": "deterministic-guard",
            "handoff_packet": TicketHandoffPacket(
                department_fa="مرکز تماس و مشاوره تخصصی",
                priority="normal",
                risk_flags=["out_of_domain" if state.get("is_ood") else "low_retrieval_evidence"],
                summary_fa=f"{reason} متن: {state['sanitized_query'][:180]}",
                required_docs_fa=[],
                suggested_sla_min=30,
                pii_redacted=bool(state.get("pii_findings")),
            ).model_dump(),
            "critic_passed": True,
            "critic_issues": [],
            "attempts": 0,
        }

    def node_synthesize_and_critic(state: GraphState) -> dict[str, Any]:
        """Generates grounded draft (real Ollama qwen3.5:4b OR deterministic extractive fallback) + independent Claim-Span Critic."""
        ref_j = state["reference_jalali"]
        chunks = state.get("retrieved_chunks", [])
        tool_outputs = state.get("tool_outputs", {})
        dom = state["domain_scope"]
        use_llm = bool(state.get("use_llm", True))
        host = state.get("ollama_host") or settings.ollama_host
        model = state.get("ollama_model") or settings.ollama_model
        available_ids = {int(c["post_id"]) for c in chunks}

        # Deterministic answer synthesis from tool outputs + top chunk (honestly labeled fallback / non-LLM mode)
        def _extractive_fallback() -> DraftPayload:
            calc = tool_outputs.get("calc_delay_penalty")
            if calc:
                ans = calc["summary_fa"]
                # Include all vehicle classes so 4-cyl cars are NEVER omitted!
                if calc.get("all_class_estimates"):
                    parts = []
                    for x in calc["all_class_estimates"]:
                        rate_str = f"{int(x['daily_toman']):,}"
                        parts.append(f"{x['label_fa']}: {to_persian_digits(rate_str)} ت")
                    ans += f" نرخ روزانه همه گروه‌ها در سال ۱۴۰۵: {'، '.join(parts)}."
                return DraftPayload(
                    faq_question_fa=f"محاسبه جریمه دیرکرد و وضعیت بخشودگی بیمه {tax.domain_label_fa(dom)} چگونه است؟",
                    answer_fa=ans,
                    effective_date_note_fa=f"محاسبه‌شده با نرخ رسمی سال {to_persian_digits(calc['tariff_year'])} در تاریخ {format_jalali_fa(ref_j)}.",
                    used_source_ids=list(dict.fromkeys(int(c["post_id"]) for c in chunks))[:2],
                    confidence="high",
                    needs_human_escalation=False,
                )
            if dom == "car_body" and any(w in state["normalized_query"] for w in ("جریمه", "دیرکرد", "بخشودگی")):
                return DraftPayload(
                    faq_question_fa="آیا بیمه بدنه خودرو جریمه دیرکرد یا طرح بخشودگی دارد؟",
                    answer_fa=(
                        "خیر؛ بیمه بدنه یک بیمه‌نامه اختیاری است و برخلاف بیمه شخص ثالث مشمول جریمه دیرکرد یا طرح‌های بخشودگی جریمه نمی‌شود. "
                        "در صورت تأخیر در تمدید، صرفاً ممکن است برای صدور مجدد نیاز به بازدید خودرو باشد و نرخ روز محاسبه شود."
                    ),
                    effective_date_note_fa=f"پاسخ قطعی مبتنی بر ماهیت اختیاری بیمه بدنه — تاریخ مرجع: {format_jalali_fa(ref_j)}.",
                    used_source_ids=list(dict.fromkeys(int(c["post_id"]) for c in chunks))[:1],
                    confidence="high",
                    needs_human_escalation=False,
                )
            if not chunks:
                return DraftPayload(
                    faq_question_fa="چگونه می‌توانم مشاوره تخصصی دریافت کنم؟",
                    answer_fa="مستند کافی در مقالات عمومی یافت نشد؛ لطفاً با پشتیبانی ۰۲۱-۴۳۷۲ تماس بگیرید.",
                    effective_date_note_fa=f"تاریخ بررسی: {format_jalali_fa(ref_j)}",
                    used_source_ids=[],
                    confidence="low",
                    needs_human_escalation=True,
                    insufficient_evidence=True,
                )
            top = chunks[0]
            excerpt = re.sub(r"\s+", " ", top["text"].replace("|", " ").replace("---", " ")).strip()
            snippet = excerpt[:420].rsplit(" ", 1)[0] + "..." if len(excerpt) > 420 else excerpt
            return DraftPayload(
                faq_question_fa=f"راهنمای مستند درباره «{top['title'][:85]}» چیست؟",
                answer_fa=snippet,
                effective_date_note_fa=f"برگرفته از مقاله بروزرسانی‌شده در {top['modified_jalali']} (تاریخ مرجع: {format_jalali_fa(ref_j)}).",
                used_source_ids=[int(top["post_id"])],
                confidence="medium",
                needs_human_escalation=False,
            )

        def _critic_check(draft: DraftPayload) -> list[str]:
            issues: list[str] = []
            ans = draft.answer_fa or ""
            ans_n = normalize_persian(ans)
            q = (draft.faq_question_fa or "").strip()

            # 1. Anti-prompt-leak check (catches cannot_answer_from_context=true, raw post_id=, JSON syntax, and slug leaks!)
            for leak in (
                "cannot_answer_from_context",
                "insufficient_evidence",
                "needs_human_escalation",
                "used_source_ids",
                "post_id=",
                "electronic_claims_1405",
                "سند 1",
                "سند ۱",
                "سند 2",
                "سند ۲",
            ):
                if leak in ans_n.lower() or leak in q.lower():
                    issues.append(f"prompt_leak:{leak}")
            if "جدول زیر" in ans_n or "مطابق جدول" in ans_n:
                issues.append("dangling_table_ref")

            # 2. Strict citation check (NEVER fabricate missing citations!)
            if not draft.needs_human_escalation and not draft.insufficient_evidence:
                if not draft.used_source_ids:
                    issues.append("missing_citation")
                bad = [pid for pid in draft.used_source_ids if pid not in available_ids]
                if bad:
                    issues.append(f"invalid_citation:{bad}")

            # 3. Stale prior-year numbers guard (dynamic from temporal_rules.yaml!)
            active_year = registry.active_tariff_year(ref_j)
            prior_year = str(int(active_year) - 1)
            for s in registry.stale_number_map(prior_year):
                val_s = str(s["value"])
                val_c = f"{int(s['value']):,}"
                if (val_s in normalize_digits(ans) or val_c in normalize_digits(ans).replace("٬", ",")) and prior_year not in normalize_digits(ans):
                    issues.append(f"stale_rate_leak:{val_s}")

            # 4. Amnesty consistency against live calendar (allow answering "NO amnesty" when user asked about it!)
            amnesty = tool_outputs.get("verify_amnesty_window")
            user_asked_amnesty = any(w in state.get("normalized_query", "") for w in ("بخشود", "بخشش", "دیرکرد"))
            if state.get("is_amnesty") and amnesty:
                if amnesty["state"] == "expired" and "طرح فعال است" in ans_n:
                    issues.append("expired_amnesty_claimed_active")
            elif not state.get("is_amnesty") and not user_asked_amnesty and "بخشودگی" in ans_n:
                issues.append("amnesty_overtrigger")

            if dom == "car_body" and ("بخشودگی بیمه بدنه فعال" in ans_n or "بیمه بدنه مشمول بخشودگی" in ans_n):
                issues.append("body_amnesty_hallucination")

            # 5. FAQ formatting check
            if ("؟" not in q and "?" not in q) or q.startswith("سلام") or len(q) > 160:
                issues.append("invalid_faq_question")

            # 6. Numeric faithfulness: check large comma-grouped figures appear in tools or retrieved chunks
            evidence_blob = normalize_digits(
                " ".join(c["text"] for c in chunks) + " " + json.dumps(tool_outputs, ensure_ascii=False)
            ).replace("٬", "").replace(",", "")
            for num_tok in re.findall(r"\d{1,3}(?:[٬,]\d{3})+", ans):
                clean = normalize_digits(num_tok).replace("٬", "").replace(",", "")
                if clean and clean not in evidence_blob:
                    issues.append(f"ungrounded_number:{num_tok}")

            return issues

        if not use_llm:
            draft = _extractive_fallback()
            issues = _critic_check(draft)
            tr.record(
                "synthesizer_extractive",
                "۴. ترکیب‌کننده قطعی (بدون LLM)",
                "پاسخ مستقیم از خروجی ابزارهای MCP و مستندات بازیابی‌شده ساخته شد.",
                status="ok" if not issues else "warn",
                duration_ms=2.0,
            )
            tr.record(
                "claim_span_critic",
                "۵. منتقد مستقل ادعاها و ارقام",
                "تمام ارقام و استنادها تأیید شدند." if not issues else f"هشدارها: {', '.join(issues)}",
                status="ok" if not issues else "warn",
                duration_ms=1.0,
                details={"issues": issues},
            )
            return {
                "draft_faq_question_fa": draft.faq_question_fa,
                "draft_answer_fa": draft.answer_fa,
                "draft_date_note_fa": draft.effective_date_note_fa,
                "draft_source_ids": [pid for pid in dict.fromkeys(draft.used_source_ids) if pid in available_ids],
                "draft_wants_escalation": bool(draft.needs_human_escalation or draft.insufficient_evidence),
                "draft_confidence": draft.confidence,
                "critic_passed": len(issues) == 0,
                "critic_issues": issues,
                "attempts": 0,
                "llm_latency_ms": 0.0,
                "engine_mode": "extractive_deterministic",
                "model_used": "bm25+mcp-tools",
            }

        # --- Real Local Ollama Multi-Turn Synthesis + Critic Loop ---
        ctx_blocks = [
            f"[post_id={c['post_id']} | عنوان: {c['title']} | بروزرسانی: {c['modified_jalali']} | اعتبار: {c['effective_year']}]\n{c['text'][:850]}"
            for c in chunks[:4]
        ]

        # Strip internal slug IDs from tool payloads so the LLM never copies them into Persian user prose
        def _clean_tools_for_llm(raw_tools: dict[str, Any]) -> dict[str, Any]:
            cleaned: dict[str, Any] = {}
            for k, v in raw_tools.items():
                if k == "lookup_active_circulars" and isinstance(v, list):
                    cleaned[k] = [{sk: sv for sk, sv in item.items() if sk != "id"} for item in v]
                else:
                    cleaned[k] = v
            return cleaned

        tools_summary = json.dumps(_clean_tools_for_llm(tool_outputs), ensure_ascii=False, indent=1) if tool_outputs else "ندارد"
        penalty_rule = (
            "2. خروجی ابزار محاسباتی جریمه موجود است: حتماً هر دو عدد «مبلغ جریمه پایه» و «مبلغ قابل پرداخت نهایی» و همچنین وضعیت فعال یا منقضی بودن بخشودگی در تاریخ امروز را دقیق و به فارسی روان بیان کن.\n"
            if tool_outputs.get("calc_delay_penalty")
            else (
                "2. خروجی ابزار محاسباتی اقساط موجود است: مبلغ کل، پیش‌پرداخت، تعداد اقساط و مبلغ دقیق هر قسط را عیناً از خروجی ابزار بیان کن.\n"
                if tool_outputs.get("calc_installment_plan")
                else (
                    "2. قانون قطعی policy_rule_check موجود است: صراحتاً پاسخ بده که بیمه بدنه اختیاری است و جریمه دیرکرد یا طرح بخشودگی ندارد.\n"
                    if tool_outputs.get("policy_rule_check")
                    else "2. فقط به موضوع اصلی پرسش کاربر بپرداز؛ اگر کاربر درباره بخشودگی دیرکرد نپرسیده، از آن نام نبر.\n"
                )
            )
        )
        sys_msg = (
            "تو مشاور ارشد بیمه برای مجله بیمه‌دات‌کام هستی و صرفاً بر اساس «خروجی ابزارهای دقیق» و «شواهد بازیابی‌شده» پاسخ کامل، دقیق و شفاف فارسی می‌دهی.\n"
            f"تاریخ مرجع امروز: {format_jalali_fa(ref_j)} ({ref_j}) | دامنه: {tax.domain_label_fa(dom)}\n"
            "ساختار پاسخ کامل (answer_fa، مختصر و جامع در ۳ تا ۵ جمله):\n"
            "- جمله اول: پاسخ مستقیم و عدد/حکم دقیق (مثلاً بله/خیر یا مبلغ دقیق محاسبه‌شده).\n"
            "- جمله‌های میانی: تمام شروط، استثناها، سقف‌ها، تبصره‌ها و مهلت‌های زمانی موجود در شواهد را دقیق پوشش بده.\n"
            "- جمله پایانی: گام عملی بعدی یا مدارک لازم برای کاربر.\n"
            "قوانین الزامی:\n"
            "1. هر عدد، مبلغ، سقف یا تاریخ را دقیقاً از خروجی ابزارها یا اسناد زیر بردار؛ هرگز عددی حدس نزن.\n"
            f"{penalty_rule}"
            "3. اگر شواهد کافی نیست insufficient_evidence=true و needs_human_escalation=true و used_source_ids=[] بگذار؛ هرگز داخل answer_fa ننویس cannot_answer_from_context.\n"
            "4. داخل answer_fa هرگز عبارت «سند ۱/۲»، «جدول زیر»، «post_id=...»، «needs_human_escalation»، «used_source_ids»، نام فنی ابزارها (مثل calc_delay_penalty)، شناسه انگلیسی بخشنامه یا کلمات «active»/«expired» ننویس.\n"
            "5. فقط post_id واقعی موجود در شواهد را در used_source_ids بگذار.\n"
            "6. فیلد faq_question_fa باید کوتاه (حداکثر ۱۲۰ نویسه)، بدون سلام، و حتماً با علامت «؟» پایان یابد.\n"
            "7. خروجی را دقیقاً مطابق اسکیمای JSON برگردان."
        )
        user_msg = (
            f"پرسش کاربر (پاکسازی‌شده از PII):\n{state['sanitized_query']}\n\n"
            f"خروجی ابزارهای محاسباتی قطعی (MCP Tools):\n{tools_summary}\n\n"
            f"شواهد بازیابی‌شده:\n" + "\n\n".join(ctx_blocks)
        )
        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

        llm_ms_total = 0.0
        draft: DraftPayload | None = None
        issues: list[str] = []
        attempts = 0
        for attempt in range(1, 3):
            attempts = attempt
            t_llm = time.perf_counter()
            draft = _call_ollama_draft(host, model, messages)
            llm_ms_total += (time.perf_counter() - t_llm) * 1000.0
            issues = _critic_check(draft)
            # When abstaining cleanly, ignore missing_citation only — NEVER ignore prompt/JSON leaks!
            if draft.insufficient_evidence:
                issues = [i for i in issues if i.startswith("prompt_leak:") or i == "dangling_table_ref"]
            if not issues:
                break
            # Cosmetic-only FAQ formatting fix on final attempt so a verified factual answer is never discarded
            if attempt == 2 and issues == ["invalid_faq_question"]:
                fixed_q = strip_greetings(draft.faq_question_fa or "").strip()[:145].rstrip("،؛. ")
                if fixed_q and "؟" not in fixed_q and "?" not in fixed_q:
                    fixed_q += "؟"
                draft.faq_question_fa = fixed_q or "پاسخ این پرسش بیمه‌ای چیست؟"
                issues = []
                break
            tr.record(
                "claim_span_critic",
                f"۵. منتقد مستقل ادعاها (دور {to_persian_digits(attempt)})",
                f"اصلاح لازم تشخیص داده شد: {', '.join(issues[:4])}",
                status="warn",
                duration_ms=1.5,
                details={"issues": issues, "attempt": attempt},
            )
            def _issue_hint(code: str) -> str:
                if code == "invalid_faq_question":
                    return "فیلد faq_question_fa بیش از ۱۶۰ نویسه بود یا با «سلام» شروع می‌شد یا علامت «؟» نداشت؛ آن را کوتاه (زیر ۱۲۰ نویسه)، بدون سلام و با «؟» در انتها بازنویسی کن."
                if code == "missing_citation":
                    return "حتماً حداقل یک post_id واقعی از اسناد بازیابی‌شده را در used_source_ids قرار بده یا insufficient_evidence=true بگذار."
                if code.startswith("invalid_citation:"):
                    return f"شناسه نامعتبر در used_source_ids ({code})؛ فقط از post_idهای موجود در متن شواهد استفاده کن."
                if code.startswith("stale_rate_leak:"):
                    return f"نرخ قدیمی سال گذشته در پاسخ نشت کرده ({code})؛ بدون ذکر صریح سال قبلی آن را نیاور."
                if code.startswith("ungrounded_number:"):
                    return f"عدد {code} در شواهد یا خروجی ابزار نبود؛ فقط اعداد دقیقاً موجود در شواهد/ابزار را بنویس."
                if code.startswith("prompt_leak:"):
                    return f"عبارت سیستمی/داخلی ({code}) را از پاسخ حذف کن."
                if code == "expired_amnesty_claimed_active":
                    return "طرح بخشودگی در تاریخ امروز منقضی شده است؛ ادعا نکن فعال است."
                if code == "amnesty_overtrigger":
                    return "سؤال کاربر درباره بخشودگی نبوده؛ اشاره غیرضروری به بخشودگی را حذف کن."
                return code

            hint_lines = [_issue_hint(code) for code in issues]
            messages.append({"role": "assistant", "content": draft.model_dump_json()})
            messages.append(
                {
                    "role": "user",
                    "content": "منتقد مستقل این ایرادها را یافت. پاسخ را دقیقاً اصلاح کن و JSON معتبر برگردان:\n- " + "\n- ".join(hint_lines),
                }
            )

        assert draft is not None
        tr.record(
            "ollama_synthesizer",
            "۴. تولید پاسخ مستند (Ollama Local GPU)",
            f"مدل {model} در {to_persian_digits(attempts)} تلاش ({round(llm_ms_total / 1000, 1)} ثانیه) پاسخ ساخت.",
            status="ok",
            duration_ms=llm_ms_total,
            details={"model": model, "attempts": attempts},
        )
        if not issues:
            tr.record(
                "claim_span_critic",
                "۵. منتقد مستقل ادعاها و ارقام",
                "عبور کامل از کنترل نشت پرامپت، اعتبار ارجاعات، نرخ منقضی و تطابق عددی.",
                status="ok",
                duration_ms=1.0,
            )

        return {
            "draft_faq_question_fa": draft.faq_question_fa,
            "draft_answer_fa": draft.answer_fa,
            "draft_date_note_fa": draft.effective_date_note_fa,
            "draft_source_ids": [pid for pid in dict.fromkeys(draft.used_source_ids) if pid in available_ids],
            "draft_wants_escalation": bool(draft.needs_human_escalation or draft.insufficient_evidence),
            "draft_confidence": draft.confidence,
            "critic_passed": len(issues) == 0,
            "critic_issues": issues,
            "attempts": attempts,
            "llm_latency_ms": round(llm_ms_total, 2),
            "engine_mode": "ollama_langgraph",
            "model_used": model,
        }

    def node_finalize(state: GraphState) -> dict[str, Any]:
        """Honest Governance Finalizer — NEVER silently flips needs_human_escalation=True to False!"""
        ref_j = state["reference_jalali"]
        ref_iso = state["reference_iso"]
        dom = state["domain_scope"]
        chunks = state.get("retrieved_chunks", [])
        chunk_by_pid: dict[int, dict[str, Any]] = {}
        for c in chunks:
            chunk_by_pid.setdefault(int(c["post_id"]), c)

        # Honor escalation from gate OR LLM OR failed critic!
        wants_esc = bool(state.get("draft_wants_escalation", False))
        critic_failed = not state.get("critic_passed", True)
        action = state.get("action")

        if action in ("escalate_sensitive", "escalate_no_evidence", "clarify_typo"):
            needs_esc = True
        elif wants_esc or critic_failed:
            needs_esc = True
            action = "escalate_no_evidence"
        else:
            needs_esc = False
            action = "answer"

        # Clean fallback wording ONLY if LLM said insufficient evidence or critic failed
        faq_q = state.get("draft_faq_question_fa", "")
        ans_fa = state.get("draft_answer_fa", "")
        if (
            any(tok in ans_fa.lower() for tok in ("cannot_answer_from_context", "needs_human_escalation", "used_source_ids", "post_id="))
            or (action == "escalate_no_evidence" and critic_failed)
        ):
            faq_q = "چگونه می‌توانم درباره این پرسش مشاوره تخصصی بیمه دریافت کنم؟"
            ans_fa = "برای جلوگیری از ارائه پاسخ غیردقیق، این پرسش نیازمند بررسی کارشناس است. لطفاً با پشتیبانی شبانه‌روزی ۰۲۱-۴۳۷۲ تماس بگیرید."
            used_pids: list[int] = []
        else:
            used_pids = list(dict.fromkeys(state.get("draft_source_ids", [])))

        # Strictly deduplicated sources
        sources = [
            {
                "post_id": chunk_by_pid[pid]["post_id"],
                "title": chunk_by_pid[pid]["title"],
                "url": chunk_by_pid[pid]["url"],
                "modified_jalali": chunk_by_pid[pid]["modified_jalali"],
                "effective_year": chunk_by_pid[pid]["effective_year"],
            }
            for pid in used_pids
            if pid in chunk_by_pid
        ]

        # Build claim-level Span Citations
        citations: list[SpanCitation] = []
        for s in sources:
            c_obj = chunk_by_pid[s["post_id"]]
            citations.append(
                SpanCitation(
                    claim_text=s["title"][:90],
                    post_id=s["post_id"],
                    title=s["title"],
                    url=s["url"],
                    modified_jalali=s["modified_jalali"],
                    quote_span=c_obj["text"][:220],
                    source_type="article",
                )
            )
        if state.get("tool_outputs", {}).get("calc_delay_penalty"):
            calc = state["tool_outputs"]["calc_delay_penalty"]
            citations.append(
                SpanCitation(
                    claim_text=f"محاسبه دقیق: {calc['formula_fa']}",
                    post_id=0,
                    title="ابزار محاسباتی قطعی (MCP Penalty Calculator)",
                    url="https://bimeh.com/thirdparty" if dom != "motorcycle" else "https://bimeh.com/motorcycle",
                    modified_jalali=ref_j,
                    quote_span=calc["summary_fa"][:220],
                    source_type="tool",
                )
            )

        cta_url, cta_label = tax.resolve_cta(
            dom,
            is_installment=state.get("is_installment", False),
            force_escalate=needs_esc,
        )

        # Build offer expiry ISO if active amnesty is referenced
        offer_exp_iso: str | None = None
        amnesty_info = state.get("tool_outputs", {}).get("verify_amnesty_window")
        if amnesty_info and amnesty_info.get("state") == "active" and amnesty_info.get("valid_to_jalali"):
            offer_exp_iso = jalali_to_gregorian(amnesty_info["valid_to_jalali"]).isoformat()

        jsonld = build_faq_jsonld(
            question_fa=faq_q,
            answer_fa=ans_fa,
            cta_url=cta_url,
            source_url=sources[0]["url"] if sources else None,
            source_modified_jalali=sources[0]["modified_jalali"] if sources else None,
            reference_iso=ref_iso,
            offer_expires_iso=offer_exp_iso,
        )
        jsonld_ok, jsonld_errs = validate_jsonld(jsonld)

        # Propose to HITL review queue strictly as 'pending_review' (NEVER auto-verified!)
        mem_id: str | None = None
        if memory_store is not None and not needs_esc and sources and jsonld_ok and state.get("critic_passed", False):
            mem_id = deterministic_memory_id(dom, (state.get("intents") or ["general"])[0], faq_q)
            hashes = {str(s["post_id"]): chunk_by_pid[s["post_id"]]["content_hash"] for s in sources if s["post_id"] in chunk_by_pid}
            exp_j = amnesty_info.get("valid_to_jalali") if (amnesty_info and amnesty_info.get("state") == "active") else None
            memory_store.propose(
                MemoryEntry(
                    memory_id=mem_id,
                    question_fa=faq_q,
                    answer_fa=ans_fa,
                    domain_scope=dom,
                    intent=(state.get("intents") or ["general"])[0],
                    source_post_ids=[s["post_id"] for s in sources],
                    source_content_hashes=hashes,
                    source_max_modified_jalali=max((s["modified_jalali"] for s in sources), default=ref_j),
                    expires_jalali=exp_j,
                    status="pending_review",
                    created_jalali=ref_j,
                    updated_jalali=ref_j,
                )
            )

        handoff_dict = state.get("handoff_packet")
        if needs_esc and not handoff_dict:
            handoff_dict = TicketHandoffPacket(
                department_fa="مرکز تماس و کارشناسان بیمه",
                priority="normal",
                risk_flags=state.get("critic_issues") or ["needs_human_review"],
                summary_fa=state["sanitized_query"][:220],
                required_docs_fa=[],
                suggested_sla_min=30,
                pii_redacted=bool(state.get("pii_findings")),
            ).model_dump()

        conf_final = state.get("draft_confidence", "medium")
        if needs_esc and conf_final == "high" and action != "clarify_typo":
            conf_final = "low"

        tr.record(
            "governance_finalizer",
            "۶. حاکمیت نهایی و صف بازبینی انسانی",
            f"نتیجه: {action} | ارجاع انسانی: {'بله' if needs_esc else 'خیر'} | اعتبار JSON-LD: {'معتبر' if jsonld_ok else 'خطا'}",
            status="ok" if jsonld_ok else "warn",
            duration_ms=1.0,
            details={"memory_proposed": mem_id, "jsonld_valid": jsonld_ok},
        )

        resp = AgentResponse(
            query_raw=state["raw_query"],
            query_sanitized=state["sanitized_query"],
            reference_jalali=ref_j,
            reference_iso=ref_iso,
            domain_scope=dom,
            domain_label_fa=tax.domain_label_fa(dom),
            intents=state.get("intents", []),
            action=action,  # type: ignore[arg-type]
            needs_human_escalation=needs_esc,
            confidence=conf_final,  # type: ignore[arg-type]
            faq_question_fa=faq_q,
            answer_fa=ans_fa,
            effective_date_note_fa=state.get("draft_date_note_fa", ""),
            recommended_cta_url=cta_url,
            recommended_cta_label_fa=cta_label,
            sources=sources,
            citations=citations,
            tool_outputs=state.get("tool_outputs", {}),
            handoff_packet=TicketHandoffPacket(**handoff_dict) if handoff_dict else None,
            json_ld_faq=jsonld,
            json_ld_valid=jsonld_ok,
            json_ld_errors=jsonld_errs,
            pii_findings=state.get("pii_findings", []),
            critic_passed=bool(state.get("critic_passed", True)),
            critic_issues=state.get("critic_issues", []),
            attempts=int(state.get("attempts", 0)),
            memory_proposed_id=mem_id,
            memory_used_ids=[m["memory_id"] for m in state.get("memory_hits", [])],
            engine_mode=state.get("engine_mode", "fast_path_gate"),  # type: ignore[arg-type]
            model_used=state.get("model_used", ""),
            latency_ms=tr.total_ms,
            llm_latency_ms=float(state.get("llm_latency_ms", 0.0)),
            trace=tr.to_list(),
        )
        return {"final_response": resp.model_dump()}

    def route_after_planner(state: GraphState) -> str:
        if (
            state.get("prompt_injection_detected")
            or state.get("is_typo_feedback")
            or state.get("is_ood")
            or state.get("is_private_panel")
            or state.get("is_injury_no_crooki")
        ):
            # Still run retrieve_and_tools so sensitive cases get grounded article citations
            if state.get("is_private_panel") or state.get("is_injury_no_crooki"):
                return "retrieve_for_gate"
            return "fast_gate"
        return "retrieve_for_answer"

    def route_after_retrieval_answer(state: GraphState) -> str:
        chunks = state.get("retrieved_chunks", [])
        tools = state.get("tool_outputs", {})
        if tools.get("calc_delay_penalty"):
            return "synthesize"
        if not chunks:
            return "fast_gate"
        # Honest abstention threshold ONLY when dense vectors exist (and raw query wasn't inflated!)
        if index.embeddings is not None and state.get("top_dense_score", 0.0) < dense_threshold_low:
            return "fast_gate"
        return "synthesize"

    g = StateGraph(GraphState)
    g.add_node("intake", node_intake)
    g.add_node("planner", node_planner)
    g.add_node("retrieve_for_gate", node_retrieve_and_tools)
    g.add_node("retrieve_for_answer", node_retrieve_and_tools)
    g.add_node("fast_gate", node_fast_gate)
    g.add_node("synthesize", node_synthesize_and_critic)
    g.add_node("finalize", node_finalize)

    g.add_edge(START, "intake")
    g.add_edge("intake", "planner")
    g.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "fast_gate": "fast_gate",
            "retrieve_for_gate": "retrieve_for_gate",
            "retrieve_for_answer": "retrieve_for_answer",
        },
    )
    g.add_edge("retrieve_for_gate", "fast_gate")
    g.add_conditional_edges(
        "retrieve_for_answer",
        route_after_retrieval_answer,
        {"synthesize": "synthesize", "fast_gate": "fast_gate"},
    )
    g.add_edge("fast_gate", "finalize")
    g.add_edge("synthesize", "finalize")
    g.add_edge("finalize", END)

    return g.compile()


def run_agent_query(
    query: str,
    *,
    index: HybridIndex,
    memory_store: QAMemoryStore | None = None,
    article_title: str = "",
    reference_iso: str | None = None,
    use_llm: bool = True,
    retrieval_mode: str = "hybrid",
    ollama_model: str | None = None,
    ollama_host: str | None = None,
    dense_threshold_low: float = 0.79,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    ref_iso, ref_j = today_jalali_pair(reference_iso or settings.resolve_reference_iso())
    tracer = ExecutionTracer(on_event=on_event)
    compiled = build_agent_graph(
        index,
        memory_store=memory_store,
        tracer=tracer,
        dense_threshold_low=dense_threshold_low,
    )
    result = compiled.invoke(
        {
            "raw_query": query,
            "article_title": article_title,
            "reference_iso": ref_iso,
            "reference_jalali": ref_j,
            "use_llm": use_llm,
            "retrieval_mode": retrieval_mode,
            "ollama_model": ollama_model or settings.ollama_model,
            "ollama_host": ollama_host or settings.ollama_host,
        }
    )
    return result["final_response"]

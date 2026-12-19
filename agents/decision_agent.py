import datetime
import json
import os
import re
from pathlib import Path
from typing import Literal, Optional

import requests
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from agents.qa_memory import store_memory_record
from agents.rules import (
    ALLOWED_URLS,
    MIN_RETRIEVAL_SCORE,
    evaluate_evidence_gate,
    evaluate_final_answer_rules,
    norm,
    resolve_locked_cta,
)
from agents.schemas import (
    DecisionVerdict,
    EvidenceItem,
    KernelResult,
    MemoryRecord,
    QueryAnalysis,
    RuleCheckReport,
)

THRESHOLDS_PATH = Path("agents/thresholds.json")


def load_thresholds() -> tuple[float, float]:
    """Loads empirically calibrated (T_low, T_high) if present, else conservative defaults."""
    if THRESHOLDS_PATH.exists():
        try:
            data = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
            th = data.get("thresholds", {})
            return float(th.get("t_low_hard_abstain", MIN_RETRIEVAL_SCORE)), float(
                th.get("t_high_confident_answer", 0.87)
            )
        except Exception:
            pass
    return MIN_RETRIEVAL_SCORE, 0.87


class GeneratedDraft(BaseModel):
    faq_question_fa: str = Field(
        ...,
        description="یک سؤال کوتاه و استاندارد فارسی (زیر ۱۲۰ کاراکتر، بدون سلام و همراه با ؟) مناسب Schema.org FAQPage",
    )
    answer_fa: str = Field(
        ...,
        description="پاسخ فارسی دقیق، روان و مستند (۳ تا ۴ جمله) بدون عبارت 'سند ۱/۲' و بدون 'جدول زیر'",
    )
    temporal_status: Literal[
        "time_sensitive_active_offer",
        "current_1405",
        "mixed_with_historical",
        "needs_human_followup",
    ]
    effective_date_note_fa: str = Field(..., description="یادداشت کوتاه و دقیق تاریخ اعتبار همین پاسخ")
    confidence: Literal["high", "medium", "low"]
    needs_human_escalation: bool
    used_source_ids: list[int] = Field(
        default_factory=list,
        description="فهرست غیرتکراری post_id اسنادی که واقعاً در پاسخ استفاده شده‌اند؛ اگر مستند کافی نبود خالی بگذار",
    )
    cannot_answer_from_context: bool = Field(
        default=False,
        description="اگر شواهد ارائه‌شده جواب دقیق سؤال کاربر را ندارند true بگذار",
    )


def _extract_json(raw: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    s, e = cleaned.find("{"), cleaned.rfind("}")
    return cleaned[s : e + 1] if (s != -1 and e != -1 and e > s) else cleaned


def _call_ollama(ollama_host: str, model: str, messages: list[dict]) -> GeneratedDraft:
    payload = {
        "model": model,
        "stream": False,
        "format": GeneratedDraft.model_json_schema(),
        "keep_alive": "15m",
        "options": {"temperature": 0.05, "num_ctx": 4096},
        "messages": messages,
    }
    resp = requests.post(f"{ollama_host.rstrip('/')}/api/chat", json=payload, timeout=240)
    if resp.status_code != 200:
        raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:300]}")
    raw = resp.json().get("message", {}).get("content", "")
    return GeneratedDraft.model_validate_json(_extract_json(raw))


def _merge_small_context(kernel_results: list[KernelResult], max_items: int = 4) -> tuple[list[EvidenceItem], list[str], list[str]]:
    """
    Merges evidence from all kernels into a tight, deduplicated small-context bundle.
    Official articles always take precedence over verified memory records.
    """
    official: list[EvidenceItem] = []
    memory: list[EvidenceItem] = []
    audit_warnings: list[str] = []
    seen_keys: set[tuple[int, str]] = set()
    used_mem_ids: list[str] = []

    for kr in kernel_results:
        for w in kr.audit_warnings:
            if w not in audit_warnings:
                audit_warnings.append(w)
        for ev in kr.evidences:
            key = (ev.post_id, ev.excerpt[:80])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            if ev.is_from_verified_memory:
                memory.append(ev)
            else:
                official.append(ev)

    official.sort(key=lambda x: x.score, reverse=True)
    memory.sort(key=lambda x: x.score, reverse=True)

    # Budget: up to 3 official excerpts + up to 1 verified memory excerpt (max 4 total)
    selected = official[:3]
    if memory and len(selected) < max_items:
        selected.append(memory[0])
        used_mem_ids.append(memory[0].url.replace("memory://", ""))

    return selected, audit_warnings, used_mem_ids


def _build_json_ld(faq_q: str, answer_fa: str, cta_url: str, primary_source: Optional[EvidenceItem], today_iso: str) -> dict:
    src_note = f" (آخرین بروزرسانی مرجع: {primary_source.modified_jalali})" if primary_source else ""
    src_url = primary_source.url if primary_source else "https://bimeh.com/mag/"
    return {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": faq_q,
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": f"{answer_fa}{src_note}\nلینک مرتبط: {cta_url}",
                    "dateModified": today_iso,
                    "url": src_url,
                },
            }
        ],
    }


def _build_escalation_result(
    analysis: QueryAnalysis,
    reason_fa: str,
    today_iso: str,
    today_jalali: str,
    action: Literal["escalate_no_evidence", "escalate_sensitive_case"],
    evidences: list[EvidenceItem],
    audit_warnings: list[str],
    model_name: str,
    elapsed: float,
) -> dict:
    cta_url, cta_label = resolve_locked_cta(analysis, force_escalate=True)
    if action == "escalate_no_evidence":
        faq_q = "چگونه می‌توانم درباره این پرسش بیمه‌ای مشاوره تخصصی دریافت کنم؟"
        answer_fa = (
            "در مقالات عمومی مجله بیمه‌دات‌کام مستند قطعی با تطابق کافی برای پاسخ دقیق به این پرسش یافت نشد. "
            "برای دریافت راهنمایی دقیق و بدون خطا، لطفاً با پشتیبانی شبانه‌روزی بیمه‌دات‌کام به شماره ۰۲۱-۴۳۷۲ تماس بگیرید."
        )
        cited_sources = []
        primary = None
    elif analysis.is_private_panel_support:
        faq_q = "چگونه می‌توانم وضعیت یا تصاویر ثبت‌شده در پنل کاربری بازدید آنلاین را مشاهده کنم؟"
        answer_fa = (
            "در راهنماهای عمومی مجله بیمه‌دات‌کام مسیر مشاهده مجدد تصاویر خصوصی آپلودشده در پنل کاربری مستند نشده است. "
            "برای بررسی دقیق پرونده و دسترسی به تصاویر بازدید آنلاین، لطفاً با پشتیبانی شبانه‌روزی ۰۲۱-۴۳۷۲ تماس بگیرید."
        )
        cited_sources = [ev for ev in evidences if ev.post_id == 5207][:1]
        primary = cited_sources[0] if cited_sources else None
    else:
        # Injury / no-crooki sensitive case: grounded high-level guidance + mandatory human escalation
        faq_q = "در تصادف جرحی بدون کروکی چگونه می‌توان از پوشش حوادث راننده بیمه شخص ثالث استفاده کرد؟"
        answer_fa = (
            "در تصادفاتی که راننده مقصر دچار آسیب جانی می‌شود، پوشش حوادث راننده بیمه شخص ثالث (با سقف ۲ میلیارد و ۱۰۰ میلیون تومان در سال ۱۴۰۵) "
            "قابل بررسی است؛ اما در نبود کروکی و به‌ویژه با گذشت بیش از مهلت معمول ۵ روزه، تشکیل پرونده نیازمند گزارش اورژانس، پلیس یا پزشکی قانونی و پیگیری کارشناسی/قضایی است. "
            "به دلیل حساسیت حقوقی پرونده، برای راهنمایی دقیق مراحل لطفاً با کارشناسان پشتیبانی ۰۲۱-۴۳۷۲ تماس بگیرید."
        )
        cited_sources = [ev for ev in evidences if ev.post_id in (3925, 37255, 11629)][:2]
        primary = cited_sources[0] if cited_sources else None

    date_note = f"بررسی‌شده در تاریخ {today_jalali}؛ این مورد نیازمند پیگیری مستقیم کارشناس است."
    rule_rep = RuleCheckReport(
        passed=True,
        force_escalate=True,
        critical_violations=[],
        minor_warnings=[],
        locked_cta_url=cta_url,
        locked_cta_label_fa=cta_label,
    )
    verdict = DecisionVerdict(
        action=action,
        selected_post_ids=list(dict.fromkeys(ev.post_id for ev in cited_sources if ev.post_id > 0)),
        used_memory_ids=[],
        confidence="low",
        needs_human_escalation=True,
        escalation_reason_fa=reason_fa,
        rule_report=rule_rep,
    )

    return {
        "verdict": verdict.model_dump(),
        "latency_sec": round(elapsed, 2),
        "attempts": 0,
        "model": model_name,
        "output": {
            "faq_question_fa": faq_q,
            "answer_fa": answer_fa,
            "temporal_status": "needs_human_followup",
            "effective_date_note_fa": date_note,
            "recommended_cta_label_fa": cta_label,
            "recommended_checkout_url": cta_url,
            "confidence": "low",
            "needs_human_escalation": True,
            "data_quality_warning_fa": " | ".join(audit_warnings) if audit_warnings else None,
            "used_source_ids": verdict.selected_post_ids,
        },
        "sources": [
            {
                "post_id": ev.post_id,
                "title": ev.title,
                "url": ev.url,
                "modified_jalali": ev.modified_jalali,
                "effective_year": ev.effective_year,
            }
            for ev in cited_sources
        ],
        "json_ld_faq": _build_json_ld(faq_q, answer_fa, cta_url, primary, today_iso),
        "memory_saved": False,
    }


def decide_and_generate(
    analysis: QueryAnalysis,
    kernel_results: list[KernelResult],
    ollama_host: str,
    ollama_model: str,
    today_iso: str = "2026-12-19",
    today_jalali: str = "1405/09/28",
    memory_client: Optional[QdrantClient] = None,
    embedder: Optional[SentenceTransformer] = None,
    promote_to_memory: bool = True,
) -> dict:
    """
    Layer 3 & 4: Decision Agent + Small-Context Generator + Deterministic Final Rules Gate.
    """
    t0 = datetime.datetime.now()
    t_low, t_high = load_thresholds()
    evidences, audit_warnings, used_mem_ids = _merge_small_context(kernel_results, max_items=4)
    best_score = max((kr.top_score for kr in kernel_results), default=0.0)

    # 1. Hard Pre-Generation Gate (short-circuit before calling LLM on sensitive or low-evidence cases)
    should_esc, esc_reason = evaluate_evidence_gate(analysis, kernel_results)
    if should_esc or best_score < t_low:
        action: Literal["escalate_no_evidence", "escalate_sensitive_case"] = (
            "escalate_sensitive_case"
            if (analysis.is_private_panel_support or analysis.is_injury_or_no_crooki)
            else "escalate_no_evidence"
        )
        elapsed = (datetime.datetime.now() - t0).total_seconds()
        return _build_escalation_result(
            analysis=analysis,
            reason_fa=esc_reason or f"امتیاز بازیابی ({best_score}) کمتر از آستانه تجربی ({t_low}) بود.",
            today_iso=today_iso,
            today_jalali=today_jalali,
            action=action,
            evidences=evidences,
            audit_warnings=audit_warnings,
            model_name=ollama_model,
            elapsed=elapsed,
        )

    # 2. Build tight small-context prompt for the Generator
    in_gray_zone = t_low <= best_score < t_high
    ctx_blocks = []
    for ev in evidences:
        tag = "[حافظه تأییدشده]" if ev.is_from_verified_memory else f"post_id={ev.post_id}"
        ctx_blocks.append(
            f"--- {tag} | عنوان: {ev.title} | بروزرسانی: {ev.modified_jalali} | اعتبار: {ev.effective_year} ---\n{ev.excerpt}"
        )
    context_text = "\n\n".join(ctx_blocks)

    system_prompt = (
        "تو ایجنت تولید پاسخ نهایی مجله بیمه‌دات‌کام هستی و صرفاً بر پایه شواهد محدود زیر پاسخ می‌دهی.\n"
        f"تاریخ امروز: {today_jalali} ({today_iso}) | دامنه مجاز: {analysis.domain_scope}\n"
        "قوانین قطعی:\n"
        "1. اگر شواهد زیر جواب دقیق سؤال را ندارند، cannot_answer_from_context=true و used_source_ids=[] بگذار.\n"
        "2. هرگز عبارت «سند ۱/۲» یا «جدول زیر» ننویس؛ اعداد واقعی سال ۱۴۰۵ را مستقیم در متن ۳ تا ۴ جمله‌ای روان بنویس.\n"
        "3. faq_question_fa باید سؤال کوتاه، بازنویسی‌شده، بدون سلام و دارای علامت «؟» باشد.\n"
        "4. فقط post_idهایی را در used_source_ids بگذار که واقعاً در شواهد بالا هستند.\n"
        "5. فقط JSON معتبر مطابق اسکیما برگردان."
    )

    extra_hints = []
    if analysis.is_amnesty_relevant:
        extra_hints.append(
            "نکته زمانی: طرح بخشودگی ۱۰۰٪ جریمه دیرکرد شخص ثالث از ۱۲ تا ۳۰ آذر ۱۴۰۵ (۲ روز مانده) فقط برای خرید بیمه‌نامه یک‌ساله فعال است؛ "
            "سقف جریمه دیرکرد حتی برای چند سال بی‌بیمه بودن حداکثر ۳۶۵ روز است و پارکینگ منزل یا خرابی خودرو معافیت نمی‌آورد. "
            "اگر کاربر پرسید چند سال بیمه نداشته چقدر جریمه می‌شود، با ذکر سقف ۳۶۵ روز و نرخ روزانه ۱۴۰۵ پاسخ بده و cannot_answer_from_context=false بگذار. "
            "temporal_status='time_sensitive_active_offer'."
        )
    else:
        extra_hints.append("این سؤال درباره بخشودگی دیرکرد نیست؛ هرگز نامی از بخشودگی نبر.")
    if in_gray_zone:
        extra_hints.append(
            "هشدار ناحیه خاکستری: تطابق بازیابی در بازه میانی است؛ فقط در صورتی پاسخ بده که شواهد دقیقاً جواب سؤال را داشته باشند وگرنه cannot_answer_from_context=true بگذار."
        )

    user_prompt = (
        f"پرسش کاربر:\n{analysis.raw_query}\n\n"
        + "\n".join(extra_hints)
        + f"\n\nشواهد بازیابی‌شده (کانتکست محدود دامنه {analysis.domain_scope}):\n{context_text}"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    available_ids = {ev.post_id for ev in evidences if ev.post_id > 0}
    draft: Optional[GeneratedDraft] = None
    rule_report: Optional[RuleCheckReport] = None
    attempts = 0

    for attempt in range(1, 3):
        attempts = attempt
        draft = _call_ollama(ollama_host, ollama_model, messages)

        # If model honestly abstains -> short-circuit to empty-reference escalation
        if draft.cannot_answer_from_context:
            elapsed = (datetime.datetime.now() - t0).total_seconds()
            return _build_escalation_result(
                analysis=analysis,
                reason_fa="ایجنت تصمیم‌گیرنده تشخیص داد شواهد بازیابی‌شده برای پاسخ قطعی کافی نیست.",
                today_iso=today_iso,
                today_jalali=today_jalali,
                action="escalate_no_evidence",
                evidences=evidences,
                audit_warnings=audit_warnings,
                model_name=ollama_model,
                elapsed=elapsed,
            )

        draft.used_source_ids = [pid for pid in dict.fromkeys(draft.used_source_ids) if pid in available_ids]
        if not draft.used_source_ids and available_ids:
            draft.used_source_ids = list(dict.fromkeys(ev.post_id for ev in evidences if not ev.is_from_verified_memory and ev.post_id > 0))[:2]

        # Enforce non-escalation for well-grounded standard amnesty/rate queries
        if analysis.is_amnesty_relevant and not in_gray_zone:
            draft.needs_human_escalation = False
            if draft.confidence == "low":
                draft.confidence = "medium"

        rule_report = evaluate_final_answer_rules(
            analysis=analysis,
            faq_question_fa=draft.faq_question_fa,
            answer_fa=draft.answer_fa,
            effective_date_note_fa=draft.effective_date_note_fa,
            used_source_ids=draft.used_source_ids,
            available_post_ids=available_ids,
            confidence=draft.confidence,
            needs_human_escalation=draft.needs_human_escalation,
        )
        if rule_report.passed:
            break

        messages.append({"role": "assistant", "content": draft.model_dump_json()})
        messages.append(
            {
                "role": "user",
                "content": "خروجی قبلی این قوانین قطعی را نقض کرد. دقیقاً اصلاح کن و JSON معتبر برگردان:\n- "
                + "\n- ".join(rule_report.critical_violations),
            }
        )

    elapsed = (datetime.datetime.now() - t0).total_seconds()

    # If critical rules still failed after retry -> safe abstain/escalation instead of hallucinating
    if not rule_report or not rule_report.passed:
        return _build_escalation_result(
            analysis=analysis,
            reason_fa="خروجی مدل از لایه قوانین قطعی عبور نکرد: " + " | ".join(rule_report.critical_violations if rule_report else []),
            today_iso=today_iso,
            today_jalali=today_jalali,
            action="escalate_no_evidence",
            evidences=evidences,
            audit_warnings=audit_warnings,
            model_name=ollama_model,
            elapsed=elapsed,
        )

    if not (draft.effective_date_note_fa or "").strip():
        draft.effective_date_note_fa = (
            "طرح بخشودگی جریمه دیرکرد تا ۳۰ آذر ۱۴۰۵ فعال است."
            if analysis.is_amnesty_relevant
            else f"معتبر بر اساس داده‌های سال ۱۴۰۵ تا تاریخ {today_jalali}."
        )

    ev_by_pid: dict[int, EvidenceItem] = {}
    for ev in evidences:
        if not ev.is_from_verified_memory and ev.post_id not in ev_by_pid:
            ev_by_pid[ev.post_id] = ev

    used_sources = [ev_by_pid[pid] for pid in draft.used_source_ids if pid in ev_by_pid]
    primary = used_sources[0] if used_sources else None

    cta_url = rule_report.locked_cta_url or "https://bimeh.com/thirdparty"
    cta_label = rule_report.locked_cta_label_fa or ALLOWED_URLS.get(cta_url, "استعلام آنلاین بیمه")

    # Controlled Memory Promotion: store ONLY rule-verified, grounded, non-escalated answers
    memory_saved = False
    if (
        promote_to_memory
        and memory_client is not None
        and embedder is not None
        and not draft.needs_human_escalation
        and draft.used_source_ids
    ):
        max_mod = max((ev.modified_jalali for ev in used_sources), default=today_jalali)
        mem_rec = MemoryRecord(
            memory_id=f"{analysis.domain_scope}:{analysis.intent}:{abs(hash(draft.faq_question_fa)) % 1000000}",
            question_fa=draft.faq_question_fa,
            answer_fa=draft.answer_fa,
            domain_scope=analysis.domain_scope,
            intent=analysis.intent,
            source_post_ids=draft.used_source_ids,
            source_max_modified_jalali=max_mod,
            expires_jalali="1405/09/30" if analysis.is_amnesty_relevant else None,
            status="verified",
            created_jalali=today_jalali,
        )
        store_memory_record(memory_client, embedder, mem_rec)
        memory_saved = True

    verdict = DecisionVerdict(
        action="answer",
        selected_post_ids=draft.used_source_ids,
        used_memory_ids=used_mem_ids,
        confidence=draft.confidence,
        needs_human_escalation=False,
        escalation_reason_fa=None,
        rule_report=rule_report,
    )

    return {
        "verdict": verdict.model_dump(),
        "latency_sec": round(elapsed, 2),
        "attempts": attempts,
        "model": ollama_model,
        "output": {
            "faq_question_fa": draft.faq_question_fa,
            "answer_fa": draft.answer_fa,
            "temporal_status": draft.temporal_status,
            "effective_date_note_fa": draft.effective_date_note_fa,
            "recommended_cta_label_fa": cta_label,
            "recommended_checkout_url": cta_url,
            "confidence": draft.confidence,
            "needs_human_escalation": False,
            "data_quality_warning_fa": " | ".join(audit_warnings) if audit_warnings else None,
            "used_source_ids": draft.used_source_ids,
        },
        "sources": [
            {
                "post_id": ev.post_id,
                "title": ev.title,
                "url": ev.url,
                "modified_jalali": ev.modified_jalali,
                "effective_year": ev.effective_year,
            }
            for ev in used_sources
        ],
        "json_ld_faq": _build_json_ld(draft.faq_question_fa, draft.answer_fa, cta_url, primary, today_iso),
        "memory_saved": memory_saved,
    }

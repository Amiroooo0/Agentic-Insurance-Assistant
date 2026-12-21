import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  ExternalLink,
  ShieldAlert,
  ShieldCheck,
  Wrench,
} from "lucide-react";
import { useState } from "react";
import type { AgentResponse } from "../types";
import { ACTION_LABELS_FA, copyToClipboard, safeHttpsUrl, toFaDigits } from "../lib/persian";

function renderInlineBold(text: string) {
  // Isolate Iranian phone numbers (e.g. ۰۲۱-۴۳۷۲ or 021-4372) and bold spans cleanly inside RTL prose
  const parts = text.split(/(\*\*[^*]+\*\*|[۰-۹0-9]{2,4}[-–][۰-۹0-9]{3,8})/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return (
        <strong key={idx} className="font-bold text-slate-900 dark:text-white">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (/^[۰-۹0-9]{2,4}[-–][۰-۹0-9]{3,8}$/.test(part)) {
      return (
        <bdi key={idx} dir="ltr" className="inline-block font-semibold tabular-nums">
          {part}
        </bdi>
      );
    }
    return <span key={idx}>{part}</span>;
  });
}

function FormattedAnswer({ text }: { text: string }) {
  const lines = (text || "")
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);

  const isBullet = (l: string) => /^[-*•]\s+/.test(l);
  const blocks: Array<{ kind: "list" | "para"; items: string[] }> = [];
  for (const ln of lines) {
    if (isBullet(ln)) {
      const cleaned = ln.replace(/^[-*•]\s+/, "").replace(/^\*\*موضوع:\*\*\s*/, "");
      if (blocks.length > 0 && blocks[blocks.length - 1].kind === "list") {
        blocks[blocks.length - 1].items.push(cleaned);
      } else {
        blocks.push({ kind: "list", items: [cleaned] });
      }
    } else {
      blocks.push({ kind: "para", items: [ln] });
    }
  }

  return (
    <div className="mt-3 space-y-2.5 text-sm leading-8 text-slate-700 dark:text-slate-200">
      {blocks.map((blk, i) =>
        blk.kind === "list" ? (
          <ul key={i} className="space-y-2 pr-1">
            {blk.items.map((item, j) => (
              <li
                key={j}
                className="flex items-start gap-2.5 rounded-xl border border-slate-100 bg-slate-50/70 px-3.5 py-2.5 leading-7 dark:border-slate-800/80 dark:bg-slate-900/60"
              >
                <span className="mt-2.5 h-1.5 w-1.5 shrink-0 rounded-full bg-brand-600 dark:bg-blue-400" />
                <span className="min-w-0 flex-1 break-words">{renderInlineBold(item)}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p key={i} className="whitespace-pre-line break-words leading-8">
            {renderInlineBold(blk.items[0])}
          </p>
        ),
      )}
    </div>
  );
}

export function TraceViewer({
  response,
  onToast,
  compact = false,
}: {
  response: AgentResponse;
  onToast: (msg: string) => void;
  compact?: boolean;
}) {
  const [showJsonLd, setShowJsonLd] = useState(false);
  const [activeCit, setActiveCit] = useState<number | null>(null);

  const act = ACTION_LABELS_FA[response.action] ?? {
    label: response.action,
    color: "bg-slate-100 text-slate-700 border-slate-300",
  };

  const statusStyle = (st: string) => {
    if (st === "blocked") return "border-rose-300 bg-rose-50 text-rose-800 dark:border-rose-800 dark:bg-rose-950/50 dark:text-rose-200";
    if (st === "warn") return "border-amber-300 bg-amber-50 text-amber-800 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200";
    if (st === "tool") return "border-indigo-300 bg-indigo-50 text-indigo-800 dark:border-indigo-800 dark:bg-indigo-950/50 dark:text-indigo-200";
    return "border-emerald-200 bg-emerald-50/70 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-200";
  };

  return (
    <div className="space-y-4">
      {/* Header badges */}
      <div className="flex flex-wrap items-center gap-2">
        <span className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${act.color}`}>
          {response.needs_human_escalation ? <ShieldAlert className="h-3.5 w-3.5" /> : <ShieldCheck className="h-3.5 w-3.5" />}
          {act.label}
        </span>
        <span className="rounded-full border border-slate-200 bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200">
          دامنه: {response.domain_label_fa}
        </span>
        <span className="rounded-full border border-blue-200 bg-blue-50 px-3 py-1 text-xs font-medium text-blue-700 dark:border-blue-800 dark:bg-blue-950/50 dark:text-blue-200">
          {response.engine_mode === "ollama_langgraph"
            ? `اجرای زنده GPU (${response.model_used})`
            : response.engine_mode === "browser_live"
              ? "موتور زنده مرورگر (BM25 + MCP)"
              : response.engine_mode === "fast_path_gate"
                ? "گیت سریع بدون LLM"
                : "ترکیب قطعی (BM25 + MCP)"}
        </span>
        <span className="rounded-full border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300">
          {response.llm_latency_ms > 0
            ? `زمان LLM: ${toFaDigits((response.llm_latency_ms / 1000).toFixed(1))} ثانیه`
            : `زمان کل: ${toFaDigits(response.latency_ms.toFixed(1))} میلی‌ثانیه`}
        </span>
        {response.pii_findings.length > 0 && (
          <span className="inline-flex items-center gap-1 rounded-full border border-amber-300 bg-amber-50 px-2.5 py-1 text-xs font-semibold text-amber-800">
            <AlertTriangle className="h-3 w-3" />
            {toFaDigits(response.pii_findings.length)} داده هویتی مخفی شد
          </span>
        )}
      </div>

      {/* Main Answer Card */}
      <div className="card-surface p-5">
        <div className="mb-2 text-xs font-medium text-slate-500 dark:text-slate-400">
          سؤال استاندارد FAQ (آماده Schema.org و AI Overviews)
        </div>
        <h3 className="text-base font-bold text-slate-900 dark:text-white">{response.faq_question_fa}</h3>
        <FormattedAnswer text={response.answer_fa} />

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3 dark:border-slate-800">
          <div className="text-xs text-slate-500 dark:text-slate-400">{response.effective_date_note_fa}</div>
          <a
            href={safeHttpsUrl(response.recommended_cta_url)}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 rounded-xl bg-brand-700 px-4 py-2 text-xs font-semibold text-white transition hover:bg-brand-600"
          >
            {renderInlineBold(response.recommended_cta_label_fa)}
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </div>
      </div>

      {/* PII Sanitized Preview if triggered */}
      {response.pii_findings.length > 0 && (
        <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-3.5 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
          <strong className="mb-1 block">نسخه پاک‌سازی‌شده ارسالی به ایجنت (بدون خروج اطلاعات شخصی):</strong>
          <p className="leading-6">{response.query_sanitized}</p>
        </div>
      )}

      {/* Structured Escalation Handoff Packet */}
      {response.handoff_packet && (
        <div className="rounded-2xl border border-rose-200 bg-rose-50/60 p-4 dark:border-rose-900 dark:bg-rose-950/30">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-sm font-bold text-rose-900 dark:text-rose-200">
              بسته ارجاع هوشمند به کارشناس — {response.handoff_packet.department_fa}
            </div>
            <span className="rounded-full bg-rose-600 px-2.5 py-0.5 text-[11px] font-bold text-white">
              اولویت: {response.handoff_packet.priority === "urgent" ? "فوری" : response.handoff_packet.priority === "high" ? "بالا" : "عادی"} • مهلت پاسخگویی: {toFaDigits(response.handoff_packet.suggested_sla_min)} دقیقه
            </span>
          </div>
          <p className="mt-2 text-xs leading-6 text-rose-800 dark:text-rose-200">{response.handoff_packet.summary_fa}</p>
          {response.handoff_packet.required_docs_fa.length > 0 && (
            <div className="mt-3">
              <div className="mb-1 text-[11px] font-semibold text-rose-900 dark:text-rose-300">مدارک پیشنهادی آماده برای تماس:</div>
              <ul className="grid gap-1 text-xs text-rose-800 sm:grid-cols-2 dark:text-rose-200">
                {response.handoff_packet.required_docs_fa.map((d) => (
                  <li key={d} className="flex items-center gap-1.5">
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-rose-600" />
                    {d}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {/* Claim-Span Citations */}
      {response.citations.length > 0 && (
        <div className="card-muted p-4">
          <div className="mb-2 text-xs font-bold text-slate-700 dark:text-slate-200">
            استنادهای دقیق در سطح جمله و ابزار ({toFaDigits(response.citations.length)} مرجع)
          </div>
          <div className="space-y-2">
            {response.citations.map((cit, i) => (
              <div key={`${cit.post_id}-${i}`} className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
                <button
                  type="button"
                  onClick={() => setActiveCit(activeCit === i ? null : i)}
                  className="flex w-full items-center justify-between gap-2 text-right text-xs font-semibold text-slate-800 dark:text-slate-100"
                >
                  <span className="flex items-center gap-2">
                    {cit.source_type === "tool" ? (
                      <Wrench className="h-3.5 w-3.5 text-indigo-600" />
                    ) : (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                    )}
                    {cit.title}
                  </span>
                  <span className="text-[11px] font-normal text-slate-500">
                    {cit.source_type === "tool" ? "محاسبه قطعی" : `بروزرسانی ${toFaDigits(cit.modified_jalali)}`}
                  </span>
                </button>
                {activeCit === i && (
                  <div className="mt-2 border-t border-slate-100 pt-2 text-xs leading-6 text-slate-600 dark:border-slate-800 dark:text-slate-300">
                    <p>{cit.quote_span}</p>
                    <a
                      href={safeHttpsUrl(cit.url)}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="mt-1 inline-flex items-center gap-1 text-brand-600 hover:underline dark:text-blue-400"
                    >
                      مشاهده منبع اصلی
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* LangGraph Trace Timeline */}
      {!compact && response.trace.length > 0 && (
        <div className="card-surface p-4">
          <div className="mb-3 flex items-center justify-between">
            <h4 className="text-xs font-bold text-slate-800 dark:text-slate-100">
              ردپای اجرای گراف چندعاملی (LangGraph Execution Trace)
            </h4>
            <span className="text-[11px] text-slate-500">
              {toFaDigits(response.trace.length)} گام • اعتبار JSON-LD:{" "}
              <strong className={response.json_ld_valid ? "text-emerald-600" : "text-rose-600"}>
                {response.json_ld_valid ? "تأییدشده" : "خطا"}
              </strong>
            </span>
          </div>
          <div className="space-y-2">
            {[...response.trace]
              .sort((a, b) => a.step_index - b.step_index)
              .map((step) => (
                <div key={step.step_index} className={`rounded-xl border px-3 py-2 text-xs ${statusStyle(step.status)}`}>
                  <div className="flex flex-wrap items-center justify-between gap-2 font-semibold">
                    <span>{step.title_fa}</span>
                    <span className="ltr-box font-mono text-[11px] opacity-80">{step.duration_ms.toFixed(1)} ms</span>
                  </div>
                  <p className="mt-0.5 text-[11px] opacity-90">{step.summary_fa}</p>
                </div>
              ))}
          </div>
        </div>
      )}

      {/* Collapsible JSON-LD */}
      <div className="card-muted overflow-hidden">
        <button
          type="button"
          onClick={() => setShowJsonLd(!showJsonLd)}
          className="flex w-full items-center justify-between px-4 py-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-100/80 dark:text-slate-200 dark:hover:bg-slate-800/60"
        >
          <span>کد آماده Schema.org FAQPage JSON-LD (مناسب GEO / AI Overviews)</span>
          {showJsonLd ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
        </button>
        {showJsonLd && (
          <div className="border-t border-slate-200 bg-slate-950 p-3 dark:border-slate-800">
            <div className="mb-2 flex justify-end">
              <button
                type="button"
                onClick={async () => {
                  const ok = await copyToClipboard(JSON.stringify(response.json_ld_faq, null, 2));
                  if (ok) onToast("کد JSON-LD در حافظه کپی شد.");
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1 text-xs text-slate-100 hover:bg-slate-700"
              >
                <Copy className="h-3.5 w-3.5" />
                کپی کد
              </button>
            </div>
            <pre className="ltr-box max-h-64 overflow-auto text-[11px] leading-5 text-emerald-300">
              {JSON.stringify(response.json_ld_faq, null, 2)}
            </pre>
          </div>
        )}
      </div>
    </div>
  );
}

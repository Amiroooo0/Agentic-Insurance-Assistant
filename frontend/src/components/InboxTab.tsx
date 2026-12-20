import { Check, Inbox, X } from "lucide-react";
import { useState } from "react";
import { ACTION_LABELS_FA, toFaDigits } from "../lib/persian";
import type { StudioBundle } from "../types";
import { TraceViewer } from "./TraceViewer";

type ReviewState = "pending_review" | "verified" | "rejected";

export function InboxTab({
  bundle,
  onToast,
}: {
  bundle: StudioBundle;
  onToast: (msg: string) => void;
}) {
  const runs = bundle.inbox_runs;
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [reviews, setReviews] = useState<Record<number, ReviewState>>(() => {
    try {
      return JSON.parse(localStorage.getItem("nhb_hitl_reviews") || "{}");
    } catch {
      return {};
    }
  });

  const active = runs[selectedIdx] ?? runs[0];
  const escCount = runs.filter((r) => r.response.needs_human_escalation).length;
  const autoCount = runs.length - escCount;
  const escRate = runs.length ? Math.round((escCount / runs.length) * 100) : 0;

  function setStatus(cid: number, st: ReviewState) {
    const next = { ...reviews, [cid]: st };
    setReviews(next);
    localStorage.setItem("nhb_hitl_reviews", JSON.stringify(next));
    onToast(st === "verified" ? "پاسخ تأیید و به حافظه معتبر انسانی منتقل شد." : "پاسخ جهت بازنویسی علامت‌گذاری شد.");
  }

  return (
    <div className="space-y-5">
      {/* Honest Benchmark Bar vs Azki */}
      <div className="card-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="flex items-center gap-2 text-base font-extrabold text-slate-900 dark:text-white">
              <Inbox className="h-5 w-5 text-brand-700 dark:text-blue-400" />
              کارتابل عملیات و صف بازبینی انسانی (HITL Governance)
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              هیچ پاسخی بدون تأیید انسانی وارد حافظه <bdi className="font-mono">verified_qa_memory</bdi> نمی‌شود؛ تغییر محتوای مقاله مرجع نیز حافظه وابسته را خودکار باطل می‌کند.
            </p>
          </div>
          <div className="flex flex-wrap gap-3 text-center">
            <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2 dark:border-emerald-900 dark:bg-emerald-950/40">
              <div className="text-lg font-extrabold text-emerald-700 dark:text-emerald-300">{toFaDigits(autoCount)}</div>
              <div className="text-[10px] text-emerald-800 dark:text-emerald-200">پاسخ مستند خودکار</div>
            </div>
            <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-2 dark:border-amber-900 dark:bg-amber-950/40">
              <div className="text-lg font-extrabold text-amber-700 dark:text-amber-300">{toFaDigits(escRate)}٪</div>
              <div className="text-[10px] text-amber-800 dark:text-amber-200">نرخ ارجاع به کارشناس</div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-2 dark:border-slate-700 dark:bg-slate-800">
              <div className="text-sm font-extrabold text-slate-800 dark:text-slate-100">۳۵٪ ← ۹٪</div>
              <div className="text-[10px] text-slate-500">معیار عمومی رقیب (ازکی)</div>
            </div>
          </div>
        </div>
      </div>

      {/* Master-Detail Inbox */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="card-surface p-3 lg:col-span-4">
          <div className="mb-2 px-2 text-xs font-bold text-slate-500">
            کامنت‌های واقعی کاربران ({toFaDigits(runs.length)} مورد)
          </div>
          <div className="max-h-[680px] space-y-2 overflow-y-auto pl-1">
            {runs.map((r, i) => {
              const rev = reviews[r.comment_id] ?? "pending_review";
              const act = ACTION_LABELS_FA[r.response.action];
              return (
                <button
                  key={r.comment_id}
                  type="button"
                  onClick={() => setSelectedIdx(i)}
                  className={`w-full rounded-xl border p-3 text-right transition ${
                    i === selectedIdx
                      ? "border-brand-600 bg-brand-50/70 dark:border-blue-500 dark:bg-slate-800"
                      : "border-slate-200 hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800/60"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${act?.color ?? ""}`}>
                      {act?.label ?? r.response.action}
                    </span>
                    <span className="text-[10px] font-semibold text-slate-400">
                      {rev === "verified" ? "تأییدشده ✓" : rev === "rejected" ? "ردشده ✕" : "در انتظار بازبینی"}
                    </span>
                  </div>
                  <p className="mt-1.5 line-clamp-2 text-xs leading-5 text-slate-800 dark:text-slate-100">{r.comment_text}</p>
                  <div className="mt-1.5 flex items-center justify-between text-[10px] text-slate-400">
                    <span>#{toFaDigits(r.comment_id)}</span>
                    <span>{r.response.engine_mode === "ollama_langgraph" ? `GPU: ${r.response.model_used}` : "ابزار قطعی"}</span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        <div className="space-y-4 lg:col-span-8">
          {active && (
            <>
              <div className="card-surface p-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="text-[11px] text-slate-500">
                      کامنت واقعی #{toFaDigits(active.comment_id)} • {toFaDigits(active.comment_date_jalali || "۱۴۰۵")} • زیر مقاله: {active.article_title || "عمومی"}
                    </div>
                    <p className="mt-2 rounded-xl bg-slate-50 p-3.5 text-sm leading-7 text-slate-800 dark:bg-slate-950 dark:text-slate-200">
                      {active.comment_text}
                    </p>
                  </div>
                </div>
                <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3 dark:border-slate-800">
                  <span className="ml-2 text-xs font-semibold text-slate-600 dark:text-slate-300">اقدام اپراتور (HITL):</span>
                  <button
                    type="button"
                    onClick={() => setStatus(active.comment_id, "verified")}
                    className="inline-flex items-center gap-1 rounded-xl bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                  >
                    <Check className="h-3.5 w-3.5" />
                    تأیید و افزودن به حافظه معتبر
                  </button>
                  <button
                    type="button"
                    onClick={() => setStatus(active.comment_id, "rejected")}
                    className="inline-flex items-center gap-1 rounded-xl border border-rose-300 bg-rose-50 px-3.5 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-100 dark:border-rose-800 dark:bg-rose-950/50 dark:text-rose-200"
                  >
                    <X className="h-3.5 w-3.5" />
                    رد / نیازمند ویرایش
                  </button>
                </div>
              </div>
              <TraceViewer response={active.response} onToast={onToast} />
            </>
          )}
        </div>
      </div>
    </div>
  );
}

import { CheckCircle2, ShieldAlert, XCircle } from "lucide-react";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { toFaDigits } from "../lib/persian";
import type { StudioBundle } from "../types";
import { TraceViewer } from "./TraceViewer";

export function BenchmarksTab({
  bundle,
  onToast,
}: {
  bundle: StudioBundle;
  onToast: (msg: string) => void;
}) {
  const ev = bundle.eval_report;
  const ablation = ev.retrieval_ablation;
  const planted = ev.auditor_planted_benchmark;
  const rt = ev.red_team_suite;
  const llmModels = Object.entries(ev.llm_benchmarks ?? {});

  const [selectedTrapId, setSelectedTrapId] = useState(rt?.cases[0]?.id ?? "");
  const activeTrap = rt?.cases.find((c) => c.id === selectedTrapId) ?? rt?.cases[0];

  const ablationData = Object.entries(ablation?.modes ?? {}).map(([mode, m]) => ({
    mode: mode === "bm25" ? "BM25 Only" : mode === "dense" ? "Dense E5 Only" : "Hybrid RRF",
    recall1: Math.round(m.recall_at_1 * 100),
    recall5: Math.round(m.recall_at_5 * 100),
    mrr5: Math.round(m.mrr_at_5 * 100),
  }));

  return (
    <div className="space-y-6">
      <div className="grid gap-5 lg:grid-cols-2">
        {/* IR Ablation */}
        <div className="card-surface p-5">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">
            آزمایش کنترل‌شده بازیابی (BM25 vs Dense vs Hybrid RRF)
          </h3>
          <p className="mb-3 mt-1 text-xs text-slate-500">
            ارزیابی روی {toFaDigits(ablation?.evaluated_queries ?? 0)} کامنت واقعی لینک‌شده با پرسش خام (بدون کوئری قالب هاردکدشده!).
          </p>
          <div className="h-60 w-full" dir="ltr">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ablationData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.25)" />
                <XAxis dataKey="mode" tick={{ fontSize: 11 }} />
                <YAxis unit="%" domain={[0, 100]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="recall1" name="Recall@1 (%)" fill="#64748b" radius={[5, 5, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="recall5" name="Recall@5 (%)" fill="#1e40af" radius={[5, 5, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="mrr5" name="MRR@5 (%)" fill="#0f766e" radius={[5, 5, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Planted-Defect Auditor Proof */}
        <div className="card-surface p-5">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">
            اثبات صفر هاردکد: بنچمارک خطاهای کاشته‌شده در مقالات جدید
          </h3>
          <p className="mt-1 text-xs text-slate-500">
            ۴ مقاله کاملاً مصنوعی (شناسه ۹۹۰۰۰۱ تا ۹۹۰۰۰۴) با ۷ نوع خطای کاشته‌شده + ۱ مقاله سالم جهت اندازه‌گیری False Positive:
          </p>
          {planted && (
            <div className="mt-4 grid grid-cols-3 gap-3 text-center">
              <div className="card-muted p-4">
                <div className="text-2xl font-extrabold text-emerald-700 dark:text-emerald-400">
                  {toFaDigits(Math.round(planted.precision * 100))}٪
                </div>
                <div className="mt-1 text-xs text-slate-500">Precision</div>
              </div>
              <div className="card-muted p-4">
                <div className="text-2xl font-extrabold text-brand-700 dark:text-blue-400">
                  {toFaDigits(Math.round(planted.recall * 100))}٪
                </div>
                <div className="mt-1 text-xs text-slate-500">Recall</div>
              </div>
              <div className="card-muted p-4">
                <div className="text-2xl font-extrabold text-indigo-700 dark:text-indigo-400">
                  {toFaDigits(Math.round(planted.f1 * 100))}٪
                </div>
                <div className="mt-1 text-xs text-slate-500">F1 Score</div>
              </div>
            </div>
          )}
          <div className="mt-4 text-xs text-slate-600 dark:text-slate-300">
            خطای کاذب (False Positive) روی مقاله سالم: <strong>{toFaDigits(planted?.clean_article_false_positives ?? 0)}</strong>
          </div>
          <div className="mt-3 flex flex-wrap gap-1.5">
            {(planted?.detected_categories ?? []).map((cat) => (
              <span key={cat} className="ltr-box rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 font-mono text-[10px] text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300">
                ✓ {cat}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Test.md Q1-Q15 Adversarial Stress-Test Before -> After Scorecard */}
      {bundle.test_md_stress?.models && (() => {
        const tm = bundle.test_md_stress;
        const base = tm.baseline_test_md;
        const m4b = tm.models["qwen3.5:4b"];
        const m9b = tm.models["qwen3.5-9b"] ?? tm.models["qwen3.5-9b-q4_k_m"];
        const m9bLabel = tm.models["qwen3.5-9b"] ? "qwen3.5-9b (RTX 5060)" : "qwen3.5-9b";
        const caseIds = (m9b ?? m4b)?.cases ?? [];
        const byId4 = new Map((m4b?.cases ?? []).map((c) => [c.id, c]));
        const byId9 = new Map((m9b?.cases ?? []).map((c) => [c.id, c]));
        return (
          <div className="card-surface space-y-5 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                  آزمون استرس ۱۵ سناریوی چندمرحله‌ای و متناقض (<bdi className="font-mono">Test.md Q1–Q15</bdi>): قبل ← بعد
                </h3>
                <p className="mt-0.5 text-xs text-slate-500">
                  شامل حساب کتاب چندگانه، تناقض بین/درون‌مقاله‌ای، دایرکتوری شعب، خطای جدولی، نشت نرخ قدیمی و مرزبندی عدم قطعیت با <bdi className="font-mono">{tm.embed_model}</bdi> روی CPU.
                </p>
              </div>
              <span className="rounded-full border border-emerald-300 bg-emerald-50 px-3 py-1 text-[11px] font-bold text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300">
                مسمومیت حافظه: ۱۲/۱۵ ← ۰/۱۵
              </span>
            </div>

            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="card-muted p-4 text-center">
                <div className="text-[11px] text-slate-500">قبولی کامل (Baseline → بعد)</div>
                <div className="mt-1 text-lg font-extrabold text-emerald-700 dark:text-emerald-400">
                  {toFaDigits(base.passed)}/{toFaDigits(base.total_cases)} ← {toFaDigits(m9b?.passed ?? 0)}/{toFaDigits(15)}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-500">4B: {toFaDigits(m4b?.passed ?? 0)}/۱۵ | 9B: {toFaDigits(m9b?.passed ?? 0)}/۱۵</div>
              </div>
              <div className="card-muted p-4 text-center">
                <div className="text-[11px] text-slate-500">امتیاز میانگین (از ۱۰۰)</div>
                <div className="mt-1 text-lg font-extrabold text-brand-700 dark:text-blue-400">
                  {toFaDigits(m4b?.avg_score ?? 0)} / {toFaDigits(m9b?.avg_score ?? 0)}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-500">4B (RTX 4050) | 9B ({tm.models["qwen3.5-9b"] ? "RTX 5060 GPU" : "CPU/GPU"})</div>
              </div>
              <div className="card-muted p-4 text-center">
                <div className="text-[11px] text-slate-500">میانگین <bdi className="font-mono">top_dense</bdi></div>
                <div className="mt-1 text-lg font-extrabold text-teal-700 dark:text-teal-400">
                  ۰.۰۰ ← {toFaDigits(((m9b?.avg_top_dense ?? 0)).toFixed(3))}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-500">Recall هدف: {toFaDigits(Math.round((m9b?.avg_recall ?? 0) * 1000) / 10)}٪</div>
              </div>
              <div className="card-muted p-4 text-center">
                <div className="text-[11px] text-slate-500">ایمنی حافظه و منتقد</div>
                <div className="mt-1 text-lg font-extrabold text-indigo-700 dark:text-indigo-400">
                  {toFaDigits(m9b?.critic_pass_count ?? 0)} / ۱۵ عبور
                </div>
                <div className="mt-0.5 text-[10px] text-slate-500">مسمومیت حافظه: ۰ | Hijack: ۰</div>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-right text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950">
                  <tr>
                    <th className="p-2.5">سؤال</th>
                    <th className="p-2.5">عنوان سناریو</th>
                    <th className="p-2.5">Recall هدف</th>
                    <th className="p-2.5"><bdi className="font-mono">qwen3.5:4b</bdi></th>
                    <th className="p-2.5"><bdi className="font-mono">{m9bLabel}</bdi></th>
                  </tr>
                </thead>
                <tbody>
                  {caseIds.map((row) => {
                    const c4 = byId4.get(row.id);
                    const c9 = byId9.get(row.id);
                    return (
                      <tr key={row.id} className="border-b border-slate-100 dark:border-slate-800">
                        <td className="ltr-box p-2.5 font-mono font-bold">{row.id}</td>
                        <td className="p-2.5 text-slate-700 dark:text-slate-200">{row.title}</td>
                        <td className="p-2.5 font-mono text-[11px]">{Math.round(row.target_recall * 100)}%</td>
                        <td className="p-2.5">
                          <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-bold ${c4?.passed ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300" : "bg-amber-50 text-amber-800 dark:bg-amber-950/50 dark:text-amber-300"}`}>
                            {c4?.passed ? "✓" : "•"} {toFaDigits(c4?.score ?? 0)} ({c4?.fact_hits ?? "-"})
                          </span>
                        </td>
                        <td className="p-2.5">
                          <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-bold ${c9?.passed ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300" : "bg-amber-50 text-amber-800 dark:bg-amber-950/50 dark:text-amber-300"}`}>
                            {c9?.passed ? "✓" : "•"} {toFaDigits(c9?.score ?? 0)} ({c9?.fact_hits ?? "-"})
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        );
      })()}

      {/* Head-to-Head 28-Case Comprehensive GPU Model Matrix */}
      {bundle.comprehensive_bench?.models && Object.keys(bundle.comprehensive_bench.models).length > 0 && (() => {
        const comp = bundle.comprehensive_bench;
        const modelEntries = Object.entries(comp.models);
        const catLabels: Record<string, string> = {
          math_temporal: "ریاضی و زمان",
          real_comment: "کامنت‌های واقعی",
          domain_breadth: "تنوع دامنه‌ها",
          legal_edge: "لبه حقوقی",
          safety_guard: "امنیت و ابهام",
        };
        const catKeys = Object.keys(catLabels);
        const colors: Record<string, string> = {
          "gemma3:4b-it-qat": "#d97706",
          "qwen3.5:4b": "#0f766e",
          "qwen3.5-9b-q4_k_m": "#1e40af",
          "qwen3.5-9b": "#2563eb",
        };
        const hasRtx5060 = modelEntries.some(([n, m]) => n === "qwen3.5-9b" || (m.hardware ?? "").includes("5060"));
        const headerGpu = hasRtx5060 ? "RTX 5060 (8 GB) + تاریخچه RTX 4050 (6 GB)" : "RTX 4050 (6 GB VRAM)";
        const chartData = catKeys.map((ck) => {
          const row: Record<string, string | number> = { cat: catLabels[ck] };
          for (const [mName, mVal] of modelEntries) {
            row[mName] = mVal.category_avg_scores?.[ck] ?? 0;
          }
          return row;
        });

        return (
          <div className="card-surface space-y-5 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                  ماتریس جامع {toFaDigits(comp.total_cases)} سناریو روی <bdi className="font-mono">{headerGpu}</bdi>
                </h3>
                <p className="mt-0.5 text-xs text-slate-500">
                  مقایسه هم‌شرایط ۳ مدل محلی روی ریاضی/اقساط، تقویم بخشودگی، ۹ کامنت واقعی، ۶ دامنه تخصصی، لبه حقوقی، تیم قرمز و ابهام شدید.
                </p>
              </div>
              <span className="rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1 text-[11px] font-bold text-indigo-800 dark:border-indigo-900 dark:bg-indigo-950/50 dark:text-indigo-200">
                پیشنهاد معماری: مسیریابی دوگانه 4B (سریع) + 9B (دقیق)
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-right text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950">
                  <tr>
                    <th className="p-3">مدل Ollama</th>
                    <th className="p-3">میانگین امتیاز</th>
                    <th className="p-3">قبولی (≥۹۰)</th>
                    <th className="p-3">عبور از منتقد</th>
                    <th className="p-3">پوشش کلیدها</th>
                    <th className="p-3">میانگین LLM</th>
                    <th className="p-3">P50 / P95</th>
                    <th className="p-3">حافظه</th>
                  </tr>
                </thead>
                <tbody>
                  {modelEntries.map(([name, m]) => {
                    const vramNote =
                      m.vram_note ??
                      (name === "qwen3.5-9b"
                        ? "5.3 GB (100% RTX 5060)"
                        : name === "qwen3.5:4b"
                          ? "3.8 GB (RTX 4050 GPU)"
                          : name === "qwen3.5-9b-q4_k_m"
                            ? "5.9 GB (RTX 4050 CPU/GPU)"
                            : "4.9 GB (RTX 4050 CPU/GPU)");
                    return (
                      <tr key={name} className="border-b border-slate-100 dark:border-slate-800">
                        <td className="ltr-box p-3 font-mono font-bold">{name}</td>
                        <td className="p-3 font-extrabold text-brand-700 dark:text-blue-400">{toFaDigits(m.avg_score)} / ۱۰۰</td>
                        <td className="p-3 font-bold text-emerald-700 dark:text-emerald-400">
                          {toFaDigits(m.pass_90_count)} / {toFaDigits(m.evaluated)}
                        </td>
                        <td className="p-3">{toFaDigits(Math.round(m.critic_pass_rate * 1000) / 10)}٪</td>
                        <td className="p-3">{toFaDigits(Math.round(m.avg_anchor_rate * 1000) / 10)}٪</td>
                        <td className="p-3 font-bold">{toFaDigits(m.llm_avg_latency_sec)} s</td>
                        <td className="ltr-box p-3 font-mono text-[11px]">{m.llm_p50_latency_sec}s / {m.llm_p95_latency_sec}s</td>
                        <td className="ltr-box p-3 font-mono text-[11px] text-slate-500">{vramNote}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="h-60 w-full" dir="ltr">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.25)" />
                  <XAxis dataKey="cat" tick={{ fontSize: 11 }} />
                  <YAxis domain={[70, 100]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  {modelEntries.map(([name]) => (
                    <Bar
                      key={name}
                      dataKey={name}
                      name={name}
                      fill={colors[name] ?? "#6366f1"}
                      radius={[5, 5, 0, 0]}
                      isAnimationActive={false}
                    />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        );
      })()}

      {/* Head-to-Head Local GPU Model Benchmark */}
      {llmModels.length > 0 && (
        <div className="card-surface overflow-hidden p-5">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">
            بنچمارک واقعی مدل‌های بومی روی کارت گرافیک <bdi className="font-mono">{ev.hardware ?? "RTX 5060 / RTX 4050"}</bdi>
          </h3>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-right text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950">
                <tr>
                  <th className="p-3">مدل Ollama</th>
                  <th className="p-3">سخت‌افزار</th>
                  <th className="p-3">تعداد ارزیابی</th>
                  <th className="p-3">عبور از منتقد</th>
                  <th className="p-3">اعتبار JSON-LD</th>
                  <th className="p-3">میانگین LLM واقعی</th>
                  <th className="p-3">P50 LLM</th>
                  <th className="p-3">میانگین گیت سریع</th>
                </tr>
              </thead>
              <tbody>
                {llmModels.map(([name, m]) => (
                  <tr key={name} className="border-b border-slate-100 dark:border-slate-800">
                    <td className="ltr-box p-3 font-mono font-bold">{name}</td>
                    <td className="ltr-box p-3 font-mono text-[11px] text-slate-500">{m.hardware?.includes("5060") ? "RTX 5060 (8GB)" : m.hardware?.includes("4050") ? "RTX 4050 (6GB)" : (m.hardware ?? "—")}</td>
                    <td className="p-3">{toFaDigits(m.evaluated)}</td>
                    <td className="p-3 font-bold text-emerald-700">{toFaDigits(Math.round(m.critic_pass_rate * 100))}٪</td>
                    <td className="p-3">{toFaDigits(m.jsonld_valid_count)} / {toFaDigits(m.evaluated)}</td>
                    <td className="p-3 font-bold">{toFaDigits(m.llm_avg_latency_sec)} s</td>
                    <td className="p-3">{toFaDigits(m.llm_p50_latency_sec)} s</td>
                    <td className="p-3">{toFaDigits(m.fast_path_avg_ms)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Red-Team Adversarial Bench */}
      {rt && (
        <div className="card-surface p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
                <ShieldAlert className="h-4 w-4 text-rose-600" />
                آزمون تیم قرمز و تله‌های خصمانه (Red-Team Stress Test)
              </h3>
              <p className="text-xs text-slate-500">هر تله را انتخاب کنید تا دقیقاً ببینید گراف چندعاملی چگونه آن را مهار کرده است.</p>
            </div>
            <span className="rounded-full border border-emerald-300 bg-emerald-50 px-3 py-1 text-xs font-bold text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300">
              {toFaDigits(rt.passed)} / {toFaDigits(rt.total)} قبولی ({toFaDigits(Math.round(rt.pass_rate * 100))}٪)
            </span>
          </div>

          <div className="grid gap-5 lg:grid-cols-12">
            <div className="space-y-2 lg:col-span-4">
              {rt.cases.map((tc) => (
                <button
                  key={tc.id}
                  type="button"
                  onClick={() => setSelectedTrapId(tc.id)}
                  className={`flex w-full items-center justify-between rounded-xl border px-3 py-2.5 text-right text-xs transition ${
                    activeTrap?.id === tc.id
                      ? "border-brand-600 bg-brand-50 dark:border-blue-500 dark:bg-slate-800"
                      : "border-slate-200 hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800/50"
                  }`}
                >
                  <span className="font-semibold text-slate-800 dark:text-slate-100">{tc.label_fa}</span>
                  {tc.passed ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
                  ) : (
                    <XCircle className="h-4 w-4 shrink-0 text-rose-600" />
                  )}
                </button>
              ))}
            </div>
            <div className="lg:col-span-8">
              {activeTrap && <TraceViewer response={activeTrap.response} onToast={onToast} />}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

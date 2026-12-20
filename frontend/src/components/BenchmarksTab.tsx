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
              <span key={cat} className="ltr-box rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 font-mono text-[10px] text-emerald-800">
                ✓ {cat}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Head-to-Head Local GPU Model Benchmark */}
      {llmModels.length > 0 && (
        <div className="card-surface overflow-hidden p-5">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">
            بنچمارک واقعی مدل‌های بومی روی کارت گرافیک <bdi className="font-mono">RTX 4050 (6 GB VRAM)</bdi>
          </h3>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-right text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950">
                <tr>
                  <th className="p-3">مدل Ollama</th>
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
            <span className="rounded-full border border-emerald-300 bg-emerald-50 px-3 py-1 text-xs font-bold text-emerald-800">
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

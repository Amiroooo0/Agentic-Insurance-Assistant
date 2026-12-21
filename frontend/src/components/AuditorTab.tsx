import { AlertCircle, Copy, Download, ExternalLink, FileCode2, FileSearch } from "lucide-react";
import { useMemo, useState } from "react";
import { auditDraftClient } from "../lib/browserEngine";
import { copyToClipboard, safeHttpsUrl, toFaDigits } from "../lib/persian";
import type { StudioBundle } from "../types";

const SAMPLE_DRAFT_TITLE = "راهنمای کامل بیمه شخص ثالث و طرح درمان (آپدیت 1405)";
const SAMPLE_DRAFT_BODY = `طرح بخشودگی جریمه دیرکرد از 10 آذر تا 25 آذر 1405 فعال است.
اما در یک مثال دیگر ذکر شده مهلت بخشودگی از 13 آذر تا 2 دی 1405 ادامه دارد.
جریمه روزانه پراید در جدول قدیمی 18,355 تومان مانده است.
حق بیمه ماهانه طرح اول 350 هزار تومان، طرح دوم 420 هزار تومان و طرح سوم 490 میلیون تومان ثبت شده است.
مبلغ تایپی اشتباه: 2,061,5,682 تومان.
این قانون از 15 آذر 1405 اجرایی شده است، اما در پایان توجه کنید هنوز فرایند رسمی ثبت نام آغاز نشده است.`;

export function AuditorTab({
  bundle,
  onToast,
}: {
  bundle: StudioBundle;
  onToast: (msg: string) => void;
}) {
  const audit = bundle.audit_report;
  const [sevFilter, setSevFilter] = useState("all");
  const [selectedFindingId, setSelectedFindingId] = useState<string>(audit.findings[0]?.id ?? "");
  const [subView, setSubView] = useState<"findings" | "draft" | "geo" | "llms">("findings");

  const [draftTitle, setDraftTitle] = useState(SAMPLE_DRAFT_TITLE);
  const [draftBody, setDraftBody] = useState(SAMPLE_DRAFT_BODY);

  const filtered = useMemo(
    () => (sevFilter === "all" ? audit.findings : audit.findings.filter((f) => f.severity === sevFilter)),
    [audit.findings, sevFilter],
  );
  const selected = filtered.find((f) => f.id === selectedFindingId) ?? filtered[0];
  const draftResult = useMemo(() => auditDraftClient(draftTitle, draftBody), [draftTitle, draftBody]);

  // SVG Conflict Graph layout
  const graphNodes = audit.conflict_graph.nodes.slice(0, 18);
  const graphEdges = audit.conflict_graph.edges.filter(
    (e) => graphNodes.some((n) => n.id === e.source) && graphNodes.some((n) => n.id === e.target),
  );
  const posMap = new Map<string, { x: number; y: number }>();
  const artNodes = graphNodes.filter((n) => n.kind === "article");
  const entNodes = graphNodes.filter((n) => n.kind === "entity");
  artNodes.forEach((n, i) => {
    const y = 36 + (i * 228) / Math.max(artNodes.length - 1, 1);
    posMap.set(n.id, { x: 640, y: artNodes.length === 1 ? 150 : y });
  });
  entNodes.forEach((n, i) => {
    const y = 44 + (i * 212) / Math.max(entNodes.length - 1, 1);
    posMap.set(n.id, { x: 180, y: entNodes.length === 1 ? 150 : y });
  });

  const sevBadge = (s: string) =>
    s === "critical"
      ? "bg-rose-50 text-rose-700 border-rose-200 dark:bg-rose-950/60 dark:text-rose-300"
      : s === "high"
        ? "bg-amber-50 text-amber-800 border-amber-200 dark:bg-amber-950/60 dark:text-amber-300"
        : "bg-blue-50 text-blue-700 border-blue-200 dark:bg-blue-950/60 dark:text-blue-300";

  return (
    <div className="space-y-5">
      {/* Sub-navigation */}
      <div className="flex flex-wrap gap-2">
        {[
          { id: "findings", label: `یافته‌های واقعی و گراف تناقض (${toFaDigits(audit.findings_count)})` },
          { id: "draft", label: "آزمایش زنده روی پیش‌نویس جدید (Paste Any Draft)" },
          { id: "geo", label: "نمره آمادگی GEO / AI Overviews" },
          { id: "llms", label: "فایل آماده /llms.txt" },
        ].map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setSubView(t.id as typeof subView)}
            className={`rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
              subView === t.id
                ? "border-brand-700 bg-brand-700 text-white"
                : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {subView === "findings" && (
        <div className="space-y-5">
          {/* Conflict Knowledge Graph */}
          {graphNodes.length > 0 && (
            <div className="card-surface p-5">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                  گراف دانش تناقض‌های بین‌مقاله‌ای (استخراج‌شده بدون هیچ شناسه هاردکدشده)
                </h3>
                <span className="text-[11px] text-slate-500">
                  {toFaDigits(audit.substantive_articles)} مقاله بررسی شد • {toFaDigits(audit.total_facts_extracted)} فکت استخراج شد
                </span>
              </div>
              <div className="overflow-x-auto">
                <svg viewBox="0 0 820 300" className="h-64 w-full min-w-[600px] rounded-xl bg-slate-50 dark:bg-slate-950">
                  {graphEdges.map((e, i) => {
                    const a = posMap.get(e.source);
                    const b = posMap.get(e.target);
                    if (!a || !b) return null;
                    const stroke = e.severity === "critical" ? "#dc2626" : "#d97706";
                    return (
                      <g key={i}>
                        <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={stroke} strokeWidth={2} strokeOpacity={0.65} />
                        <text
                          x={(a.x + b.x) / 2}
                          y={(a.y + b.y) / 2 - 5}
                          textAnchor="middle"
                          fontSize="10"
                          fill={stroke}
                          fontWeight="700"
                        >
                          {e.label}
                        </text>
                      </g>
                    );
                  })}
                  {graphNodes.map((n) => {
                    const p = posMap.get(n.id);
                    if (!p) return null;
                    const isArt = n.kind === "article";
                    return (
                      <g key={n.id}>
                        <rect
                          x={isArt ? p.x - 10 : p.x - 140}
                          y={p.y - 16}
                          width={isArt ? 170 : 150}
                          height={32}
                          rx={9}
                          fill={isArt ? "#1e3a8a" : "#7c2d12"}
                        />
                        <text
                          x={isArt ? p.x + 75 : p.x - 65}
                          y={p.y + 4}
                          textAnchor="middle"
                          fontSize="10"
                          fill="#ffffff"
                          fontWeight="600"
                        >
                          {n.label.length > 26 ? n.label.slice(0, 26) + "…" : n.label}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>
            </div>
          )}

          {/* Filter + list + side-by-side patch viewer */}
          <div className="grid gap-5 lg:grid-cols-12">
            <div className="card-surface p-4 lg:col-span-5">
              <div className="mb-3 flex flex-wrap gap-1.5">
                {[
                  { id: "all", lbl: "همه" },
                  { id: "critical", lbl: "بحرانی" },
                  { id: "high", lbl: "مهم" },
                  { id: "medium", lbl: "متوسط" },
                ].map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setSevFilter(f.id)}
                    className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold ${
                      sevFilter === f.id
                        ? "border-slate-900 bg-slate-900 text-white dark:bg-white dark:text-slate-900"
                        : "border-slate-200 text-slate-600 dark:border-slate-700 dark:text-slate-300"
                    }`}
                  >
                    {f.lbl}
                  </button>
                ))}
              </div>
              <div className="max-h-[440px] space-y-2 overflow-y-auto pl-1">
                {filtered.map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setSelectedFindingId(f.id)}
                    className={`w-full rounded-xl border p-3 text-right transition ${
                      selected?.id === f.id
                        ? "border-brand-600 bg-brand-50/60 dark:border-blue-500 dark:bg-slate-800"
                        : "border-slate-200 hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800/60"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className={`rounded-full border px-2 py-0.5 text-[10px] font-bold ${sevBadge(f.severity)}`}>
                        {f.severity === "critical" ? "بحرانی" : f.severity === "high" ? "مهم" : "متوسط"}
                      </span>
                      <span className="font-mono text-[10px] text-slate-400">
                        {f.post_ids.map((p) => `#${p}`).join(" ↔ ")}
                      </span>
                    </div>
                    <div className="mt-1.5 text-xs font-bold text-slate-900 dark:text-white">{f.category_fa}</div>
                    <div className="mt-0.5 line-clamp-1 text-[11px] text-slate-500">{f.title}</div>
                  </button>
                ))}
              </div>
            </div>

            <div className="card-surface p-5 lg:col-span-7">
              {selected ? (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-100 pb-3 dark:border-slate-800">
                    <div>
                      <span className={`inline-block rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${sevBadge(selected.severity)}`}>
                        {selected.category_fa}
                      </span>
                      <h3 className="mt-2 text-base font-bold text-slate-900 dark:text-white">{selected.title}</h3>
                    </div>
                    <a
                      href={safeHttpsUrl(selected.url)}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="btn-secondary text-xs"
                    >
                      باز کردن مقاله
                      <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                  </div>
                  <p className="text-sm leading-7 text-slate-700 dark:text-slate-200">{selected.detail_fa}</p>

                  {/* Side-by-side Diff */}
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div className="rounded-xl border border-rose-200 bg-rose-50/70 p-3.5 dark:border-rose-900 dark:bg-rose-950/40">
                      <div className="mb-1 text-[11px] font-bold text-rose-800 dark:text-rose-300">شاهد فعلی در متن زنده</div>
                      <p className="text-xs leading-6 text-rose-900 dark:text-rose-100">{selected.patch.before}</p>
                    </div>
                    <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5 dark:border-emerald-900 dark:bg-emerald-950/40">
                      <div className="mb-1 text-[11px] font-bold text-emerald-800 dark:text-emerald-300">پیشنهاد اصلاحی خودکار</div>
                      <p className="text-xs leading-6 text-emerald-900 dark:text-emerald-100">{selected.patch.after_suggestion}</p>
                    </div>
                  </div>

                  <div className="rounded-xl bg-slate-950 p-3">
                    <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
                      <span>Unified Diff Patch (آماده WP-JSON / تیکت تحریریه)</span>
                      <button
                        type="button"
                        onClick={async () => {
                          const ok = await copyToClipboard(selected.patch.unified_diff);
                          if (ok) onToast("پچ اصلاحی کپی شد.");
                        }}
                        className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1 text-slate-100 hover:bg-slate-700"
                      >
                        <Copy className="h-3 w-3" />
                        کپی پچ
                      </button>
                    </div>
                    <pre className="ltr-box overflow-auto text-[11px] leading-5 text-slate-200">{selected.patch.unified_diff}</pre>
                  </div>
                </div>
              ) : (
                <div className="py-12 text-center text-sm text-slate-500">یک یافته را از فهرست سمت راست انتخاب کنید.</div>
              )}
            </div>
          </div>
        </div>
      )}

      {subView === "draft" && (
        <div className="grid gap-5 lg:grid-cols-2">
          <div className="card-surface p-5">
            <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
              <FileSearch className="h-4 w-4 text-brand-700 dark:text-blue-400" />
              هر پیش‌نویس جدیدی را بچسبانید و ممیزی زنده را ببینید
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              اثبات صفر هاردکد: حتی اگر تیم سئو متن کاملاً جدیدی همین الان در جلسه وارد کند، خطاها لحظه‌ای کشف می‌شوند.
            </p>
            <input
              value={draftTitle}
              onChange={(e) => setDraftTitle(e.target.value)}
              className="mt-3 w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-950"
              placeholder="عنوان مقاله پیش‌نویس..."
            />
            <textarea
              value={draftBody}
              onChange={(e) => setDraftBody(e.target.value)}
              rows={9}
              className="mt-3 w-full rounded-xl border border-slate-300 bg-slate-50 p-3 text-sm leading-7 dark:border-slate-700 dark:bg-slate-950"
              placeholder="متن مقاله یا HTML را اینجا قرار دهید..."
            />
          </div>
          <div className="card-surface space-y-4 p-5">
            <div className="flex items-center justify-between rounded-xl bg-slate-100 p-4 dark:bg-slate-800">
              <div>
                <div className="text-xs text-slate-500">نمره آمادگی AI Overviews / GEO</div>
                <div className="mt-1 text-2xl font-extrabold text-brand-700 dark:text-blue-400">
                  {toFaDigits(draftResult.geoScore)} / ۱۰۰
                </div>
              </div>
              <span className="rounded-xl bg-brand-700 px-3.5 py-2 text-lg font-extrabold text-white">
                Grade {draftResult.geoGrade}
              </span>
            </div>
            <div className="space-y-2.5">
              {draftResult.findings.length === 0 ? (
                <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-4 text-xs text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300">
                  هیچ تناقض یا خطای نگارشی/آماری در پیش‌نویس دیده نشد.
                </div>
              ) : (
                draftResult.findings.map((f) => (
                  <div key={f.id} className={`rounded-xl border p-3.5 text-xs ${sevBadge(f.severity)}`}>
                    <div className="flex items-center gap-1.5 font-bold">
                      <AlertCircle className="h-3.5 w-3.5" />
                      {f.category_fa}
                    </div>
                    <p className="mt-1 leading-6">{f.detail_fa}</p>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {subView === "geo" && (
        <div className="card-surface overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-right text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-300">
                <tr>
                  <th className="p-3">عنوان مقاله</th>
                  <th className="p-3">دامنه</th>
                  <th className="p-3">جدول HTML</th>
                  <th className="p-3">خطاها</th>
                  <th className="p-3">نمره GEO</th>
                  <th className="p-3">رتبه</th>
                </tr>
              </thead>
              <tbody>
                {bundle.compact_articles.slice(0, 35).map((a) => (
                  <tr key={a.id} className="border-b border-slate-100 hover:bg-slate-50/70 dark:border-slate-800 dark:hover:bg-slate-800/40">
                    <td className="p-3 font-medium">
                      <a href={safeHttpsUrl(a.url)} target="_blank" rel="noopener noreferrer" className="hover:text-brand-700 hover:underline">
                        {a.title}
                      </a>
                    </td>
                    <td className="p-3 text-slate-500">{a.domain_scope}</td>
                    <td className="p-3">{a.has_table ? "دارد" : "ندارد"}</td>
                    <td className="p-3 font-bold text-rose-600">{toFaDigits(a.issues_count)}</td>
                    <td className="p-3 font-bold">{toFaDigits(a.geo_score)}</td>
                    <td className="p-3">
                      <span className="rounded-lg bg-slate-100 px-2 py-0.5 font-mono font-bold dark:bg-slate-800">{a.geo_grade}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {subView === "llms" && (
        <div className="card-surface p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
                <FileCode2 className="h-4 w-4 text-brand-700 dark:text-blue-400" />
                فایل خودکار <bdi className="font-mono">bimeh.com/mag/llms.txt</bdi> برای خزنده‌های AI
              </h3>
              <p className="text-xs text-slate-500">نقشه دانش استاندارد و تاریخ‌دار جهت افزایش استناد در ChatGPT / Perplexity / Google AI Overviews.</p>
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                className="btn-secondary text-xs"
                onClick={async () => {
                  const ok = await copyToClipboard(bundle.llms_txt);
                  if (ok) onToast("محتوای llms.txt کپی شد.");
                }}
              >
                <Copy className="h-3.5 w-3.5" />
                کپی
              </button>
              <button
                type="button"
                className="btn-primary text-xs"
                onClick={() => {
                  const blob = new Blob([bundle.llms_txt], { type: "text/plain;charset=utf-8" });
                  const url = URL.createObjectURL(blob);
                  const a = document.createElement("a");
                  a.href = url;
                  a.download = "llms.txt";
                  a.click();
                  URL.revokeObjectURL(url);
                }}
              >
                <Download className="h-3.5 w-3.5" />
                دانلود
              </button>
            </div>
          </div>
          <pre className="ltr-box max-h-[460px] overflow-auto rounded-xl bg-slate-950 p-4 text-[11px] leading-6 text-slate-200">
            {bundle.llms_txt}
          </pre>
        </div>
      )}
    </div>
  );
}

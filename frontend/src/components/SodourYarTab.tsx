import { AlertOctagon, AlertTriangle, CheckCircle2, Copy, ScanLine } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { validateVehicleCardClient } from "../lib/browserEngine";
import { copyToClipboard, toFaDigits } from "../lib/persian";
import type { StudioBundle, VehicleCardFields } from "../types";

export function SodourYarTab({
  bundle,
  onToast,
}: {
  bundle: StudioBundle;
  onToast: (msg: string) => void;
}) {
  const cases = bundle.sodour_yar_cases;
  const [selectedId, setSelectedId] = useState(cases[0]?.case_id ?? "");
  const active = cases.find((c) => c.case_id === selectedId) ?? cases[0];

  const [editable, setEditable] = useState<VehicleCardFields | null>(active ? { ...active.verdict.extracted_fields } : null);

  useEffect(() => {
    if (active) setEditable({ ...active.verdict.extracted_fields });
  }, [active?.case_id]);

  const liveVerdict = useMemo(() => {
    if (!editable) return null;
    return validateVehicleCardClient(editable, bundle.meta.generated_at_jalali || "1405/09/29");
  }, [editable, bundle.meta.generated_at_jalali]);

  const statusUI = (st: string) => {
    if (st === "ready_for_issuance")
      return { lbl: "تأیید و آماده صدور", cls: "bg-emerald-50 text-emerald-800 border-emerald-200 dark:bg-emerald-950/50 dark:text-emerald-300 dark:border-emerald-800", icon: CheckCircle2 };
    if (st === "hold_for_review")
      return { lbl: "توقف موقت (نیاز به بررسی)", cls: "bg-amber-50 text-amber-800 border-amber-200 dark:bg-amber-950/50 dark:text-amber-300 dark:border-amber-800", icon: AlertTriangle };
    return { lbl: "مسدود — تناقض منطقی", cls: "bg-rose-50 text-rose-800 border-rose-200 dark:bg-rose-950/50 dark:text-rose-300 dark:border-rose-800", icon: AlertOctagon };
  };

  if (!active || !editable || !liveVerdict) return null;
  const st = statusUI(liveVerdict.status);
  const StIcon = st.icon;

  return (
    <div className="space-y-5">
      <div className="card-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-base font-extrabold text-slate-900 dark:text-white">
              <ScanLine className="h-5 w-5 text-brand-700 dark:text-blue-400" />
              آزمایشگاه صدور-یار (OCR محلی + منتقد منطقی پیش از میز صدور فناوران)
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              تمام اسناد ۱۰۰٪ مصنوعی (Synthetic) هستند. پس از انتخاب هر کارت می‌توانید فیلدها را دستی ویرایش کنید و واکنش آنی منتقد قطعی را ببینید.
            </p>
          </div>
          <span className="rounded-full border border-teal-200 bg-teal-50 px-3 py-1 text-xs font-semibold text-teal-800">
            بدون تعارض منافع (سبز) • هم‌میزبانی روی GPU مشترک
          </span>
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {cases.map((c) => {
            const cSt = statusUI(c.verdict.status);
            return (
              <button
                key={c.case_id}
                type="button"
                onClick={() => setSelectedId(c.case_id)}
                className={`rounded-xl border p-3.5 text-right transition ${
                  c.case_id === active.case_id
                    ? "border-brand-700 bg-brand-50/70 ring-1 ring-brand-500/40 dark:border-blue-500 dark:bg-slate-800"
                    : "border-slate-200 hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800/50"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className={`rounded-full border px-2 py-0.5 text-[10px] font-bold ${cSt.cls}`}>{cSt.lbl}</span>
                  <span className="font-mono text-[10px] text-slate-400" dir="rtl">{c.plate}</span>
                </div>
                <div className="mt-2 text-xs font-bold text-slate-900 dark:text-white">{c.title_fa}</div>
                <div className="mt-0.5 text-[11px] text-slate-500">{c.brand_model}</div>
              </button>
            );
          })}
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Card image preview */}
        <div className="card-surface p-4 lg:col-span-6">
          <img
            src={active.image_url}
            alt={active.title_fa}
            className="w-full rounded-xl border border-slate-200 bg-white dark:border-slate-800"
          />
          <div className="mt-3 rounded-xl bg-slate-50 p-3 text-xs leading-6 text-slate-600 dark:bg-slate-950 dark:text-slate-300">
            <strong>سناریوی آزمون:</strong> {active.injected_defect_fa}
          </div>
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
            <span>مدل استخراج: <bdi className="font-mono">{active.verdict.model_used}</bdi></span>
            <span>
              حالت:{" "}
              {active.verdict.mode === "live_vlm"
                ? `استخراج زنده VLM روی RTX 4050 (${toFaDigits((active.verdict.latency_ms / 1000).toFixed(1))} ثانیه)`
                : "پایش فیلدهای ساختارمند"}
            </span>
          </div>
        </div>

        {/* Interactive Critic & Field Editor */}
        <div className="card-surface space-y-4 p-5 lg:col-span-6">
          <div className={`flex items-center justify-between rounded-xl border p-3.5 ${st.cls}`}>
            <div className="flex items-center gap-2 text-sm font-extrabold">
              <StIcon className="h-5 w-5" />
              {st.lbl}
            </div>
            <span className="text-xs font-semibold">{toFaDigits(liveVerdict.issues.length)} هشدار/تناقض</span>
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            <label className="text-xs">
              تیپ / مدل خودرو
              <input
                value={editable.brand_model}
                onChange={(e) => setEditable({ ...editable, brand_model: e.target.value })}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
              />
            </label>
            <label className="text-xs">
              تعداد سیلندر
              <input
                type="number"
                value={editable.cylinders ?? 4}
                onChange={(e) => setEditable({ ...editable, cylinders: Number(e.target.value) })}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
              />
            </label>
            <label className="text-xs">
              کاربری روی کارت
              <select
                value={editable.usage}
                onChange={(e) => setEditable({ ...editable, usage: e.target.value })}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
              >
                <option value="شخصی">شخصی</option>
                <option value="تاکسی">تاکسی</option>
                <option value="عمومی">عمومی</option>
              </select>
            </label>
            <label className="text-xs">
              کاربری انتخاب‌شده در سفارش صدور
              <select
                value={editable.claimed_usage_on_order ?? "شخصی"}
                onChange={(e) => setEditable({ ...editable, claimed_usage_on_order: e.target.value })}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
              >
                <option value="شخصی">شخصی</option>
                <option value="تاکسی">تاکسی</option>
                <option value="عمومی">عمومی</option>
              </select>
            </label>
            <label className="text-xs sm:col-span-2">
              شناسه VIN (۱۷ نویسه بدون I/O/Q)
              <input
                value={editable.vin}
                onChange={(e) => setEditable({ ...editable, vin: e.target.value })}
                className="ltr-box mt-1 w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-950"
              />
            </label>
            <label className="text-xs">
              سال ساخت (شمسی)
              <input
                value={editable.production_year_jalali}
                onChange={(e) => setEditable({ ...editable, production_year_jalali: e.target.value })}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
              />
            </label>
            <label className="text-xs">
              تخفیف عدم خسارت (٪)
              <input
                type="number"
                value={editable.prior_no_claim_discount_pct ?? 0}
                onChange={(e) => setEditable({ ...editable, prior_no_claim_discount_pct: Number(e.target.value) })}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950"
              />
            </label>
          </div>

          {/* Issues list */}
          {liveVerdict.issues.length > 0 && (
            <div className="space-y-2">
              {liveVerdict.issues.map((iss) => (
                <div
                  key={iss.code}
                  className={`rounded-xl border p-3 text-xs ${
                    iss.severity === "critical"
                      ? "border-rose-200 bg-rose-50 text-rose-900 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200"
                      : "border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200"
                  }`}
                >
                  <div className="font-bold">{iss.title_fa}</div>
                  <p className="mt-0.5 leading-5">{iss.detail_fa}</p>
                </div>
              ))}
            </div>
          )}

          {/* Live Fanavaran JSON payload (synced instantaneously with field edits!) */}
          {(() => {
            const livePayload = {
              ...active.verdict.fanavaran_ready_payload,
              canAutoProceed: liveVerdict.status === "ready_for_issuance",
              vehicle: {
                vin: editable.vin.trim().toUpperCase(),
                plate: editable.plate.trim(),
                model: editable.brand_model.trim(),
                productionYearJalali: editable.production_year_jalali.trim(),
                cylinders: editable.cylinders,
                usage: editable.usage,
                fuelType: editable.fuel_type,
                color: editable.color,
              },
              riskFlags: liveVerdict.issues.map((i) => i.code),
              referenceDateJalali: bundle.meta.generated_at_jalali || "1405/09/29",
            };
            return (
              <div className="rounded-xl bg-slate-950 p-3">
                <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-400">
                  <span>JSON زنده برای درگاه صدور فناوران (هماهنگ با ویرایش)</span>
                  <button
                    type="button"
                    onClick={async () => {
                      const ok = await copyToClipboard(JSON.stringify(livePayload, null, 2));
                      if (ok) onToast("ساختار JSON صدور-یار کپی شد.");
                    }}
                    className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1 text-slate-100 hover:bg-slate-700"
                  >
                    <Copy className="h-3 w-3" />
                    کپی
                  </button>
                </div>
                <pre className="ltr-box max-h-44 overflow-auto text-[11px] leading-5 text-emerald-300">
                  {JSON.stringify(livePayload, null, 2)}
                </pre>
              </div>
            );
          })()}
        </div>
      </div>
    </div>
  );
}

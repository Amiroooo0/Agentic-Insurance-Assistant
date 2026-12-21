import { Calculator, CalendarClock } from "lucide-react";
import { useMemo, useState } from "react";
import { calcInstallmentClient, calcPenaltyClient, DAILY_RATES_1405 } from "../lib/browserEngine";
import { formatTomanFa, toFaDigits } from "../lib/persian";
import type { StudioBundle } from "../types";

export function TimeMachineTab({ bundle }: { bundle: StudioBundle }) {
  const snaps = bundle.time_machine.snapshots;
  const queries = bundle.time_machine.queries;
  const [dateIdx, setDateIdx] = useState(1); // Default today 1405/09/29
  const [selectedQ, setSelectedQ] = useState(queries[0]?.id ?? "tm_moto_98");

  // Interactive custom calculator state
  const [calcDom, setCalcDom] = useState<"car_thirdparty" | "motorcycle">("car_thirdparty");
  const [vClass, setVClass] = useState("pride_4_cyl");
  const [days, setDays] = useState(730);
  const [term, setTerm] = useState<"annual" | "short_term">("annual");
  const [parking, setParking] = useState(true);
  const [prem, setPrem] = useState(10_500_000);
  const [months, setMonths] = useState(6);

  const activeSnap = snaps[dateIdx] ?? snaps[0];
  const resp = activeSnap?.results?.[selectedQ];

  const liveCalc = useMemo(
    () =>
      calcPenaltyClient({
        domain: calcDom,
        vehicleClass: vClass,
        daysUninsured: days,
        referenceJalali: activeSnap?.jalali ?? "1405/09/29",
        policyTerm: term,
        wasInParking: parking,
      }),
    [calcDom, vClass, days, activeSnap?.jalali, term, parking],
  );

  const instPlan = useMemo(() => calcInstallmentClient(prem, months, 0), [prem, months]);

  return (
    <div className="space-y-6">
      <div className="card-surface p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-base font-extrabold text-slate-900 dark:text-white">
              <CalendarClock className="h-5 w-5 text-brand-700 dark:text-blue-400" />
              سفر در زمان مقررات و انقضای کمپین (Policy Drift Time Machine)
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              اسلایدر را حرکت دهید و ببینید همان پرسش ثابت چگونه پس از پایان ۳۰ آذر ۱۴۰۵ به‌صورت زنده مبلغ جریمه، وضعیت بخشودگی، JSON-LD و حافظه تأییدشده را تغییر می‌دهد.
            </p>
          </div>
          <span
            className={`rounded-full border px-3.5 py-1.5 text-xs font-bold ${
              activeSnap?.amnesty_state === "active"
                ? "border-emerald-300 bg-emerald-50 text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-300"
                : "border-rose-300 bg-rose-50 text-rose-800 dark:border-rose-800 dark:bg-rose-950/60 dark:text-rose-300"
            }`}
          >
            {activeSnap?.amnesty_state === "active"
              ? `بخشودگی فعال (${toFaDigits(activeSnap.days_remaining)} روز مانده)`
              : activeSnap?.amnesty_state === "expired"
                ? "طرح بخشودگی منقضی‌شده است"
                : "وضعیت عادی مقررات"}
          </span>
        </div>

        {/* Date slider */}
        <div className="mt-6">
          <input
            type="range"
            min={0}
            max={Math.max(0, snaps.length - 1)}
            value={dateIdx}
            onChange={(e) => setDateIdx(Number(e.target.value))}
            className="h-2.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-brand-700 dark:bg-slate-700"
          />
          <div className="mt-3 grid grid-cols-2 gap-2 text-center text-[11px] sm:grid-cols-3 md:grid-cols-5">
            {snaps.map((s, i) => (
              <button
                key={s.jalali}
                type="button"
                onClick={() => setDateIdx(i)}
                className={`rounded-xl border px-2 py-2 transition ${
                  i === dateIdx
                    ? "border-brand-700 bg-brand-700 font-bold text-white"
                    : "border-slate-200 bg-slate-50 text-slate-600 hover:border-brand-400 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
                }`}
              >
                <div>{toFaDigits(s.jalali)}</div>
                <div className="mt-0.5 text-[10px] opacity-85">{s.label_fa}</div>
              </button>
            ))}
          </div>
        </div>

        {/* Query selector & Live result */}
        <div className="mt-5 flex flex-wrap gap-2">
          {queries.map((q) => (
            <button
              key={q.id}
              type="button"
              onClick={() => setSelectedQ(q.id)}
              className={`rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                selectedQ === q.id
                  ? "border-brand-700 bg-brand-50 text-brand-800 dark:bg-brand-900/40 dark:text-blue-200"
                  : "border-slate-200 bg-white text-slate-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
              }`}
            >
              {q.label_fa}
            </button>
          ))}
        </div>

        {resp && (
          <div className="mt-5 grid gap-4 md:grid-cols-3">
            <div className="card-muted p-4">
              <div className="text-[11px] text-slate-500">جریمه پایه (با سقف ۳۶۵ روز)</div>
              <div className="mt-1 text-xl font-extrabold text-slate-900 dark:text-white">
                {formatTomanFa(resp.tool_outputs.calc_delay_penalty?.base_penalty_toman ?? 0)}
              </div>
              <div className="mt-1 text-[11px] text-slate-500">{resp.tool_outputs.calc_delay_penalty?.formula_fa}</div>
            </div>
            <div className="card-muted p-4">
              <div className="text-[11px] text-slate-500">تخفیف بخشودگی در {toFaDigits(activeSnap.jalali)}</div>
              <div className="mt-1 text-xl font-extrabold text-emerald-700 dark:text-emerald-400">
                {formatTomanFa(resp.tool_outputs.calc_delay_penalty?.amnesty_discount_toman ?? 0)}
              </div>
              <div className="mt-1 text-[11px] text-slate-500">
                {resp.tool_outputs.calc_delay_penalty?.amnesty_eligible ? "۱۰۰٪ بخشودگی فعال" : "شامل بخشودگی نیست"}
              </div>
            </div>
            <div className="card-muted p-4">
              <div className="text-[11px] text-slate-500">مبلغ قابل پرداخت جریمه</div>
              <div
                className={`mt-1 text-xl font-extrabold ${
                  (resp.tool_outputs.calc_delay_penalty?.payable_penalty_toman ?? 0) === 0
                    ? "text-emerald-700 dark:text-emerald-400"
                    : "text-rose-700 dark:text-rose-400"
                }`}
              >
                {formatTomanFa(resp.tool_outputs.calc_delay_penalty?.payable_penalty_toman ?? 0)}
              </div>
              <div className="mt-1 text-[11px] text-slate-500">
                وضعیت حافظه تأییدشده: {activeSnap.amnesty_state === "expired" ? "ابطال خودکار (Expired)" : "معتبر"}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm leading-7 text-slate-800 md:col-span-3 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-200">
              {resp.answer_fa}
            </div>
          </div>
        )}
      </div>

      {/* Interactive Custom Calculator */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="card-surface p-5">
          <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
            <Calculator className="h-4 w-4 text-brand-700 dark:text-blue-400" />
            ماشین‌حساب قطعی جریمه دیرکرد (بدون توهم ریاضی LLM)
          </h3>
          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <label className="text-xs">
              نوع وسیله نقلیه
              <select
                value={calcDom}
                onChange={(e) => {
                  const d = e.target.value as "car_thirdparty" | "motorcycle";
                  setCalcDom(d);
                  setVClass(d === "motorcycle" ? "single_cyl" : "pride_4_cyl");
                }}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="car_thirdparty">خودروی سواری</option>
                <option value="motorcycle">موتورسیکلت</option>
              </select>
            </label>
            <label className="text-xs">
              گروه / تعداد سیلندر
              <select
                value={vClass}
                onChange={(e) => setVClass(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
              >
                {Object.entries(DAILY_RATES_1405[calcDom]).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v.label_fa}
                  </option>
                ))}
              </select>
            </label>
            <label className="text-xs">
              تعداد روز بدون بیمه ({toFaDigits(days)} روز)
              <input
                type="number"
                min={0}
                max={4000}
                value={days}
                onChange={(e) => setDays(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
              />
            </label>
            <label className="text-xs">
              نوع بیمه‌نامه انتخابی
              <select
                value={term}
                onChange={(e) => setTerm(e.target.value as "annual" | "short_term")}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="annual">یک‌ساله (مشمول بخشودگی)</option>
                <option value="short_term">کوتاه‌مدت (بدون بخشودگی)</option>
              </select>
            </label>
          </div>
          <label className="mt-3 flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
            <input type="checkbox" checked={parking} onChange={(e) => setParking(e.target.checked)} />
            خودرو/موتور در پارکینگ منزل یا خراب بوده است
          </label>
          <div className="mt-4 rounded-xl bg-slate-900 p-4 text-xs leading-6 text-slate-100 dark:bg-slate-950">
            <div className="font-mono text-[11px] text-emerald-300">{liveCalc.formula_fa}</div>
            <p className="mt-1.5">{liveCalc.summary_fa}</p>
          </div>
        </div>

        <div className="card-surface p-5">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">محاسبه‌گر اقساط بیمه (ابزار MCP)</h3>
          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <label className="text-xs">
              حق‌بیمه کل (تومان)
              <input
                type="number"
                step={500000}
                value={prem}
                onChange={(e) => setPrem(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
              />
            </label>
            <label className="text-xs">
              تعداد اقساط ({toFaDigits(months)} ماه)
              <select
                value={months}
                onChange={(e) => setMonths(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-800"
              >
                {[3, 4, 6, 9, 12].map((m) => (
                  <option key={m} value={m}>
                    {toFaDigits(m)} قسط ماهانه
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="mt-4 flex items-center justify-between rounded-xl bg-brand-50 p-3.5 dark:bg-slate-800">
            <span className="text-xs text-slate-700 dark:text-slate-200">مبلغ هر قسط ماهانه:</span>
            <strong className="text-base font-extrabold text-brand-700 dark:text-blue-400">
              {formatTomanFa(instPlan.monthly_amount_toman)}
            </strong>
          </div>
          <p className="mt-2 text-[11px] leading-5 text-slate-500">{instPlan.disclaimer_fa}</p>
        </div>
      </div>
    </div>
  );
}

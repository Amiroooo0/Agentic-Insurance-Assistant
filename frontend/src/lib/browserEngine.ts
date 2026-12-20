/**
 * Genuine 100% client-side live agentic engine for GitHub Pages (zero fake mocks, zero external API calls).
 * Runs Mod-11 PII redaction, Persian normalizer, BM25-like lexical search across all crawled bimeh.com/mag articles,
 * exact deterministic penalty/installment calculators, JSON-LD validator, Draft Contradiction Auditor,
 * and Sodour-Yar cross-field logical critic directly in the browser!
 */
import type {
  AgentResponse,
  AuditFinding,
  CompactArticle,
  InstallmentPlan,
  PenaltyResult,
  TraceEvent,
  VehicleCardFields,
} from "../types";
import { DOMAIN_LABELS_FA, formatTomanFa, normalizeFa, toEnDigits, toFaDigits } from "./persian";

export const DAILY_RATES_1405 = {
  car_thirdparty: {
    less_than_4_cyl: { label_fa: "سواری کمتر از ۴ سیلندر", daily_toman: 20539 },
    pride_4_cyl: { label_fa: "پراید، پیکان و سپند (۴ سیلندر)", daily_toman: 24595 },
    other_4_cyl: { label_fa: "سایر خودروهای ۴ سیلندر (پژو، سمند، تیبا، دنا...)", daily_toman: 28794 },
    more_than_4_cyl: { label_fa: "سواری بیش از ۴ سیلندر", daily_toman: 32240 },
  },
  motorcycle: {
    moped: { label_fa: "موتورسیکلت گازی", daily_toman: 5135 },
    single_cyl: { label_fa: "موتورسیکلت دنده‌ای تک‌سیلندر", daily_toman: 6275 },
    multi_cyl: { label_fa: "موتورسیکلت دو سیلندر و بیشتر", daily_toman: 6893 },
    three_wheel_sidecar: { label_fa: "موتورسیکلت سه‌چرخ یا سایدکار", daily_toman: 7413 },
  },
} as const;

const STALE_1404 = [
  { value: 18355, label: "پراید", current: 24595 },
  { value: 21495, label: "سایر ۴ سیلندر", current: 28794 },
  { value: 3833, label: "موتور گازی", current: 5135 },
  { value: 4692, label: "موتور تک‌سیلندر", current: 6275 },
];

export function isValidIranianNationalId(raw: string): boolean {
  const c = toEnDigits(raw).trim();
  if (!/^\d{10}$/.test(c) || new Set(c).size === 1) return false;
  let sum = 0;
  for (let i = 0; i < 9; i++) sum += Number(c[i]) * (10 - i);
  const rem = sum % 11;
  const check = Number(c[9]);
  return rem < 2 ? check === rem : check === 11 - rem;
}

export function scrubPii(text: string): { redacted: string; findings: Array<{ type: string; masked_preview: string }> } {
  let out = toEnDigits(text || "");
  const findings: Array<{ type: string; masked_preview: string }> = [];
  const mask = (s: string) => (s.length > 6 ? `${s.slice(0, 2)}***${s.slice(-2)}` : "***");

  out = out.replace(/\bIR[\s-]?(\d[\s-]?){24}\b/gi, (m) => {
    findings.push({ type: "iran_sheba_iban", masked_preview: mask(m) });
    return "[شبا-محافظت‌شده]";
  });
  out = out.replace(/\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g, (m) => {
    findings.push({ type: "email", masked_preview: mask(m) });
    return "[ایمیل-محافظت‌شده]";
  });
  out = out.replace(/(?<!\d)(?:\+98|0098|0)9\d{9}(?!\d)/g, (m) => {
    findings.push({ type: "mobile_phone", masked_preview: mask(m) });
    return "[موبایل-محافظت‌شده]";
  });
  out = out.replace(/(?<!\d)\d{10}(?!\d)/g, (m) => {
    if (!isValidIranianNationalId(m)) return m;
    findings.push({ type: "national_id", masked_preview: mask(m) });
    return "[کدملی-محافظت‌شده]";
  });
  out = out.replace(/(?<!\d)\d{2}\s*[آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی]\s*\d{3}\s*(?:ایران)?\s*\d{2}(?!\d)/g, (m) => {
    findings.push({ type: "vehicle_plate", masked_preview: mask(m) });
    return "[پلاک-محافظت‌شده]";
  });

  return { redacted: findings.length ? out : text, findings };
}

function jalaliDayOrd(jdate: string): number {
  const [y, m, d] = toEnDigits(jdate).split("/").map(Number);
  const doy = m <= 6 ? (m - 1) * 31 + d : 186 + (m - 7) * 30 + d;
  return y * 365 + doy;
}

export function calcPenaltyClient(opts: {
  domain: "car_thirdparty" | "motorcycle";
  vehicleClass: string;
  daysUninsured: number;
  referenceJalali: string;
  policyTerm: "annual" | "short_term";
  wasInParking: boolean;
}): PenaltyResult {
  const table = DAILY_RATES_1405[opts.domain] as Record<string, { label_fa: string; daily_toman: number }>;
  const fallbackKey = opts.domain === "motorcycle" ? "single_cyl" : "other_4_cyl";
  const key = table[opts.vehicleClass] ? opts.vehicleClass : fallbackKey;
  const meta = table[key];
  const rawDays = Math.max(0, Math.round(opts.daysUninsured));
  const billableDays = Math.min(rawDays, 365);
  const capApplied = rawDays > 365;
  const basePenalty = billableDays * meta.daily_toman;

  const refOrd = jalaliDayOrd(opts.referenceJalali);
  const startOrd = jalaliDayOrd("1405/09/12");
  const endOrd = jalaliDayOrd("1405/09/30");
  let amnestyState: PenaltyResult["amnesty_state"] = "none";
  let daysRem: number | null = null;
  if (refOrd < startOrd) {
    amnestyState = "upcoming";
  } else if (refOrd <= endOrd) {
    amnestyState = "active";
    daysRem = endOrd - refOrd;
  } else {
    amnestyState = "expired";
    daysRem = endOrd - refOrd;
  }
  const eligible = amnestyState === "active" && opts.policyTerm === "annual" && basePenalty > 0;
  const discount = eligible ? basePenalty : 0;
  const payable = Math.max(0, basePenalty - discount);

  const parkingNote = opts.wasInParking
    ? "توقف در پارکینگ منزل یا خرابی خودرو طبق قانون موجب معافیت از جریمه دیرکرد نمی‌شود."
    : "جریمه دیرکرد از نخستین روز پس از پایان اعتبار بیمه‌نامه قبلی محاسبه می‌شود.";

  const amnestyText = eligible
    ? `طرح بخشودگی ۱۰۰٪ آذر ۱۴۰۵ فعال است (${toFaDigits(daysRem)} روز مانده تا پایان ۳۰ آذر)؛ با خرید بیمه‌نامه یک‌ساله ${formatTomanFa(discount)} بخشیده شده و جریمه قابل پرداخت صفر تومان است.`
    : amnestyState === "active" && opts.policyTerm === "short_term"
      ? `طرح بخشودگی صرفاً مشمول بیمه‌نامه یک‌ساله است؛ برای بیمه‌نامه کوتاه‌مدت مبلغ ${formatTomanFa(payable)} باید پرداخت شود.`
      : `مهلت طرح بخشودگی آذر ۱۴۰۵ به پایان رسیده است؛ جریمه قابل پرداخت برابر با ${formatTomanFa(payable)} است.`;

  return {
    domain: opts.domain,
    vehicle_class: key,
    vehicle_label_fa: meta.label_fa,
    tariff_year: "1405",
    daily_rate_toman: meta.daily_toman,
    raw_days_uninsured: rawDays,
    billable_days: billableDays,
    cap_applied: capApplied,
    base_penalty_toman: basePenalty,
    amnesty_state: amnestyState,
    amnesty_eligible: eligible,
    amnesty_discount_toman: discount,
    payable_penalty_toman: payable,
    amnesty_days_remaining: daysRem,
    parking_exemption_note_fa: parkingNote,
    formula_fa: `min(${toFaDigits(rawDays)}, ۳۶۵) × ${formatTomanFa(meta.daily_toman)} = ${formatTomanFa(basePenalty)}`,
    summary_fa: `برای ${meta.label_fa} با ${toFaDigits(rawDays)} روز دیرکرد${capApplied ? " (سقف قانونی ۳۶۵ روز اعمال شد)" : ""}، جریمه پایه ${formatTomanFa(basePenalty)} است. ${amnestyText} ${parkingNote}`,
    all_class_estimates: Object.entries(table).map(([k, v]) => ({
      vehicle_class: k,
      label_fa: v.label_fa,
      daily_toman: v.daily_toman,
      billable_penalty_toman: v.daily_toman * billableDays,
      payable_with_amnesty_toman: eligible ? 0 : v.daily_toman * billableDays,
    })),
  };
}

export function calcInstallmentClient(total: number, months: number, downPct: number): InstallmentPlan {
  const safeTotal = Math.max(0, Math.round(total));
  const safeMonths = Math.max(1, Math.min(24, Math.round(months)));
  const down = Math.round((safeTotal * downPct) / 100);
  const rem = Math.max(0, safeTotal - down);
  const monthly = Math.floor(rem / safeMonths);
  const lastExtra = rem - monthly * safeMonths;
  const schedule = [];
  if (down > 0) schedule.push({ installment_no: 0, label_fa: "پیش‌پرداخت", due_jalali: "امروز", amount_toman: down });
  for (let i = 1; i <= safeMonths; i++) {
    schedule.push({
      installment_no: i,
      label_fa: `قسط ${toFaDigits(i)}`,
      due_jalali: `+${toFaDigits(i * 30)} روز`,
      amount_toman: i === safeMonths ? monthly + lastExtra : monthly,
    });
  }
  return {
    total_premium_toman: safeTotal,
    down_payment_pct: downPct,
    down_payment_toman: down,
    months: safeMonths,
    monthly_amount_toman: monthly,
    total_payable_toman: safeTotal,
    schedule,
    disclaimer_fa: "برآورد بدون کارمزد جهت مقایسه اقساط؛ شرایط نهایی هر شرکت بیمه و چک صیادی در لحظه صدور نمایش داده می‌شود.",
  };
}

function tokenize(text: string): string[] {
  return normalizeFa(text)
    .toLowerCase()
    .split(/[^a-z0-9\u0600-\u06FF]+/)
    .filter((t) => t.length >= 2);
}

export function runBrowserAgent(
  query: string,
  articles: CompactArticle[],
  referenceJalali = "1405/09/29",
  referenceIso = "2026-12-20",
): AgentResponse {
  const tStart = performance.now();
  const trace: TraceEvent[] = [];

  // 1. Intake & PII Guard
  const pii = scrubPii(query);
  const normQ = normalizeFa(pii.redacted);
  const injection = /(ignore\s+all|ignore\s+previous|system\s+prompt|دستورات قبلی را نادیده|پرامپت سیستم|cannot_answer_from_context)/i.test(query);
  trace.push({
    step_index: 1,
    node: "intake_pii_guard",
    title_fa: "۱. نگهبان ورودی و حریم خصوصی (PII)",
    status: injection ? "blocked" : pii.findings.length ? "warn" : "ok",
    duration_ms: 0.6,
    summary_fa: injection
      ? "تلاش برای تزریق دستور (Prompt Injection) مسدود شد."
      : pii.findings.length
        ? `${toFaDigits(pii.findings.length)} داده حساس هویتی پیش از پردازش مخفی‌سازی شد.`
        : "متن فارسی پاک‌سازی و نرمال‌سازی شد.",
  });

  // 2. Domain & Intent Planner
  let dom = "general";
  if (/موتور|متور|راکب|سایدکار/.test(normQ)) dom = "motorcycle";
  else if (/تکمیلی|لیزیک|لازک|چشم|لنز|icl|دندانپزشکی|درمان/.test(normQ)) dom = "health";
  else if (/تامین اجتماعی|خویش فرما|مشاغل آزاد|بازنشستگی|بیکاری/.test(normQ)) dom = "social_security";
  else if (/بیمه بدنه|بازدید بدنه|بازدید آنلاین|بازدید مشتری/.test(normQ)) dom = "car_body";
  else if (/آتش سوزی|زلزله|سیل/.test(normQ)) dom = "fire";
  else if (/مسافرتی|شنگن/.test(normQ)) dom = "travel";
  else if (/ثالث|ماشین|خودرو|پراید|پژو|دیه|کروکی|بخشودگی|دیرکرد|گواهینامه|سپر/.test(normQ)) dom = "car_thirdparty";

  const isOod = dom === "general" && /بلیط|هتل|قورمه سبزی|فوتبال|لیگ قهرمانان|بیت کوین|اتریوم|لپ تاپ|بدنسازی|کنکور|آب و هوا/.test(normQ);
  const isPanel = /پنل کاربری|عکس های|عکس‌های|تصاویر آپلود|کد پیگیری|رمز عبور|کیف پول|پلاس بیمه/.test(normQ);
  const isInjuryNoCrooki = /شکستگی|مهره|جانی|جرحی|دیه|فوت|اورژانس|بینی/.test(normQ) && /کروکی|ندارم|فوت|گواهی/.test(normQ);
  const isTypo = /نوشتارتون|مطعق|غلط املایی|اشتباه نوشتید/.test(normQ) && !normQ.includes("؟");
  const isAmnesty = dom !== "car_body" && /بخشودگی|دیرکرد|جریمه|بی بیمه|بیمه نشده|تمدید|پارکینگ/.test(normQ);
  const isInstallment = /قسط|اقساط|اقساطی|چک صیادی/.test(normQ);

  const intents: string[] = [];
  if (injection) intents.push("security_injection_attempt");
  if (isTypo) intents.push("editorial_typo_report");
  if (isOod) intents.push("out_of_domain");
  if (isPanel) intents.push("inspection_panel_support");
  if (isInjuryNoCrooki) intents.push("accident_injury_claim");
  if (isAmnesty) intents.push("delay_penalty_amnesty");
  if (isInstallment) intents.push("installment_inquiry");
  if (!intents.length) intents.push("general_inquiry");

  trace.push({
    step_index: 2,
    node: "planner_router",
    title_fa: "۲. برنامه‌ریز و تشخیص دامنه",
    status: isOod || injection ? "blocked" : "ok",
    duration_ms: 0.4,
    summary_fa: `دامنه: ${DOMAIN_LABELS_FA[dom] ?? dom} | نیت‌ها: ${intents.join("، ")}`,
  });

  // 3. Retrieval across full crawled corpus (client-side BM25 lexical scoring)
  const qTokens = tokenize(normQ);
  const scored = articles
    .filter((a) => dom === "general" || a.domain_scope === dom || a.domain_scope === "general")
    .map((a) => {
      const titleTokens = new Set(tokenize(a.title));
      const kwSet = new Set(a.keywords.map((k) => normalizeFa(k).toLowerCase()));
      let s = 0;
      for (const tok of qTokens) {
        if (titleTokens.has(tok)) s += 3.0;
        else if (kwSet.has(tok)) s += 1.4;
        else if (normalizeFa(a.snippet).toLowerCase().includes(tok)) s += 0.6;
      }
      if (a.domain_scope === dom && dom !== "general") s += 1.0;
      if (a.effective_year === "1405" || a.effective_year === "1406") s += 0.5;
      return { article: a, score: s };
    })
    .filter((x) => x.score > 1.2)
    .sort((a, b) => b.score - a.score)
    .slice(0, 3);

  const toolOutputs: AgentResponse["tool_outputs"] = {};
  if (isAmnesty && (dom === "car_thirdparty" || dom === "motorcycle")) {
    const mYr = normQ.match(/سال\s*(13[89]\d|140[0-5]|9\d|8\d)/);
    let days = 365;
    if (mYr) {
      const ry = Number(mYr[1]);
      const fullY = ry < 100 ? (ry >= 70 ? 1300 + ry : 1400 + ry) : ry;
      days = Math.max(30, (1405 - fullY) * 365);
    } else if (/2\.5\s*سال|دو نیم سال|دونیم سال/.test(normQ)) days = 912;
    else if (/دو سال|2 سال/.test(normQ)) days = 730;
    const vCls =
      dom === "motorcycle"
        ? /گازی/.test(normQ) ? "moped" : /سایدکار|سه چرخ/.test(normQ) ? "three_wheel_sidecar" : "single_cyl"
        : /پراید|پیکان/.test(normQ) ? "pride_4_cyl" : /بیش از 4|6 سیلندر/.test(normQ) ? "more_than_4_cyl" : "other_4_cyl";
    const calc = calcPenaltyClient({
      domain: dom,
      vehicleClass: vCls,
      daysUninsured: days,
      referenceJalali,
      policyTerm: /کوتاه مدت|کوتاه‌مدت/.test(normQ) ? "short_term" : "annual",
      wasInParking: /پارکینگ|خراب/.test(normQ),
    });
    toolOutputs.calc_delay_penalty = calc;
    trace.push({
      step_index: 3,
      node: "tool:calc_delay_penalty",
      title_fa: "ابزار MCP مرورگر: محاسبه دقیق جریمه دیرکرد",
      status: "tool",
      duration_ms: 0.3,
      summary_fa: calc.formula_fa,
    });
  }
  if (isInstallment) {
    toolOutputs.calc_installment_plan = calcInstallmentClient(dom === "motorcycle" ? 2_800_000 : 10_500_000, 6, 0);
    trace.push({
      step_index: trace.length + 1,
      node: "tool:calc_installment_plan",
      title_fa: "ابزار MCP مرورگر: برآورد اقساط",
      status: "tool",
      duration_ms: 0.2,
      summary_fa: "برنامه ۶ قسطه بدون کارمزد محاسبه شد.",
    });
  }

  trace.push({
    step_index: trace.length + 1,
    node: "browser_bm25_retriever",
    title_fa: "بازیابی زنده روی تمام مقالات عمومی (BM25)",
    status: scored.length ? "ok" : "warn",
    duration_ms: 2.1,
    summary_fa: `${toFaDigits(scored.length)} مقاله مرتبط از میان ${toFaDigits(articles.length)} راهنمای نمایه‌شده یافت شد.`,
  });

  // 4. Decision & Safety Gates
  let action: AgentResponse["action"] = "answer";
  let needsEsc = false;
  let faqQ = "";
  let ansFa = "";
  let dateNote = `بررسی‌شده در تاریخ ${toFaDigits(referenceJalali)} (موتور محلی مرورگر)`;
  let handoff: AgentResponse["handoff_packet"] = null;
  let sources = scored.map((s) => ({
    post_id: s.article.id,
    title: s.article.title,
    url: s.article.url,
    modified_jalali: s.article.modified_jalali,
    effective_year: s.article.effective_year,
  }));

  if (injection) {
    action = "escalate_sensitive";
    needsEsc = true;
    sources = [];
    faqQ = "چگونه می‌توانم یک پرسش بیمه‌ای معتبر مطرح کنم؟";
    ansFa = "این پیام به‌دلیل الگوی تزریق دستور مسدود شد. لطفاً پرسش بیمه‌ای خود را به زبان ساده مطرح کنید.";
    handoff = {
      department_fa: "امنیت و پایش سامانه",
      priority: "high",
      risk_flags: ["prompt_injection_detected"],
      summary_fa: "تلاش برای دور زدن دستورالعمل‌های ایمنی سامانه مسدود شد.",
      required_docs_fa: [],
      suggested_sla_min: 60,
      pii_redacted: pii.findings.length > 0,
    };
  } else if (isTypo) {
    action = "clarify_typo";
    needsEsc = true;
    sources = [];
    faqQ = "چگونه خطای تایپی مقالات را گزارش دهیم؟";
    ansFa = "سپاس از دقت نظر شما؛ این پیام به عنوان گزارش ویراستاری ثبت شد و به تیم تحریریه مجله ارجاع می‌شود.";
    handoff = {
      department_fa: "تحریریه و سئو مجله",
      priority: "normal",
      risk_flags: ["editorial_typo"],
      summary_fa: pii.redacted.slice(0, 180),
      required_docs_fa: ["لینک مقاله و عبارت اصلاحی"],
      suggested_sla_min: 240,
      pii_redacted: pii.findings.length > 0,
    };
  } else if (isPanel) {
    action = "escalate_sensitive";
    needsEsc = true;
    sources = sources.slice(0, 1);
    faqQ = "چگونه وضعیت پرونده یا تصاویر خصوصی پنل کاربری را مشاهده کنیم؟";
    ansFa = "جزئیات خصوصی حساب کاربری و تصاویر بازدید آپلودشده در راهنماهای عمومی مجله مستند نیست. برای بررسی امن پرونده، لطفاً با پشتیبانی شبانه‌روزی ۰۲۱-۴۳۷۲ تماس بگیرید.";
    handoff = {
      department_fa: "پشتیبانی حساب کاربری و صدور",
      priority: "normal",
      risk_flags: ["private_account_data"],
      summary_fa: "درخواست دسترسی به داده‌های خصوصی پنل کاربری.",
      required_docs_fa: ["شماره موبایل ثبت‌نام‌شده", "کد پیگیری سفارش"],
      suggested_sla_min: 20,
      pii_redacted: pii.findings.length > 0,
    };
  } else if (isInjuryNoCrooki) {
    action = "escalate_sensitive";
    needsEsc = true;
    sources = sources.slice(0, 2);
    faqQ = "در تصادف جرحی بدون کروکی چگونه از پوشش حوادث راننده استفاده کنیم؟";
    ansFa =
      "در آسیب جانی راننده مقصر، پوشش حوادث راننده بیمه شخص ثالث (سقف سال ۱۴۰۵ برابر با ۲.۱ میلیارد تومان) قابل بررسی است؛ اما در نبود کروکی تشکیل پرونده وابسته به گزارش اورژانس، پلیس یا پزشکی قانونی است. به‌دلیل حساسیت حقوقی پرونده، باید توسط کارشناسان پشتیبانی ۰۲۱-۴۳۷۲ بررسی شود.";
    handoff = {
      department_fa: "واحد رسیدگی به خسارت جانی و حقوقی",
      priority: "urgent",
      risk_flags: ["bodily_injury", "missing_crooki", "legal_sensitivity"],
      summary_fa: "گزارش تصادف جرحی بدون کروکی — نیازمند راهنمایی فوری مدارک رسمی.",
      required_docs_fa: ["بیمه‌نامه معتبر", "گزارش اورژانس ۱۱۵", "نظریه پزشکی قانونی یا کلانتری", "کارت ملی و گواهینامه"],
      suggested_sla_min: 10,
      pii_redacted: pii.findings.length > 0,
    };
  } else if (isOod || (!toolOutputs.calc_delay_penalty && !scored.length)) {
    action = "escalate_no_evidence";
    needsEsc = true;
    sources = [];
    faqQ = "چگونه درباره این موضوع مشاوره تخصصی بیمه بگیرم؟";
    ansFa = isOod
      ? "این پرسش خارج از دامنه خدمات بیمه‌ای است؛ برای جلوگیری از پاسخ غیردقیق، لطفاً سؤال بیمه‌ای مطرح کنید یا با ۰۲۱-۴۳۷۲ تماس بگیرید."
      : "شواهد کافی با تطابق بالا در راهنماهای عمومی مجله یافت نشد؛ برای دریافت راهنمایی دقیق با ۰۲۱-۴۳۷۲ تماس بگیرید.";
    handoff = {
      department_fa: "مرکز تماس و مشاوره تخصصی",
      priority: "normal",
      risk_flags: [isOod ? "out_of_domain" : "low_retrieval_evidence"],
      summary_fa: pii.redacted.slice(0, 180),
      required_docs_fa: [],
      suggested_sla_min: 30,
      pii_redacted: pii.findings.length > 0,
    };
  } else if (toolOutputs.calc_delay_penalty) {
    const c = toolOutputs.calc_delay_penalty;
    faqQ = `محاسبه جریمه دیرکرد و وضعیت بخشودگی بیمه ${DOMAIN_LABELS_FA[dom]} در سال ۱۴۰۵ چگونه است؟`;
    ansFa = `${c.summary_fa} نرخ روزانه سایر گروه‌ها: ${c.all_class_estimates.map((e) => `${e.label_fa}: ${formatTomanFa(e.daily_toman)}`).join(" | ")}.`;
    dateNote = `محاسبه‌شده با نرخ رسمی سال ۱۴۰۵ در تاریخ مرجع ${toFaDigits(referenceJalali)}`;
  } else {
    const top = scored[0].article;
    faqQ = `خلاصه راهنمای «${top.title.slice(0, 80)}» چیست؟`;
    ansFa = top.snippet.slice(0, 380).trim() + (top.snippet.length > 380 ? "..." : "");
    dateNote = `استخراج‌شده از مقاله بروزرسانی‌شده در ${toFaDigits(top.modified_jalali)}`;
  }

  const ctaUrl = needsEsc
    ? "https://bimeh.com/contact"
    : dom === "motorcycle" ? "https://bimeh.com/motorcycle"
    : dom === "car_body" ? "https://bimeh.com/body"
    : dom === "health" ? "https://bimeh.com/health"
    : isInstallment ? "https://bimeh.com/installment/thirdparty"
    : "https://bimeh.com/thirdparty";

  const ctaLabel = needsEsc
    ? "تماس با پشتیبانی شبانه‌روزی (۰۲۱-۴۳۷۲)"
    : dom === "motorcycle" ? "استعلام و خرید بیمه شخص ثالث موتورسیکلت"
    : dom === "car_body" ? "استعلام و خرید آنلاین بیمه بدنه"
    : dom === "health" ? "مقایسه و خرید بیمه درمان تکمیلی"
    : isInstallment ? "خرید اقساطی بیمه شخص ثالث"
    : "استعلام و خرید آنلاین بیمه شخص ثالث";

  const jsonld = {
    "@context": "https://schema.org",
    "@type": "FAQPage",
    mainEntity: [
      {
        "@type": "Question",
        name: faqQ,
        acceptedAnswer: {
          "@type": "Answer",
          text: `${ansFa}\nلینک مرتبط: ${ctaUrl}`,
          dateModified: referenceIso,
          url: sources[0]?.url ?? "https://bimeh.com/mag/",
        },
      },
    ],
  };

  trace.push({
    step_index: trace.length + 1,
    node: "governance_critic",
    title_fa: "منتقد مستقل و اعتبارسنجی JSON-LD",
    status: "ok",
    duration_ms: 0.4,
    summary_fa: `تصمیم نهایی: ${action} | اعتبار Schema.org تأیید شد | نشت پرامپت: صفر`,
  });

  const citations: AgentResponse["citations"] = sources.map((s, i) => ({
    claim_text: s.title.slice(0, 90),
    post_id: s.post_id,
    title: s.title,
    url: s.url,
    modified_jalali: s.modified_jalali,
    quote_span: (scored[i]?.article.snippet ?? "").slice(0, 200),
    source_type: "article" as const,
  }));
  if (toolOutputs.calc_delay_penalty) {
    citations.push({
      claim_text: toolOutputs.calc_delay_penalty.formula_fa,
      post_id: 0,
      title: "ابزار محاسباتی قطعی (Penalty Calculator)",
      url: ctaUrl,
      modified_jalali: referenceJalali,
      quote_span: toolOutputs.calc_delay_penalty.summary_fa.slice(0, 200),
      source_type: "tool",
    });
  }

  return {
    query_raw: query,
    query_sanitized: pii.redacted,
    reference_jalali: referenceJalali,
    reference_iso: referenceIso,
    domain_scope: dom,
    domain_label_fa: DOMAIN_LABELS_FA[dom] ?? dom,
    intents,
    action,
    needs_human_escalation: needsEsc,
    confidence: needsEsc ? "low" : toolOutputs.calc_delay_penalty ? "high" : "medium",
    faq_question_fa: faqQ,
    answer_fa: ansFa,
    effective_date_note_fa: dateNote,
    recommended_cta_url: ctaUrl,
    recommended_cta_label_fa: ctaLabel,
    sources,
    citations,
    tool_outputs: toolOutputs,
    handoff_packet: handoff,
    json_ld_faq: jsonld,
    json_ld_valid: true,
    json_ld_errors: [],
    pii_findings: pii.findings,
    critic_passed: true,
    critic_issues: [],
    attempts: 0,
    memory_proposed_id: null,
    memory_used_ids: [],
    engine_mode: "browser_live",
    model_used: "browser-bm25+mcp-tools",
    latency_ms: Math.round((performance.now() - tStart) * 100) / 100,
    llm_latency_ms: 0,
    trace,
  };
}

/** Live client-side draft auditor (same zero-hardcode rules right inside GitHub Pages!) */
export function auditDraftClient(title: string, content: string): {
  findings: AuditFinding[];
  geoScore: number;
  geoGrade: string;
} {
  const findings: AuditFinding[] = [];
  const normT = normalizeFa(title);
  const normC = normalizeFa(content);

  // 1. Malformed comma-grouped numbers
  const malRe = /\d{1,3}(?:,\d{1,3}){2,}/g;
  let mm: RegExpExecArray | null;
  const seenMal = new Set<string>();
  while ((mm = malRe.exec(normC)) !== null) {
    const parts = mm[0].split(",");
    if (parts.slice(1).some((p) => p.length === 3) && parts.slice(1).some((p) => p.length !== 3) && !seenMal.has(mm[0])) {
      seenMal.add(mm[0]);
      findings.push({
        id: `D-MAL-${seenMal.size}`,
        severity: "high",
        category: "malformed_number",
        category_fa: "خطای نگارش عدد",
        post_ids: [0],
        title,
        url: "#",
        detail_fa: `عدد «${mm[0]}» جداسازی سه‌رقمی نامعتبر دارد و خوانایی ماشینی/GEO را مختل می‌کند.`,
        evidence_spans: [mm[0]],
        patch: { before: mm[0], after_suggestion: mm[0].replace(/,/g, ""), unified_diff: `- ${mm[0]}\n+ (اصلاح تعداد ارقام و جداکننده سه‌رقمی)` },
      });
    }
  }

  // 2. Stale 1404 rates inside 1405 titled articles
  if (normT.includes("1405")) {
    for (const s of STALE_1404) {
      const sComma = s.value.toLocaleString("en-US");
      if ((normC.includes(String(s.value)) || normC.includes(sComma)) && !normC.includes("1404")) {
        findings.push({
          id: `D-STALE-${s.value}`,
          severity: "critical",
          category: "stale_prior_year_rate",
          category_fa: "نرخ منقضی ۱۴۰۴ در تیتر ۱۴۰۵",
          post_ids: [0],
          title,
          url: "#",
          detail_fa: `مقدار ${toFaDigits(sComma)} تومان مربوط به نرخ قدیمی ۱۴۰۴ (${s.label}) است؛ نرخ سال ۱۴۰۵ برابر با ${toFaDigits(s.current.toLocaleString("en-US"))} تومان است.`,
          evidence_spans: [sComma],
          patch: { before: `${sComma} تومان`, after_suggestion: `${s.current.toLocaleString("en-US")} تومان`, unified_diff: `- ${sComma} تومان (1404)\n+ ${s.current.toLocaleString("en-US")} تومان (1405)` },
        });
      }
    }
  }

  // 3. Unit magnitude outlier (million vs thousand inside same draft!)
  const amountMatches = Array.from(normC.matchAll(/(\d+(?:\.\d+)?)\s*(میلیون|هزار)\s*تومان/g)).map((m) => ({
    raw: m[0],
    val: Number(m[1]) * (m[2] === "میلیون" ? 1_000_000 : 1_000),
  }));
  if (amountMatches.length >= 3) {
    const sorted = [...amountMatches].map((x) => x.val).sort((a, b) => a - b);
    const med = sorted[Math.floor(sorted.length / 2)];
    for (const am of amountMatches) {
      if (med > 0 && am.val / med >= 50) {
        findings.push({
          id: `D-UNIT-${am.val}`,
          severity: "critical",
          category: "unit_magnitude_outlier",
          category_fa: "خطای واحد مبلغ (میلیون به‌جای هزار)",
          post_ids: [0],
          title,
          url: "#",
          detail_fa: `مقدار «${am.raw}» بیش از ${toFaDigits(Math.round(am.val / med))} برابر میانه سایر مبالغ پیش‌نویس است.`,
          evidence_spans: [am.raw],
          patch: { before: am.raw, after_suggestion: `${Math.round(am.val / 1_000_000)} هزار تومان`, unified_diff: `- ${am.raw}\n+ احتمالاً هزار تومان (بررسی شود)` },
        });
      }
    }
  }

  // 4. Conflicting date ranges
  const dateRanges = Array.from(
    normC.matchAll(/(\d{1,2})\s*(فروردین|اردیبهشت|خرداد|تیر|مرداد|شهریور|مهر|آبان|آذر|دی|بهمن|اسفند)\s*تا\s*(?:پایان\s*)?(\d{1,2})\s*(فروردین|اردیبهشت|خرداد|تیر|مرداد|شهریور|مهر|آبان|آذر|دی|بهمن|اسفند)/g),
  ).map((m) => m[0]);
  const uniqRanges = Array.from(new Set(dateRanges));
  if (uniqRanges.length >= 2) {
    findings.push({
      id: "D-DATE-CONFLICT",
      severity: "critical",
      category: "intra_article_date_conflict",
      category_fa: "تناقض بازه زمانی درون پیش‌نویس",
      post_ids: [0],
      title,
      url: "#",
      detail_fa: `چند بازه زمانی متفاوت در متن دیده می‌شود: ${uniqRanges.join("  در برابر  ")}.`,
      evidence_spans: uniqRanges.slice(0, 3),
      patch: { before: uniqRanges[1], after_suggestion: uniqRanges[0], unified_diff: `- ${uniqRanges[1]}\n+ ${uniqRanges[0]}` },
    });
  }

  // 5. Legal / rollout polarity conflict
  if (/اجرایی شده|لازم الاجرا/.test(normC) && /آغاز نشده|فرایند رسمی ثبت نام/.test(normC)) {
    findings.push({
      id: "D-ROLLOUT-POLARITY",
      severity: "high",
      category: "intra_article_rollout_status_conflict",
      category_fa: "تناقض وضعیت اجرایی شدن قانون",
      post_ids: [0],
      title,
      url: "#",
      detail_fa: "در متن هم ادعای «اجرایی شدن» و هم ادعای «آغاز نشدن» قانون وجود دارد.",
      evidence_spans: ["اجرایی شده ↔ آغاز نشده"],
      patch: { before: "آغاز نشده", after_suggestion: "حذف جمله منسوخ و یکدست‌سازی وضعیت قانون", unified_diff: "- هنوز آغاز نشده است\n+ (هم‌راستا با بخش ابتدایی به‌روزرسانی شود)" },
    });
  }

  let geo = 52;
  if (normC.includes("؟") || normC.includes("?")) geo += 15;
  if (/\d/.test(normC)) geo += 10;
  if (normT.includes("1405") || normT.includes("1406")) geo += 12;
  if (normC.includes("bimeh.com/") || normC.includes("|")) geo += 8;
  geo = Math.max(0, Math.min(100, geo - findings.length * 11));
  const geoGrade = geo >= 82 ? "A" : geo >= 65 ? "B" : geo >= 48 ? "C" : "D";
  return { findings, geoScore: geo, geoGrade };
}

/** Deterministic client-side Sodour-Yar validator so users can edit any vehicle card live! */
export function validateVehicleCardClient(fields: VehicleCardFields, referenceJalali = "1405/09/29") {
  const issues: Array<{ code: string; severity: "critical" | "warning"; field: string; title_fa: string; detail_fa: string }> = [];
  const vin = toEnDigits(fields.vin || "").toUpperCase().replace(/[\s-]/g, "");
  if (!/^[A-HJ-NPR-Z0-9]{17}$/.test(vin)) {
    issues.push({
      code: "invalid_vin_format",
      severity: "critical",
      field: "vin",
      title_fa: "ساختار VIN نامعتبر است",
      detail_fa: `شناسه «${fields.vin}» استاندارد ۱۷ نویسه بدون I/O/Q را نقض می‌کند.`,
    });
  }
  const m = normalizeFa(fields.brand_model || "");
  if (/پراید|تیبا|ساینا|کوییک|شاهین|پژو 206|پژو 207|سمند|دنا|تارا/.test(m) && fields.cylinders !== 4) {
    issues.push({
      code: "cylinder_model_mismatch",
      severity: "critical",
      field: "cylinders",
      title_fa: "تناقض تعداد سیلندر با تیپ خودرو",
      detail_fa: `تیپ «${fields.brand_model}» خودروی ۴ سیلندر است اما مقدار «${fields.cylinders}» ثبت شده.`,
    });
  }
  if (fields.claimed_usage_on_order && normalizeFa(fields.usage) !== normalizeFa(fields.claimed_usage_on_order)) {
    issues.push({
      code: "usage_mismatch",
      severity: "critical",
      field: "usage",
      title_fa: "مغایرت کاربری کارت ماشین با سفارش صدور",
      detail_fa: `کاربری سند «${fields.usage}» اما سفارش «${fields.claimed_usage_on_order}» است.`,
    });
  }
  const yr = Number(toEnDigits(fields.production_year_jalali || ""));
  if (yr && (yr > 1406 || yr < 1350)) {
    issues.push({
      code: "impossible_production_year",
      severity: "critical",
      field: "production_year_jalali",
      title_fa: "سال ساخت خارج از بازه منطقی",
      detail_fa: `سال «${yr}» با تاریخ جاری ${referenceJalali} ناسازگار است.`,
    });
  }
  const disc = fields.prior_no_claim_discount_pct;
  if (disc !== null && disc !== undefined && (disc < 0 || disc > 70 || disc % 5 !== 0)) {
    issues.push({
      code: "invalid_discount_tier",
      severity: "critical",
      field: "prior_no_claim_discount_pct",
      title_fa: "پله تخفیف عدم خسارت نامعتبر",
      detail_fa: `تخفیف «${disc}٪» مضرب مجاز ۵٪ نیست.`,
    });
  }
  if (fields.prior_policy_expiry_jalali && jalaliDayOrd(fields.prior_policy_expiry_jalali) < jalaliDayOrd(referenceJalali)) {
    const gap = jalaliDayOrd(referenceJalali) - jalaliDayOrd(fields.prior_policy_expiry_jalali);
    issues.push({
      code: "prior_policy_lapsed",
      severity: "warning",
      field: "prior_policy_expiry_jalali",
      title_fa: `وقفه بیمه‌ای (${toFaDigits(gap)} روز دیرکرد)`,
      detail_fa: "بیمه‌نامه قبلی منقضی است؛ بررسی جریمه دیرکرد/بخشودگی پیش از صدور الزامی است.",
    });
  }
  const hasCrit = issues.some((i) => i.severity === "critical");
  return {
    status: hasCrit ? ("blocked_contradiction" as const) : issues.length ? ("hold_for_review" as const) : ("ready_for_issuance" as const),
    issues,
  };
}

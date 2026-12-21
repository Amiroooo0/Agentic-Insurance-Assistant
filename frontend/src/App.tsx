import {
  BarChart3,
  CalendarClock,
  FileSearch,
  Inbox,
  LayoutDashboard,
  Moon,
  PlugZap,
  ScanLine,
  Server,
  Sparkles,
  Sun,
} from "lucide-react";
import { useEffect, useState } from "react";
import { AuditorTab } from "./components/AuditorTab";
import { BenchmarksTab } from "./components/BenchmarksTab";
import { InboxTab } from "./components/InboxTab";
import { OverviewTab } from "./components/OverviewTab";
import { PlaygroundTab } from "./components/PlaygroundTab";
import { SidecarTab } from "./components/SidecarTab";
import { SodourYarTab } from "./components/SodourYarTab";
import { TimeMachineTab } from "./components/TimeMachineTab";
import { toFaDigits } from "./lib/persian";
import type { LocalModelOption, RoleLens, StudioBundle } from "./types";

const NAV_ITEMS = [
  { id: "overview", label: "داشبورد اجرایی", icon: LayoutDashboard },
  { id: "playground", label: "پرسش از مقالات (GPU)", icon: Sparkles },
  { id: "sodouryar", label: "صدور-یار (آپلود کارت)", icon: ScanLine },
  { id: "timemachine", label: "سفر در زمان مقررات", icon: CalendarClock },
  { id: "auditor", label: "ممیزی خودکار و GEO", icon: FileSearch },
  { id: "inbox", label: "کارتابل عملیات و HITL", icon: Inbox },
  { id: "benchmarks", label: "بنچمارک و تیم قرمز", icon: BarChart3 },
  { id: "sidecar", label: "Sidecar و ROI", icon: Server },
] as const;

const ROLES: Array<{ id: RoleLens; label: string }> = [
  { id: "overview", label: "نمای جامع" },
  { id: "ceo", label: "مدیرعامل / مالی" },
  { id: "cto", label: "CTO / مهندسی" },
  { id: "seo", label: "سئو و GEO" },
  { id: "ops", label: "عملیات / QC" },
];

export default function App() {
  const [bundle, setBundle] = useState<StudioBundle | null>(null);
  const [err, setErr] = useState("");
  const [tab, setTab] = useState<string>("overview");
  const [role, setRole] = useState<RoleLens>("overview");
  const [dark, setDark] = useState(false);
  const [toast, setToast] = useState("");

  // Shared live local Ollama / Cloudflare Tunnel GPU sidecar connection
  const [showConnect, setShowConnect] = useState(false);
  const [sidecarUrl, setSidecarUrl] = useState(() => {
    try {
      return sessionStorage.getItem("nhb_sidecar_url") || "http://127.0.0.1:8000";
    } catch {
      return "http://127.0.0.1:8000";
    }
  });
  const [demoKey, setDemoKey] = useState(() => {
    try {
      return sessionStorage.getItem("nhb_demo_key") || "";
    } catch {
      return "";
    }
  });
  const [backendReachable, setBackendReachable] = useState(false);
  const [sidecarConnected, setSidecarConnected] = useState(false);
  const [visionAvailable, setVisionAvailable] = useState(false);
  const [visionModel, setVisionModel] = useState("qwen2.5vl:7b");
  const [gpuLabel, setGpuLabel] = useState("");
  const [sidecarInfo, setSidecarInfo] = useState("");
  const [probing, setProbing] = useState(false);
  const [authNeeded, setAuthNeeded] = useState(false);
  const [availableModels, setAvailableModels] = useState<LocalModelOption[]>([]);
  const [selectedModel, setSelectedModel] = useState(() => {
    try {
      return sessionStorage.getItem("nhb_selected_model") || "qwen3.5-9b";
    } catch {
      return "qwen3.5-9b";
    }
  });

  function chooseModel(modelId: string) {
    setSelectedModel(modelId);
    try {
      sessionStorage.setItem("nhb_selected_model", modelId);
    } catch {
      // ignore restricted storage
    }
    notify(`مدل فعال برای پردازش بعدی: ${modelId}`);
  }

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  useEffect(() => {
    fetch("./data/studio_bundle.json")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data: StudioBundle) => setBundle(data))
      .catch((e) => setErr(String(e)));
  }, []);

  function isAllowedApiUrl(raw: string): boolean {
    try {
      const u = new URL(raw);
      if (u.protocol === "https:") return true;
      return u.protocol === "http:" && (u.hostname === "127.0.0.1" || u.hostname === "localhost");
    } catch {
      return false;
    }
  }

  function saveDemoKey(val: string) {
    setDemoKey(val);
    try {
      if (val) sessionStorage.setItem("nhb_demo_key", val);
      else sessionStorage.removeItem("nhb_demo_key");
    } catch {
      // ignore storage errors on restricted mobile browsers
    }
  }

  function saveSidecarUrl(val: string) {
    setSidecarUrl(val);
    try {
      if (val) sessionStorage.setItem("nhb_sidecar_url", val);
      else sessionStorage.removeItem("nhb_sidecar_url");
    } catch {
      // ignore
    }
  }

  async function probeSidecar(urlInput: string, keyInput: string, silent: boolean) {
    const clean = urlInput.trim().replace(/\/$/, "");
    if (!isAllowedApiUrl(clean)) {
      if (!silent) {
        setSidecarInfo("آدرس باید HTTPS یا localhost / 127.0.0.1 باشد.");
        notify("آدرس سرور معتبر نیست (فقط HTTPS یا localhost مجاز است).");
      }
      return;
    }
    setProbing(true);
    if (!silent) {
      setSidecarInfo("در حال بررسی اتصال به سرور GPU (در تونل عمومی ممکن است ۱۰ تا ۲۰ ثانیه طول بکشد)...");
    }
    try {
      const headers: Record<string, string> = {};
      if (keyInput.trim()) headers["X-Demo-Key"] = keyInput.trim();
      const r = await fetch(`${clean}/api/v1/health`, {
        headers,
        signal: AbortSignal.timeout(25000),
      });
      if (!r.ok) {
        if (r.status === 530) {
          throw new Error("TUNNEL_530");
        }
        if (r.status === 502 || r.status === 504) {
          throw new Error(`TUNNEL_${r.status}`);
        }
        throw new Error(`HTTP_${r.status}`);
      }
      const j = await r.json();
      const q = j.gpu_queue ?? { active: 0, waiting: 0 };
      const needKey = Boolean(j.auth_required);
      const validKey = j.key_valid !== false;
      setAuthNeeded(needKey);
      setBackendReachable(true);
      if (j.gpu_label) setGpuLabel(String(j.gpu_label));
      if (j.vision_model) setVisionModel(String(j.vision_model));
      setVisionAvailable(Boolean(j.vision_available));

      if (needKey && !validKey) {
        setSidecarConnected(false);
        setVisionAvailable(false);
        setShowConnect(true);
        setSidecarInfo("سرور در دسترس است اما برای اجرای GPU زنده باید کد دسترسی (Passcode) صحیح وارد شود.");
        if (!silent) notify("کد دسترسی سرور GPU نامعتبر یا وارد نشده است.");
        return;
      }

      saveSidecarUrl(clean);
      setSidecarConnected(Boolean(j.ollama_connected));
      const serverModels: LocalModelOption[] = Array.isArray(j.available_models) ? j.available_models : [];
      if (serverModels.length > 0) {
        setAvailableModels(serverModels);
        if (!serverModels.some((m) => m.id === selectedModel)) {
          const def = serverModels.find((m) => m.id === j.default_model)?.id ?? serverModels[0].id;
          setSelectedModel(def);
          try {
            sessionStorage.setItem("nhb_selected_model", def);
          } catch {
            // ignore
          }
        }
      }
      const modeLbl = j.public_tunnel ? "تونل HTTPS عمومی" : "لوکال";
      const qLbl = `صف: ${toFaDigits(q.active)} فعال / ${toFaDigits(q.waiting)} منتظر`;
      const vLbl = j.vision_available ? ` • صدور-یار: ${j.vision_model}` : " • بدون مدل بینایی";
      setSidecarInfo(
        j.ollama_connected
          ? `متصل (${modeLbl})${vLbl} • ${qLbl} • سقف: ${toFaDigits(j.rate_limit_per_min ?? 6)}/دقیقه`
          : `Sidecar متصل است اما Ollama خاموش است • موتور مرورگر فعال می‌ماند`,
      );
      if (!silent) {
        notify(
          j.ollama_connected
            ? j.vision_available
              ? "اتصال زنده به GPU برقرار شد (مشاور مقالات + صدور-یار VLM آماده هستند)!"
              : "اتصال به GPU برقرار شد (مدل متنی آماده است؛ مدل بینایی نصب نیست)."
            : "Sidecar متصل شد اما سرویس Ollama پاسخ نداد.",
        );
      }
    } catch (e) {
      setBackendReachable(false);
      setSidecarConnected(false);
      setVisionAvailable(false);
      if (!silent) {
        const code = e instanceof Error ? e.message : "";
        const errName = e instanceof Error ? e.name : "";
        if (code === "TUNNEL_530") {
          setSidecarInfo("تونل Cloudflare متصل نیست (HTTP 530 / Error 1033)؛ اسکریپت را با --provider localhostrun اجرا کنید.");
          notify("تونل Cloudflare خطای 530/1033 داد — اتصال edge برقرار نشده است.");
        } else if (code.startsWith("TUNNEL_")) {
          const st = code.replace("TUNNEL_", "");
          setSidecarInfo(`تونل پاسخ داد اما سرور محلی در دسترس نبود (HTTP ${st}).`);
          notify(`سرور محلی پشت تونل پاسخ نداد (HTTP ${st}).`);
        } else if (errName === "TimeoutError" || errName === "AbortError") {
          setSidecarInfo("زمان انتظار اتصال به پایان رسید (کندی شبکه/تونل)؛ موتور مرورگر فعال است.");
          notify("زمان اتصال به پایان رسید — دوباره تلاش کنید یا وضعیت تونل را بررسی کنید.");
        } else {
          setSidecarInfo("سرور GPU در دسترس نیست؛ موتور زنده مرورگر فعال است.");
          notify("سرور GPU پیدا نشد — همچنان می‌توانید آزادانه با موتور زنده مرورگر کار کنید.");
        }
      }
    } finally {
      setProbing(false);
    }
  }

  // Auto-connect from ?api=https://...(&key=...), runtime_config.json, or stored session URL
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const qApi = (params.get("api") || "").trim();
    const qKey = (params.get("key") || "").trim();
    const initialKey = qKey || demoKey;
    if (qKey) {
      saveDemoKey(qKey);
      params.delete("key");
      const nextSearch = params.toString();
      const nextUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ""}${window.location.hash}`;
      window.history.replaceState(null, "", nextUrl);
    }
    if (qApi && isAllowedApiUrl(qApi)) {
      saveSidecarUrl(qApi.replace(/\/$/, ""));
      void probeSidecar(qApi, initialKey, true);
      return;
    }
    fetch("./runtime_config.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((cfg: { public_api_url?: string } | null) => {
        const cfgUrl = (cfg?.public_api_url || "").trim();
        if (cfgUrl && isAllowedApiUrl(cfgUrl)) {
          saveSidecarUrl(cfgUrl.replace(/\/$/, ""));
          void probeSidecar(cfgUrl, initialKey, true);
        } else if (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost") {
          void probeSidecar(sidecarUrl, initialKey, true);
        }
      })
      .catch(() => {
        // Standalone GitHub Pages mode
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function notify(msg: string) {
    setToast(msg);
    window.setTimeout(() => setToast(""), 3500);
  }

  function handleDisconnected() {
    setBackendReachable(false);
    setSidecarConnected(false);
    setVisionAvailable(false);
    setSidecarInfo("ارتباط با سرور GPU قطع شد؛ موتور زنده مرورگر فعال است.");
  }

  if (err) {
    return (
      <div className="flex min-h-screen items-center justify-center p-6 text-center text-sm text-rose-700">
        خطا در بارگذاری بسته داده‌ها: {err}
      </div>
    );
  }
  if (!bundle) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-3 p-6 text-sm text-slate-600">
        <div className="h-8 w-8 animate-spin rounded-full border-2 border-brand-700 border-t-transparent" />
        در حال بارگذاری استودیوی بومی ایجنتیک و آزمایشگاه صدور-یار...
      </div>
    );
  }

  const shortGpu = gpuLabel ? gpuLabel.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "") : "";

  return (
    <div className="min-h-screen overflow-x-clip bg-slate-50 dark:bg-slate-950">
      {/* Top Executive Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200/90 bg-white/95 backdrop-blur dark:border-slate-800 dark:bg-slate-900/95">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3 lg:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-brand-900 text-sm font-extrabold text-white shadow-sm">
              NHB
            </div>
            <div>
              <h1 className="text-sm font-extrabold text-slate-900 sm:text-base dark:text-white">
                {bundle.meta.studio_name_fa}
              </h1>
              <p className="text-[11px] text-slate-500">
                آزمایشگاه هوش مصنوعی کاربردی نوآوران هوش بهشتی • نسخه {toFaDigits(bundle.meta.version)} • تاریخ مبنا:{" "}
                {toFaDigits(bundle.meta.generated_at_jalali)}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Role Lens Switcher */}
            <div className="hidden items-center gap-1 rounded-xl border border-slate-200 bg-slate-100 p-1 xl:flex dark:border-slate-700 dark:bg-slate-800">
              {ROLES.map((r) => (
                <button
                  key={r.id}
                  type="button"
                  onClick={() => {
                    setRole(r.id);
                    if (r.id === "seo") setTab("auditor");
                    else if (r.id === "ops") setTab("sodouryar");
                    else if (r.id === "cto") setTab("benchmarks");
                    else if (r.id === "ceo") setTab("sidecar");
                    else setTab("overview");
                  }}
                  className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                    role === r.id
                      ? "bg-white text-brand-700 shadow-sm dark:bg-slate-900 dark:text-blue-400"
                      : "text-slate-600 hover:text-slate-900 dark:text-slate-300"
                  }`}
                >
                  {r.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => setShowConnect(!showConnect)}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${
                sidecarConnected
                  ? "border-emerald-300 bg-emerald-50 text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300"
                  : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              }`}
            >
              {sidecarConnected ? (
                <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-500" />
              ) : (
                <PlugZap className="h-3.5 w-3.5" />
              )}
              {sidecarConnected ? (
                <span className="flex items-center gap-1.5">
                  GPU زنده{shortGpu ? ` • ${shortGpu}` : ""}
                  <bdi className="hidden rounded bg-emerald-200/70 px-1.5 py-0.5 font-mono text-[10px] sm:inline dark:bg-emerald-900">
                    {selectedModel}
                  </bdi>
                </span>
              ) : (
                "اتصال سرور GPU"
              )}
            </button>

            <button
              type="button"
              aria-label="تغییر تم"
              onClick={() => setDark(!dark)}
              className="rounded-xl border border-slate-300 bg-white p-2 text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {/* Optional Local Sidecar / Cloudflare Tunnel GPU Connect Drawer */}
        {showConnect && (
          <div className="border-t border-slate-200 bg-slate-50 px-4 py-3 dark:border-slate-800 dark:bg-slate-950">
            <div className="mx-auto flex max-w-[1440px] flex-wrap items-center gap-3 text-xs">
              <span className="font-semibold text-slate-700 dark:text-slate-200">
                آدرس سرور GPU (<bdi className="font-mono">localhost</bdi> یا تونل <bdi className="font-mono">Cloudflare HTTPS</bdi>):
              </span>
              <input
                value={sidecarUrl}
                onChange={(e) => setSidecarUrl(e.target.value)}
                placeholder="https://...trycloudflare.com یا http://127.0.0.1:8000"
                className="ltr-box w-64 rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900"
              />
              <input
                type="password"
                value={demoKey}
                onChange={(e) => saveDemoKey(e.target.value)}
                placeholder={authNeeded ? "کد دسترسی (الزامی)" : "کد دسترسی (اختیاری)"}
                className="ltr-box w-40 rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900"
              />
              <button
                type="button"
                disabled={probing}
                onClick={() => void probeSidecar(sidecarUrl, demoKey, false)}
                className="btn-primary py-1.5 text-xs"
              >
                {probing ? "در حال بررسی..." : "بررسی اتصال"}
              </button>
              {sidecarConnected && (
                <button
                  type="button"
                  onClick={() => {
                    handleDisconnected();
                    setSidecarInfo("قطع شد؛ موتور زنده مرورگر فعال است.");
                  }}
                  className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-200"
                >
                  قطع اتصال
                </button>
              )}
              {sidecarConnected && availableModels.length > 0 && (
                <label className="flex items-center gap-1.5 font-semibold text-slate-700 dark:text-slate-200">
                  مدل گفتگو:
                  <select
                    value={selectedModel}
                    onChange={(e) => chooseModel(e.target.value)}
                    className="ltr-box rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900"
                  >
                    {availableModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.id} {m.score_100 > 0 ? `(${m.score_100}/100 • ~${m.p50_sec}s)` : ""}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {sidecarInfo && <span className="text-slate-600 dark:text-slate-300">{sidecarInfo}</span>}
            </div>
          </div>
        )}
      </header>

      {/* Disclaimer Strip */}
      <div className="border-b border-slate-200/70 bg-brand-50/60 px-4 py-1.5 text-center text-[11px] text-brand-900 dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-300">
        {bundle.meta.disclaimer_fa}
      </div>

      {/* Main Layout */}
      <div className="mx-auto grid max-w-[1440px] gap-6 px-4 py-6 lg:grid-cols-12 lg:px-6">
        {/* Sidebar Navigation */}
        <aside className="min-w-0 lg:col-span-3 xl:col-span-2">
          <nav className="no-scrollbar flex max-w-full gap-2 overflow-x-auto pb-2 lg:sticky lg:top-24 lg:flex-col lg:overflow-visible lg:pb-0">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setTab(item.id)}
                  className={`flex shrink-0 items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-xs font-semibold transition lg:w-full ${
                    active
                      ? "bg-brand-700 text-white shadow-sm"
                      : "border border-slate-200/80 bg-white text-slate-700 hover:bg-slate-100 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </aside>

        {/* Active Workspace */}
        <main key={tab} className="panel-fade min-w-0 lg:col-span-9 xl:col-span-10">
          {tab === "overview" && <OverviewTab bundle={bundle} role={role} onNavigate={setTab} />}
          {tab === "playground" && (
            <PlaygroundTab
              bundle={bundle}
              sidecarUrl={sidecarUrl}
              sidecarConnected={sidecarConnected}
              gpuLabel={gpuLabel}
              demoKey={demoKey}
              availableModels={availableModels}
              selectedModel={selectedModel}
              onSelectModel={chooseModel}
              onOpenConnect={() => setShowConnect(true)}
              onDisconnected={handleDisconnected}
              onToast={notify}
            />
          )}
          {tab === "sodouryar" && (
            <SodourYarTab
              bundle={bundle}
              sidecarUrl={sidecarUrl}
              sidecarConnected={sidecarConnected}
              backendReachable={backendReachable}
              visionAvailable={visionAvailable}
              visionModel={visionModel}
              gpuLabel={gpuLabel}
              demoKey={demoKey}
              onOpenConnect={() => setShowConnect(true)}
              onDisconnected={handleDisconnected}
              onToast={notify}
            />
          )}
          {tab === "timemachine" && <TimeMachineTab bundle={bundle} />}
          {tab === "auditor" && <AuditorTab bundle={bundle} onToast={notify} />}
          {tab === "inbox" && <InboxTab bundle={bundle} onToast={notify} />}
          {tab === "benchmarks" && <BenchmarksTab bundle={bundle} onToast={notify} />}
          {tab === "sidecar" && <SidecarTab onToast={notify} />}
        </main>
      </div>

      {/* Footer */}
      <footer className="mt-12 border-t border-slate-200 bg-white py-5 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900">
        طراحی و توسعه توسط آزمایشگاه هوش مصنوعی کاربردی <strong>نوآوران هوش بهشتی (NHB)</strong> • یکپارچه با موتور بینایی{" "}
        <strong>صدور-یار (Qwen2.5-VL)</strong> • بدون وابستگی به API خارجی
      </footer>

      {toast && (
        <div className="fixed bottom-5 left-5 z-50 max-w-sm rounded-xl bg-slate-900 px-4 py-2.5 text-xs font-semibold text-white shadow-lg dark:bg-emerald-600">
          {toast}
        </div>
      )}
    </div>
  );
}

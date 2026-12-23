import { useCallback, useEffect, useState } from "react";
import {
  ArrowUpRight,
  BarChart3,
  BookOpen,
  Cpu,
  History as HistoryIcon,
  RefreshCw,
  ScanEye,
  Server,
} from "lucide-react";
import { apiGet, type Health } from "./api";
import BenchmarkView from "./views/BenchmarkView";
import HistoryView from "./views/HistoryView";
import InspectView from "./views/InspectView";
import ModelsView from "./views/ModelsView";

type View = "inspect" | "benchmark" | "models" | "history";

const NAV: { key: View; label: string; hint: string; icon: React.ReactNode }[] = [
  { key: "inspect", label: "Inspect", hint: "Run a part", icon: <ScanEye className="h-[18px] w-[18px]" /> },
  { key: "benchmark", label: "Benchmark", hint: "Real test metrics", icon: <BarChart3 className="h-[18px] w-[18px]" /> },
  { key: "models", label: "Models", hint: "Runtime & checkpoints", icon: <Cpu className="h-[18px] w-[18px]" /> },
  { key: "history", label: "History", hint: "Stored inspections", icon: <HistoryIcon className="h-[18px] w-[18px]" /> },
];

function viewFromHash(): View {
  const h = window.location.hash.replace(/^#\/?/, "").split("?")[0];
  return h === "benchmark" || h === "models" || h === "history" ? h : "inspect";
}

function Logo() {
  return (
    <div className="flex items-center gap-3">
      <div className="relative flex h-10 w-10 items-center justify-center rounded-2xl bg-gradient-to-br from-emerald-400/25 to-cyan-400/10 ring-1 ring-emerald-400/40">
        <svg viewBox="0 0 24 24" className="h-5 w-5 text-emerald-300" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <path d="M4 8V5.5A1.5 1.5 0 0 1 5.5 4H8M16 4h2.5A1.5 1.5 0 0 1 20 5.5V8M20 16v2.5a1.5 1.5 0 0 1-1.5 1.5H16M8 20H5.5A1.5 1.5 0 0 1 4 18.5V16" />
          <path d="M8 12h8M12 8v8" />
        </svg>
        <span className="absolute -right-0.5 -top-0.5 h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.9)]" />
      </div>
      <div>
        <div className="text-[17px] font-semibold leading-tight tracking-tight text-slate-50">
          Defect<span className="text-emerald-300">Lab</span>
        </div>
        <div className="text-[10px] font-semibold uppercase tracking-[0.2em] text-slate-500">Industrial vision</div>
      </div>
    </div>
  );
}

export default function App() {
  const [view, setView] = useState<View>(() => viewFromHash());
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);

  useEffect(() => {
    const onHash = () => setView(viewFromHash());
    window.addEventListener("hashchange", onHash);
    if (!window.location.hash) window.history.replaceState(null, "", "#/inspect");
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const go = useCallback((next: View) => {
    window.location.hash = `#/${next}`;
    setView(next);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);

  const loadHealth = useCallback(async () => {
    try {
      const h = await apiGet<Health>("/api/health");
      setHealth(h);
      setHealthError(null);
    } catch (e) {
      setHealthError(e instanceof Error ? e.message : String(e));
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHealth();
    const t = window.setInterval(loadHealth, 20000);
    return () => window.clearInterval(t);
  }, [loadHealth]);

  const modelRows = health
    ? [
        { label: "PatchCore", available: health.models.patchcore?.available, count: health.models.patchcore?.categories ?? 0 },
        { label: "U-Net AE", available: health.models.unet_autoencoder?.available, count: health.models.unet_autoencoder?.categories ?? 0 },
        { label: "U-Net seg", available: health.models.unet_segmentation?.available, count: health.models.unet_segmentation?.categories ?? 0 },
        { label: "YOLO11", available: health.models.yolo?.available, count: health.models.yolo?.categories ?? 0 },
      ]
    : [];
  const online = !healthError && health?.status === "ok";

  return (
    <div className="app-bg min-h-screen text-slate-200">
      <div className="flex min-h-screen flex-col lg:flex-row">
        {/* ------------------------------ sidebar ------------------------------ */}
        <aside className="shrink-0 border-b border-edge bg-panel/70 backdrop-blur-xl lg:sticky lg:top-0 lg:h-screen lg:w-[268px] lg:border-b-0 lg:border-r">
          <div className="flex h-full flex-col px-4 py-4 lg:px-5 lg:py-6">
            <div className="flex items-center justify-between">
              <Logo />
              <span className="rounded-md border border-edge bg-panel2 px-1.5 py-0.5 text-[10px] font-semibold text-slate-400 lg:hidden">v{health?.version ?? "1.0"}</span>
            </div>

            <nav className="mt-5 flex gap-1.5 overflow-x-auto lg:mt-8 lg:flex-col lg:gap-1 lg:overflow-visible">
              {NAV.map((n) => {
                const active = view === n.key;
                return (
                  <button
                    key={n.key}
                    onClick={() => go(n.key)}
                    data-testid={`nav-${n.key}`}
                    className={`group relative flex shrink-0 items-center gap-3 rounded-xl px-3 py-2.5 text-left transition ${
                      active
                        ? "bg-emerald-400/10 text-emerald-100 ring-1 ring-inset ring-emerald-400/25"
                        : "text-slate-400 hover:bg-slate-700/25 hover:text-slate-100"
                    }`}
                  >
                    <span className={`${active ? "text-emerald-300" : "text-slate-500 group-hover:text-slate-300"}`}>{n.icon}</span>
                    <span className="flex flex-col">
                      <span className="text-sm font-semibold">{n.label}</span>
                      <span className="hidden text-[11px] text-slate-500 lg:block">{n.hint}</span>
                    </span>
                    {active && <span className="absolute -left-4 top-1/2 hidden h-6 w-1 -translate-y-1/2 rounded-r-full bg-emerald-400 lg:block" />}
                  </button>
                );
              })}
            </nav>

            <div className="mt-auto hidden pt-6 lg:block">
              {/* system status */}
              <div className="rounded-2xl border border-edge bg-panel2/60 p-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    <Server className="h-3.5 w-3.5" /> System
                  </div>
                  <button onClick={loadHealth} title="Refresh status" className="rounded-md p-1 text-slate-500 transition hover:bg-slate-700/40 hover:text-slate-200">
                    <RefreshCw className={`h-3 w-3 ${healthLoading ? "animate-spin" : ""}`} />
                  </button>
                </div>
                <div className="mt-3 flex items-center gap-2">
                  <span className={`relative flex h-2 w-2 ${online ? "" : "opacity-80"}`}>
                    {online && <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-60" />}
                    <span className={`relative inline-flex h-2 w-2 rounded-full ${online ? (health?.ready ? "bg-emerald-400" : "bg-amber-400") : "bg-rose-500"}`} />
                  </span>
                  <span className="text-xs font-medium text-slate-200">
                    {online ? (health?.pipeline_loaded ? (health.ready ? "Pipeline ready" : "No checkpoints yet") : "API up · models offline") : "API unreachable"}
                  </span>
                </div>
                <div className="mt-1 truncate text-[11px] text-slate-500" title={health?.device ?? ""}>
                  {online ? health?.device ?? "–" : healthError ?? "start the server on port 8000"}
                </div>
                {health && (
                  <div className="mt-3 space-y-1.5 border-t border-edge pt-3">
                    {modelRows.map((m) => (
                      <div key={m.label} className="flex items-center justify-between text-[11px]">
                        <span className="text-slate-400">{m.label}</span>
                        <span className={`num inline-flex items-center gap-1.5 font-medium ${m.available ? "text-slate-200" : "text-slate-600"}`}>
                          <span className={`h-1.5 w-1.5 rounded-full ${m.available ? "bg-emerald-400" : "bg-slate-600"}`} />
                          {m.available ? `${Math.max(m.count, 0)} cat.` : "off"}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
                <div className="mt-3 flex items-center justify-between border-t border-edge pt-3 text-[11px] text-slate-500">
                  <span className="inline-flex items-center gap-1.5">
                    <BookOpen className="h-3 w-3" /> Benchmark
                  </span>
                  <span className={health?.benchmark_available ? "font-medium text-emerald-300" : "text-slate-500"}>
                    {health?.benchmark_available ? "generated" : "not run"}
                  </span>
                </div>
              </div>
              <div className="mt-3 flex items-center justify-between px-1 text-[11px] text-slate-500">
                <span className="num">DefectLab v{health?.version ?? "1.0.0"}</span>
                <a href="/docs" target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-slate-400 transition hover:text-emerald-300">
                  API docs <ArrowUpRight className="h-3 w-3" />
                </a>
              </div>
            </div>
          </div>
        </aside>

        {/* ------------------------------- main -------------------------------- */}
        <main className="min-w-0 flex-1">
          <div className="mx-auto w-full max-w-[1520px] px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
            {!online && !healthLoading && (
              <div className="mb-5 flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-rose-500/30 bg-rose-500/8 px-4 py-3 text-sm text-rose-200">
                <span className="flex items-center gap-2">
                  <Server className="h-4 w-4" /> Backend not reachable{healthError ? `: ${healthError}` : ""}
                </span>
                <button onClick={loadHealth} className="rounded-lg border border-rose-400/30 px-3 py-1 text-xs font-semibold hover:bg-rose-500/15">
                  Retry
                </button>
              </div>
            )}
            {online && health && !health.pipeline_loaded && (
              <div className="mb-5 rounded-2xl border border-amber-500/25 bg-amber-500/[0.06] px-4 py-2.5 text-xs text-amber-100/80">
                API is running but the inference pipeline is not loaded{health.load_error ? ` (${health.load_error})` : ""}. {view === "benchmark" ? "Benchmark results can still be viewed once generated." : "Train the models and restart the server to enable live inspection."}
              </div>
            )}

            {view === "inspect" && <InspectView />}
            {view === "benchmark" && <BenchmarkView />}
            {view === "models" && <ModelsView />}
            {view === "history" && <HistoryView onGoInspect={() => go("inspect")} />}

            <footer className="mt-10 flex flex-wrap items-center justify-between gap-2 border-t border-edge pt-4 text-[11px] text-slate-600">
              <span>DefectLab · YOLO11 + U-Net + PatchCore on MVTec AD · research prototype</span>
              <span>Dataset: MVTec AD (CC BY-NC-SA 4.0, non-commercial use)</span>
            </footer>
          </div>
        </main>
      </div>
    </div>
  );
}

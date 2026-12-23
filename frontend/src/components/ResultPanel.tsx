import { useEffect, useState } from "react";
import {
  Activity,
  AlertOctagon,
  CheckCircle2,
  Clock,
  Crosshair,
  Gauge,
  Layers,
  ScanEye,
  ShieldCheck,
  Target,
  XCircle,
  Zap,
} from "lucide-react";
import type { Prediction } from "../api";
import { Badge, fmtMs, fmtNum, humanize, MiniBar } from "../ui";

const OVERLAY_TABS: { key: keyof Prediction["overlays"] | "gt"; label: string }[] = [
  { key: "combined", label: "Combined" },
  { key: "heatmap", label: "Anomaly map" },
  { key: "segmentation", label: "Segmentation" },
  { key: "detection", label: "Detections" },
  { key: "original", label: "Original" },
  { key: "gt", label: "Ground truth" },
];

function ModelScoreRow({
  name,
  color,
  detail,
  weight,
}: {
  name: string;
  color: "amber" | "violet";
  detail: Prediction["anomaly"]["models"]["patchcore"];
  weight: number;
}) {
  const text = color === "amber" ? "text-amber-300" : "text-violet-300";
  const bar = color === "amber" ? "amber" : "violet";
  if (!detail) {
    return (
      <div className="flex items-center justify-between rounded-xl border border-edge bg-panel/60 px-3.5 py-3 text-xs text-slate-500">
        <span className="font-medium text-slate-400">{name}</span>
        <span>not available</span>
      </div>
    );
  }
  const ratio = detail.threshold_z > 0 ? detail.z / detail.threshold_z : 0;
  return (
    <div className="rounded-xl border border-edge bg-panel/60 px-3.5 py-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className={`text-xs font-semibold text-slate-100`}>{name}</span>
          <span className="num rounded bg-slate-700/40 px-1.5 py-0.5 text-[10px] text-slate-400">weight {weight.toFixed(2)}</span>
        </div>
        {detail.is_anomalous ? (
          <Badge tone="rose">anomalous</Badge>
        ) : (
          <Badge tone="emerald">normal</Badge>
        )}
      </div>
      <div className="mt-2.5">
        <MiniBar value={Math.min(1, ratio / 2)} tone={bar} />
        <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-400">
          <span>
            z <span className={`num font-semibold ${text}`}>{fmtNum(detail.z, 2)}</span> vs threshold{" "}
            <span className="num">{fmtNum(detail.threshold_z, 2)}</span>
          </span>
          <span className="num">raw {fmtNum(detail.score, 4)}</span>
        </div>
      </div>
    </div>
  );
}

export default function ResultPanel({ result }: { result: Prediction }) {
  const [tab, setTab] = useState<string>("combined");
  const defect = result.verdict === "defect";

  useEffect(() => {
    // choose the most informative overlay when a new result arrives
    const o = result.overlays;
    if (o.combined) setTab("combined");
    else if (o.detection) setTab("detection");
    else if (o.original) setTab("original");
    else setTab("combined");
  }, [result.id, result.overlays]);

  const tabs = OVERLAY_TABS.filter((t) => {
    if (t.key === "gt") return Boolean(result.ground_truth?.mask_url || result.ground_truth?.is_good);
    return Boolean(result.overlays[t.key as keyof Prediction["overlays"]]);
  });
  const activeUrl =
    tab === "gt"
      ? result.ground_truth?.mask_url ?? result.overlays.original
      : result.overlays[tab as keyof Prediction["overlays"]] ?? result.overlays.original;

  const anomaly = result.anomaly;
  const pc = anomaly.models.patchcore;
  const ae = anomaly.models.unet_autoencoder;
  const gt = result.ground_truth;
  const seg = result.segmentation;

  const latencyEntries = Object.entries(result.latency_ms).filter(([k]) => k !== "total");
  const maxLatency = Math.max(1, ...latencyEntries.map(([, v]) => v));

  return (
    <div className="fade-up space-y-4" data-testid="result-panel">
      {/* ------------------------------ verdict ------------------------------ */}
      <div
        className={`relative overflow-hidden rounded-2xl border px-5 py-4 ${
          defect
            ? "border-rose-500/40 bg-gradient-to-r from-rose-500/15 via-rose-500/5 to-transparent"
            : "border-emerald-500/40 bg-gradient-to-r from-emerald-500/15 via-emerald-500/5 to-transparent"
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-4">
            <div
              className={`flex h-12 w-12 items-center justify-center rounded-2xl ${
                defect ? "bg-rose-500/15 text-rose-300" : "bg-emerald-500/15 text-emerald-300"
              }`}
            >
              {defect ? <AlertOctagon className="h-6 w-6" /> : <ShieldCheck className="h-6 w-6" />}
            </div>
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-[0.18em] text-slate-400">
                Inspection verdict · {result.category}
              </div>
              <div className={`text-2xl font-semibold tracking-tight ${defect ? "text-rose-200" : "text-emerald-200"}`}>
                {defect ? "Defect detected" : "No defect (OK)"}
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-400">
                <span className="font-medium text-slate-200">
                  {defect ? result.classification.label : "good"}
                </span>
                <span className="text-slate-600">·</span>
                <span>{result.agreement}</span>
                <span className="text-slate-600">·</span>
                <span>{result.filename}</span>
              </div>
            </div>
          </div>
          <div className="flex items-center gap-5">
            {gt && (
              <div className="text-right">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">Ground truth</div>
                <div className="mt-1 flex items-center justify-end gap-1.5">
                  {gt.verdict_correct ? (
                    <Badge tone="emerald">
                      <CheckCircle2 className="h-3 w-3" /> verdict ✓
                    </Badge>
                  ) : (
                    <Badge tone="rose">
                      <XCircle className="h-3 w-3" /> verdict ✗
                    </Badge>
                  )}
                  {!gt.is_good && (
                    <Badge tone={gt.classification_correct ? "emerald" : "rose"}>
                      {gt.classification_correct ? "type ✓" : "type ✗"} {gt.defect_type}
                    </Badge>
                  )}
                </div>
              </div>
            )}
            <div className="text-right">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">Confidence</div>
              <div className={`num text-3xl font-semibold ${defect ? "text-rose-200" : "text-emerald-200"}`}>
                {(result.confidence * 100).toFixed(1)}%
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="grid gap-4 xl:grid-cols-12">
        {/* ------------------------------ viewer ----------------------------- */}
        <div className="card overflow-hidden xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-edge px-4 py-3">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Layers className="h-3.5 w-3.5 text-cyan-300" /> Visual explanation
            </div>
            <div className="flex flex-wrap gap-1">
              {tabs.map((t) => (
                <button
                  key={t.key}
                  onClick={() => setTab(t.key)}
                  className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                    tab === t.key ? "bg-cyan-500/15 text-cyan-200 ring-1 ring-cyan-400/30" : "text-slate-400 hover:bg-slate-700/30 hover:text-slate-200"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>
          </div>
          <div className="relative flex items-center justify-center bg-[#04070d] p-3">
            {activeUrl ? (
              <img
                src={tab === "gt" && gt?.mask_url ? gt.mask_url : activeUrl}
                alt={`${result.filename} – ${tab}`}
                className="max-h-[520px] w-auto max-w-full rounded-lg object-contain"
                data-testid="result-image"
              />
            ) : (
              <div className="flex h-64 items-center justify-center text-sm text-slate-500">No overlay available</div>
            )}
            {tab === "gt" && gt && (
              <div className="absolute bottom-5 left-5 rounded-lg bg-black/70 px-3 py-1.5 text-xs text-slate-200 backdrop-blur">
                Ground truth: <span className="font-semibold">{gt.is_good ? "good (no defect)" : gt.defect_type}</span> · {gt.source}
              </div>
            )}
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-edge px-4 py-2.5 text-[11px] text-slate-400">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-amber-400" /> YOLO boxes
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-cyan-400" /> U-Net mask
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-rose-400" /> anomaly heatmap
              </span>
            </div>
            <span className="num">
              {result.image_size[0]}×{result.image_size[1]} px · total {fmtMs(result.latency_ms.total)}
            </span>
          </div>
        </div>

        {/* --------------------------- scores column -------------------------- */}
        <div className="space-y-4 xl:col-span-5">
          {/* anomaly score */}
          <div className="card px-4 py-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                <Gauge className="h-3.5 w-3.5 text-emerald-300" /> Anomaly score (unsupervised)
              </div>
              {anomaly.available ? (
                anomaly.is_anomalous ? (
                  <Badge tone="rose">above threshold</Badge>
                ) : (
                  <Badge tone="emerald">within normal range</Badge>
                )
              ) : (
                <Badge tone="slate">unavailable</Badge>
              )}
            </div>
            {anomaly.available ? (
              <>
                <div className="mt-3 flex items-end justify-between">
                  <div>
                    <span className={`num text-3xl font-semibold ${anomaly.is_anomalous ? "text-rose-300" : "text-emerald-300"}`}>
                      {fmtNum(anomaly.score, 2)}
                    </span>
                    <span className="ml-1.5 text-sm text-slate-400">z-score</span>
                  </div>
                  <div className="text-right text-xs text-slate-400">
                    threshold <span className="num font-semibold text-slate-200">{fmtNum(anomaly.threshold, 2)}</span>
                    <div>
                      ratio <span className="num font-semibold text-slate-200">{anomaly.ratio !== null ? anomaly.ratio.toFixed(2) : "–"}×</span>
                    </div>
                  </div>
                </div>
                <div className="relative mt-3 h-2.5 w-full overflow-hidden rounded-full bg-slate-700/50">
                  <div
                    className={`h-full rounded-full transition-all duration-700 ${
                      anomaly.is_anomalous ? "bg-gradient-to-r from-amber-400 via-orange-400 to-rose-500" : "bg-gradient-to-r from-emerald-500 to-emerald-300"
                    }`}
                    style={{ width: `${Math.min(100, Math.max(2, anomaly.display_score))}%` }}
                  />
                  <div className="absolute top-0 h-full w-0.5 bg-slate-100/80" style={{ left: "50%" }} title="calibrated threshold" />
                </div>
                <div className="mt-1.5 flex justify-between text-[10px] uppercase tracking-wider text-slate-500">
                  <span>normal</span>
                  <span>threshold (99th pct of normal)</span>
                  <span>strong anomaly</span>
                </div>
                <div className="mt-3.5 space-y-2">
                  <ModelScoreRow name="PatchCore (WideResNet-50-2)" color="amber" detail={pc} weight={anomaly.weights.patchcore} />
                  <ModelScoreRow name="U-Net autoencoder (L1+SSIM)" color="violet" detail={ae} weight={anomaly.weights.unet_autoencoder} />
                </div>
                <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
                  {anomaly.method}. Threshold calibrated on {anomaly.threshold_basis}.
                </p>
              </>
            ) : (
              <p className="mt-3 text-sm text-slate-500">No anomaly model is trained for this category yet.</p>
            )}
          </div>

          {/* segmentation */}
          <div className="card px-4 py-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                <Crosshair className="h-3.5 w-3.5 text-cyan-300" /> Defect segmentation (supervised U-Net)
              </div>
              {seg.available ? (
                seg.area_px > 0 ? (
                  <Badge tone="cyan">mask found</Badge>
                ) : (
                  <Badge tone="emerald">no mask</Badge>
                )
              ) : (
                <Badge tone="slate">unavailable</Badge>
              )}
            </div>
            {seg.available ? (
              <div className="mt-3 grid grid-cols-3 gap-2 text-center">
                <div className="rounded-xl border border-edge bg-panel/60 px-2 py-2.5">
                  <div className="num text-lg font-semibold text-cyan-200">{seg.area_px.toLocaleString()}</div>
                  <div className="text-[10px] uppercase tracking-wider text-slate-500">mask pixels</div>
                </div>
                <div className="rounded-xl border border-edge bg-panel/60 px-2 py-2.5">
                  <div className="num text-lg font-semibold text-cyan-200">{(seg.area_ratio * 100).toFixed(2)}%</div>
                  <div className="text-[10px] uppercase tracking-wider text-slate-500">of image area</div>
                </div>
                <div className="rounded-xl border border-edge bg-panel/60 px-2 py-2.5">
                  <div className="num text-sm font-semibold leading-6 text-cyan-200">
                    {seg.bbox ? seg.bbox.join(", ") : "–"}
                  </div>
                  <div className="text-[10px] uppercase tracking-wider text-slate-500">bbox x1,y1,x2,y2</div>
                </div>
              </div>
            ) : (
              <p className="mt-3 text-sm text-slate-500">Segmentation model not loaded.</p>
            )}
          </div>

          {/* detections */}
          <div className="card px-4 py-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                <Target className="h-3.5 w-3.5 text-amber-300" /> Detections & classification (YOLO11)
              </div>
              {result.detections.length > 0 ? (
                <Badge tone="amber">
                  {result.detections.length} box{result.detections.length > 1 ? "es" : ""}
                </Badge>
              ) : (
                <Badge tone="emerald">none</Badge>
              )}
            </div>
            {result.detections.length === 0 ? (
              <p className="mt-3 text-sm text-slate-500">No defect boxes above the confidence threshold (0.25).</p>
            ) : (
              <ul className="mt-3 space-y-2">
                {result.detections.map((d, i) => (
                  <li key={i} className="rounded-xl border border-edge bg-panel/60 px-3 py-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-semibold text-amber-100">{d.defect_type}</span>
                        <span className="rounded bg-slate-700/40 px-1.5 py-0.5 text-[10px] text-slate-400">{d.category}</span>
                      </div>
                      <span className="num text-sm font-semibold text-amber-200">{(d.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div className="mt-2">
                      <MiniBar value={d.confidence} tone="amber" />
                    </div>
                    <div className="num mt-1.5 text-[11px] text-slate-500">
                      bbox [{d.bbox.map((v) => v.toFixed(0)).join(", ")}]
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* latency */}
          <div className="card px-4 py-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                <Clock className="h-3.5 w-3.5 text-sky-300" /> Stage latency
              </div>
              <span className="num text-xs font-semibold text-slate-200">{fmtMs(result.latency_ms.total)}</span>
            </div>
            <div className="mt-3 space-y-1.5">
              {latencyEntries.map(([k, v]) => (
                <div key={k} className="flex items-center gap-2 text-[11px]">
                  <span className="w-24 shrink-0 text-slate-400">{humanize(k)}</span>
                  <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-700/40">
                    <div className="h-full rounded-full bg-sky-400/80" style={{ width: `${Math.max(2, (v / maxLatency) * 100)}%` }} />
                  </div>
                  <span className="num w-16 shrink-0 text-right text-slate-300">{v.toFixed(1)} ms</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* signals strip */}
      <div className="grid gap-3 sm:grid-cols-3">
        <SignalCard
          icon={<Zap className="h-4 w-4" />}
          label="Anomaly signal"
          active={result.signals.anomaly}
          detail={anomaly.available ? `fused z-score ${fmtNum(anomaly.score, 2)} / threshold ${fmtNum(anomaly.threshold, 2)}` : "model unavailable"}
          tone="rose"
        />
        <SignalCard
          icon={<ScanEye className="h-4 w-4" />}
          label="Detection signal"
          active={result.signals.detection}
          detail={result.detections.length ? `top detection ${(result.detections[0].confidence * 100).toFixed(0)}% (flags at ≥ 50%)` : "no boxes above 0.25 confidence"}
          tone="amber"
        />
        <SignalCard
          icon={<Activity className="h-4 w-4" />}
          label="Segmentation area"
          active={(result.segmentation.area_ratio ?? 0) > 0.0002}
          detail={seg.available ? `${(seg.area_ratio * 100).toFixed(2)}% of the image marked as defect` : "model unavailable"}
          tone="cyan"
        />
      </div>
    </div>
  );
}

function SignalCard({
  icon,
  label,
  active,
  detail,
  tone,
}: {
  icon: React.ReactNode;
  label: string;
  active: boolean;
  detail: string;
  tone: "rose" | "amber" | "cyan";
}) {
  const toneActive: Record<string, string> = {
    rose: "text-rose-300 bg-rose-500/10 border-rose-500/30",
    amber: "text-amber-300 bg-amber-500/10 border-amber-500/30",
    cyan: "text-cyan-300 bg-cyan-500/10 border-cyan-500/30",
  };
  return (
    <div className={`flex items-center gap-3 rounded-2xl border px-4 py-3 ${active ? toneActive[tone] : "border-edge bg-panel/50 text-slate-400"}`}>
      <div className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl ${active ? "" : "bg-slate-700/30"}`}>{icon}</div>
      <div className="min-w-0">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider">
          {label}
          <span className={`rounded-full px-1.5 py-0.5 text-[10px] ${active ? "bg-white/10" : "bg-slate-700/40 text-slate-400"}`}>
            {active ? "triggered" : "clear"}
          </span>
        </div>
        <div className="mt-0.5 truncate text-xs opacity-80">{detail}</div>
      </div>
    </div>
  );
}

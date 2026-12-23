import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Award,
  BarChart3,
  BookOpen,
  Clock,
  Cpu,
  Info,
  RefreshCw,
  ScanEye,
  Target,
  TrendingUp,
} from "lucide-react";
import { apiGet, type BenchmarkResponse } from "../api";
import { Badge, Card, ErrorBox, LoadingBlock, SectionHeading, StatTile, fmtNum, fmtPct } from "../ui";

const MODEL_LABELS: Record<string, { label: string; tone: "amber" | "violet" | "emerald" }> = {
  patchcore: { label: "PatchCore", tone: "amber" },
  unet_autoencoder: { label: "U-Net autoencoder", tone: "violet" },
  fusion: { label: "Fusion (z-score)", tone: "emerald" },
};

const UNSUP_COLS: { key: string; label: string; hint?: string }[] = [
  { key: "image_auroc", label: "Image AUROC" },
  { key: "image_f1", label: "Image F1*" },
  { key: "image_precision", label: "Precision*" },
  { key: "image_recall", label: "Recall*" },
  { key: "image_specificity", label: "Specificity*" },
  { key: "pixel_auroc", label: "Pixel AUROC" },
  { key: "aupro", label: "AUPRO" },
  { key: "pixel_best_f1", label: "Pixel F1**" },
  { key: "pixel_best_iou", label: "Pixel IoU**" },
];

const CAT_METRICS: { key: string; label: string; digits: number }[] = [
  { key: "image_auroc", label: "Image AUROC", digits: 3 },
  { key: "pixel_auroc", label: "Pixel AUROC", digits: 3 },
  { key: "aupro", label: "AUPRO (FPR ≤ 0.3)", digits: 3 },
  { key: "image_f1", label: "Image F1 @ calibrated threshold", digits: 3 },
  { key: "best_f1", label: "Image best F1 (oracle)", digits: 3 },
];

function num(v: unknown, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "–";
  return Number(v).toFixed(digits);
}

function pct0(v: unknown, digits = 0): string {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "–";
  return `${(Number(v) * 100).toFixed(digits)}%`;
}

function bestOf(values: (number | null | undefined)[], higherIsBetter = true): number | null {
  const nums = values.filter((v): v is number => typeof v === "number" && !Number.isNaN(v));
  if (!nums.length) return null;
  return higherIsBetter ? Math.max(...nums) : Math.min(...nums);
}

export default function BenchmarkView() {
  const [data, setData] = useState<BenchmarkResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [metric, setMetric] = useState<string>("image_auroc");
  const [zoom, setZoom] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await apiGet<BenchmarkResponse>("/api/benchmark"));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const cats = data?.dataset.categories ?? [];
  const macro = data?.unsupervised.macro ?? {};
  const per = data?.unsupervised.per_category ?? {};
  const seg = data?.supervised.segmentation;
  const det = data?.supervised.detection;
  const activeMetric = useMemo(() => CAT_METRICS.find((m) => m.key === metric) ?? CAT_METRICS[0], [metric]);

  if (loading) return <LoadingBlock label="Loading benchmark results…" />;
  if (error || !data) {
    return (
      <div>
        <SectionHeading eyebrow="Benchmark" title="Results on MVTec AD" desc="Quantitative evaluation of every model on the selected categories." />
        <ErrorBox
          message={
            error
              ? error
              : "No benchmark available yet — run `.venv\\Scripts\\python -m defectlab evaluate` from the project root to generate results/metrics.json, tables and figures."
          }
          onRetry={load}
        />
      </div>
    );
  }

  const fusion = macro.fusion ?? {};
  const yolo = det?.overall ?? {};

  return (
    <div>
      <SectionHeading
        eyebrow="Benchmark"
        title="Results on MVTec AD"
        desc={`All metrics are computed from saved model checkpoints on held-out data (${data.dataset.categories.join(", ")}). Generated ${new Date(data.generated_at).toLocaleString()}.`}
        right={
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone="sky">
              <Cpu className="h-3 w-3" /> {data.devices}
            </Badge>
            <Badge tone="slate">
              <Clock className="h-3 w-3" /> eval {data.evaluation_seconds}s
            </Badge>
            <button
              onClick={load}
              className="inline-flex items-center gap-1.5 rounded-lg border border-edge bg-panel2 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-edge2 hover:text-slate-100"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Reload
            </button>
          </div>
        }
      />

      {/* headline metrics */}
      <div className="mb-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile
          label="Unsupervised · Image AUROC"
          value={num(fusion.image_auroc)}
          sub={`fusion macro over ${data.unsupervised.n_categories} categories`}
          icon={<ScanEye className="h-5 w-5" />}
          tone="emerald"
        />
        <StatTile
          label="Unsupervised · Pixel AUROC"
          value={num(fusion.pixel_auroc)}
          sub={`AUPRO ${num(fusion.aupro)} · pixel F1 ${num(fusion.pixel_best_f1)}`}
          icon={<BarChart3 className="h-5 w-5" />}
          tone="amber"
        />
        <StatTile
          label="Supervised U-Net · Dice"
          value={num(seg?.overall.micro_dice)}
          sub={`micro IoU ${num(seg?.overall.micro_iou)} · pixel AUROC ${num(seg?.overall.pixel_auroc)}`}
          icon={<TrendingUp className="h-5 w-5" />}
          tone="cyan"
        />
        <StatTile
          label="Supervised YOLO11 · mAP@0.5"
          value={num(yolo.mAP50)}
          sub={`F1 ${num(yolo.f1)} · defect-type accuracy ${pct0(yolo.defect_type_accuracy)}`}
          icon={<Target className="h-5 w-5" />}
          tone="sky"
        />
      </div>

      {/* protocols */}
      <div className="mb-5 grid gap-3 lg:grid-cols-2">
        <ProtocolCard
          icon={<BookOpen className="h-4 w-4 text-emerald-300" />}
          title="Protocol A · Unsupervised anomaly detection (official MVTec AD)"
          text={data.protocols.unsupervised}
        />
        <ProtocolCard
          icon={<Info className="h-4 w-4 text-amber-300" />}
          title="Protocol B · Supervised segmentation & detection (held-out split)"
          text={data.protocols.supervised}
          accent="amber"
        />
      </div>

      {/* model comparison */}
      <Card className="mb-5 overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-edge px-5 py-3.5">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Award className="h-4 w-4 text-emerald-300" /> Unsupervised anomaly detection — macro average over categories
          </div>
          <span className="text-[11px] text-slate-500">{data.protocols.fusion}</span>
        </div>
        <div className="scroll-thin overflow-x-auto">
          <table className="w-full min-w-[940px] text-sm">
            <thead>
              <tr className="border-b border-edge text-left text-[11px] uppercase tracking-wider text-slate-500">
                <th className="px-5 py-2.5 font-semibold">Model</th>
                {UNSUP_COLS.map((c) => (
                  <th key={c.key} className="px-3 py-2.5 text-right font-semibold">
                    {c.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.keys(MODEL_LABELS).map((key) => {
                const row = macro[key] ?? {};
                const meta = MODEL_LABELS[key];
                const isFusion = key === "fusion";
                return (
                  <tr key={key} className={`border-b border-edge/60 last:border-0 ${isFusion ? "bg-emerald-400/[0.05]" : ""}`}>
                    <td className="px-5 py-3">
                      <div className="flex items-center gap-2">
                        <Badge tone={meta.tone}>{meta.label}</Badge>
                        {isFusion && <span className="text-[10px] text-emerald-300/80">recommended</span>}
                      </div>
                    </td>
                    {UNSUP_COLS.map((c) => {
                      const v = row[c.key];
                      const best = bestOf(Object.keys(MODEL_LABELS).map((m) => (macro[m] ?? {})[c.key] as number | null));
                      const isBest = typeof v === "number" && best !== null && Math.abs(v - best) < 1e-9;
                      return (
                        <td key={c.key} className={`num px-3 py-3 text-right ${isBest ? "font-semibold text-emerald-300" : "text-slate-200"}`}>
                          {num(v)}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="border-t border-edge px-5 py-2.5 text-[11px] text-slate-500">
          * at the calibrated threshold (99th percentile of held-out normal training scores) · ** best threshold chosen on the test set (optimistic, reference only). Fusion weights: PatchCore{" "}
          {data.system?.fusion_weight_patchcore ?? "–"} / autoencoder {typeof data.system?.fusion_weight_patchcore === "number" ? (1 - Number(data.system.fusion_weight_patchcore)).toFixed(2) : "–"}.
        </div>
      </Card>

      {/* figures */}
      {data.figures.length > 0 && (
        <div className="mb-5">
          <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-100">
            <BarChart3 className="h-4 w-4 text-cyan-300" /> Figures
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            {data.figures.map((f) => (
              <button
                key={f.name}
                onClick={() => setZoom(f.url)}
                className="card group overflow-hidden text-left transition hover:border-edge2"
                title="Click to enlarge"
              >
                <div className="overflow-hidden bg-[#0b1220]">
                  <img src={f.url} alt={f.caption} loading="lazy" className="w-full transition duration-500 group-hover:scale-[1.015]" />
                </div>
                <div className="border-t border-edge px-4 py-2.5 text-xs text-slate-400">{f.caption}</div>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* per-category unsupervised */}
      <Card className="mb-5 overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-edge px-5 py-3.5">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <ScanEye className="h-4 w-4 text-amber-300" /> Per-category anomaly metrics
          </div>
          <div className="flex flex-wrap gap-1">
            {CAT_METRICS.map((m) => (
              <button
                key={m.key}
                onClick={() => setMetric(m.key)}
                className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                  metric === m.key ? "bg-amber-400/15 text-amber-200 ring-1 ring-amber-400/30" : "text-slate-400 hover:bg-slate-700/30 hover:text-slate-200"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>
        <div className="scroll-thin overflow-x-auto">
          <table className="w-full min-w-[640px] text-sm">
            <thead>
              <tr className="border-b border-edge text-left text-[11px] uppercase tracking-wider text-slate-500">
                <th className="px-5 py-2.5 font-semibold">Category</th>
                <th className="px-4 py-2.5 text-right font-semibold">PatchCore</th>
                <th className="px-4 py-2.5 text-right font-semibold">U-Net autoencoder</th>
                <th className="px-4 py-2.5 text-right font-semibold">Fusion</th>
                <th className="px-4 py-2.5 text-right font-semibold">Test images (good / defect)</th>
              </tr>
            </thead>
            <tbody>
              {cats.map((c) => {
                const r = per[c] ?? {};
                const vals = ["patchcore", "unet_autoencoder", "fusion"].map((m) => r[m]?.[activeMetric.key] as number | null | undefined);
                const best = bestOf(vals);
                const f = r.fusion ?? {};
                return (
                  <tr key={c} className="border-b border-edge/60 last:border-0">
                    <td className="px-5 py-2.5 font-medium capitalize text-slate-200">{c.replace(/_/g, " ")}</td>
                    {vals.map((v, i) => (
                      <td
                        key={i}
                        className={`num px-4 py-2.5 text-right ${
                          typeof v === "number" && best !== null && Math.abs(v - best) < 1e-9 ? "font-semibold text-emerald-300" : "text-slate-200"
                        }`}
                      >
                        {num(v, activeMetric.digits)}
                      </td>
                    ))}
                    <td className="num px-4 py-2.5 text-right text-xs text-slate-400">
                      {f.n_good ?? "–"} / {f.n_defect ?? "–"}
                    </td>
                  </tr>
                );
              })}
              <tr className="bg-panel2/60">
                <td className="px-5 py-2.5 text-xs font-semibold uppercase tracking-wider text-slate-300">Macro average</td>
                {["patchcore", "unet_autoencoder", "fusion"].map((m) => (
                  <td key={m} className="num px-4 py-2.5 text-right font-semibold text-slate-50">
                    {num(macro[m]?.[activeMetric.key], activeMetric.digits)}
                  </td>
                ))}
                <td className="px-4 py-2.5" />
              </tr>
            </tbody>
          </table>
        </div>
        <div className="border-t border-edge px-5 py-2.5 text-[11px] text-slate-500">
          Thresholds are calibrated once per category on normal training images. Fusion z-scores use each model's calibration mean/std, so the fused score is on a comparable scale across categories.
        </div>
      </Card>

      {/* supervised */}
      <div className="grid gap-5 2xl:grid-cols-2">
        <SupervisedTable
          title="Supervised U-Net defect segmentation"
          icon={<TrendingUp className="h-4 w-4 text-cyan-300" />}
          cats={cats}
          overall={seg?.overall ?? {}}
          per={seg?.per_category ?? {}}
          cols={[
            { key: "micro_dice", label: "Micro Dice", digits: 3 },
            { key: "micro_iou", label: "Micro IoU", digits: 3 },
            { key: "micro_precision", label: "Pixel prec.", digits: 3 },
            { key: "micro_recall", label: "Pixel rec.", digits: 3 },
            { key: "mean_image_dice", label: "Mean img Dice", digits: 3 },
            { key: "defect_detection_rate", label: "Defect det. rate", pct: true },
            { key: "good_false_positive_rate", label: "Good FP rate", pct: true },
            { key: "pixel_auroc", label: "Pixel AUROC", digits: 3 },
          ]}
          highlightKey="micro_dice"
          footnote="Micro Dice/IoU pool pixels over all test images of a category; mean image Dice averages per-image Dice. Good FP rate = share of defect-free test images with any predicted mask pixel."
        />
        <SupervisedTable
          title="Supervised YOLO11 detection & classification"
          icon={<Target className="h-4 w-4 text-sky-300" />}
          cats={cats}
          overall={det?.overall ?? {}}
          per={det?.per_category ?? {}}
          cols={[
            { key: "precision", label: "Precision", digits: 3 },
            { key: "recall", label: "Recall", digits: 3 },
            { key: "f1", label: "F1", digits: 3 },
            { key: "mAP50", label: "mAP@0.5", digits: 3 },
            { key: "mAP50_95", label: "mAP@.5:.95", digits: 3 },
            { key: "defect_detection_rate", label: "Defect det. rate", pct: true },
            { key: "defect_type_accuracy", label: "Type accuracy", pct: true },
            { key: "good_false_positive_rate", label: "Good FP rate", pct: true },
          ]}
          highlightKey="mAP50"
          footnote="Boxes = connected components of the ground-truth mask. Precision/recall/F1 at IoU 0.5 (class-aware greedy matching, conf ≥ 0.25). Type accuracy counts a defect image as correct only when the top detection has the right defect type."
        />
      </div>

      <div className="mt-5 flex items-start gap-2.5 rounded-2xl border border-edge bg-panel/50 px-4 py-3 text-xs leading-relaxed text-slate-400">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" />
        <div>
          <span className="font-semibold text-slate-300">Reading the numbers.</span> {data.protocols.metrics}
          <span className="block pt-1 text-slate-500">
            Dataset: {data.dataset.name} · {data.dataset.source} · {data.dataset.license}. Supervised numbers use a 60/20/20 split of the labelled defect images, so they are not directly comparable with the official unsupervised protocol or with published MVTec AD leaderboards.
          </span>
        </div>
      </div>

      {zoom && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
          onClick={() => setZoom(null)}
          role="dialog"
        >
          <img src={zoom} alt="figure" className="max-h-[92vh] max-w-[95vw] rounded-xl border border-edge2 shadow-2xl" />
        </div>
      )}
    </div>
  );
}

function ProtocolCard({ icon, title, text, accent = "emerald" }: { icon: React.ReactNode; title: string; text: string; accent?: "emerald" | "amber" }) {
  return (
    <div className={`rounded-2xl border px-4 py-3.5 ${accent === "emerald" ? "border-emerald-500/20 bg-emerald-500/[0.04]" : "border-amber-500/20 bg-amber-500/[0.04]"}`}>
      <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-200">
        {icon} {title}
      </div>
      <p className="mt-1.5 text-[13px] leading-relaxed text-slate-400">{text}</p>
    </div>
  );
}

function SupervisedTable({
  title,
  icon,
  cats,
  overall,
  per,
  cols,
  highlightKey,
  footnote,
}: {
  title: string;
  icon: React.ReactNode;
  cats: string[];
  overall: Record<string, number | null>;
  per: Record<string, Record<string, number | null>>;
  cols: { key: string; label: string; digits?: number; pct?: boolean }[];
  highlightKey: string;
  footnote: string;
}) {
  return (
    <Card className="overflow-hidden">
      <div className="border-b border-edge px-5 py-3.5">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
          {icon} {title}
        </div>
        <div className="mt-0.5 text-[11px] text-slate-500">held-out supervised test split · macro averages are unweighted means of category metrics</div>
      </div>
      <div className="scroll-thin overflow-x-auto">
        <table className="w-full min-w-[760px] text-sm">
          <thead>
            <tr className="border-b border-edge text-left text-[11px] uppercase tracking-wider text-slate-500">
              <th className="px-4 py-2.5 font-semibold">Category</th>
              {cols.map((c) => (
                <th key={c.key} className="px-2.5 py-2.5 text-right font-semibold">
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cats.map((c) => {
              const row = per[c] ?? {};
              const best = bestOf(cols.map((col) => row[col.key] as number | null | undefined));
              return (
                <tr key={c} className="border-b border-edge/60">
                  <td className="px-4 py-2.5 font-medium capitalize text-slate-200">{c.replace(/_/g, " ")}</td>
                  {cols.map((col) => {
                    const v = row[col.key];
                    const isBest = typeof v === "number" && best !== null && Math.abs(v - best) < 1e-9 && col.key !== "good_false_positive_rate";
                    return (
                      <td key={col.key} className={`num px-2.5 py-2.5 text-right ${isBest ? "font-semibold text-emerald-300" : "text-slate-200"}`}>
                        {col.pct ? pct0(v, 1) : num(v, col.digits ?? 3)}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
            <tr className="bg-panel2/60">
              <td className="px-4 py-2.5 text-xs font-semibold uppercase tracking-wider text-slate-300">Macro average</td>
              {cols.map((col) => (
                <td key={col.key} className={`num px-2.5 py-2.5 text-right font-semibold ${col.key === highlightKey ? "text-emerald-300" : "text-slate-50"}`}>
                  {col.pct ? pct0(overall[col.key], 1) : num(overall[col.key], col.digits ?? 3)}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      <div className="border-t border-edge px-4 py-2.5 text-[11px] leading-relaxed text-slate-500">{footnote}</div>
    </Card>
  );
}

import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Boxes,
  Cpu,
  Crosshair,
  Database,
  Gauge,
  Layers,
  RefreshCw,
  ScanEye,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import { apiGet, type ModelsResponse, type RuntimeDescription } from "../api";
import { Badge, Card, ErrorBox, LoadingBlock, SectionHeading, StatTile, fmtNum, fmtPct } from "../ui";

/* eslint-disable @typescript-eslint/no-explicit-any */
function dig(obj: unknown, ...keys: string[]): any {
  let cur: any = obj;
  for (const k of keys) {
    if (cur === null || cur === undefined || typeof cur !== "object") return undefined;
    cur = cur[k];
  }
  return cur;
}

function KV({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-edge/60 py-1.5 last:border-0">
      <span className="text-xs text-slate-500">{label}</span>
      <span className="num text-right text-xs font-medium text-slate-200">{value}</span>
    </div>
  );
}

function ModelCard({
  icon,
  name,
  kind,
  tone,
  available,
  desc,
  children,
}: {
  icon: React.ReactNode;
  name: string;
  kind: string;
  tone: "amber" | "violet" | "cyan" | "sky";
  available: boolean;
  desc: string;
  children: React.ReactNode;
}) {
  const toneRing: Record<string, string> = {
    amber: "bg-amber-400/10 text-amber-300 border-amber-400/25",
    violet: "bg-violet-400/10 text-violet-300 border-violet-400/25",
    cyan: "bg-cyan-400/10 text-cyan-300 border-cyan-400/25",
    sky: "bg-sky-400/10 text-sky-300 border-sky-400/25",
  };
  return (
    <Card className="p-5">
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className={`flex h-11 w-11 items-center justify-center rounded-2xl border ${toneRing[tone]}`}>{icon}</div>
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">{kind}</div>
            <div className="text-base font-semibold text-slate-50">{name}</div>
          </div>
        </div>
        {available ? <Badge tone="emerald">loaded</Badge> : <Badge tone="slate">not trained</Badge>}
      </div>
      <p className="mt-3 text-[13px] leading-relaxed text-slate-400">{desc}</p>
      <div className="mt-4">{children}</div>
    </Card>
  );
}

export default function ModelsView() {
  const [data, setData] = useState<ModelsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await apiGet<ModelsResponse>("/api/models"));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (loading) return <LoadingBlock label="Loading model registry…" />;
  if (error || !data) {
    return (
      <div>
        <SectionHeading eyebrow="Models" title="Models & runtime" />
        <ErrorBox message={error ?? "Failed to load model information."} onRetry={load} />
      </div>
    );
  }

  const rt: RuntimeDescription | null = data.runtime;
  const bench = data.benchmark;
  const bm = bench?.models ?? {};
  const pcDetails = rt?.models.patchcore.details ?? {};
  const aeDetails = rt?.models.unet_autoencoder.details ?? {};
  const pcCats = Object.keys(pcDetails);
  const aeCats = Object.keys(aeDetails);
  const pcFit = dig(bm, "patchcore", "fit_info") ?? {};
  const aeTrain = dig(bm, "unet_autoencoder", "training_info") ?? {};
  const segInfo = dig(bm, "unet_segmentation") ?? {};
  const yoloInfo = dig(bm, "yolo") ?? {};
  const yoloStats = dig(yoloInfo, "export_stats") ?? {};
  const allCats = Array.from(new Set([...pcCats, ...aeCats])).sort();

  return (
    <div>
      <SectionHeading
        eyebrow="Models"
        title="Models & runtime"
        desc="Architecture, checkpoint metadata and the exact per-category calibration used at inference time. Thresholds come from held-out normal training images (99th percentile)."
        right={
          <button
            onClick={load}
            className="inline-flex items-center gap-1.5 rounded-lg border border-edge bg-panel2 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-edge2 hover:text-slate-100"
          >
            <RefreshCw className="h-3.5 w-3.5" /> Refresh
          </button>
        }
      />

      {!rt && (
        <div className="mb-5">
          <ErrorBox
            message={
              (data.load_error ? `Pipeline failed to load: ${data.load_error}` : "No models are loaded in the running server.") +
              " Train checkpoints first (defectlab train-anomaly / train-unet / train-yolo) and restart the server."
            }
            onRetry={load}
          />
        </div>
      )}

      <div className="mb-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="Compute device" value={rt ? (rt.device_type === "cuda" ? "CUDA GPU" : rt.device_type.toUpperCase()) : "offline"} sub={rt?.device ?? "pipeline not loaded"} icon={<Cpu className="h-5 w-5" />} tone="sky" />
        <StatTile label="PatchCore detectors" value={`${pcCats.length} / ${allCats.length || "–"}`} sub="per-category memory banks ready" icon={<ScanEye className="h-5 w-5" />} tone="amber" />
        <StatTile label="U-Net autoencoders" value={`${aeCats.length} / ${allCats.length || "–"}`} sub="per-category reconstruction models ready" icon={<Sparkles className="h-5 w-5" />} tone="violet" />
        <StatTile
          label="Anomaly fusion weight"
          value={rt ? rt.fusion_patchcore_weight.toFixed(2) : "–"}
          sub={rt ? `PatchCore ${rt.fusion_patchcore_weight.toFixed(2)} · autoencoder ${(1 - rt.fusion_patchcore_weight).toFixed(2)} (z-score space)` : "not available"}
          icon={<Gauge className="h-5 w-5" />}
          tone="emerald"
        />
      </div>

      {rt && rt.errors.length > 0 && (
        <div className="mb-5 rounded-2xl border border-amber-500/30 bg-amber-500/8 px-4 py-3 text-xs text-amber-100">
          <div className="mb-1 flex items-center gap-2 font-semibold"><AlertTriangle className="h-3.5 w-3.5" /> Loader warnings</div>
          <ul className="list-inside list-disc space-y-0.5 text-amber-100/80">
            {rt.errors.map((e, i) => (
              <li key={i}>{e}</li>
            ))}
          </ul>
        </div>
      )}

      {bench?.protocols && (
        <div className="mb-5 flex flex-wrap items-center gap-x-5 gap-y-1 rounded-2xl border border-edge bg-panel/50 px-4 py-2.5 text-[11px] text-slate-500">
          <span>Benchmark generated <span className="text-slate-300">{bench.generated_at ? new Date(bench.generated_at).toLocaleString() : "–"}</span></span>
          <span>Verdict rule: <span className="text-slate-300">{String(dig(bench, "system", "verdict_rule") ?? "–")}</span></span>
          <span>YOLO conf ≥ <span className="num text-slate-300">{String(dig(bench, "system", "detection_conf") ?? "–")}</span> · high-conf flag ≥ <span className="num text-slate-300">{String(dig(bench, "system", "detection_high_conf") ?? "–")}</span></span>
        </div>
      )}

      <div className="grid gap-4 xl:grid-cols-2">
        <ModelCard
          icon={<ScanEye className="h-5 w-5" />}
          kind="Unsupervised anomaly detection"
          name="PatchCore"
          tone="amber"
          available={Boolean(rt?.models.patchcore.available)}
          desc="Frozen ImageNet backbone extracts dense local features from layer2 + layer3 with 3×3 neighbourhood averaging. A greedy coreset of normal patches forms the memory bank; the anomaly score of a patch is its nearest-neighbour distance, pooled to an image score (top 1%)."
        >
          <div className="grid gap-x-5 sm:grid-cols-2">
            <KV label="Backbone" value={String(dig(bm, "patchcore", "backbone") ?? dig(pcDetails, pcCats[0], "backbone") ?? "wide_resnet50_2")} />
            <KV label="Feature layers" value={(dig(bm, "patchcore", "layers") ?? ["layer2", "layer3"]).join(" + ")} />
            <KV label="Input size" value={`${dig(bm, "patchcore", "image_size") ?? dig(pcDetails, pcCats[0], "image_size") ?? 256} px`} />
            <KV label="Coreset ratio" value={String(dig(bm, "patchcore", "coreset_ratio") ?? "–")} />
            <KV label="Bank fraction of train-good" value={String(dig(bm, "patchcore", "bank_fraction") ?? "–")} />
            <KV label="Training" value="no gradients · normal patches only" />
          </div>
        </ModelCard>

        <ModelCard
          icon={<Sparkles className="h-5 w-5" />}
          kind="Unsupervised anomaly detection"
          name="U-Net autoencoder"
          tone="violet"
          available={Boolean(rt?.models.unet_autoencoder.available)}
          desc="A per-category U-Net trained to reconstruct defect-free images (L1 + SSIM loss). At test time the residual between input and reconstruction (0.6 · structure term + 0.4 · L1) gives a pixel anomaly map; defects reconstruct worse than normal texture."
        >
          <div className="grid gap-x-5 sm:grid-cols-2">
            <KV label="Input size" value={`${dig(bm, "unet_autoencoder", "image_size") ?? dig(aeDetails, aeCats[0], "image_size") ?? 256} px`} />
            <KV label="Epochs" value={String(dig(bm, "unet_autoencoder", "epochs") ?? "–")} />
            <KV label="Loss" value={String(dig(bm, "unet_autoencoder", "loss") ?? "L1 + 0.6 * (1 - SSIM)")} />
            <KV label="Parameters" value={dig(aeDetails, aeCats[0], "num_parameters") ? Number(dig(aeDetails, aeCats[0], "num_parameters")).toLocaleString() : "–"} />
            <KV label="Calibration split" value="15% of train-good held out for threshold" />
            <KV label="Training" value="normal images only" />
          </div>
        </ModelCard>

        <ModelCard
          icon={<Crosshair className="h-5 w-5" />}
          kind="Supervised defect segmentation"
          name="Joint U-Net"
          tone="cyan"
          available={Boolean(rt?.models.unet_segmentation.available)}
          desc="One U-Net trained jointly on all categories from labelled defect masks (60/20/20 stratified split of MVTec test defects) with good images as empty masks. BCE (pos_weight 3) + Dice loss, mixed precision, best checkpoint selected by validation defect Dice minus good-image false-positive ratio."
        >
          <div className="grid gap-x-5 sm:grid-cols-2">
            <KV label="Parameters" value={dig(rt, "models", "unet_segmentation", "details", "num_parameters") ? Number(dig(rt, "models", "unet_segmentation", "details", "num_parameters")).toLocaleString() : dig(segInfo, "config", "base_channels") ? `base ${dig(segInfo, "config", "base_channels")}` : "–"} />
            <KV label="Input size" value={`${dig(rt, "models", "unet_segmentation", "details", "image_size") ?? dig(segInfo, "config", "image_size") ?? 512} px`} />
            <KV label="Epochs run / planned" value={`${dig(segInfo, "training", "epochs_run") ?? "–"} / ${dig(segInfo, "training", "epochs_planned") ?? "–"}`} />
            <KV label="Batch size · LR" value={`${dig(segInfo, "training", "batch_size") ?? "–"} · ${dig(segInfo, "training", "lr") ?? "–"}`} />
            <KV label="Train / val images" value={`${dig(segInfo, "training", "train_images") ?? "–"} / ${dig(segInfo, "training", "val_images") ?? "–"}`} />
            <KV label="Best val defect Dice" value={fmtNum(dig(segInfo, "best_val", "defect_dice"), 4)} />
            <KV label="Best val good-image FP ratio" value={fmtNum(dig(segInfo, "best_val", "good_pos_ratio"), 5)} />
            <KV label="Training time" value={dig(segInfo, "training", "train_seconds") ? `${dig(segInfo, "training", "train_seconds")} s` : "–"} />
          </div>
        </ModelCard>

        <ModelCard
          icon={<Boxes className="h-5 w-5" />}
          kind="Supervised detection & classification"
          name="YOLO11"
          tone="sky"
          available={Boolean(rt?.models.yolo.available)}
          desc="YOLO11s fine-tuned on bounding boxes derived from mask connected components. Classes are global (<category>__<defect_type>) so one model detects and classifies defects across all selected categories; defect-free images have empty label files."
        >
          <div className="grid gap-x-5 sm:grid-cols-2">
            <KV label="Weights" value={String(dig(rt, "models", "yolo", "details", "weights") ?? dig(yoloInfo, "model") ?? "yolo11s.pt")} />
            <KV label="Classes" value={String(dig(rt, "models", "yolo", "details", "num_classes") ?? dig(yoloInfo, "num_classes") ?? "–")} />
            <KV label="Input size" value={`${dig(rt, "models", "yolo", "details", "imgsz") ?? dig(yoloInfo, "imgsz") ?? 512} px`} />
            <KV label="Epochs planned" value={String(dig(yoloInfo, "epochs") ?? "–")} />
            <KV label="Train images / boxes" value={`${dig(yoloStats, "train", "images") ?? "–"} / ${dig(yoloStats, "train", "boxes") ?? "–"}`} />
            <KV label="Val images / boxes" value={`${dig(yoloStats, "val", "images") ?? "–"} / ${dig(yoloStats, "val", "boxes") ?? "–"}`} />
            <KV label="Good images (no boxes)" value={`train ${dig(yoloStats, "train", "good") ?? "–"} · val ${dig(yoloStats, "val", "good") ?? "–"}`} />
            <KV label="Inference confidence" value={`≥ 0.25 shown · ≥ 0.50 triggers defect verdict`} />
          </div>
        </ModelCard>
      </div>

      {/* per-category calibration table */}
      <Card className="mt-5 overflow-hidden">
        <div className="flex items-center gap-2 border-b border-edge px-5 py-3.5 text-sm font-semibold text-slate-100">
          <SlidersHorizontal className="h-4 w-4 text-emerald-300" /> Per-category calibration & checkpoints
        </div>
        {allCats.length === 0 ? (
          <div className="px-5 py-8 text-sm text-slate-500">No anomaly checkpoints found in the artifacts directory.</div>
        ) : (
          <div className="scroll-thin overflow-x-auto">
            <table className="w-full min-w-[880px] text-sm">
              <thead>
                <tr className="border-b border-edge text-left text-[11px] uppercase tracking-wider text-slate-500">
                  <th className="px-5 py-2.5 font-semibold">Category</th>
                  <th className="px-3 py-2.5 text-right font-semibold">PatchCore bank</th>
                  <th className="px-3 py-2.5 text-right font-semibold">Patches extracted</th>
                  <th className="px-3 py-2.5 text-right font-semibold">PC threshold (raw)</th>
                  <th className="px-3 py-2.5 text-right font-semibold">PC threshold (z)</th>
                  <th className="px-3 py-2.5 text-right font-semibold">AE threshold (raw)</th>
                  <th className="px-3 py-2.5 text-right font-semibold">AE threshold (z)</th>
                  <th className="px-3 py-2.5 text-right font-semibold">AE final loss</th>
                </tr>
              </thead>
              <tbody>
                {allCats.map((c) => (
                  <tr key={c} className="border-b border-edge/60 last:border-0">
                    <td className="px-5 py-2.5 font-medium capitalize text-slate-200">{c.replace(/_/g, " ")}</td>
                    <td className="num px-3 py-2.5 text-right text-slate-200">{dig(pcDetails, c, "bank_size") ? Number(dig(pcDetails, c, "bank_size")).toLocaleString() : "–"}</td>
                    <td className="num px-3 py-2.5 text-right text-slate-300">{dig(pcFit, c, "patches_extracted") ? Number(dig(pcFit, c, "patches_extracted")).toLocaleString() : "–"}</td>
                    <td className="num px-3 py-2.5 text-right text-slate-200">{fmtNum(dig(pcDetails, c, "threshold"), 4)}</td>
                    <td className="num px-3 py-2.5 text-right font-semibold text-amber-300">{fmtNum(dig(pcDetails, c, "threshold_z"), 2)}</td>
                    <td className="num px-3 py-2.5 text-right text-slate-200">{fmtNum(dig(aeDetails, c, "threshold"), 4)}</td>
                    <td className="num px-3 py-2.5 text-right font-semibold text-violet-300">{fmtNum(dig(aeDetails, c, "threshold_z"), 2)}</td>
                    <td className="num px-3 py-2.5 text-right text-slate-300">{fmtNum(dig(aeTrain, c, "final_loss"), 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <div className="border-t border-edge px-5 py-2.5 text-[11px] text-slate-500">
          Raw thresholds live in each model's native score space; z-thresholds (raw − calibration mean) / calibration std are what the fusion combines. An image is anomalous when its z-score reaches its threshold.
        </div>
      </Card>

      <div className="mt-5 grid gap-4 lg:grid-cols-2">
        <Card className="p-5">
          <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Layers className="h-4 w-4 text-cyan-300" /> Decision logic at inference
          </div>
          <ol className="space-y-2.5 text-[13px] leading-relaxed text-slate-400">
            <li><span className="font-semibold text-slate-200">1 · Anomaly branch.</span> z_fused = w · z_PatchCore + (1 − w) · z_autoencoder; thr_fused = w · thr_PatchCore + (1 − w) · thr_autoencoder. Flag if z_fused ≥ thr_fused. Fused heatmap = w · map_PC / q99(map_PC) + (1 − w) · map_AE / q99(map_AE).</li>
            <li><span className="font-semibold text-slate-200">2 · Segmentation branch.</span> U-Net probability map thresholded at 0.50 and small connected components removed (min area 0.02% of the image).</li>
            <li><span className="font-semibold text-slate-200">3 · Detection branch.</span> YOLO11 boxes with confidence ≥ 0.25 are shown; any box with confidence ≥ 0.50 triggers a defect verdict and its defect type becomes the classification label.</li>
            <li><span className="font-semibold text-slate-200">4 · Verdict.</span> defect if anomaly flag OR detection flag; otherwise OK. When the anomaly branch fires without a confident YOLO detection the label is “unidentified anomaly”, keeping the two signals transparent.</li>
          </ol>
        </Card>
        <Card className="p-5">
          <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Database className="h-4 w-4 text-emerald-300" /> Artifacts on disk
          </div>
          <div className="space-y-1 font-mono text-[12px] text-slate-400">
            <div><span className="text-slate-500">artifacts/</span>anomaly/patchcore/&lt;category&gt;.pt</div>
            <div><span className="text-slate-500">artifacts/</span>anomaly/autoencoder/&lt;category&gt;.pt</div>
            <div><span className="text-slate-500">artifacts/</span>segmentation/unet_best.pt</div>
            <div><span className="text-slate-500">artifacts/</span>detection/yolo_best.pt</div>
            <div><span className="text-slate-500">artifacts/</span>detection/yolo/&lt;run&gt;/ (Ultralytics run)</div>
            <div><span className="text-slate-500">artifacts/</span>logs/ (fit, training curves, calibration)</div>
            <div><span className="text-slate-500">artifacts/</span>splits.json · yolo_dataset/ · defectlab.db · inference/</div>
            <div><span className="text-slate-500">results/</span>metrics.json · metrics.csv · tables.md · figures/</div>
          </div>
          <div className="mt-4 rounded-xl border border-edge bg-panel/60 px-3.5 py-2.5 text-[12px] leading-relaxed text-slate-400">
            Thresholds and hyperparameters are stored inside each checkpoint, so the API always reports exactly what ran. Full metric tables live in <span className="font-mono text-slate-300">results/tables.md</span> and the Benchmark tab.
            {bench?.segmentation_overall && (
              <span className="mt-1 block text-slate-300">
                Current supervised test split: U-Net good FP rate {fmtPct(bench.segmentation_overall.good_false_positive_rate)} · YOLO good FP rate {fmtPct(bench.detection_overall?.good_false_positive_rate)}.
              </span>
            )}
          </div>
        </Card>
      </div>
    </div>
  );
}

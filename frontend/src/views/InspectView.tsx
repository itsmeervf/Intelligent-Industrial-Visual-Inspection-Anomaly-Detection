import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CheckCircle2,
  Info,
  RefreshCw,
  ScanEye,
  ScanLine,
  ShieldAlert,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import {
  apiGet,
  apiPost,
  apiUpload,
  type CategoriesResponse,
  type CategoryInfo,
  type Prediction,
  type SampleItem,
  type SamplesResponse,
} from "../api";
import ResultPanel from "../components/ResultPanel";
import { Badge, Card, ErrorBox, LoadingBlock, SectionHeading, Spinner } from "../ui";

function ModelDots({ models }: { models: CategoryInfo["models"] }) {
  const items: { key: keyof CategoryInfo["models"]; label: string; cls: string }[] = [
    { key: "patchcore", label: "PC", cls: "bg-amber-400/15 text-amber-300" },
    { key: "unet_autoencoder", label: "AE", cls: "bg-violet-400/15 text-violet-300" },
    { key: "unet_segmentation", label: "UN", cls: "bg-cyan-400/15 text-cyan-300" },
    { key: "yolo", label: "YO", cls: "bg-sky-400/15 text-sky-300" },
  ];
  return (
    <span className="flex items-center gap-1">
      {items.map((it) => (
        <span
          key={it.key}
          title={`${it.key}: ${models[it.key] ? "available" : "not trained"}`}
          className={`rounded px-1 py-0.5 text-[9px] font-bold tracking-wide ${models[it.key] ? it.cls : "bg-slate-800/60 text-slate-600 line-through"}`}
        >
          {it.label}
        </span>
      ))}
    </span>
  );
}

export default function InspectView() {
  const [cats, setCats] = useState<CategoryInfo[]>([]);
  const [category, setCategory] = useState<string>("");
  const [loadingCats, setLoadingCats] = useState(true);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [loadingSamples, setLoadingSamples] = useState(false);
  const [result, setResult] = useState<Prediction | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [busy, setBusy] = useState<null | "sample" | "upload">(null);
  const [pendingSample, setPendingSample] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [catError, setCatError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [uploadName, setUploadName] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const objectUrlRef = useRef<string | null>(null);
  const resultRef = useRef<HTMLDivElement>(null);

  const loadCategories = useCallback(async () => {
    setLoadingCats(true);
    setCatError(null);
    try {
      const data = await apiGet<CategoriesResponse>("/api/categories");
      setCats(data.categories);
      setCategory((prev) => {
        if (prev) return prev;
        const ready = data.categories.find((c) => c.models.patchcore || c.models.unet_autoencoder);
        return (ready ?? data.categories[0])?.name ?? "";
      });
    } catch (e) {
      setCatError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoadingCats(false);
    }
  }, []);

  useEffect(() => {
    loadCategories();
  }, [loadCategories]);

  useEffect(() => {
    if (!category) return;
    let cancelled = false;
    setLoadingSamples(true);
    apiGet<SamplesResponse>(`/api/samples?category=${encodeURIComponent(category)}&limit=24`)
      .then((data) => {
        if (!cancelled) setSamples(data.samples);
      })
      .catch(() => {
        if (!cancelled) setSamples([]);
      })
      .finally(() => {
        if (!cancelled) setLoadingSamples(false);
      });
    return () => {
      cancelled = true;
    };
  }, [category]);

  useEffect(() => {
    return () => {
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, []);

  const activeCat = useMemo(() => cats.find((c) => c.name === category) ?? null, [cats, category]);
  const readyForCategory = Boolean(activeCat && (activeCat.models.patchcore || activeCat.models.unet_autoencoder));
  const anyModelReady = cats.some((c) => c.models.patchcore || c.models.unet_autoencoder);
  const allModelsTrained = Boolean(activeCat && activeCat.models.patchcore && activeCat.models.unet_autoencoder && activeCat.models.unet_segmentation && activeCat.models.yolo);

  const selectCategory = (name: string) => {
    if (name === category) return;
    setCategory(name);
    setResult(null);
    setPreview(null);
    setError(null);
    setUploadName(null);
  };

  const runSample = async (s: SampleItem) => {
    if (busy) return;
    setBusy("sample");
    setPendingSample(s.id);
    setError(null);
    setUploadName(null);
    setPreview(s.image_url);
    setResult(null);
    try {
      const res = await apiPost<Prediction>("/api/predict/sample", {
        category: s.category,
        defect: s.defect_type,
        filename: s.filename,
      });
      setResult(res);
      requestAnimationFrame(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" }));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
      setPendingSample(null);
    }
  };

  const runUpload = async (file: File) => {
    if (busy || !category) return;
    if (!file.type.startsWith("image/")) {
      setError(`"${file.name}" is not an image file. Use PNG, JPEG, BMP or WebP.`);
      return;
    }
    if (file.size > 30 * 1024 * 1024) {
      setError("Image is larger than 30 MB.");
      return;
    }
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    const url = URL.createObjectURL(file);
    objectUrlRef.current = url;
    setBusy("upload");
    setError(null);
    setResult(null);
    setPreview(url);
    setUploadName(file.name);
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("category", category);
      const res = await apiUpload<Prediction>("/api/predict", form);
      setResult(res);
      requestAnimationFrame(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" }));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) runUpload(file);
  };

  if (loadingCats) return <LoadingBlock label="Loading categories and models…" />;

  return (
    <div>
      <SectionHeading
        eyebrow="Inspection studio"
        title="Inspect a part"
        desc="Drop in an image or pick a real MVTec AD test sample. Four models run in one pass: unsupervised PatchCore + U-Net autoencoder (fused z-score), supervised U-Net segmentation and YOLO11 detection / classification."
        right={
          <div className="flex items-center gap-2">
            {anyModelReady ? (
              <Badge tone="emerald">
                <CheckCircle2 className="h-3 w-3" /> models loaded
              </Badge>
            ) : (
              <Badge tone="amber">
                <ShieldAlert className="h-3 w-3" /> no trained models yet
              </Badge>
            )}
            <button
              onClick={loadCategories}
              className="inline-flex items-center gap-1.5 rounded-lg border border-edge bg-panel2 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-edge2 hover:text-slate-100"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Refresh
            </button>
          </div>
        }
      />

      {catError && (
        <div className="mb-4">
          <ErrorBox message={catError} onRetry={loadCategories} />
        </div>
      )}

      {/* category selector */}
      <div className="mb-5 flex flex-wrap gap-2" data-testid="category-selector">
        {cats.map((c) => {
          const selected = c.name === category;
          const ready = c.models.patchcore || c.models.unet_autoencoder;
          return (
            <button
              key={c.name}
              onClick={() => selectCategory(c.name)}
              className={`group flex items-center gap-2.5 rounded-xl border px-3.5 py-2 text-left transition ${
                selected
                  ? "border-emerald-400/50 bg-emerald-400/10 shadow-[0_0_0_1px_rgba(52,211,153,0.15)]"
                  : "border-edge bg-panel/70 hover:border-edge2 hover:bg-panel2"
              }`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${ready ? "bg-emerald-400" : "bg-slate-600"}`} />
              <span className="flex flex-col">
                <span className={`text-sm font-semibold capitalize ${selected ? "text-emerald-100" : "text-slate-200"}`}>{c.name}</span>
                <span className="text-[10px] text-slate-500">
                  {c.test_defect} defects · {c.defect_types.length} types
                </span>
              </span>
              <ModelDots models={c.models} />
            </button>
          );
        })}
      </div>

      {!anyModelReady && (
        <div className="mb-5 flex flex-wrap items-start gap-3 rounded-2xl border border-amber-500/30 bg-amber-500/8 px-4 py-3.5 text-sm text-amber-100/90">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" />
          <div className="space-y-1 leading-relaxed">
            <p>
              The dataset is ready but no model checkpoints are loaded yet. Train the models from the project folder, then
              press <span className="font-semibold">Refresh</span>:
            </p>
            <code className="num inline-block rounded bg-black/30 px-2 py-1 text-xs text-amber-200">
              .venv\Scripts\python -m defectlab train-anomaly &amp;&amp; ... train-unet &amp;&amp; ... train-yolo
            </code>
          </div>
        </div>
      )}

      <div className="grid gap-5 xl:grid-cols-12">
        {/* ------------------------------- input ------------------------------- */}
        <div className="xl:col-span-4">
          <Card className="p-4">
            <div className="mb-3 flex items-center justify-between">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">1 · Provide an image</div>
              <span className="text-[11px] text-slate-500">category: <span className="font-semibold text-slate-300">{category || "–"}</span></span>
            </div>
            <div
              role="button"
              tabIndex={0}
              onClick={() => !busy && fileRef.current?.click()}
              onKeyDown={(e) => {
                if ((e.key === "Enter" || e.key === " ") && !busy) fileRef.current?.click();
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={onDrop}
              className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-4 py-7 text-center transition ${
                dragOver
                  ? "border-emerald-400/70 bg-emerald-400/10"
                  : "border-edge2/70 bg-panel/50 hover:border-emerald-400/40 hover:bg-panel2"
              } ${busy ? "pointer-events-none opacity-60" : ""}`}
              data-testid="dropzone"
            >
              <div className="mb-2.5 flex h-11 w-11 items-center justify-center rounded-2xl bg-emerald-400/10 text-emerald-300">
                <UploadCloud className="h-5 w-5" />
              </div>
              <div className="text-sm font-semibold text-slate-200">Drop an image or click to browse</div>
              <div className="mt-1 text-xs text-slate-500">PNG · JPEG · BMP · WebP — up to 30 MB</div>
              <input
                ref={fileRef}
                type="file"
                accept="image/*"
                data-testid="file-input"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) runUpload(f);
                  e.target.value = "";
                }}
              />
            </div>

            <div className="mb-2 mt-5 flex items-center justify-between">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">or test-set samples</div>
              <span className="text-[11px] text-slate-500">{samples.length} picked</span>
            </div>
            {activeCat && (
              <div className="mb-2.5 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-slate-500">
                <span><span className="num text-slate-300">{activeCat.train_good}</span> train-good</span>
                <span><span className="num text-slate-300">{activeCat.test_good}</span> test-good</span>
                <span><span className="num text-slate-300">{activeCat.test_defect}</span> test defects</span>
                {!allModelsTrained && <span className="text-amber-400/80">partial model coverage</span>}
              </div>
            )}
            {loadingSamples ? (
              <div className="grid grid-cols-4 gap-2">
                {Array.from({ length: 8 }).map((_, i) => (
                  <div key={i} className="shimmer aspect-square rounded-xl" />
                ))}
              </div>
            ) : (
              <div className="scroll-thin grid max-h-[430px] grid-cols-4 gap-2 overflow-y-auto pr-1 sm:grid-cols-6 xl:grid-cols-4 2xl:grid-cols-6" data-testid="sample-gallery">
                {samples.map((s) => {
                  const isPending = pendingSample === s.id;
                  const isShown = preview === s.image_url && !uploadName;
                  return (
                    <button
                      key={s.id}
                      onClick={() => runSample(s)}
                      disabled={Boolean(busy)}
                      title={`${s.defect_type} · ${s.filename}${s.is_good ? " (good)" : ""}`}
                      className={`group relative aspect-square overflow-hidden rounded-xl border transition ${
                        isShown ? "border-emerald-400/70 ring-2 ring-emerald-400/25" : "border-edge hover:border-edge2"
                      } ${busy && !isPending ? "opacity-50" : ""}`}
                    >
                      <img src={s.image_url} alt={`${s.defect_type} ${s.filename}`} loading="lazy" className="h-full w-full object-cover transition duration-300 group-hover:scale-105" />
                      <span
                        className={`absolute inset-x-0 bottom-0 truncate px-1.5 pb-1 pt-3 text-left text-[10px] font-semibold capitalize ${
                          s.is_good ? "bg-gradient-to-t from-emerald-950/90 to-transparent text-emerald-200" : "bg-gradient-to-t from-black/85 to-transparent text-amber-100"
                        }`}
                      >
                        {s.is_good ? "good" : s.defect_type}
                      </span>
                      {isPending && (
                        <span className="absolute inset-0 flex items-center justify-center bg-black/55">
                          <Spinner className="h-5 w-5 text-emerald-300" />
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            )}
            <p className="mt-3 flex items-start gap-1.5 text-[11px] leading-relaxed text-slate-500">
              <Info className="mt-0.5 h-3 w-3 shrink-0" />
              Samples are real MVTec AD test images with ground-truth labels and masks — results show whether the verdict and defect type were correct.
            </p>
          </Card>
        </div>

        {/* ------------------------------ output ------------------------------- */}
        <div className="xl:col-span-8" ref={resultRef}>
          {error && (
            <div className="mb-4">
              <ErrorBox message={error} />
            </div>
          )}

          {busy && (
            <Card className="overflow-hidden">
              <div className="grid gap-0 sm:grid-cols-5">
                <div className="relative flex min-h-[220px] items-center justify-center bg-[#04070d] sm:col-span-2">
                  {preview ? (
                    <img src={preview} alt="preview" className="max-h-[340px] w-full object-contain" />
                  ) : (
                    <ScanLine className="h-10 w-10 text-slate-700" />
                  )}
                  <div className="pointer-events-none absolute inset-0 bg-gradient-to-b from-emerald-400/0 via-emerald-400/15 to-emerald-400/0" />
                  <div className="scan-pulse absolute h-24 w-24 rounded-2xl border border-emerald-300/60" />
                </div>
                <div className="flex flex-col justify-center gap-3 p-5 sm:col-span-3">
                  <div className="flex items-center gap-2 text-sm font-semibold text-emerald-200">
                    <Spinner className="h-4 w-4" /> Running the inspection pipeline…
                  </div>
                  <div className="space-y-1.5 text-xs text-slate-400">
                    <div className="flex items-center gap-2"><ScanEye className="h-3.5 w-3.5 text-amber-300" /> PatchCore memory-bank matching + U-Net autoencoder reconstruction → fused z-score</div>
                    <div className="flex items-center gap-2"><Sparkles className="h-3.5 w-3.5 text-cyan-300" /> Supervised U-Net defect segmentation</div>
                    <div className="flex items-center gap-2"><ScanLine className="h-3.5 w-3.5 text-sky-300" /> YOLO11 detection &amp; defect-type classification</div>
                  </div>
                  <div className="num text-[11px] text-slate-500">{uploadName ? `uploading ${uploadName}` : "scoring test sample"}</div>
                </div>
              </div>
            </Card>
          )}

          {!busy && result && <ResultPanel result={result} />}

          {!busy && !result && (
            <Card className="relative overflow-hidden p-6 sm:p-8">
              <div className="pointer-events-none absolute -right-16 -top-16 h-56 w-56 rounded-full bg-emerald-400/10 blur-3xl" />
              <div className="relative">
                <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-edge bg-panel2/80 px-3 py-1 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
                  <Sparkles className="h-3.5 w-3.5 text-emerald-300" /> How the verdict is produced
                </div>
                <h2 className="text-xl font-semibold tracking-tight text-slate-100">Pick a sample or upload an image to start</h2>
                <p className="mt-1.5 max-w-2xl text-sm leading-relaxed text-slate-400">
                  Every inspection combines unsupervised anomaly detection, supervised segmentation and object detection into a
                  single verdict with a visual explanation you can inspect layer by layer.
                </p>
                <div className="mt-6 grid gap-3 md:grid-cols-2">
                  <Step
                    n="01"
                    title="Unsupervised anomaly detection"
                    tone="amber"
                    body="PatchCore (frozen WideResNet-50-2, coreset memory bank of normal patches) and a U-Net autoencoder (L1 + SSIM reconstruction error). Each model's score is converted to a z-score with statistics from held-out normal training images and fused (0.65 / 0.35). A pixel heatmap localises the anomaly."
                  />
                  <Step
                    n="02"
                    title="Supervised defect segmentation"
                    tone="cyan"
                    body="A U-Net trained on labelled defect masks (60/20/20 split of MVTec test defects) predicts a probability map and binary mask at the original resolution, with small components removed."
                  />
                  <Step
                    n="03"
                    title="Detection & classification"
                    tone="sky"
                    body="YOLO11s localises each defect with a bounding box and assigns a defect type (<category>__<defect>), also distinguishing normal parts (no boxes)."
                  />
                  <Step
                    n="04"
                    title="Fusion & decision rule"
                    tone="emerald"
                    body="Verdict = defect if the fused anomaly z-score reaches its calibrated threshold (99th percentile of normal training scores) OR YOLO reports a box with confidence ≥ 0.50. Otherwise the part is OK. Disagreements between signals stay visible in the result."
                  />
                </div>
                {!readyForCategory && category && (
                  <p className="mt-5 text-xs text-amber-300/80">
                    Heads-up: no anomaly model is trained for “{category}” yet, so anomaly outputs will be unavailable.
                  </p>
                )}
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

function Step({ n, title, body, tone }: { n: string; title: string; body: string; tone: "amber" | "cyan" | "sky" | "emerald" }) {
  const ring: Record<string, string> = {
    amber: "text-amber-300 bg-amber-400/10 border-amber-400/25",
    cyan: "text-cyan-300 bg-cyan-400/10 border-cyan-400/25",
    sky: "text-sky-300 bg-sky-400/10 border-sky-400/25",
    emerald: "text-emerald-300 bg-emerald-400/10 border-emerald-400/25",
  };
  return (
    <div className="rounded-2xl border border-edge bg-panel/50 p-4">
      <div className="flex items-center gap-2.5">
        <span className={`num rounded-lg border px-2 py-0.5 text-[11px] font-semibold ${ring[tone]}`}>{n}</span>
        <span className="text-sm font-semibold text-slate-100">{title}</span>
      </div>
      <p className="mt-2 text-[13px] leading-relaxed text-slate-400">{body}</p>
    </div>
  );
}

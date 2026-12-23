/** Typed API client and shared response types for the DefectLab backend. */

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function parseError(res: Response): Promise<ApiError> {
  let detail = res.statusText || `Request failed (${res.status})`;
  try {
    const body = await res.json();
    if (body && typeof body.detail === "string") detail = body.detail;
    else if (body && body.detail) detail = JSON.stringify(body.detail);
  } catch {
    /* not JSON */
  }
  return new ApiError(detail, res.status);
}

export async function apiGet<T>(path: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path);
  } catch {
    throw new ApiError("Cannot reach the DefectLab API. Is the server running on port 8000?", 0);
  }
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

export async function apiPost<T>(path: string, body: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError("Cannot reach the DefectLab API. Is the server running on port 8000?", 0);
  }
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

export async function apiUpload<T>(path: string, form: FormData): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, { method: "POST", body: form });
  } catch {
    throw new ApiError("Cannot reach the DefectLab API. Is the server running on port 8000?", 0);
  }
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

export async function apiDelete<T>(path: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, { method: "DELETE" });
  } catch {
    throw new ApiError("Cannot reach the DefectLab API. Is the server running on port 8000?", 0);
  }
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

// --------------------------------------------------------------------------- //
// Response types
// --------------------------------------------------------------------------- //

export interface Health {
  status: string;
  version: string;
  time: string;
  pipeline_loaded: boolean;
  load_error: string | null;
  device: string | null;
  device_type: string | null;
  ready: boolean;
  models: Record<string, { available: boolean; categories: number }>;
  benchmark_available: boolean;
}

export interface ModelFlags {
  patchcore: boolean;
  unet_autoencoder: boolean;
  unet_segmentation: boolean;
  yolo: boolean;
}

export interface CategoryInfo {
  name: string;
  train_good: number;
  test_good: number;
  test_defect: number;
  defect_types: { name: string; count: number }[];
  models: ModelFlags;
}

export interface CategoriesResponse {
  categories: CategoryInfo[];
  fusion_weight_patchcore: number;
}

export interface SampleItem {
  id: string;
  category: string;
  defect_type: string;
  is_good: boolean;
  filename: string;
  image_url: string;
  mask_url: string | null;
}

export interface SamplesResponse {
  category: string;
  samples: SampleItem[];
}

export interface ModelScore {
  score: number;
  z: number;
  threshold: number;
  threshold_z: number;
  is_anomalous: boolean;
}

export interface AnomalyInfo {
  available: boolean;
  score: number;
  threshold: number;
  is_anomalous: boolean;
  ratio: number | null;
  display_score: number;
  confidence: number;
  method: string;
  models: {
    patchcore: ModelScore | null;
    unet_autoencoder: ModelScore | null;
  };
  weights: { patchcore: number; unet_autoencoder: number };
  threshold_basis: string;
}

export interface SegmentationInfo {
  available: boolean;
  area_px: number;
  area_ratio: number;
  bbox: number[] | null;
  threshold?: number;
  overlaps_anomaly?: boolean;
}

export interface Detection {
  defect_type: string;
  category: string;
  class_name: string;
  confidence: number;
  bbox: number[];
}

export interface GroundTruth {
  defect_type: string;
  is_good: boolean;
  expected_verdict: "ok" | "defect";
  verdict_correct: boolean;
  classification_correct: boolean;
  mask_url: string | null;
  source: string;
}

export interface Overlays {
  original: string | null;
  heatmap: string | null;
  segmentation: string | null;
  detection: string | null;
  combined: string | null;
}

export interface Prediction {
  id: string;
  created_at: string;
  filename: string;
  category: string;
  image_size: [number, number];
  verdict: "ok" | "defect";
  agreement: string;
  confidence: number;
  classification: {
    label: string;
    defect_type: string | null;
    category: string | null;
    confidence: number;
    source: string;
  };
  anomaly: AnomalyInfo;
  segmentation: SegmentationInfo;
  detections: Detection[];
  signals: { anomaly: boolean; detection: boolean; segmentation_area_ratio: number };
  latency_ms: Record<string, number>;
  overlays: Overlays;
  ground_truth: GroundTruth | null;
  sample?: { defect: string; filename: string };
}

export interface HistoryItem {
  id: string;
  created_at: string;
  filename: string;
  category: string;
  verdict: string;
  agreement: string;
  defect_type: string | null;
  confidence: number;
  anomaly_score: number;
  anomaly_threshold: number;
  latency_ms: number;
  thumbnail_url: string;
}

export interface HistoryStats {
  total: number;
  defect: number;
  ok: number;
  by_category: Record<string, number>;
  avg_latency_ms: number | null;
}

export interface HistoryResponse {
  items: HistoryItem[];
  total: number;
  stats: HistoryStats;
}

export interface RuntimeModel<T = Record<string, unknown>> {
  available: boolean;
  categories: string[];
  details: T;
}

export interface RuntimeDescription {
  device: string;
  device_type: string;
  fusion_patchcore_weight: number;
  models: {
    patchcore: RuntimeModel<Record<string, { bank_size: number; threshold: number; threshold_z: number; backbone: string; image_size: number }>>;
    unet_autoencoder: RuntimeModel<Record<string, { threshold: number; threshold_z: number; num_parameters: number; image_size: number }>>;
    unet_segmentation: RuntimeModel<{ num_parameters?: number; image_size?: number }>;
    yolo: RuntimeModel<{ weights?: string | null; num_classes?: number; imgsz?: number | null }>;
  };
  errors: string[];
  ready: boolean;
}

export interface ModelsResponse {
  runtime: RuntimeDescription | null;
  load_error: string | null;
  benchmark: null | {
    generated_at: string | null;
    unsupervised_macro: Record<string, Record<string, number | null>> | null;
    segmentation_overall: Record<string, number | null> | null;
    detection_overall: Record<string, number | null> | null;
    models: Record<string, unknown> | null;
    protocols: Record<string, string> | null;
    system: Record<string, unknown> | null;
    dataset: Record<string, unknown> | null;
  };
}

export interface BenchmarkResponse {
  generated_at: string;
  project: string;
  dataset: { name: string; categories: string[]; source: string; license: string; num_classes: number };
  devices: string;
  protocols: Record<string, string>;
  unsupervised: {
    per_category: Record<string, Record<string, Record<string, number | null>>>;
    macro: Record<string, Record<string, number | null>>;
    n_categories: number;
  };
  supervised: {
    segmentation: { overall: Record<string, number | null>; per_category: Record<string, Record<string, number | null>> };
    detection: { overall: Record<string, number | null>; per_category: Record<string, Record<string, number | null>> };
  };
  models: Record<string, any>;
  system: Record<string, any>;
  evaluation_seconds: number;
  figures: { name: string; url: string; caption: string }[];
}

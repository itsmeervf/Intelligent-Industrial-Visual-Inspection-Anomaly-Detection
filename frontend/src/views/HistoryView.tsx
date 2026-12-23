import { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  Clock,
  Eye,
  Gauge,
  History as HistoryIcon,
  Image as ImageIcon,
  RefreshCw,
  ShieldAlert,
  Trash2,
  X,
} from "lucide-react";
import { apiDelete, apiGet, type HistoryResponse, type Prediction } from "../api";
import ResultPanel from "../components/ResultPanel";
import { Badge, Card, ErrorBox, LoadingBlock, SectionHeading, Spinner, StatTile, fmtDate, fmtNum, fmtPct } from "../ui";

export default function HistoryView({ onGoInspect }: { onGoInspect: () => void }) {
  const [data, setData] = useState<HistoryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [detail, setDetail] = useState<Prediction | null>(null);
  const [detailLoading, setDetailLoading] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await apiGet<HistoryResponse>("/api/history?limit=60"));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const openDetail = async (id: string) => {
    setDetailLoading(id);
    try {
      setDetail(await apiGet<Prediction>(`/api/history/${encodeURIComponent(id)}`));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setDetailLoading(null);
    }
  };

  const removeOne = async (id: string) => {
    setDeleting(id);
    try {
      await apiDelete(`/api/history/${encodeURIComponent(id)}`);
      if (detail?.id === id) setDetail(null);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setDeleting(null);
    }
  };

  const clearAll = async () => {
    if (!window.confirm("Delete all inspection history? This cannot be undone.")) return;
    try {
      await apiDelete("/api/history");
      setDetail(null);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  if (loading && !data) return <LoadingBlock label="Loading inspection history…" />;

  const stats = data?.stats;
  const items = data?.items ?? [];
  const flagged = stats?.total ? stats.defect / stats.total : 0;

  return (
    <div>
      <SectionHeading
        eyebrow="Audit trail"
        title="Inspection history"
        desc="Every prediction made through the API or this UI is stored locally (SQLite) with its full report and overlays. Click a row to reopen the complete result."
        right={
          <div className="flex items-center gap-2">
            <button
              onClick={load}
              className="inline-flex items-center gap-1.5 rounded-lg border border-edge bg-panel2 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-edge2 hover:text-slate-100"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Refresh
            </button>
            {items.length > 0 && (
              <button
                onClick={clearAll}
                className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-200 transition hover:bg-rose-500/20"
              >
                <Trash2 className="h-3.5 w-3.5" /> Clear all
              </button>
            )}
          </div>
        }
      />

      {error && (
        <div className="mb-4">
          <ErrorBox message={error} onRetry={load} />
        </div>
      )}

      <div className="mb-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile label="Total inspections" value={stats?.total ?? 0} sub="stored in artifacts/defectlab.db" icon={<HistoryIcon className="h-5 w-5" />} tone="sky" />
        <StatTile label="Flagged defects" value={stats?.defect ?? 0} sub={`${fmtPct(flagged)} of inspected parts`} icon={<ShieldAlert className="h-5 w-5" />} tone="rose" />
        <StatTile label="Passed (OK)" value={stats?.ok ?? 0} sub={`${fmtPct(stats?.total ? stats.ok / stats.total : 0)} of inspected parts`} icon={<CheckCircle2 className="h-5 w-5" />} tone="emerald" />
        <StatTile label="Average latency" value={stats?.avg_latency_ms != null ? `${stats.avg_latency_ms.toFixed(0)} ms` : "–"} sub="full pipeline per image" icon={<Clock className="h-5 w-5" />} tone="amber" />
      </div>

      {items.length === 0 ? (
        <Card className="flex flex-col items-center justify-center px-6 py-16 text-center">
          <div className="mb-3 flex h-14 w-14 items-center justify-center rounded-2xl bg-slate-700/30 text-slate-400">
            <ImageIcon className="h-6 w-6" />
          </div>
          <div className="text-base font-semibold text-slate-200">No inspections yet</div>
          <p className="mt-1 max-w-md text-sm text-slate-500">Run a prediction from the Inspect tab — upload a part image or click one of the MVTec AD test samples — and it will show up here.</p>
          <button
            onClick={onGoInspect}
            className="mt-4 inline-flex items-center gap-2 rounded-xl bg-emerald-400/15 px-4 py-2 text-sm font-semibold text-emerald-200 ring-1 ring-emerald-400/30 transition hover:bg-emerald-400/25"
          >
            <Gauge className="h-4 w-4" /> Go to Inspect
          </button>
        </Card>
      ) : (
        <Card className="overflow-hidden">
          <div className="scroll-thin overflow-x-auto">
            <table className="w-full min-w-[980px] text-sm">
              <thead>
                <tr className="border-b border-edge text-left text-[11px] uppercase tracking-wider text-slate-500">
                  <th className="px-4 py-2.5 font-semibold">Part</th>
                  <th className="px-3 py-2.5 font-semibold">When</th>
                  <th className="px-3 py-2.5 font-semibold">Verdict</th>
                  <th className="px-3 py-2.5 font-semibold">Label / defect type</th>
                  <th className="px-3 py-2.5 text-right font-semibold">Confidence</th>
                  <th className="px-3 py-2.5 text-right font-semibold">Anomaly z / thr</th>
                  <th className="px-3 py-2.5 text-right font-semibold">Latency</th>
                  <th className="px-3 py-2.5 text-right font-semibold">Actions</th>
                </tr>
              </thead>
              <tbody>
                {items.map((it) => {
                  const defect = it.verdict === "defect";
                  return (
                    <tr key={it.id} className="border-b border-edge/60 transition last:border-0 hover:bg-panel2/40">
                      <td className="px-4 py-2.5">
                        <div className="flex items-center gap-3">
                          <img
                            src={it.thumbnail_url}
                            alt={it.filename}
                            loading="lazy"
                            className="h-11 w-11 rounded-lg border border-edge object-cover"
                            onError={(e) => {
                              (e.currentTarget as HTMLImageElement).style.visibility = "hidden";
                            }}
                          />
                          <div className="min-w-0">
                            <div className="max-w-[220px] truncate text-[13px] font-medium text-slate-200" title={it.filename}>{it.filename}</div>
                            <div className="text-[11px] capitalize text-slate-500">{it.category.replace(/_/g, " ")}</div>
                          </div>
                        </div>
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 text-xs text-slate-400">{fmtDate(it.created_at)}</td>
                      <td className="px-3 py-2.5">
                        {defect ? <Badge tone="rose">defect</Badge> : <Badge tone="emerald">ok</Badge>}
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="text-[13px] font-medium capitalize text-slate-200">{(it.defect_type ?? "good").replace(/_/g, " ")}</div>
                        <div className="text-[11px] text-slate-500">{it.agreement}</div>
                      </td>
                      <td className="num px-3 py-2.5 text-right text-slate-200">{fmtPct(it.confidence)}</td>
                      <td className="num px-3 py-2.5 text-right text-slate-300">
                        {fmtNum(it.anomaly_score, 2)} <span className="text-slate-500">/ {fmtNum(it.anomaly_threshold, 2)}</span>
                      </td>
                      <td className="num px-3 py-2.5 text-right text-slate-300">{it.latency_ms ? `${it.latency_ms.toFixed(0)} ms` : "–"}</td>
                      <td className="px-3 py-2.5">
                        <div className="flex items-center justify-end gap-1.5">
                          <button
                            onClick={() => openDetail(it.id)}
                            disabled={detailLoading === it.id}
                            className="inline-flex items-center gap-1 rounded-lg border border-edge bg-panel2 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-400/40 hover:text-cyan-200"
                            title="View full report"
                          >
                            {detailLoading === it.id ? <Spinner className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />} View
                          </button>
                          <button
                            onClick={() => removeOne(it.id)}
                            disabled={deleting === it.id}
                            className="inline-flex items-center rounded-lg border border-edge bg-panel2 p-1.5 text-slate-400 transition hover:border-rose-400/40 hover:text-rose-300"
                            title="Delete inspection"
                          >
                            {deleting === it.id ? <Spinner className="h-3.5 w-3.5" /> : <Trash2 className="h-3.5 w-3.5" />}
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="border-t border-edge px-4 py-2.5 text-[11px] text-slate-500">
            Showing {items.length} of {data?.total ?? items.length} stored inspections, newest first.
          </div>
        </Card>
      )}

      {detail && (
        <div className="fixed inset-0 z-50 overflow-y-auto bg-black/75 p-3 backdrop-blur-sm sm:p-6" onClick={() => setDetail(null)} role="dialog">
          <div className="mx-auto max-w-6xl" onClick={(e) => e.stopPropagation()}>
            <div className="mb-3 flex items-center justify-between gap-3">
              <div className="rounded-xl border border-edge2 bg-panel px-3.5 py-2 text-xs text-slate-300">
                <span className="font-semibold text-slate-100">Stored report</span> · <span className="num">{detail.id}</span>
              </div>
              <button
                onClick={() => setDetail(null)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-edge2 bg-panel px-3.5 py-2 text-xs font-medium text-slate-300 transition hover:text-white"
              >
                <X className="h-4 w-4" /> Close
              </button>
            </div>
            <ResultPanel result={detail} />
          </div>
        </div>
      )}
    </div>
  );
}

import type { ReactNode } from "react";
import { AlertTriangle, Loader2, RefreshCw } from "lucide-react";

export function fmtNum(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return v.toFixed(digits);
}

/** Format a 0..1 ratio as a percentage. */
export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return `${(v * 100).toFixed(digits)}%`;
}

export function fmtMs(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${v.toFixed(0)} ms`;
}

export function fmtDate(iso: string | null | undefined): string {
  if (!iso) return "–";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function humanize(value: string): string {
  return value.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

type Tone = "emerald" | "rose" | "amber" | "cyan" | "violet" | "slate" | "sky";

const BADGE_STYLES: Record<Tone, string> = {
  emerald: "bg-emerald-500/12 text-emerald-300 ring-emerald-400/30",
  rose: "bg-rose-500/12 text-rose-300 ring-rose-400/30",
  amber: "bg-amber-500/12 text-amber-300 ring-amber-400/30",
  cyan: "bg-cyan-500/12 text-cyan-300 ring-cyan-400/30",
  violet: "bg-violet-500/12 text-violet-300 ring-violet-400/30",
  sky: "bg-sky-500/12 text-sky-300 ring-sky-400/30",
  slate: "bg-slate-500/12 text-slate-300 ring-slate-400/25",
};

export function Badge({
  tone = "slate",
  children,
  className = "",
}: {
  tone?: Tone;
  children: ReactNode;
  className?: string;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider ring-1 ring-inset ${BADGE_STYLES[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <div className={`card ${className}`}>{children}</div>;
}

export function SectionHeading({
  eyebrow,
  title,
  desc,
  right,
}: {
  eyebrow: string;
  title: string;
  desc?: string;
  right?: ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <div className="mb-1.5 flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.18em] text-emerald-400/90">
          <span className="h-1 w-6 rounded-full bg-emerald-400" />
          {eyebrow}
        </div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-50 sm:text-[28px]">{title}</h1>
        {desc && <p className="mt-1.5 max-w-3xl text-sm leading-relaxed text-slate-400">{desc}</p>}
      </div>
      {right}
    </div>
  );
}

export function StatTile({
  label,
  value,
  sub,
  icon,
  tone = "slate",
}: {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  icon?: ReactNode;
  tone?: Tone;
}) {
  const iconStyle: Record<Tone, string> = {
    emerald: "bg-emerald-500/12 text-emerald-300",
    rose: "bg-rose-500/12 text-rose-300",
    amber: "bg-amber-500/12 text-amber-300",
    cyan: "bg-cyan-500/12 text-cyan-300",
    violet: "bg-violet-500/12 text-violet-300",
    sky: "bg-sky-500/12 text-sky-300",
    slate: "bg-slate-500/12 text-slate-300",
  };
  return (
    <div className="card-flat flex items-center gap-3.5 px-4 py-3.5">
      {icon && <div className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${iconStyle[tone]}`}>{icon}</div>}
      <div className="min-w-0">
        <div className="truncate text-[11px] font-semibold uppercase tracking-wider text-slate-400">{label}</div>
        <div className="num mt-0.5 truncate text-xl font-semibold text-slate-50">{value}</div>
        {sub && <div className="mt-0.5 truncate text-xs text-slate-400">{sub}</div>}
      </div>
    </div>
  );
}

export function Spinner({ className = "h-4 w-4" }: { className?: string }) {
  return <Loader2 className={`${className} animate-spin`} />;
}

export function LoadingBlock({ label = "Loading…" }: { label?: string }) {
  return (
    <Card className="flex items-center justify-center gap-3 px-6 py-16 text-sm text-slate-400">
      <Spinner className="h-5 w-5 text-emerald-400" />
      {label}
    </Card>
  );
}

export function ErrorBox({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-500/30 bg-rose-500/8 px-4 py-3.5 text-sm text-rose-200">
      <div className="flex items-start gap-2.5">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-300" />
        <span className="leading-relaxed">{message}</span>
      </div>
      {onRetry && (
        <button
          onClick={onRetry}
          className="inline-flex items-center gap-1.5 rounded-lg border border-rose-400/30 bg-rose-500/10 px-3 py-1.5 text-xs font-semibold text-rose-100 transition hover:bg-rose-500/20"
        >
          <RefreshCw className="h-3.5 w-3.5" /> Retry
        </button>
      )}
    </div>
  );
}

export function MiniBar({ value, tone = "emerald" }: { value: number; tone?: "emerald" | "amber" | "cyan" | "rose" | "violet" }) {
  const toneBg: Record<string, string> = {
    emerald: "bg-emerald-400",
    amber: "bg-amber-400",
    cyan: "bg-cyan-400",
    rose: "bg-rose-400",
    violet: "bg-violet-400",
  };
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-700/50">
      <div className={`h-full rounded-full ${toneBg[tone]} transition-all duration-500`} style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} />
    </div>
  );
}

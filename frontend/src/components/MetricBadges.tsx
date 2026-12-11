import React from "react";

export function CoverageBadge({
  status,
  score,
}: {
  status: "covered" | "partial" | "missing";
  score?: number;
}) {
  const styles =
    status === "covered"
      ? "bg-sky-100 text-sky-800 border-sky-200"
      : status === "partial"
      ? "bg-indigo-100 text-indigo-800 border-indigo-200"
      : "bg-slate-100 text-slate-600 border-slate-200";

  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${styles}`}>
      <span className="uppercase tracking-wide">{status}</span>
      {typeof score === "number" && score > 0 && (
        <span className="font-mono text-[11px] opacity-80">{(score * 100).toFixed(0)}%</span>
      )}
    </span>
  );
}

export function CompletionBar({ pct }: { pct: number }) {
  const clamped = Math.max(0, Math.min(100, pct));
  return (
    <div className="flex items-center gap-2">
      <div className="h-2 w-24 overflow-hidden rounded-full bg-teal-100">
        <div
          className="h-full rounded-full bg-teal-600 transition-all duration-300"
          style={{ width: `${clamped}%` }}
        />
      </div>
      <span className="font-mono text-xs font-medium text-teal-800">{clamped.toFixed(0)}%</span>
    </div>
  );
}

export function MasteryBadge({
  status,
  score,
}: {
  status: "not_assessed" | "weak" | "developing" | "mastered" | string;
  score?: number | null;
}) {
  if (status === "not_assessed" || score === null || score === undefined) {
    return (
      <span className="inline-flex items-center rounded-full border border-slate-200 bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
        Not Assessed
      </span>
    );
  }

  const styles =
    status === "mastered"
      ? "bg-emerald-100 text-emerald-800 border-emerald-200"
      : status === "developing"
      ? "bg-amber-100 text-amber-800 border-amber-200"
      : "bg-rose-100 text-rose-800 border-rose-200";

  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${styles}`}>
      <span className="capitalize">{status}</span>
      <span className="font-mono text-[11px]">{(score * 100).toFixed(0)}%</span>
    </span>
  );
}

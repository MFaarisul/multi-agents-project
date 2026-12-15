import { AlertTriangle, Code2, Pin, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { runQuery } from "../api";
import { useDashboard } from "../store";
import type { QueryResult, Widget } from "../types";
import ChartRenderer from "./ChartRenderer";

interface Props {
  widget: Widget;
  labels: Record<string, string>;
}

export default function WidgetCard({ widget, labels }: Props) {
  const filters = useDashboard((s) => s.filters);
  const focusedWidget = useDashboard((s) => s.focusedWidget);
  const focusNonce = useDashboard((s) => s.focusNonce);
  const unpin = useDashboard((s) => s.unpin);
  const [result, setResult] = useState<QueryResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [showSql, setShowSql] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const isStatic = Boolean(widget.rows);

  useEffect(() => {
    if (isStatic) {
      setResult({ rows: widget.rows!, sql: "", ignored_filters: [] });
      setLoading(false);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    runQuery(widget.query, filters, controller.signal)
      .then((r) => {
        setResult(r);
        setError(null);
      })
      .catch((e) => {
        if (e.name !== "AbortError") setError(e.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [widget, filters, isStatic]);

  const focused = focusedWidget === widget.id;
  useEffect(() => {
    if (focused) ref.current?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [focused, focusNonce]);

  const isKpi = widget.chart.type === "kpi";
  return (
    <div
      ref={ref}
      key={focused ? focusNonce : undefined}
      className={`group relative rounded-xl border bg-white p-4 transition-colors ${
        focused ? "focus-pulse border-indigo-400" : "border-slate-200"
      } ${widget.size === "full" ? "lg:col-span-2" : ""}`}
    >
      <div className="mb-2 flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className={`truncate font-medium text-slate-700 ${isKpi ? "text-xs" : "text-sm"}`}>
            {widget.pinned && <Pin className="mr-1 inline h-3 w-3 text-indigo-500" />}
            {widget.title}
          </h3>
          {!isKpi && <p className="truncate text-xs text-slate-400">{widget.description}</p>}
        </div>
        <div className="flex shrink-0 items-center gap-1 opacity-0 transition-opacity group-hover:opacity-100">
          {result?.sql && (
            <button onClick={() => setShowSql((v) => !v)} title="Show SQL" className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700">
              <Code2 className="h-3.5 w-3.5" />
            </button>
          )}
          {widget.pinned && (
            <button onClick={() => unpin(widget.id)} title="Remove" className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700">
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {loading && !result ? (
        <div className={`animate-pulse rounded-lg bg-slate-100 ${isKpi ? "h-9" : "h-60"}`} />
      ) : error ? (
        <p className="text-sm text-rose-500">{error}</p>
      ) : (
        <div className={loading ? "opacity-50 transition-opacity" : "transition-opacity"}>
          <ChartRenderer spec={widget.chart} rows={result?.rows ?? []} labels={labels} />
        </div>
      )}

      {!!result?.ignored_filters.length && (
        <p className="mt-2 flex items-center gap-1 text-[11px] text-amber-600" title={result.ignored_filters.join("\n")}>
          <AlertTriangle className="h-3 w-3" />
          {result.ignored_filters.length === 1 ? "1 filter not applicable" : `${result.ignored_filters.length} filters not applicable`}
        </p>
      )}
      {isStatic && <p className="mt-2 text-[11px] text-slate-400">Snapshot from chat — does not follow filters</p>}
      {showSql && result?.sql && (
        <pre className="mt-3 max-h-48 overflow-auto rounded-lg bg-slate-900 p-3 text-[11px] leading-relaxed text-slate-100">{result.sql}</pre>
      )}
    </div>
  );
}

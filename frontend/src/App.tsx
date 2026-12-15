import { BarChart3 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { fetchMeta } from "./api";
import ChatWidget from "./components/ChatWidget";
import FilterBar from "./components/FilterBar";
import WidgetCard from "./components/WidgetCard";
import { useDashboard } from "./store";
import type { Meta } from "./types";

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [error, setError] = useState<string | null>(null);
  const pinned = useDashboard((s) => s.pinned);

  useEffect(() => {
    fetchMeta().then(setMeta).catch((e) => setError(e.message));
  }, []);

  const labels = useMemo(
    () => Object.fromEntries(Object.entries(meta?.metrics ?? {}).map(([k, m]) => [k, m.label])),
    [meta],
  );

  const kpis = meta?.widgets.filter((w) => w.size === "kpi") ?? [];
  const charts = [...(meta?.widgets.filter((w) => w.size !== "kpi") ?? []), ...pinned];

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/85 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-6 py-3">
          <div className="flex items-center gap-2.5">
            <div className="rounded-lg bg-indigo-600 p-1.5 text-white">
              <BarChart3 className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-sm font-semibold text-slate-900">Apex Dynamics</h1>
              <p className="text-[11px] text-slate-400">Business performance · multi-agent analytics</p>
            </div>
          </div>
          {meta && <FilterBar meta={meta} />}
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-4 px-6 py-6">
        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
            Could not reach the API: {error}
          </div>
        )}
        {!meta && !error && <div className="h-28 animate-pulse rounded-xl bg-slate-100" />}

        <section className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
          {kpis.map((w) => (
            <WidgetCard key={w.id} widget={w} labels={labels} />
          ))}
        </section>

        <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {charts.map((w) => (
            <WidgetCard key={w.id} widget={w} labels={labels} />
          ))}
        </section>

        <p className="pt-4 text-center text-[11px] text-slate-400">
          Every widget is a semantic-layer query — the assistant computes metrics with the same definitions.
        </p>
      </main>

      <ChatWidget labels={labels} />
    </div>
  );
}

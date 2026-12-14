import { AlertTriangle, ChevronRight, Database, FileDown, Lightbulb, Pin, SlidersHorizontal } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { humanize } from "../format";
import { useDashboard } from "../store";
import type { ChatResult, DashboardAction, Widget } from "../types";
import AgentTrace, { type NodeStatus } from "./AgentTrace";
import ChartRenderer, { DataTable } from "./ChartRenderer";

export interface ChatMsg {
  id: string;
  role: "user" | "assistant";
  text?: string;
  nodes: Record<string, NodeStatus>;
  actions?: DashboardAction[];
  images?: string[];
  result?: ChatResult;
  error?: string;
  pending?: boolean;
}

interface Props {
  msg: ChatMsg;
  labels: Record<string, string>;
  onAsk: (q: string) => void;
}

export default function ChatMessage({ msg, labels, onAsk }: Props) {
  const pin = useDashboard((s) => s.pin);

  if (msg.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-indigo-600 px-3.5 py-2 text-sm text-white">{msg.text}</div>
      </div>
    );
  }

  const r = msg.result;
  const showChart = r?.chart_spec && r.data?.length;
  // Figures the answer did not reference inline are shown only for document
  // answers; on data answers the closest report figures are usually unrelated.
  const extraImages =
    r && !r.data?.length
      ? (r.images ?? []).filter((url) => !r.final_response?.includes(url))
      : [];

  const pinChart = () => {
    if (!r?.chart_spec || !r.data) return;
    const widget: Widget = {
      id: `pin_${Date.now()}`,
      title: r.chart_spec.title,
      description: "Pinned from chat",
      size: "half",
      chart: r.chart_spec,
      query: r.semantic_query ?? { metrics: [] },
      // Semantic answers stay live (they re-query with the dashboard filters);
      // free-form SQL answers are pinned as a snapshot.
      rows: r.sql_strategy === "semantic" && r.semantic_query ? undefined : r.data,
    };
    pin(widget);
  };

  return (
    <div className="max-w-full rounded-2xl rounded-bl-sm border border-slate-200 bg-white px-3.5 py-3 text-sm text-slate-700">
      <AgentTrace nodes={msg.nodes} />

      {msg.actions?.length ? <ActionNote actions={msg.actions} /> : null}

      {msg.error && <p className="text-rose-600">{msg.error}</p>}
      {msg.pending && !r && !msg.error && <p className="text-slate-400">Thinking…</p>}

      {r?.final_response && (
        <div className="markdown leading-relaxed">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{r.final_response}</ReactMarkdown>
        </div>
      )}

      {showChart && (
        <div className="mt-3 rounded-xl border border-slate-100 p-2">
          {r.chart_spec!.type === "table" ? (
            <DataTable rows={r.data!} />
          ) : (
            <>
              <p className="mb-1 px-1 text-xs font-medium text-slate-500">{r.chart_spec!.title}</p>
              <ChartRenderer spec={r.chart_spec!} rows={r.data!} height={200} labels={labels} />
            </>
          )}
          <button onClick={pinChart} className="mt-1 flex items-center gap-1 rounded px-1.5 py-1 text-[11px] text-indigo-600 hover:bg-indigo-50">
            <Pin className="h-3 w-3" /> Pin to dashboard
          </button>
        </div>
      )}

      {r?.insights && (
        <div className="mt-3 rounded-xl bg-amber-50/60 p-3">
          <p className="mb-1 flex items-center gap-1 text-xs font-semibold text-amber-800">
            <Lightbulb className="h-3.5 w-3.5" /> Insights
          </p>
          <ul className="space-y-1 text-xs text-slate-700">
            {r.insights.insights.map((s, i) => (
              <li key={i}>• {s}</li>
            ))}
            {r.insights.anomalies.map((s, i) => (
              <li key={`a${i}`} className="text-amber-700">
                <AlertTriangle className="mr-1 inline h-3 w-3" />
                {s}
              </li>
            ))}
          </ul>
        </div>
      )}

      {extraImages.length > 0 && (
        <div className="mt-3 grid grid-cols-2 gap-2">
          {extraImages.map((url) => (
            <a key={url} href={url} target="_blank" rel="noreferrer">
              <img src={url} alt="Retrieved figure" className="rounded-lg border border-slate-200" />
            </a>
          ))}
        </div>
      )}

      {!!r?.ignored_filters.length && (
        <p className="mt-2 text-[11px] text-amber-600">Not applied: {r.ignored_filters.join(", ")}</p>
      )}

      {r?.pdf_file_path && (
        <a
          href={`/api/v1/reports/${r.pdf_file_path.split("/").pop()}`}
          className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs text-white hover:bg-slate-700"
        >
          <FileDown className="h-3.5 w-3.5" /> Download PDF report
        </a>
      )}

      {r?.executed_sql && (
        <details className="group mt-3">
          <summary className="flex cursor-pointer list-none items-center gap-1.5 text-[11px] text-slate-500">
            <ChevronRight className="h-3 w-3 transition-transform group-open:rotate-90" />
            <Database className="h-3 w-3" /> SQL
            <span
              className={`rounded-full px-1.5 py-px text-[10px] font-medium ${
                r.sql_strategy === "semantic" ? "bg-emerald-50 text-emerald-700" : "bg-sky-50 text-sky-700"
              }`}
              title={r.sql_strategy === "semantic" ? "Compiled by the semantic layer" : "Generated free-form by the LLM"}
            >
              {r.sql_strategy === "semantic" ? "semantic layer" : "free-form"}
            </span>
          </summary>
          <pre className="mt-2 max-h-56 overflow-auto rounded-lg bg-slate-900 p-3 text-[11px] leading-relaxed text-slate-100">
            {r.executed_sql}
          </pre>
        </details>
      )}

      {!!r?.follow_up_questions.length && (
        <div className="mt-3 flex flex-col items-start gap-1.5">
          {r.follow_up_questions.map((q) => (
            <button
              key={q}
              onClick={() => onAsk(q)}
              className="rounded-full border border-indigo-200 px-2.5 py-1 text-left text-xs text-indigo-700 hover:bg-indigo-50"
            >
              {q}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function ActionNote({ actions }: { actions: DashboardAction[] }) {
  const parts = actions.map((a) => {
    if (a.type === "reset_filters") return "filters reset";
    if (a.type === "focus_widget") return `showing ${humanize(a.widget_id ?? "")}`;
    return Object.entries(a.filters ?? {})
      .map(([k, v]) => `${humanize(k)} = ${Array.isArray(v) ? (v.length ? v.join(", ") : "All") : v ?? "any"}`)
      .join("; ");
  });
  return (
    <p className="mb-2 flex items-center gap-1.5 rounded-lg bg-indigo-50 px-2 py-1 text-[11px] text-indigo-700">
      <SlidersHorizontal className="h-3 w-3" /> Dashboard updated: {parts.join(" · ")}
    </p>
  );
}

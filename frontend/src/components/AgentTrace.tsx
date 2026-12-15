import { Check, Loader2 } from "lucide-react";

export type NodeStatus = "running" | "done";

const LABELS: Record<string, string> = {
  supervisor: "Supervisor",
  qa_rag: "Retrieval",
  supervisor_evaluator: "Evaluator",
  text_to_sql: "Text-to-SQL",
  insight: "Insight",
  visualization: "Visualization",
  synthesis: "Synthesis",
};
const ORDER = Object.keys(LABELS);

/** Live view of which agents ran for this answer (parallel ones spin together). */
export default function AgentTrace({ nodes }: { nodes: Record<string, NodeStatus> }) {
  const steps = ORDER.filter((n) => nodes[n]);
  if (!steps.length) return null;
  return (
    <div className="mb-2 flex flex-wrap items-center gap-1">
      {steps.map((node, i) => {
        const parallel = node === "visualization" && nodes.insight;
        return (
          <span key={node} className="flex items-center gap-1">
            {i > 0 && <span className="text-[10px] text-slate-300">{parallel ? "∥" : "→"}</span>}
            <span
              className={`flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
                nodes[node] === "running" ? "bg-indigo-50 text-indigo-600" : "bg-slate-100 text-slate-500"
              }`}
            >
              {nodes[node] === "running" ? <Loader2 className="h-2.5 w-2.5 animate-spin" /> : <Check className="h-2.5 w-2.5" />}
              {LABELS[node]}
            </span>
          </span>
        );
      })}
    </div>
  );
}

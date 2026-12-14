import { MessageSquarePlus, Send, Sparkles, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { streamChat } from "../api";
import { useDashboard } from "../store";
import ChatMessage, { type ChatMsg } from "./ChatMessage";

const SUGGESTIONS = [
  "What is our MRR by plan tier?",
  "Filter the dashboard to Germany and SMB",
  "Show the monthly revenue trend for the last 12 months",
  "Which refund reason costs us the most?",
  "Who are our top 5 customers by lifetime value?",
  "What does the refund policy say about Enterprise plans?",
];

const newThreadId = () => `web-${crypto.randomUUID()}`;

export default function ChatWidget({ labels }: { labels: Record<string, string> }) {
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [busy, setBusy] = useState(false);
  const [threadId, setThreadId] = useState(() => localStorage.getItem("apex-thread") ?? newThreadId());
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => localStorage.setItem("apex-thread", threadId), [threadId]);
  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages]);

  const patch = (id: string, fn: (m: ChatMsg) => ChatMsg) =>
    setMessages((ms) => ms.map((m) => (m.id === id ? fn(m) : m)));

  async function ask(text: string) {
    const question = text.trim();
    if (!question || busy) return;
    setInput("");
    setBusy(true);
    const id = crypto.randomUUID();
    setMessages((ms) => [
      ...ms,
      { id: `${id}-q`, role: "user", text: question, nodes: {} },
      { id, role: "assistant", nodes: {}, pending: true },
    ]);

    const { filters, focusedWidget, applyActions } = useDashboard.getState();
    try {
      for await (const ev of streamChat({
        message: question,
        thread_id: threadId,
        dashboard_context: { filters, focused_widget: focusedWidget },
      })) {
        if (ev.status === "node_started" || ev.status === "node_completed") {
          const status = ev.status === "node_started" ? "running" : "done";
          patch(id, (m) => ({ ...m, nodes: { ...m.nodes, [ev.node]: status } }));
        } else if (ev.status === "dashboard_actions") {
          applyActions(ev.actions);
          patch(id, (m) => ({ ...m, actions: ev.actions }));
        } else if (ev.status === "images") {
          patch(id, (m) => ({ ...m, images: ev.images }));
        } else if (ev.status === "completed") {
          patch(id, (m) => ({ ...m, result: ev.result, pending: false }));
        } else if (ev.status === "error") {
          patch(id, (m) => ({ ...m, error: ev.message, pending: false }));
        }
      }
    } catch (e) {
      patch(id, (m) => ({ ...m, error: (e as Error).message, pending: false }));
    } finally {
      setBusy(false);
    }
  }

  function reset() {
    setMessages([]);
    setThreadId(newThreadId());
  }

  return (
    <>
      {open && (
        <div className="fixed right-5 bottom-24 z-40 flex h-[min(680px,calc(100vh-8rem))] w-[min(440px,calc(100vw-2.5rem))] flex-col overflow-hidden rounded-2xl border border-slate-200 bg-slate-50 shadow-2xl">
          <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3">
            <div>
              <p className="flex items-center gap-1.5 text-sm font-semibold text-slate-800">
                <Sparkles className="h-4 w-4 text-indigo-600" /> Analytics assistant
              </p>
              <p className="text-[11px] text-slate-400">Ask about the data, or tell me to change the dashboard</p>
            </div>
            <button onClick={reset} title="New conversation" className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700">
              <MessageSquarePlus className="h-4 w-4" />
            </button>
          </header>

          <div ref={scrollRef} className="flex-1 space-y-3 overflow-y-auto p-4">
            {messages.length === 0 && (
              <div className="space-y-2">
                <p className="text-xs text-slate-500">Try one of these:</p>
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    onClick={() => ask(s)}
                    className="block w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-left text-xs text-slate-700 hover:border-indigo-300 hover:text-indigo-700"
                  >
                    {s}
                  </button>
                ))}
              </div>
            )}
            {messages.map((m) => (
              <ChatMessage key={m.id} msg={m} labels={labels} onAsk={ask} />
            ))}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              ask(input);
            }}
            className="flex items-center gap-2 border-t border-slate-200 bg-white p-3"
          >
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={busy ? "Agents are working…" : "Ask a question…"}
              disabled={busy}
              className="flex-1 rounded-xl border border-slate-200 px-3 py-2 text-sm outline-none focus:border-indigo-400 disabled:bg-slate-50"
            />
            <button
              type="submit"
              disabled={busy || !input.trim()}
              className="rounded-xl bg-indigo-600 p-2 text-white hover:bg-indigo-500 disabled:opacity-40"
              aria-label="Send"
            >
              <Send className="h-4 w-4" />
            </button>
          </form>
        </div>
      )}

      <button
        onClick={() => setOpen((o) => !o)}
        className="fixed right-5 bottom-5 z-40 flex h-14 items-center gap-2 rounded-full bg-indigo-600 px-5 text-sm font-semibold text-white shadow-lg ring-4 ring-indigo-600/20 transition hover:scale-105 hover:bg-indigo-500"
        aria-label={open ? "Close assistant" : "Open assistant"}
      >
        {open ? (
          <>
            <X className="h-5 w-5" /> Close
          </>
        ) : (
          <>
            <Sparkles className="h-5 w-5" /> Ask the data
          </>
        )}
      </button>
    </>
  );
}

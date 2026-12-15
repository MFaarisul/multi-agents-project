import type { Filters, Meta, QueryResult, SemanticQuery, StreamEvent } from "./types";

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Request failed (${res.status})`);
  }
  return res.json();
}

export const fetchMeta = () => fetch("/api/v1/dashboard/meta").then((r) => json<Meta>(r));

export const runQuery = (query: SemanticQuery, filters: Filters, signal?: AbortSignal) =>
  fetch("/api/v1/dashboard/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, filters }),
    signal,
  }).then((r) => json<QueryResult>(r));

/** POST to the SSE chat endpoint and yield parsed events as they arrive. */
export async function* streamChat(body: {
  message: string;
  thread_id: string;
  dashboard_context: { filters: Filters; focused_widget: string | null };
}): AsyncGenerator<StreamEvent> {
  const res = await fetch("/api/v1/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok || !res.body) throw new Error(`Chat request failed (${res.status})`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const chunk = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const data = chunk
        .split("\n")
        .filter((line) => line.startsWith("data: "))
        .map((line) => line.slice(6))
        .join("");
      if (data) yield JSON.parse(data) as StreamEvent;
    }
  }
}

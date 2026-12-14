import type { ValueFormat } from "./types";

const compact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });
const full = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const cents = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

export function formatValue(value: unknown, format?: ValueFormat | null, short = true): string {
  if (value === null || value === undefined || value === "") return "—";
  const n = Number(value);
  if (Number.isNaN(n)) return String(value);
  if (format === "percent") return `${(n * 100).toFixed(1)}%`;
  if (short && Math.abs(n) >= 10_000) return (format === "currency" ? "$" : "") + compact.format(n);
  if (format === "currency") return `$${Number.isInteger(n) ? full.format(n) : cents.format(n)}`;
  return full.format(n);
}

/** "2025-03-01" -> "Mar 25"; anything else is returned unchanged. */
export function formatLabel(value: unknown): string {
  const s = String(value ?? "");
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(s);
  if (!m) return s;
  const d = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
  return d.toLocaleDateString("en-US", { month: "short", year: "2-digit" });
}

export const humanize = (key: string) =>
  key.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());

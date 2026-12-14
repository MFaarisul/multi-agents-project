import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatLabel, formatValue, humanize } from "../format";
import type { ChartSpec, Row } from "../types";

export const COLORS = ["#4f46e5", "#f59e0b", "#10b981", "#0ea5e9", "#f43f5e", "#8b5cf6"];

interface Props {
  spec: ChartSpec;
  rows: Row[];
  height?: number;
  labels?: Record<string, string>;
}

export default function ChartRenderer({ spec, rows, height = 240, labels = {} }: Props) {
  const name = (key: string) => labels[key] ?? humanize(key);
  const fmt = (v: unknown) => formatValue(v, spec.format);
  const x = spec.x ?? undefined;

  if (!rows.length) return <Empty height={height} />;

  if (spec.type === "kpi") {
    const key = spec.y[0];
    return (
      <div className="text-3xl font-semibold tracking-tight text-slate-900">
        {formatValue(rows[0]?.[key], spec.format)}
      </div>
    );
  }

  if (spec.type === "table" || !x || !spec.y.length) return <DataTable rows={rows} />;

  const tooltip = (
    <Tooltip
      formatter={(v, key) => [fmt(v), name(String(key))]}
      labelFormatter={(l) => formatLabel(l)}
      contentStyle={{ borderRadius: 8, borderColor: "#e2e8f0", fontSize: 12 }}
    />
  );
  const legend = spec.y.length > 1 && <Legend formatter={(v) => name(String(v))} wrapperStyle={{ fontSize: 12 }} />;
  const axisProps = { tick: { fontSize: 11, fill: "#64748b" }, tickLine: false, axisLine: false } as const;

  return (
    <ResponsiveContainer width="100%" height={height}>
      {spec.type === "pie" ? (
        <PieChart>
          <Pie data={rows} dataKey={spec.y[0]} nameKey={x} innerRadius="55%" outerRadius="85%" paddingAngle={2}>
            {rows.map((_, i) => (
              <Cell key={i} fill={COLORS[i % COLORS.length]} />
            ))}
          </Pie>
          <Tooltip formatter={(v) => fmt(v)} contentStyle={{ borderRadius: 8, fontSize: 12 }} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
        </PieChart>
      ) : spec.type === "line" ? (
        <LineChart data={rows} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke="#f1f5f9" />
          <XAxis dataKey={x} tickFormatter={formatLabel} {...axisProps} minTickGap={24} />
          <YAxis tickFormatter={fmt} width={56} {...axisProps} />
          {tooltip}
          {legend}
          {spec.y.map((key, i) => (
            <Line key={key} dataKey={key} stroke={COLORS[i]} strokeWidth={2} dot={false} connectNulls />
          ))}
        </LineChart>
      ) : spec.type === "area" ? (
        <AreaChart data={rows} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
          <defs>
            {spec.y.map((key, i) => (
              <linearGradient key={key} id={`grad-${key}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={COLORS[i]} stopOpacity={0.3} />
                <stop offset="100%" stopColor={COLORS[i]} stopOpacity={0} />
              </linearGradient>
            ))}
          </defs>
          <CartesianGrid vertical={false} stroke="#f1f5f9" />
          <XAxis dataKey={x} tickFormatter={formatLabel} {...axisProps} minTickGap={24} />
          <YAxis tickFormatter={fmt} width={56} {...axisProps} />
          {tooltip}
          {legend}
          {spec.y.map((key, i) => (
            <Area key={key} dataKey={key} stroke={COLORS[i]} strokeWidth={2} fill={`url(#grad-${key})`} connectNulls />
          ))}
        </AreaChart>
      ) : spec.type === "horizontal_bar" ? (
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 12, left: 4, bottom: 0 }}>
          <CartesianGrid horizontal={false} stroke="#f1f5f9" />
          <XAxis type="number" tickFormatter={fmt} {...axisProps} />
          <YAxis type="category" dataKey={x} width={150} {...axisProps} />
          {tooltip}
          {legend}
          {spec.y.map((key, i) => (
            <Bar key={key} dataKey={key} fill={COLORS[i]} radius={[0, 4, 4, 0]} maxBarSize={22} />
          ))}
        </BarChart>
      ) : (
        <BarChart data={rows} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke="#f1f5f9" />
          <XAxis dataKey={x} tickFormatter={formatLabel} {...axisProps} interval={0} />
          <YAxis tickFormatter={fmt} width={56} {...axisProps} />
          {tooltip}
          {legend}
          {spec.y.map((key, i) => (
            <Bar key={key} dataKey={key} fill={COLORS[i]} radius={[4, 4, 0, 0]} maxBarSize={44} />
          ))}
        </BarChart>
      )}
    </ResponsiveContainer>
  );
}

function Empty({ height }: { height: number }) {
  return (
    <div style={{ height }} className="flex items-center justify-center text-sm text-slate-400">
      No data for the current filters
    </div>
  );
}

export function DataTable({ rows, max = 50 }: { rows: Row[]; max?: number }) {
  if (!rows.length) return null;
  const cols = Object.keys(rows[0]);
  return (
    <div className="max-h-64 overflow-auto rounded-lg border border-slate-200">
      <table className="w-full text-xs">
        <thead className="sticky top-0 bg-slate-50 text-slate-500">
          <tr>
            {cols.map((c) => (
              <th key={c} className="px-2 py-1.5 text-left font-medium">
                {humanize(c)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.slice(0, max).map((row, i) => (
            <tr key={i} className="border-t border-slate-100">
              {cols.map((c) => (
                <td key={c} className="px-2 py-1 text-slate-700">
                  {typeof row[c] === "number" ? formatValue(row[c], null, false) : String(row[c] ?? "—")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

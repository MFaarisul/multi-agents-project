import { Calendar, ChevronDown, RotateCcw } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { humanize } from "../format";
import { useDashboard } from "../store";
import type { FilterDimension, Meta } from "../types";

export default function FilterBar({ meta }: { meta: Meta }) {
  const filters = useDashboard((s) => s.filters);
  const setFilters = useDashboard((s) => s.setFilters);
  const resetFilters = useDashboard((s) => s.resetFilters);
  const active =
    meta.filters.some((d) => filters[d].length) || Boolean(filters.date_from || filters.date_to);

  return (
    <div className="flex flex-wrap items-center gap-2">
      {meta.filters.map((dim) => (
        <MultiSelect
          key={dim}
          dim={dim}
          options={(meta.dimensions[dim]?.values ?? []).map(String)}
          selected={filters[dim]}
          onChange={(values) => setFilters({ [dim]: values })}
        />
      ))}
      <label className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-600">
        <Calendar className="h-3.5 w-3.5 text-slate-400" />
        <input
          type="date"
          value={filters.date_from ?? ""}
          onChange={(e) => setFilters({ date_from: e.target.value || null })}
          className="bg-transparent outline-none"
          aria-label="From date"
        />
        <span className="text-slate-300">–</span>
        <input
          type="date"
          value={filters.date_to ?? ""}
          onChange={(e) => setFilters({ date_to: e.target.value || null })}
          className="bg-transparent outline-none"
          aria-label="To date"
        />
      </label>
      {active && (
        <button
          onClick={resetFilters}
          className="flex items-center gap-1 rounded-lg px-2 py-1.5 text-xs text-slate-500 hover:bg-slate-100 hover:text-slate-800"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Reset
        </button>
      )}
    </div>
  );
}

interface MultiSelectProps {
  dim: FilterDimension;
  options: string[];
  selected: string[];
  onChange: (values: string[]) => void;
}

function MultiSelect({ dim, options, selected, onChange }: MultiSelectProps) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const close = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);

  const label = selected.length === 0 ? "All" : selected.length === 1 ? selected[0] : `${selected.length} selected`;
  const toggle = (v: string) =>
    onChange(selected.includes(v) ? selected.filter((s) => s !== v) : [...selected, v]);

  return (
    <div ref={ref} className="relative">
      <button
        onClick={() => setOpen((o) => !o)}
        className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs transition-colors ${
          selected.length ? "border-indigo-300 bg-indigo-50 text-indigo-700" : "border-slate-200 bg-white text-slate-600 hover:border-slate-300"
        }`}
      >
        <span className="text-slate-400">{humanize(dim)}:</span> {label}
        <ChevronDown className="h-3.5 w-3.5 opacity-60" />
      </button>
      {open && (
        <div className="absolute left-0 z-30 mt-1 w-52 rounded-lg border border-slate-200 bg-white p-1 shadow-lg">
          {options.map((opt) => (
            <label key={opt} className="flex cursor-pointer items-center gap-2 rounded px-2 py-1.5 text-xs text-slate-700 hover:bg-slate-50">
              <input type="checkbox" checked={selected.includes(opt)} onChange={() => toggle(opt)} className="accent-indigo-600" />
              {opt}
            </label>
          ))}
          {selected.length > 0 && (
            <button onClick={() => onChange([])} className="mt-1 w-full rounded px-2 py-1 text-left text-xs text-slate-500 hover:bg-slate-50">
              Clear
            </button>
          )}
        </div>
      )}
    </div>
  );
}

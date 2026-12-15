import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { DashboardAction, Filters, Widget } from "./types";

export const EMPTY_FILTERS: Filters = {
  country: [],
  segment: [],
  plan_tier: [],
  date_from: null,
  date_to: null,
};

interface DashboardState {
  filters: Filters;
  focusedWidget: string | null;
  focusNonce: number;
  pinned: Widget[];
  setFilters: (patch: Partial<Filters>) => void;
  resetFilters: () => void;
  focus: (id: string) => void;
  pin: (widget: Widget) => void;
  unpin: (id: string) => void;
  applyActions: (actions: DashboardAction[]) => void;
}

export const useDashboard = create<DashboardState>()(
  persist(
    (set, get) => ({
      filters: EMPTY_FILTERS,
      focusedWidget: null,
      focusNonce: 0,
      pinned: [],
      setFilters: (patch) => set((s) => ({ filters: { ...s.filters, ...patch } })),
      resetFilters: () => set({ filters: EMPTY_FILTERS }),
      focus: (id) => set((s) => ({ focusedWidget: id, focusNonce: s.focusNonce + 1 })),
      pin: (widget) => set((s) => ({ pinned: [...s.pinned, { ...widget, pinned: true }] })),
      unpin: (id) => set((s) => ({ pinned: s.pinned.filter((w) => w.id !== id) })),
      applyActions: (actions) => {
        for (const action of actions) {
          if (action.type === "set_filters" && action.filters) get().setFilters(action.filters);
          if (action.type === "reset_filters") get().resetFilters();
          if (action.type === "focus_widget" && action.widget_id) get().focus(action.widget_id);
        }
      },
    }),
    {
      name: "apex-dashboard",
      partialize: (s) => ({ filters: s.filters, pinned: s.pinned }),
    },
  ),
);

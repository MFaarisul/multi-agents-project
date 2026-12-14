export type ValueFormat = "currency" | "number" | "percent";
export type Row = Record<string, string | number | null>;

export interface ChartSpec {
  type: "bar" | "horizontal_bar" | "line" | "area" | "pie" | "kpi" | "table";
  x?: string | null;
  y: string[];
  title: string;
  format?: ValueFormat | null;
}

export interface SemanticQuery {
  metrics: string[];
  dimensions?: string[];
  filters?: { dimension: string; op?: "in" | "not_in"; values: string[] }[];
  time_grain?: "day" | "week" | "month" | "quarter" | "year" | null;
  date_from?: string | null;
  date_to?: string | null;
  order_by?: { field: string; direction?: "asc" | "desc" }[];
  limit?: number | null;
}

export interface Widget {
  id: string;
  title: string;
  description: string;
  size: "kpi" | "half" | "full";
  query: SemanticQuery;
  chart: ChartSpec;
  /** Pinned from chat without a semantic query: a static snapshot. */
  rows?: Row[];
  pinned?: boolean;
}

export interface Filters {
  country: string[];
  segment: string[];
  plan_tier: string[];
  date_from: string | null;
  date_to: string | null;
}

export type FilterDimension = "country" | "segment" | "plan_tier";

export interface Meta {
  widgets: Widget[];
  metrics: Record<string, { label: string; format: ValueFormat; description: string }>;
  dimensions: Record<string, { description: string; values: (string | number)[] }>;
  filters: FilterDimension[];
}

export interface QueryResult {
  rows: Row[];
  sql: string;
  ignored_filters: string[];
}

export interface DashboardAction {
  type: "set_filters" | "reset_filters" | "focus_widget";
  filters?: Partial<Filters>;
  widget_id?: string;
}

export interface Insights {
  headline: string;
  insights: string[];
  anomalies: string[];
}

export interface ChatResult {
  intent: "analytics" | "dashboard_control" | "off_topic" | null;
  final_response: string | null;
  output_mode: string | null;
  pdf_file_path: string | null;
  executed_sql: string | null;
  sql_strategy: "semantic" | "freeform" | null;
  semantic_query: SemanticQuery | null;
  ignored_filters: string[];
  data: Row[] | null;
  chart_spec: ChartSpec | null;
  insights: Insights | null;
  follow_up_questions: string[];
  dashboard_actions: DashboardAction[];
  images: string[] | null;
}

export type StreamEvent =
  | { status: "node_started" | "node_completed"; node: string }
  | { status: "dashboard_actions"; actions: DashboardAction[] }
  | { status: "images"; images: string[] }
  | { status: "completed"; result: ChatResult }
  | { status: "error"; message: string };

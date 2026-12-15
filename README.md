# Apex Dynamics: Multi-Agent Analytics

A LangGraph multi-agent system behind a live business dashboard. You ask a
question in the chat in the bottom-right corner, and a team of agents works
on it:

- They route the question and retrieve the relevant corporate documents.
- They query Postgres through a **governed semantic layer**.
- They analyse the result and choose a chart.
- They write the answer, and can **drive the dashboard** (set filters, focus
  widgets).

The dashboard and the agents compute every metric from the same
definitions, so the numbers always match.

```
React dashboard + chat  ──SSE──►  FastAPI  ──►  LangGraph agents  ──►  Postgres (data + checkpoints)
        ▲                                             │                 ChromaDB (documents)
        └──── dashboard_actions (filters / focus) ◄───┘
```

## The agent graph

```
supervisor ─┬─ off_topic ──────────► END   (fixed scope reply, no answer generated)
            ├─ dashboard_control ──► END   (dashboard actions + one-line confirmation)
            └─ analytics ─► qa_rag ─► supervisor_evaluator ─┬─► text_to_sql ─┬─► insight ───────┐
                                                            │                └─► visualization ─┴─► synthesis ─► END
                                                            └──────────────────────────────────────► synthesis
```

| Node | Role |
|---|---|
| **supervisor** | Classifies intent (`analytics`, `dashboard_control`, `off_topic`) and picks the output mode (text, table or PDF). It also emits validated **dashboard actions** (set or reset filters, focus a widget) and knows the current dashboard state. |
| **qa_rag** | Hybrid retrieval over the corporate documents: dense BGE plus BM25, fused with RRF, then re-scored by a cross-encoder. Figures are matched separately through their VLM-written captions. |
| **supervisor_evaluator** | Reads the retrieved context and decides whether SQL is still needed. A policy or definition question skips the database entirely. |
| **text_to_sql** | Works **semantic layer first**. The LLM expresses the question as a metric query, and Python compiles it into SQL the same way every time. Questions the layer can't express (row-level lists, churn, CLV) fall back to free-form SQL with the same catalog as context, plus self-correction. |
| **insight** ∥ | Computes statistics in Python (totals, shares, period-over-period change, z-score outliers), then an LLM narrates *those numbers*: a headline, insights, anomalies and 3 follow-up questions. |
| **visualization** ∥ | The LLM proposes a `ChartSpec`. Python checks it against the real result (columns exist, y is numeric, time on x means a line, pies have ≤ 6 slices) and repairs it or falls back to a heuristic chart. |
| **synthesis** | Writes the final markdown answer, grounded in the data and the insights. Attaches a table or a PDF report (chart included) when the output mode asks for one. |

`insight` and `visualization` run **in parallel** (LangGraph fan-out/fan-in)
whenever the query returned rows. The `PostgresSaver` checkpointer keeps
conversation memory per `thread_id`, so follow-ups like *"and for Canada?"*
resolve against earlier turns.

## Semantic layer

[`app/semantic/semantic_model.yaml`](app/semantic/semantic_model.yaml) is the
single source of truth for business metrics. It is modelled on MetricFlow and
the definitions come from the corporate glossary.

- **Entities**: the 6 tables, with **many-to-one joins only**. Fan-out double
  counting (e.g. revenue joined through subscriptions) cannot happen,
  because the compiler never builds that join.
- **Dimensions**: country, segment, plan tier, statuses, refund reason,
  channel, quarter and so on, each with its allowed values. The LLM's
  filter values are validated and normalised against these lists
  (`"germany"` becomes `'Germany'`), and anything else is rejected.
- **Metrics**: `revenue`, `order_count`, `avg_order_value`, `mrr`,
  `active_customers`, `active_subscriptions`, `refund_amount`,
  `refund_rate` (ratio), `new_customers`, `marketing_spend`,
  `budget_utilization` (ratio) and more. Each one has its default filters,
  time dimension and display format.

[`compiler.py`](app/semantic/compiler.py) turns a `SemanticQuery` (metrics,
dimensions, filters, time grain, date range, order, limit) into a single
read-only `SELECT`:

- Ratio metrics and metrics from different tables are compiled as CTEs and
  joined on the shared dimensions.
- A filter that cannot apply to a metric (e.g. country on marketing spend)
  is skipped and **reported** back, never silently dropped.

The dashboard API, the chat agent and the tests all use this same compiler.

## Dashboard and chat

`frontend/` is built with React, Vite, TypeScript, Tailwind and Recharts.

- **Dashboard**
  - KPI tiles and 7 charts. The widgets are declared on the backend
    ([`app/dashboard/widgets.py`](app/dashboard/widgets.py)), and each one
    is a semantic query plus a chart spec.
  - Global filters (country, segment, plan tier, date range) re-query every
    widget. A widget shows a note when a filter does not apply to its
    metric.
  - Hover a widget to see its compiled SQL.
- **Chat**
  - Streams a **live agent trace** (Supervisor → Retrieval → Evaluator →
    Text-to-SQL → Insight ∥ Visualization → Synthesis).
  - Each answer comes with an inline chart, an insights card, follow-up
    question chips, and the SQL with a `semantic layer` or `free-form`
    badge.
  - **Pin to dashboard**: semantic answers become live widgets that follow
    the filters. Free-form answers are pinned as snapshots.
  - **Drives the dashboard**: *"filter to Germany and SMB"*, *"reset the
    filters"* and *"show me the refunds chart"* all work. The current
    filters are sent with every question, so *"what's driving revenue
    here?"* means the current view.

## Read-only security

SQL mutation risk is blocked at three independent layers:

1. **Statement guardrails**: only `SELECT`/`WITH` is allowed, and
   mutating keywords are rejected before anything runs.
2. **Role sandboxing**: the `agent_readonly` user has `SELECT`-only
   privileges (see `resources/sql/init_db.sql`).
3. **Transaction enforcement**: the driver sets
   `default_transaction_read_only=on` and `statement_timeout=5000`.

Semantic queries also never contain LLM-written SQL. Filter values are
checked against allowed lists and escaped.

## Project layout

```
app/
  agents/      supervisor, qa_rag, supervisor_evaluator, text_to_sql,
               insight, visualization, synthesis
  semantic/    semantic_model.yaml, models (SemanticQuery), compiler, catalog
  dashboard/   widget definitions + global-filter merging
  api/         dashboard endpoints (/meta, /query)
  core/        config, state, shared LLM, trace logging, history/tabular helpers
  tools/       read-only SQL, hybrid RAG retrieval, PDF/chart rendering
  graph.py     LangGraph wiring       main.py   FastAPI (chat SSE + invoke)
frontend/      React dashboard + chat widget (nginx in Docker, proxies /api)
ingestion/     Docling parse → VLM image captions → HybridChunker → BGE → ChromaDB
resources/     RAG documents + init_db.sql (schema, seed data, read-only role)
tests/         semantic compiler, agent logic, guardrails, live multi-turn
```

## Quick start

```bash
cp .env.example .env          # set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
docker compose up --build
```

| URL | What |
|---|---|
| http://localhost:3000 | Dashboard + chat |
| http://localhost:8080/docs | API docs |

Compose starts Postgres and ChromaDB, runs the ingestion worker once, then
starts FastAPI and the dashboard.

To add a RAG document, drop it into `resources/rag/` and run
`docker compose run --rm ingestion_worker`.

### Local development

```bash
uv sync --extra dev
docker compose up -d db vector_db
python -m ingestion.pipeline
uvicorn app.main:app --reload --port 8080
cd frontend && npm install && npm run dev      # http://localhost:5173 (proxies /api)
```

### Tests

```bash
uv run pytest -q                               # offline: compiler, routing, insight stats, chart validation, graph fan-out
RUN_LIVE_TESTS=1 uv run pytest tests/test_multi_turn.py   # needs Postgres + LLM
```

`tests/test_sql_guardrails.py` needs the Postgres container running.

## API

| Endpoint | Description |
|---|---|
| `POST /api/v1/chat/stream` | SSE: `node_started` / `node_completed`, `dashboard_actions`, `images`, then `completed` with the full result |
| `POST /api/v1/chat/invoke` | Same result as JSON |
| `GET /api/v1/dashboard/meta` | Widgets, metric labels/formats, filter options |
| `POST /api/v1/dashboard/query` | `{query: SemanticQuery, filters}` → `{rows, sql, ignored_filters}` |
| `GET /api/v1/reports/{file}` | Download a generated PDF report |
| `GET /api/v1/rag-images/{file}` | Serve a retrieved document figure |

Chat request:

```json
{ "message": "MRR by plan tier", "thread_id": "sess-1",
  "dashboard_context": { "filters": { "country": ["Germany"] } } }
```

The chat result contains:

- `final_response` (markdown) and `output_mode`
- `data`, `chart_spec`, `insights` and `follow_up_questions`
- `executed_sql`, `sql_strategy` (`semantic` or `freeform`),
  `semantic_query` and `ignored_filters`
- `dashboard_actions`, `images` and `pdf_file_path`

Every request logs a per-node trace. Parallel branches are shown in brackets:

```
INFO [trace] input -> supervisor (2.1s) -> qa_rag (0.4s) -> supervisor_evaluator (1.8s) -> text_to_sql (2.6s) -> [insight (2.2s) ∥ visualization (1.4s)] -> synthesis (3.0s) -> output | total 12.3s
```

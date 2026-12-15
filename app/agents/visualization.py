"""Visualization agent: picks the chart that best answers the question.

The LLM proposes a ChartSpec; Python then validates it against the actual
result (columns exist, y is numeric, pie only for few parts, time on x means
a line…) and repairs or replaces it with a heuristic chart when needed.
"""

from __future__ import annotations

import json
import logging

from langchain_core.messages import SystemMessage

from app.core.llm import structured
from app.core.state import SystemState
from app.core.tabular import Columns, classify_columns
from app.schemas.decisions import ChartSpec
from app.semantic.models import load_model

logger = logging.getLogger(__name__)

PIE_MAX_SLICES = 6
BAR_MAX_CATEGORIES = 25

PROMPT = """You are the Visualization agent. Choose the single chart that best answers
the user's question from this query result.

User question: {query}
Rows: {row_count}
Numeric columns: {numeric}
Time column: {time}
Category columns: {categorical}
Sample rows: {sample}

Chart types: bar (compare categories), horizontal_bar (many or long category labels),
line / area (trends over time), pie (share of a whole, at most 6 parts), kpi (a single
number), table (row-level records or no good chart).
x is the category/time column; y lists 1-3 numeric columns that belong on the same scale.
Write a short, specific title.
"""


def _metric_format(column: str) -> str | None:
    metric = load_model().metrics.get(column)
    return metric.format if metric else None


def heuristic_chart(rows: list[dict], cols: Columns, title: str) -> ChartSpec:
    if not cols.numeric:
        return ChartSpec(type="table", y=[], title=title)
    if len(rows) == 1 and not cols.time:
        return ChartSpec(type="kpi", y=cols.numeric[:1], title=title)
    if cols.time:
        return ChartSpec(type="line", x=cols.time, y=cols.numeric[:2], title=title)
    if not cols.label or len(rows) > BAR_MAX_CATEGORIES:
        return ChartSpec(type="table", y=cols.numeric, title=title)
    long_labels = any(len(str(r.get(cols.label))) > 14 for r in rows)
    kind = "horizontal_bar" if long_labels or len(rows) > 8 else "bar"
    return ChartSpec(type=kind, x=cols.label, y=cols.numeric[:1], title=title)


def validate_chart(spec: ChartSpec | None, rows: list[dict], title: str) -> ChartSpec:
    """Repair the proposed spec, or fall back to the heuristic chart."""
    cols = classify_columns(rows)
    fallback = heuristic_chart(rows, cols, title)
    if spec is None:
        chosen = fallback
    elif spec.type == "table":
        chosen = spec.model_copy(update={"y": cols.numeric})
    else:
        y = [c for c in spec.y if c in cols.numeric][:3]
        x = spec.x if spec.x in (cols.categorical + ([cols.time] if cols.time else [])) else cols.label
        kind = spec.type
        if kind == "kpi" and len(rows) != 1:
            kind = fallback.type
        if kind == "pie" and (len(rows) > PIE_MAX_SLICES or len(y) != 1 or x == cols.time):
            kind = "bar"
        if kind in ("bar", "horizontal_bar", "pie") and x == cols.time and x is not None:
            kind = "line"
        if kind in ("line", "area") and x != cols.time:
            kind = "bar"
        if kind in ("bar", "horizontal_bar") and len(rows) > BAR_MAX_CATEGORIES:
            kind = "table"
        if not y or (kind != "kpi" and kind != "table" and x is None):
            chosen = fallback
        else:
            chosen = ChartSpec(type=kind, x=None if kind == "kpi" else x, y=y, title=spec.title or title)
    if chosen.format is None and chosen.y:
        chosen.format = _metric_format(chosen.y[0])
    return chosen


async def node(state: SystemState) -> dict:
    rows = state.get("retrieved_data") or []
    cols = classify_columns(rows)
    title = state["user_query"][:80]
    spec = None
    try:
        spec = await structured(ChartSpec).ainvoke(
            [
                SystemMessage(
                    content=PROMPT.format(
                        query=state["user_query"],
                        row_count=len(rows),
                        numeric=", ".join(cols.numeric) or "none",
                        time=cols.time or "none",
                        categorical=", ".join(cols.categorical) or "none",
                        sample=json.dumps(rows[:5], default=str),
                    )
                )
            ]
        )
    except Exception:
        logger.exception("chart proposal failed; using heuristic chart")
    return {"chart_spec": validate_chart(spec, rows, title).model_dump()}

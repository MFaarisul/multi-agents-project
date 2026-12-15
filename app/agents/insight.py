"""Insight agent: turns SQL rows into analyst findings.

Statistics (totals, shares, extremes, period-over-period change, outliers)
are computed deterministically in Python first; the LLM only narrates those
numbers, which keeps the findings grounded instead of hallucinated.
"""

from __future__ import annotations

import json
import logging
from statistics import mean, pstdev

from langchain_core.messages import SystemMessage

from app.core.llm import structured
from app.core.state import SystemState
from app.core.tabular import classify_columns, is_number
from app.schemas.decisions import InsightReport

logger = logging.getLogger(__name__)

MAX_ROWS_IN_PROMPT = 30

PROMPT = """You are the Insight agent, a senior business analyst at Apex Dynamics.
Write findings about the query result below for a business audience.

User question: {query}
SQL result: {row_count} rows; columns: {columns}
Pre-computed statistics (authoritative — quote these numbers, never compute new ones):
{stats}

Sample rows:
{rows}

Guidelines: lead with what matters for the business (concentration, growth/decline,
gaps between groups). Each insight is one sentence containing a number. Only flag an
anomaly if the statistics show an outlier or a sharp change. Follow-up questions must
be answerable from sales, subscription, refund, customer or marketing data.
"""


def compute_stats(rows: list[dict]) -> dict:
    """Deterministic descriptive statistics for a tabular result."""
    if not rows:
        return {"row_count": 0}
    cols = classify_columns(rows)
    numeric, time_col, label_col = cols.numeric, cols.time, cols.label

    def label(r):
        return str(r.get(label_col)) if label_col else "value"

    stats: dict = {"row_count": len(rows), "metrics": {}}
    if time_col:
        stats["time_column"] = time_col
    for col in numeric:
        points = [(label(r), float(r[col])) for r in rows if is_number(r.get(col))]
        values = [v for _, v in points]
        total = sum(values)
        s: dict = {
            "total": round(total, 2),
            "mean": round(mean(values), 2),
            "max": {"label": max(points, key=lambda p: p[1])[0], "value": round(max(values), 2)},
            "min": {"label": min(points, key=lambda p: p[1])[0], "value": round(min(values), 2)},
        }
        if not time_col and len(points) > 1 and total > 0 and min(values) >= 0:
            ranked = sorted(points, key=lambda p: p[1], reverse=True)
            s["top_shares"] = [
                {"label": lbl, "value": round(v, 2), "share_pct": round(100 * v / total, 1)}
                for lbl, v in ranked[:3]
            ]
        if time_col and len(points) > 1:
            ordered = sorted(points, key=lambda p: p[0])
            first, last = ordered[0], ordered[-1]
            s["first_period"] = {"label": first[0], "value": round(first[1], 2)}
            s["last_period"] = {"label": last[0], "value": round(last[1], 2)}
            if first[1]:
                s["change_pct_first_to_last"] = round(100 * (last[1] - first[1]) / abs(first[1]), 1)
        if len(values) >= 5:
            sd = pstdev(values)
            if sd > 0:
                avg = mean(values)
                outliers = [
                    {"label": lbl, "value": round(v, 2), "z": round((v - avg) / sd, 2)}
                    for lbl, v in points
                    if abs(v - avg) / sd > 2
                ]
                if outliers:
                    s["outliers"] = outliers
        stats["metrics"][col] = s
    return stats


async def node(state: SystemState) -> dict:
    rows = state.get("retrieved_data") or []
    stats = compute_stats(rows)
    prompt = PROMPT.format(
        query=state["user_query"],
        row_count=len(rows),
        columns=", ".join(rows[0].keys()) if rows else "none",
        stats=json.dumps(stats, indent=1),
        rows=json.dumps(rows[:MAX_ROWS_IN_PROMPT], default=str),
    )
    try:
        report: InsightReport = await structured(InsightReport).ainvoke([SystemMessage(content=prompt)])
    except Exception:
        logger.exception("insight generation failed")
        return {"insights": None, "follow_up_questions": []}
    return {
        "insights": {
            "headline": report.headline,
            "insights": report.insights[:4],
            "anomalies": report.anomalies[:3],
            "stats": stats,
        },
        "follow_up_questions": report.follow_up_questions[:3],
    }

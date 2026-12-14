"""Text-to-SQL agent with a semantic layer.

1. Plan: the LLM expresses the question as a SemanticQuery (metrics,
   dimensions, filters, grain) — it never writes SQL on this path.
2. Compile: app.semantic.compiler turns it into SQL deterministically, so
   governed metrics (revenue, MRR, refund rate…) are always computed the
   same way as on the dashboard.
3. Fallback: questions outside the layer (row-level lists, churn, CLV…) get
   free-form SQL generation with the same catalog as context, plus a
   self-correction loop on database errors.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date

from langchain_core.messages import SystemMessage

from app.core.history import format_history
from app.core.llm import get_llm, structured
from app.core.state import SystemState
from app.schemas.decisions import SemanticPlan
from app.semantic.catalog import render_metric_catalog, render_schema_catalog
from app.semantic.compiler import SemanticError, compile_query
from app.semantic.models import SemanticQuery
from app.tools.sql_tools import execute_read_only_sql

logger = logging.getLogger(__name__)

MAX_RETRIES = 3

PLAN_PROMPT = """You are the Text-to-SQL agent of the Apex Dynamics analytics assistant.
First try to express the user's question as a metric query against the semantic layer.

{catalog}

Today's date: {today}
Current dashboard filters: {dashboard}
Apply the dashboard filters only when the user refers to the current view
("this", "these", "on the dashboard", "here"); otherwise ignore them.

Business context retrieved from documents:
{rag}

Recent conversation (resolve follow-ups like "and for Canada?" from it):
{history}

Rules:
- Use ONLY metric and dimension names listed above, and only listed dimension values.
- Breakdowns ("by country", "per plan") are dimensions; trends ("by month", "over time")
  are time_grain. Snapshot metrics cannot take a time_grain.
- "Top N" questions: order_by the metric desc and set limit.
- Set answerable=false when the question needs row-level records (e.g. listing customers
  or campaigns), per-customer logic (churn, CLV), or anything not expressible above.
"""

FREEFORM_PROMPT = """You are a PostgreSQL expert. Write ONE read-only query (SELECT or WITH)
that answers the user's question.

{schema}

Today's date: {today}
Business context retrieved from documents:
{rag}

Recent conversation:
{history}
{note}
Rules: use the metric definitions above exactly; give every computed column a clear
snake_case alias; round money to 2 decimals; add LIMIT 100 for row-level results.
Return ONLY the SQL — no markdown fences, no explanation.
"""

CORRECTION_PROMPT = """The previous SQL query failed with this error:
{error}

Previous query:
{sql}

Rewrite the query to fix the error. Return ONLY the corrected SQL.
"""

_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_sql(text: str) -> str:
    match = _SQL_FENCE_RE.search(text)
    return (match.group(1) if match else text).strip().rstrip(";")


async def _run(sql: str) -> tuple[list[dict] | None, str | None]:
    """Execute through the read-only tool; returns (rows, error)."""
    result = json.loads(await execute_read_only_sql.ainvoke({"query": sql}))
    if result.get("status") == "success":
        return result.get("data", []), None
    return None, result.get("error") or result.get("message", "Unknown error")


async def _semantic(state: SystemState, context: dict) -> dict | None:
    prompt = PLAN_PROMPT.format(catalog=render_metric_catalog(), **context)
    plan: SemanticPlan = await structured(SemanticPlan).ainvoke(
        [SystemMessage(content=prompt), ("user", state["user_query"])]
    )
    if not plan.answerable or plan.query is None:
        logger.info("semantic layer declined: %s", plan.reason)
        return {"note": f"The semantic layer cannot answer this: {plan.reason}"}

    try:
        query = SemanticQuery.model_validate(plan.query.model_dump())
        compiled = compile_query(query)
    except SemanticError as e:
        logger.info("semantic query rejected: %s", e)
        return {"note": f"A metric query was attempted but rejected: {e}"}

    rows, error = await _run(compiled.sql)
    if error is not None:
        logger.warning("compiled semantic SQL failed: %s", error)
        return {"note": ""}
    return {
        "result": {
            "sql_strategy": "semantic",
            "semantic_query": query.model_dump(mode="json", exclude_defaults=True),
            "ignored_filters": compiled.ignored_filters,
            "executed_sql": compiled.sql,
            "retrieved_data": rows,
            "sql_error_count": 0,
        }
    }


async def _freeform(state: SystemState, context: dict, note: str) -> dict:
    llm = get_llm()
    system = FREEFORM_PROMPT.format(
        schema=render_schema_catalog(), note=f"\nNote: {note}\n" if note else "", **context
    )
    response = await llm.ainvoke([SystemMessage(content=system), ("user", state["user_query"])])
    sql = _extract_sql(response.content)

    errors = 0
    for attempt in range(MAX_RETRIES):
        rows, error = await _run(sql)
        if error is None:
            break
        errors += 1
        if attempt == MAX_RETRIES - 1:
            rows = []
            break
        response = await llm.ainvoke(
            [
                SystemMessage(content=system),
                ("user", state["user_query"]),
                ("user", CORRECTION_PROMPT.format(error=error, sql=sql)),
            ]
        )
        sql = _extract_sql(response.content)

    return {
        "sql_strategy": "freeform",
        "semantic_query": None,
        "ignored_filters": [],
        "executed_sql": sql,
        "retrieved_data": rows,
        "sql_error_count": errors,
    }


async def node(state: SystemState) -> dict:
    context = {
        "today": date.today().isoformat(),
        "dashboard": json.dumps(state.get("dashboard_context") or {}),
        "rag": state.get("business_rules") or "None",
        "history": format_history(state.get("messages", [])),
    }
    note = ""
    try:
        outcome = await _semantic(state, context)
        if "result" in outcome:
            return outcome["result"]
        note = outcome["note"]
    except Exception:
        logger.exception("semantic planning failed; falling back to free-form SQL")
    return await _freeform(state, context, note)


def route(state: SystemState) -> list[str] | str:
    """Fan out to insight + visualization in parallel when there is data."""
    return ["insight", "visualization"] if state.get("retrieved_data") else "synthesis"

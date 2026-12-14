"""Dashboard endpoints. Widgets are compiled by the same semantic layer the
text-to-SQL agent uses, so dashboard and chatbot numbers always agree."""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.dashboard.widgets import FILTER_DIMENSIONS, WIDGETS, apply_filters
from app.schemas.decisions import DashboardFilters
from app.semantic.compiler import SemanticError, compile_query
from app.semantic.models import SemanticQuery, load_model
from app.tools.sql_tools import SQLGuardrailError, run_read_only

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/dashboard", tags=["dashboard"])


class DashboardQueryRequest(BaseModel):
    query: SemanticQuery
    filters: Optional[DashboardFilters] = None


class DashboardQueryResponse(BaseModel):
    rows: list[dict[str, Any]]
    sql: str
    ignored_filters: list[str]


@router.get("/meta")
def meta():
    """Widgets, metric formats and filter options for the UI."""
    model = load_model()
    return {
        "widgets": [w.model_dump(mode="json", exclude_defaults=False) for w in WIDGETS],
        "metrics": {
            name: {"label": m.label, "format": m.format, "description": m.description}
            for name, m in model.metrics.items()
        },
        "dimensions": {
            name: {"description": d.description, "values": d.allowed_values}
            for name, d in model.dimensions.items()
        },
        "filters": list(FILTER_DIMENSIONS),
    }


# Sync endpoint: FastAPI runs it in a worker thread (blocking DB driver).
@router.post("/query", response_model=DashboardQueryResponse)
def query(payload: DashboardQueryRequest):
    try:
        compiled = compile_query(apply_filters(payload.query, payload.filters))
    except SemanticError as e:
        raise HTTPException(status_code=422, detail=str(e))
    try:
        rows = run_read_only(compiled.sql, max_rows=500)
    except SQLGuardrailError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("dashboard query failed")
        raise HTTPException(status_code=500, detail="Query failed - see server logs")
    return DashboardQueryResponse(rows=rows, sql=compiled.sql, ignored_filters=compiled.ignored_filters)

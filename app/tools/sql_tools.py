import json
import re
from datetime import date, datetime
from decimal import Decimal

from langchain_core.tools import tool
from sqlalchemy import create_engine, text

from app.core.config import settings
from app.schemas.tools import SQLExecutionInput

engine = create_engine(
    settings.readonly_db_uri,
    isolation_level="AUTOCOMMIT",
    connect_args={
        "options": "-c default_transaction_read_only=on -c statement_timeout=5000"
    },
)

# Statements that must never reach the database. These are checked before the
# role-level guardrail so that tool-call errors are descriptive to the agent.
# Word-boundary matching avoids false positives on column names like
# `updated_at` (which contains `update` as a substring).
_FORBIDDEN_KEYWORDS = (
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "truncate",
    "create",
    "grant",
    "revoke",
    "vacuum",
)
_FORBIDDEN_RE = re.compile(
    r"\b(" + "|".join(_FORBIDDEN_KEYWORDS) + r")\b", re.IGNORECASE
)


class SQLGuardrailError(ValueError):
    """The statement was rejected before reaching the database."""


def validate_read_only(query: str) -> str:
    """Return the cleaned statement, or raise SQLGuardrailError."""
    clean_sql = query.strip().rstrip(";")

    # Guardrail 1: only SELECT / WITH statements permitted.
    if not clean_sql.lower().startswith(("select", "with")):
        raise SQLGuardrailError("Security Restriction: Only SELECT or WITH queries permitted.")

    # Guardrail 2: reject mutating keywords as standalone words in the statement.
    match = _FORBIDDEN_RE.search(clean_sql)
    if match:
        raise SQLGuardrailError(
            f"Security Restriction: '{match.group(1)}' statements are not permitted."
        )
    return clean_sql


def _jsonable(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def run_read_only(query: str, max_rows: int = 100) -> list[dict]:
    """Validate and execute a read-only query; returns at most max_rows rows.
    Raises SQLGuardrailError or the database error."""
    clean_sql = validate_read_only(query)
    with engine.connect() as conn:
        result = conn.execute(text(clean_sql))
        return [
            {k: _jsonable(v) for k, v in row._mapping.items()}
            for row in result.fetchmany(max_rows)
        ]


@tool("execute_read_only_sql", args_schema=SQLExecutionInput)
def execute_read_only_sql(query: str) -> str:
    """Executes SELECT queries against PostgreSQL database using read-only permissions."""
    try:
        rows = run_read_only(query)
    except SQLGuardrailError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})
    return json.dumps({"status": "success", "data": rows}, default=str)

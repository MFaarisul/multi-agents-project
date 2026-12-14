"""Deterministic SemanticQuery -> PostgreSQL compiler.

Every simple metric compiles to one aggregate SELECT over its base entity,
joined many-to-one to whatever entities the requested dimensions/filters live
on. Several metrics (and ratio metrics) are combined as CTEs joined on the
shared group-by columns. Filter values are validated against the model's
allowed values and emitted as escaped literals, so the output is always a
single read-only SELECT.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Optional

from app.semantic.models import Join, SemanticModel, SemanticQuery, load_model

DEFAULT_LIMIT = 100
_AGG = {
    "sum": "SUM({})",
    "count": "COUNT({})",
    "count_distinct": "COUNT(DISTINCT {})",
    "avg": "ROUND(AVG({}), 2)",
}


class SemanticError(ValueError):
    """The query cannot be expressed with the semantic layer."""


@dataclass
class CompiledQuery:
    sql: str
    columns: list[str]
    ignored_filters: list[str] = field(default_factory=list)


def _lit(value) -> str:
    if isinstance(value, int):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def _normalize(model: SemanticModel, dim_name: str, values: list[str]) -> list:
    dim = model.dimensions[dim_name]
    if not values:
        raise SemanticError(f"Filter on '{dim_name}' has no values.")
    if dim.type == "number":
        try:
            out = [int(v) for v in values]
        except (TypeError, ValueError):
            raise SemanticError(f"Filter on '{dim_name}' needs integer values, got {values}.")
    else:
        lookup = {str(v).lower(): v for v in dim.allowed_values}
        out = []
        for v in values:
            canonical = lookup.get(str(v).strip().lower())
            if canonical is None:
                raise SemanticError(
                    f"'{v}' is not a valid {dim_name}. Allowed: {', '.join(map(str, dim.allowed_values))}."
                )
            out.append(canonical)
    return out


def _validate(q: SemanticQuery, model: SemanticModel) -> None:
    for m in q.metrics:
        if m not in model.metrics:
            raise SemanticError(f"Unknown metric '{m}'. Available: {', '.join(model.metrics)}.")
    for d in q.dimensions:
        if d not in model.dimensions:
            raise SemanticError(f"Unknown dimension '{d}'. Available: {', '.join(model.dimensions)}.")
    for f in q.filters:
        if f.dimension not in model.dimensions:
            raise SemanticError(f"Unknown filter dimension '{f.dimension}'.")
    if q.date_from and q.date_to and q.date_from > q.date_to:
        raise SemanticError("date_from is after date_to.")
    if len(set(q.metrics)) != len(q.metrics) or len(set(q.dimensions)) != len(q.dimensions):
        raise SemanticError("Metrics and dimensions must not repeat.")


def _leaf_select(
    name: str, q: SemanticQuery, model: SemanticModel, ignored: list[str]
) -> tuple[str, list[str]]:
    """SELECT computing one simple metric grouped by the query's dimensions."""
    m = model.metrics[name]
    reach = model.reachable(m.entity)
    needed: set[str] = set()
    select, group_cols = [], []

    for d in q.dimensions:
        dim = model.dimensions[d]
        if dim.entity not in reach:
            raise SemanticError(
                f"Dimension '{d}' cannot be combined with metric '{name}': there is no "
                f"many-to-one path from {m.entity} to {dim.entity}."
            )
        needed.add(dim.entity)
        select.append(f"{dim.entity}.{dim.column} AS {d}")
        group_cols.append(d)

    td = model.time_dimensions[m.time_dimension] if m.time_dimension else None
    if q.time_grain:
        if td is None:
            raise SemanticError(
                f"Metric '{name}' is a point-in-time snapshot with no time dimension; "
                "it cannot be broken down by period."
            )
        needed.add(td.entity)
        select.append(f"date_trunc('{q.time_grain}', {td.entity}.{td.column})::date AS period")
        group_cols.append("period")

    select.append(f"{_AGG[m.agg].format(m.expr)} AS {name}")

    where = list(m.filters)
    for f in q.filters:
        dim = model.dimensions[f.dimension]
        if dim.entity not in reach:
            ignored.append(f"{f.dimension} (does not apply to {m.label})")
            continue
        needed.add(dim.entity)
        values = ", ".join(_lit(v) for v in _normalize(model, f.dimension, f.values))
        op = "IN" if f.op == "in" else "NOT IN"
        where.append(f"{dim.entity}.{dim.column} {op} ({values})")

    if q.date_from or q.date_to:
        if td is None:
            ignored.append(f"date range (does not apply to {m.label})")
        else:
            needed.add(td.entity)
            col = f"{td.entity}.{td.column}"
            if q.date_from:
                where.append(f"{col} >= {_lit(q.date_from.isoformat())}")
            if q.date_to:
                where.append(f"{col} < {_lit((q.date_to + timedelta(days=1)).isoformat())}")

    # Union of join paths, parents always after the child that reaches them.
    steps: list[tuple[str, Join]] = []
    for ent in sorted(needed, key=lambda e: len(reach[e])):
        for step in reach[ent]:
            if step not in steps:
                steps.append(step)

    sql = f"SELECT {', '.join(select)}\nFROM {model.entities[m.entity].table}"
    for _, join in steps:
        sql += f"\nJOIN {model.entities[join.to].table} ON {join.condition}"
    if where:
        sql += "\nWHERE " + "\n  AND ".join(where)
    if group_cols:
        sql += "\nGROUP BY " + ", ".join(str(i) for i in range(1, len(group_cols) + 1))
    return sql, group_cols


def _order_and_limit(q: SemanticQuery, columns: list[str], group_cols: list[str]) -> str:
    clauses = []
    for ob in q.order_by:
        if ob.field not in columns:
            raise SemanticError(f"Cannot order by '{ob.field}'; it is not an output column.")
        clauses.append(f"{ob.field} {ob.direction.upper()} NULLS LAST")
    if not clauses:
        if "period" in group_cols:
            clauses.append("period ASC")
        elif group_cols:
            clauses.append(f"{q.metrics[0]} DESC NULLS LAST")
    sql = f"\nORDER BY {', '.join(clauses)}" if clauses else ""
    if group_cols:
        sql += f"\nLIMIT {min(q.limit or DEFAULT_LIMIT, 500)}"
    return sql


def compile_query(q: SemanticQuery, model: Optional[SemanticModel] = None) -> CompiledQuery:
    model = model or load_model()
    _validate(q, model)

    ignored: list[str] = []
    leaves: list[str] = []
    for name in q.metrics:
        for leaf in model.leaf_metrics(name):
            if leaf not in leaves:
                leaves.append(leaf)

    selects = {}
    group_cols: list[str] = []
    for leaf in leaves:
        selects[leaf], group_cols = _leaf_select(leaf, q, model, ignored)
    ignored = list(dict.fromkeys(ignored))
    columns = group_cols + list(q.metrics)

    # Single simple metric: one flat, readable SELECT.
    if len(q.metrics) == 1 and leaves == q.metrics:
        sql = selects[leaves[0]] + _order_and_limit(q, columns, group_cols)
        return CompiledQuery(sql=sql, columns=columns, ignored_filters=ignored)

    ctes = ",\n".join(
        f"m_{leaf} AS (\n  " + selects[leaf].replace("\n", "\n  ") + "\n)" for leaf in leaves
    )
    join_kw = f"FULL OUTER JOIN {{}} USING ({', '.join(group_cols)})" if group_cols else "CROSS JOIN {}"
    from_sql = f"m_{leaves[0]}" + "".join(
        "\n" + join_kw.format(f"m_{leaf}") for leaf in leaves[1:]
    )

    out = list(group_cols)
    for name in q.metrics:
        metric = model.metrics[name]
        if metric.type == "ratio":
            out.append(
                f"ROUND(m_{metric.numerator}.{metric.numerator}::numeric"
                f" / NULLIF(m_{metric.denominator}.{metric.denominator}, 0), 4) AS {name}"
            )
        elif metric.agg in ("sum", "count", "count_distinct"):
            # A group missing from one metric's CTE has nothing to add up: 0.
            out.append(f"COALESCE(m_{name}.{name}, 0) AS {name}")
        else:
            out.append(f"m_{name}.{name}")

    sql = f"WITH {ctes}\nSELECT {', '.join(out)}\nFROM {from_sql}"
    sql += _order_and_limit(q, columns, group_cols)
    return CompiledQuery(sql=sql, columns=columns, ignored_filters=ignored)

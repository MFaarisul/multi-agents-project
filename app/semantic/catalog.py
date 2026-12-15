"""Prompt-ready renderings of the semantic model."""

from __future__ import annotations

from functools import lru_cache

from app.semantic.models import load_model


@lru_cache
def render_metric_catalog() -> str:
    """Metrics, dimensions and grains: context for planning a SemanticQuery."""
    model = load_model()
    lines = ["METRICS (name [format] — definition | time-aware? | usable dimensions):"]
    for name, m in model.metrics.items():
        time_aware = "time-aware" if model.metric_time_dimension(name) else "snapshot, no period breakdown"
        dims = ", ".join(model.compatible_dimensions(name)) or "none"
        lines.append(f"- {name} [{m.format}] — {m.description} | {time_aware} | dims: {dims}")
    lines.append("")
    lines.append("DIMENSIONS (name — description: allowed values):")
    for name, d in model.dimensions.items():
        values = ", ".join(map(str, d.allowed_values))
        lines.append(f"- {name} — {d.description}: {values}")
    lines.append("")
    lines.append(
        "TIME: time_grain in day|week|month|quarter|year groups each metric by its own "
        "time dimension (output column 'period'); date_from/date_to filter that same date."
    )
    return "\n".join(lines)


@lru_cache
def render_schema_catalog() -> str:
    """Physical tables, joins and business rules: context for free-form SQL."""
    model = load_model()
    lines = ["POSTGRESQL TABLES:"]
    for ent in model.entities.values():
        cols = ", ".join(f"{c} ({t})" for c, t in ent.columns.items())
        lines.append(f"- {ent.table}: {ent.description}\n    columns: {cols}")
        for j in ent.joins:
            lines.append(f"    join: {j.condition}")
    lines.append("")
    lines.append("METRIC DEFINITIONS (use exactly these definitions):")
    for name, m in model.metrics.items():
        if m.type == "ratio":
            lines.append(f"- {name}: {m.numerator} / {m.denominator}")
        else:
            where = f" WHERE {' AND '.join(m.filters)}" if m.filters else ""
            lines.append(f"- {name}: {m.agg.upper()}({m.expr}) FROM {m.entity}{where}")
    if model.notes:
        lines.append("")
        lines.append("BUSINESS RULES:")
        lines.extend(f"- {n}" for n in model.notes)
    return "\n".join(lines)

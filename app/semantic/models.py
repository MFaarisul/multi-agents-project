"""Typed view of semantic_model.yaml plus the query contract (SemanticQuery)
shared by the text-to-SQL agent and the dashboard API."""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

MODEL_PATH = Path(__file__).with_name("semantic_model.yaml")

TimeGrain = Literal["day", "week", "month", "quarter", "year"]


# --- Model definition ----------------------------------------------------------
class Join(BaseModel):
    to: str
    condition: str


class Entity(BaseModel):
    table: str
    primary_key: str
    description: str = ""
    columns: dict[str, str] = {}
    joins: list[Join] = []


class Dimension(BaseModel):
    entity: str
    column: str
    description: str = ""
    type: Literal["category", "number"] = "category"
    allowed_values: list[str | int] = []


class TimeDimension(BaseModel):
    entity: str
    column: str


class Metric(BaseModel):
    label: str
    description: str
    type: Literal["simple", "ratio"] = "simple"
    entity: Optional[str] = None
    agg: Optional[Literal["sum", "count", "count_distinct", "avg"]] = None
    expr: Optional[str] = None
    filters: list[str] = []
    time_dimension: Optional[str] = None
    numerator: Optional[str] = None
    denominator: Optional[str] = None
    format: Literal["currency", "number", "percent"] = "number"


class SemanticModel(BaseModel):
    entities: dict[str, Entity]
    dimensions: dict[str, Dimension]
    time_dimensions: dict[str, TimeDimension]
    metrics: dict[str, Metric]
    notes: list[str] = []

    @model_validator(mode="after")
    def _check_references(self) -> "SemanticModel":
        for name, ent in self.entities.items():
            for j in ent.joins:
                if j.to not in self.entities:
                    raise ValueError(f"entity {name}: join to unknown entity {j.to}")
        for name, dim in {**self.dimensions, **self.time_dimensions}.items():
            if dim.entity not in self.entities:
                raise ValueError(f"dimension {name}: unknown entity {dim.entity}")
        for name, m in self.metrics.items():
            if m.type == "ratio":
                for part in (m.numerator, m.denominator):
                    if part not in self.metrics or self.metrics[part].type != "simple":
                        raise ValueError(f"metric {name}: ratio parts must be simple metrics")
            else:
                if m.entity not in self.entities or not m.agg or not m.expr:
                    raise ValueError(f"metric {name}: simple metrics need entity, agg and expr")
                if m.time_dimension and m.time_dimension not in self.time_dimensions:
                    raise ValueError(f"metric {name}: unknown time dimension {m.time_dimension}")
        return self

    def reachable(self, base: str) -> dict[str, list[tuple[str, Join]]]:
        """Entities reachable from `base` along many-to-one joins, each with
        the ordered join path [(from_entity, join), ...] that reaches it."""
        paths: dict[str, list[tuple[str, Join]]] = {base: []}
        queue = [base]
        while queue:
            current = queue.pop(0)
            for join in self.entities[current].joins:
                if join.to not in paths:
                    paths[join.to] = paths[current] + [(current, join)]
                    queue.append(join.to)
        return paths

    def leaf_metrics(self, name: str) -> list[str]:
        m = self.metrics[name]
        return [m.numerator, m.denominator] if m.type == "ratio" else [name]

    def metric_entities(self, name: str) -> list[str]:
        return [self.metrics[leaf].entity for leaf in self.leaf_metrics(name)]

    def metric_time_dimension(self, name: str) -> Optional[str]:
        """A metric is time-aware only if every leaf has a time dimension."""
        tds = [self.metrics[leaf].time_dimension for leaf in self.leaf_metrics(name)]
        return tds[0] if all(tds) else None

    def compatible_dimensions(self, name: str) -> list[str]:
        """Dimensions usable (group-by or filter) with every leaf of a metric."""
        reach = [set(self.reachable(e)) for e in self.metric_entities(name)]
        return [d for d, dim in self.dimensions.items() if all(dim.entity in r for r in reach)]


@lru_cache
def load_model() -> SemanticModel:
    with open(MODEL_PATH, encoding="utf-8") as f:
        return SemanticModel.model_validate(yaml.safe_load(f))


# --- Query contract -------------------------------------------------------------
class Filter(BaseModel):
    dimension: str = Field(description="Dimension name from the semantic layer.")
    op: Literal["in", "not_in"] = "in"
    values: list[str] = Field(description="Allowed values of the dimension.")


class OrderBy(BaseModel):
    field: str = Field(description="A requested metric, dimension, or 'period'.")
    direction: Literal["asc", "desc"] = "desc"


class SemanticQuery(BaseModel):
    """A metric query against the semantic layer. It is compiled to SQL
    deterministically; the model never writes SQL on this path."""

    metrics: list[str] = Field(min_length=1, description="Metric names to compute.")
    dimensions: list[str] = Field(default=[], description="Dimensions to group by.")
    filters: list[Filter] = Field(default=[], description="Dimension filters.")
    time_grain: Optional[TimeGrain] = Field(
        default=None,
        description="Group by this grain of each metric's own time dimension (output column 'period').",
    )
    date_from: Optional[date] = Field(default=None, description="Inclusive start date (YYYY-MM-DD).")
    date_to: Optional[date] = Field(default=None, description="Inclusive end date (YYYY-MM-DD).")
    order_by: list[OrderBy] = Field(default=[], description="Sort order; defaults are sensible.")
    limit: Optional[int] = Field(default=None, ge=1, le=500, description="Max rows (top-N questions).")

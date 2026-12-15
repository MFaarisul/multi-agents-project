"""Structured contracts produced by the LLM agents (tool-calling structured output)."""

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.semantic.models import Filter, OrderBy, SemanticQuery

OutputMode = Literal["concise_text", "markdown_table", "pdf_report"]
ValueFormat = Literal["currency", "number", "percent"]


# --- Dashboard ------------------------------------------------------------------
class DashboardFilters(BaseModel):
    """Global dashboard filters. Empty lists mean 'all'."""
    country: list[str] = []
    segment: list[str] = []
    plan_tier: list[str] = []
    date_from: Optional[date] = None
    date_to: Optional[date] = None


class DashboardAction(BaseModel):
    """A UI command the chatbot sends to the dashboard.

    LLM-facing schemas keep list fields flat and REQUIRED ("[] if unused"):
    tool-calling models tend to omit optional array arguments entirely."""
    type: Literal["set_filters", "reset_filters", "focus_widget"] = Field(
        description=(
            "set_filters: change the filters given below (filters left empty are kept); "
            "reset_filters: clear all filters; focus_widget: scroll to and highlight a widget."
        )
    )
    country: list[str] = Field(description="set_filters: countries to show; [] leaves the filter unchanged.")
    segment: list[str] = Field(description="set_filters: segments to show; [] leaves the filter unchanged.")
    plan_tier: list[str] = Field(description="set_filters: plan tiers to show; [] leaves the filter unchanged.")
    date_from: Optional[date] = Field(default=None, description="set_filters: start date.")
    date_to: Optional[date] = Field(default=None, description="set_filters: end date.")
    widget_id: Optional[str] = Field(default=None, description="focus_widget: the widget id.")


# --- Supervisor -------------------------------------------------------------------
class SupervisorDecision(BaseModel):
    """Routing decision produced by the supervisor LLM."""
    intent: Literal["analytics", "dashboard_control", "off_topic"] = Field(
        description=(
            "analytics: a question about Apex Dynamics data, metrics, documents or policies. "
            "dashboard_control: ONLY asks to change or navigate the dashboard (filter, reset, show a widget). "
            "off_topic: greetings, small talk, or anything unrelated to Apex Dynamics analytics."
        )
    )
    requires_rag_context: bool = Field(
        description="True if corporate documents (glossary, policies, reports, figures) are needed."
    )
    requires_sql_data: bool = Field(
        description="True if structured data from the database is needed."
    )
    output_mode: OutputMode = Field(
        description=(
            "concise_text for quick factual answers, markdown_table when the user wants a table "
            "or breakdown, pdf_report only when the user explicitly asks for a report or document."
        )
    )
    dashboard_actions: list[DashboardAction] = Field(
        description="Dashboard commands, only when the user explicitly asks to change the dashboard; [] otherwise.",
    )
    reply: Optional[str] = Field(
        default=None,
        description="For dashboard_control only: one short sentence confirming what changed.",
    )


class EvaluatorDecision(BaseModel):
    """Structured decision produced by the supervisor evaluator LLM."""
    requires_sql_data: bool = Field(
        description=(
            "True if structured SQL data from the database is still needed to "
            "answer the user's query after reviewing the retrieved RAG context. "
            "False if the RAG context alone is sufficient."
        )
    )


# --- Text-to-SQL ----------------------------------------------------------------------
class PlannedQuery(SemanticQuery):
    """SemanticQuery as the LLM fills it: list fields are required."""
    dimensions: list[str] = Field(description="Dimensions to group by; [] for none.")
    filters: list[Filter] = Field(description="Dimension filters; [] for none.")
    order_by: list[OrderBy] = Field(description="Sort order; [] for the default.")


class SemanticPlan(BaseModel):
    """The text-to-SQL agent's first step: express the question as a metric query."""
    answerable: bool = Field(
        description="True if the question can be answered exactly with the listed metrics and dimensions."
    )
    query: Optional[PlannedQuery] = Field(
        default=None, description="The metric query, when answerable is true."
    )
    reason: str = Field(description="One short sentence justifying the choice.")


# --- Insight & visualization ---------------------------------------------------------
class InsightReport(BaseModel):
    """Analyst-style findings grounded in pre-computed statistics."""
    headline: str = Field(description="The single most important finding, one sentence with a number.")
    insights: list[str] = Field(description="2 to 4 additional findings, each one sentence with numbers.")
    anomalies: list[str] = Field(
        description="Outliers or surprising values worth checking; [] if none."
    )
    follow_up_questions: list[str] = Field(
        description="Exactly 3 natural follow-up questions the user could ask next."
    )


class ChartSpec(BaseModel):
    """Renderer-agnostic chart description (Recharts in the UI, matplotlib in PDFs)."""
    type: Literal["bar", "horizontal_bar", "line", "area", "pie", "kpi", "table"]
    x: Optional[str] = Field(default=None, description="Category or time column (none for kpi).")
    y: list[str] = Field(description="Numeric column(s) to plot.")
    title: str
    format: Optional[ValueFormat] = Field(default=None, description="Value format of the y columns.")

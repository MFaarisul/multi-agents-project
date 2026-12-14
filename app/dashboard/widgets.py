"""Dashboard definition. Every widget is a semantic-layer query plus a chart
spec, served to the UI via /api/v1/dashboard/meta and listed in the
supervisor prompt so the chatbot can focus widgets by id."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from app.schemas.decisions import ChartSpec, DashboardFilters
from app.semantic.models import Filter, SemanticQuery


class Widget(BaseModel):
    id: str
    title: str
    description: str
    size: Literal["kpi", "half", "full"]
    query: SemanticQuery
    chart: ChartSpec


def _kpi(wid: str, metric: str, title: str, fmt: str, description: str) -> Widget:
    return Widget(
        id=wid,
        title=title,
        description=description,
        size="kpi",
        query=SemanticQuery(metrics=[metric]),
        chart=ChartSpec(type="kpi", y=[metric], title=title, format=fmt),
    )


WIDGETS: list[Widget] = [
    _kpi("kpi_revenue", "revenue", "Revenue", "currency", "Completed-order revenue"),
    _kpi("kpi_mrr", "mrr", "MRR", "currency", "Monthly recurring revenue (active subscriptions)"),
    _kpi("kpi_active_customers", "active_customers", "Active customers", "number", "Customers with an active subscription"),
    _kpi("kpi_refund_rate", "refund_rate", "Refund rate", "percent", "Refunded amount / revenue"),
    _kpi("kpi_aov", "avg_order_value", "Avg order value", "currency", "Average completed order"),
    _kpi("kpi_marketing_spend", "marketing_spend", "Marketing spend", "currency", "Total campaign spend"),
    Widget(
        id="revenue_trend",
        title="Revenue trend",
        description="Monthly completed-order revenue",
        size="full",
        query=SemanticQuery(metrics=["revenue", "order_count"], time_grain="month"),
        chart=ChartSpec(type="area", x="period", y=["revenue"], title="Revenue by month", format="currency"),
    ),
    Widget(
        id="revenue_by_country",
        title="Revenue by country",
        description="Completed-order revenue per customer country",
        size="half",
        query=SemanticQuery(metrics=["revenue"], dimensions=["country"]),
        chart=ChartSpec(type="bar", x="country", y=["revenue"], title="Revenue by country", format="currency"),
    ),
    Widget(
        id="mrr_by_plan",
        title="MRR by plan tier",
        description="Monthly recurring revenue per plan tier",
        size="half",
        query=SemanticQuery(metrics=["mrr", "active_subscriptions"], dimensions=["plan_tier"]),
        chart=ChartSpec(type="bar", x="plan_tier", y=["mrr"], title="MRR by plan tier", format="currency"),
    ),
    Widget(
        id="refunds_by_reason",
        title="Refunds by reason",
        description="Refunded amount per refund reason",
        size="half",
        query=SemanticQuery(metrics=["refund_amount", "refund_count"], dimensions=["refund_reason"]),
        chart=ChartSpec(type="horizontal_bar", x="refund_reason", y=["refund_amount"], title="Refunds by reason", format="currency"),
    ),
    Widget(
        id="orders_by_status",
        title="Orders by status",
        description="Order count per order status",
        size="half",
        query=SemanticQuery(metrics=["order_count"], dimensions=["order_status"]),
        chart=ChartSpec(type="pie", x="order_status", y=["order_count"], title="Orders by status", format="number"),
    ),
    Widget(
        id="marketing_by_channel",
        title="Marketing spend vs budget",
        description="Campaign spend and budget per channel",
        size="half",
        query=SemanticQuery(metrics=["marketing_spend", "marketing_budget"], dimensions=["channel"]),
        chart=ChartSpec(type="bar", x="channel", y=["marketing_spend", "marketing_budget"], title="Spend vs budget by channel", format="currency"),
    ),
    Widget(
        id="new_customers_trend",
        title="New customers",
        description="Monthly customer signups",
        size="half",
        query=SemanticQuery(metrics=["new_customers"], time_grain="month"),
        chart=ChartSpec(type="line", x="period", y=["new_customers"], title="New customers by month", format="number"),
    ),
]

WIDGET_IDS = {w.id for w in WIDGETS}
FILTER_DIMENSIONS = ("country", "segment", "plan_tier")


def apply_filters(query: SemanticQuery, filters: DashboardFilters | None) -> SemanticQuery:
    """Merge global dashboard filters into a widget query (query values win)."""
    if filters is None:
        return query
    q = query.model_copy(deep=True)
    own = {f.dimension for f in q.filters}
    for dim in FILTER_DIMENSIONS:
        values = getattr(filters, dim)
        if values and dim not in own:
            q.filters.append(Filter(dimension=dim, values=values))
    q.date_from = q.date_from or filters.date_from
    q.date_to = q.date_to or filters.date_to
    return q


def render_widget_catalog() -> str:
    return "\n".join(f"- {w.id}: {w.title} ({w.description})" for w in WIDGETS)

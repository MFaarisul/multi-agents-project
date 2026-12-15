import pytest

from app.dashboard.widgets import WIDGETS, apply_filters
from app.schemas.decisions import DashboardFilters
from app.semantic.catalog import render_metric_catalog, render_schema_catalog
from app.semantic.compiler import SemanticError, compile_query
from app.semantic.models import SemanticQuery, load_model
from app.tools.sql_tools import validate_read_only


def q(**kwargs) -> SemanticQuery:
    return SemanticQuery(**kwargs)


def test_model_loads_and_references_are_valid():
    model = load_model()
    assert "revenue" in model.metrics and "country" in model.dimensions


def test_revenue_by_country_applies_metric_filter_and_join():
    c = compile_query(q(metrics=["revenue"], dimensions=["country"]))
    assert "SUM(orders.amount) AS revenue" in c.sql
    assert "orders.order_status = 'completed'" in c.sql
    assert "JOIN customers ON orders.customer_id = customers.customer_id" in c.sql
    assert "ORDER BY revenue DESC" in c.sql
    assert c.columns == ["country", "revenue"]


def test_time_grain_and_date_range_use_metric_time_dimension():
    c = compile_query(q(metrics=["revenue"], time_grain="month", date_from="2025-01-01", date_to="2025-03-31"))
    assert "date_trunc('month', orders.created_at)::date AS period" in c.sql
    assert "orders.created_at >= '2025-01-01'" in c.sql
    assert "orders.created_at < '2025-04-01'" in c.sql  # inclusive end date
    assert "ORDER BY period ASC" in c.sql


def test_filter_values_are_normalized_to_allowed_values():
    c = compile_query(q(metrics=["mrr"], filters=[{"dimension": "country", "values": ["germany"]}]))
    assert "customers.country IN ('Germany')" in c.sql


def test_invalid_filter_value_is_rejected():
    with pytest.raises(SemanticError, match="not a valid country"):
        compile_query(q(metrics=["revenue"], filters=[{"dimension": "country", "values": ["Mars'; DROP"]}]))


def test_unknown_metric_is_rejected():
    with pytest.raises(SemanticError, match="Unknown metric"):
        compile_query(q(metrics=["profit"]))


def test_fan_out_dimension_is_rejected():
    # orders -> subscriptions is one-to-many through customers: never joined.
    with pytest.raises(SemanticError, match="cannot be combined"):
        compile_query(q(metrics=["revenue"], dimensions=["plan_tier"]))


def test_snapshot_metric_rejects_time_grain():
    with pytest.raises(SemanticError, match="snapshot"):
        compile_query(q(metrics=["mrr"], time_grain="month"))


def test_unreachable_filter_is_ignored_and_reported():
    c = compile_query(q(metrics=["marketing_spend"], filters=[{"dimension": "country", "values": ["Germany"]}]))
    assert "country" not in c.sql
    assert c.ignored_filters == ["country (does not apply to Marketing spend)"]


def test_ratio_metric_compiles_to_ctes():
    c = compile_query(q(metrics=["refund_rate"], dimensions=["country"]))
    assert "m_refund_amount AS (" in c.sql and "m_revenue AS (" in c.sql
    assert "FULL OUTER JOIN m_revenue USING (country)" in c.sql
    assert "NULLIF(m_revenue.revenue, 0)" in c.sql


def test_multi_metric_without_dimensions_cross_joins():
    c = compile_query(q(metrics=["revenue", "mrr"]))
    assert "CROSS JOIN m_mrr" in c.sql


def test_order_by_unknown_column_is_rejected():
    with pytest.raises(SemanticError):
        compile_query(q(metrics=["revenue"], dimensions=["country"], order_by=[{"field": "profit"}]))


@pytest.mark.parametrize("widget", WIDGETS, ids=lambda w: w.id)
def test_every_widget_compiles_and_passes_guardrails(widget):
    filters = DashboardFilters(country=["Germany"], segment=["SMB"], date_from="2025-01-01")
    compiled = compile_query(apply_filters(widget.query, filters))
    validate_read_only(compiled.sql)


def test_catalogs_render():
    assert "revenue [currency]" in render_metric_catalog()
    assert "BUSINESS RULES" in render_schema_catalog()

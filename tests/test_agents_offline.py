"""Agent logic that needs neither an LLM nor a database."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END

from app.agents import insight, qa_rag, supervisor, supervisor_evaluator, synthesis, text_to_sql, visualization
from app.agents.insight import compute_stats
from app.agents.supervisor import _clean_actions
from app.agents.visualization import validate_chart
from app.schemas.decisions import ChartSpec, DashboardAction


# --- routing -------------------------------------------------------------------
@pytest.mark.parametrize(
    "intent,expected", [("analytics", "qa_rag"), ("off_topic", END), ("dashboard_control", END)]
)
def test_supervisor_route(intent, expected):
    assert supervisor.route({"intent": intent}) == expected


def test_text_to_sql_fans_out_only_with_rows():
    assert text_to_sql.route({"retrieved_data": [{"x": 1}]}) == ["insight", "visualization"]
    assert text_to_sql.route({"retrieved_data": []}) == "synthesis"


NO_FILTERS = {"country": [], "segment": [], "plan_tier": []}


def test_dashboard_actions_are_sanitized():
    actions = _clean_actions([
        DashboardAction(type="set_filters", country=["germany", "Atlantis"], segment=[], plan_tier=[]),
        DashboardAction(type="set_filters", country=[], segment=[], plan_tier=[]),  # nothing to set
        DashboardAction(type="focus_widget", widget_id="not_a_widget", **NO_FILTERS),
        DashboardAction(type="focus_widget", widget_id="revenue_by_country", **NO_FILTERS),
    ])
    assert actions == [
        {"type": "set_filters", "filters": {"country": ["Germany"]}},
        {"type": "focus_widget", "widget_id": "revenue_by_country"},
    ]


# --- insight statistics ------------------------------------------------------------
def test_stats_for_categories_include_shares():
    rows = [{"country": "A", "revenue": 60.0}, {"country": "B", "revenue": 30.0}, {"country": "C", "revenue": 10.0}]
    s = compute_stats(rows)["metrics"]["revenue"]
    assert s["total"] == 100.0
    assert s["top_shares"][0] == {"label": "A", "value": 60.0, "share_pct": 60.0}
    assert s["min"]["label"] == "C"


def test_stats_for_time_series_include_change_and_outliers():
    rows = [{"period": f"2025-{m:02d}-01", "revenue": 100.0} for m in range(1, 12)]
    rows.append({"period": "2025-12-01", "revenue": 1000.0})
    s = compute_stats(rows)["metrics"]["revenue"]
    assert s["change_pct_first_to_last"] == 900.0
    assert s["outliers"][0]["label"] == "2025-12-01"


# --- chart validation ----------------------------------------------------------------
CATS = [{"plan_tier": t, "mrr": v} for t, v in [("Basic", 1.0), ("Pro", 2.0), ("Enterprise", 3.0)]]


def test_valid_spec_is_kept_and_format_inferred():
    spec = validate_chart(ChartSpec(type="bar", x="plan_tier", y=["mrr"], title="MRR"), CATS, "q")
    assert (spec.type, spec.x, spec.y, spec.format) == ("bar", "plan_tier", ["mrr"], "currency")


def test_bad_columns_are_repaired():
    spec = validate_chart(ChartSpec(type="bar", x="tier", y=["value"], title="MRR"), CATS, "q")
    assert spec.x == "plan_tier" and spec.y == ["mrr"]


def test_time_series_becomes_line_and_single_row_becomes_kpi():
    trend = [{"period": f"2025-0{m}-01", "revenue": float(m)} for m in range(1, 5)]
    assert validate_chart(ChartSpec(type="pie", x="period", y=["revenue"], title="t"), trend, "q").type == "line"
    assert validate_chart(None, [{"revenue": 5.0}], "q").type == "kpi"


def test_pie_with_too_many_slices_becomes_bar():
    rows = [{"c": str(i), "v": float(i)} for i in range(10)]
    assert validate_chart(ChartSpec(type="pie", x="c", y=["v"], title="t"), rows, "q").type in ("bar", "horizontal_bar")


# --- full graph with stubbed agents ------------------------------------------------------
async def test_graph_runs_insight_and_visualization_before_synthesis(monkeypatch):
    calls = []

    def stub(name, update):
        async def _node(state):
            calls.append(name)
            return update(state) if callable(update) else update
        return _node

    monkeypatch.setattr(supervisor, "supervisor_node", stub("supervisor", {"intent": "analytics"}))
    monkeypatch.setattr(qa_rag, "node", stub("qa_rag", {"business_rules": "None"}))
    monkeypatch.setattr(supervisor_evaluator, "node", stub("evaluator", {"requires_sql_data": True}))
    monkeypatch.setattr(text_to_sql, "node", stub("text_to_sql", {"retrieved_data": [{"x": "a", "y": 1.0}]}))
    monkeypatch.setattr(insight, "node", stub("insight", {"insights": {"headline": "h"}}))
    monkeypatch.setattr(visualization, "node", stub("visualization", {"chart_spec": {"type": "bar"}}))
    monkeypatch.setattr(
        synthesis,
        "node",
        stub("synthesis", lambda s: {
            "final_response": f"{s['insights']['headline']}|{s['chart_spec']['type']}",
            "messages": [AIMessage(content="done")],
        }),
    )

    from app.graph import build_builder

    graph = build_builder().compile()
    result = await graph.ainvoke({"messages": [HumanMessage(content="q")], "user_query": "q"})
    assert result["final_response"] == "h|bar"
    assert set(calls[4:6]) == {"insight", "visualization"} and calls[-1] == "synthesis"


# ── Figure selection ─────────────────────────────────────────────────────────

def test_embed_figure_links_shows_only_referenced_known_figure():
    from app.agents.synthesis import _embed_figure_links

    text = "Board → CEO [figure: org.png] and also [figure: chart.png] [figure: invented.png]"
    answer, shown = _embed_figure_links(text, ["org.png", "chart.png"])
    assert shown == ["org.png"]                      # at most one figure
    assert "/api/v1/rag-images/org.png" in answer
    assert "chart.png" not in answer and "invented.png" not in answer


def test_embed_figure_links_no_marker_means_no_figure():
    from app.agents.synthesis import _embed_figure_links

    answer, shown = _embed_figure_links("You ran **191** campaigns.", ["chart.png"])
    assert shown == [] and answer == "You ran **191** campaigns."

from __future__ import annotations

import json

from langchain_core.messages import AIMessage, SystemMessage, trim_messages
from langgraph.graph import END

from app.core.llm import structured
from app.core.state import SystemState
from app.dashboard.widgets import FILTER_DIMENSIONS, WIDGET_IDS, render_widget_catalog
from app.schemas.decisions import DashboardAction, SupervisorDecision
from app.semantic.models import load_model

OFF_TOPIC_REPLY = (
    "I'm the **Apex Dynamics analytics assistant** — I answer questions about the "
    "company's data and documents, and I can drive this dashboard. Try:\n"
    "- *What is our MRR by plan tier?*\n"
    "- *Show the revenue trend for Germany*\n"
    "- *What does our refund policy say about Enterprise customers?*"
)

SYSTEM_PROMPT = """You are the Supervisor of a multi-agent analytics assistant for Apex Dynamics,
embedded next to a live business dashboard. Classify the latest user message.

Capabilities behind you:
- Document retrieval (RAG): corporate glossary, refund policy, marketing guidelines,
  governance policy, org structure, revenue report figures/charts.
- SQL database: customers, subscriptions, orders, refunds, marketing campaigns, activity log.
- Dashboard control: set filters, reset filters, focus a widget.

Dashboard widgets:
{widgets}

Dashboard filters (use only these values):
{filters}
- date_from / date_to: ISO dates

Current dashboard state: {dashboard_context}

Rules:
- intent=dashboard_control only when the message just asks to change/navigate the dashboard
  ("filter to Germany", "reset filters", "show me the refunds chart"). Fill dashboard_actions
  and a one-sentence reply.
- intent=analytics for any question about the business, its data, metrics or documents. Set
  requires_sql_data and/or requires_rag_context. If the user ALSO asks to change the dashboard
  ("filter the dashboard to Canada and tell me the revenue"), include dashboard_actions too.
- intent=off_topic for greetings, small talk, thanks, or anything unrelated to Apex Dynamics.
- set_filters only lists the filters that change; "also include X" means current values + X.
- Use the conversation history to resolve follow-ups ("and for Canada?").
"""


def _filter_catalog() -> str:
    model = load_model()
    return "\n".join(
        f"- {d}: {', '.join(map(str, model.dimensions[d].allowed_values))}"
        for d in FILTER_DIMENSIONS
    )


def _clean_actions(actions: list[DashboardAction]) -> list[dict]:
    """Drop unknown widgets and invalid filter values the model may produce."""
    model = load_model()
    cleaned = []
    for action in actions:
        if action.type == "focus_widget":
            if action.widget_id in WIDGET_IDS:
                cleaned.append({"type": "focus_widget", "widget_id": action.widget_id})
        elif action.type == "reset_filters":
            cleaned.append({"type": "reset_filters"})
        elif action.type == "set_filters":
            filters: dict = {}
            for dim in FILTER_DIMENSIONS:
                values = getattr(action, dim)
                if values:  # [] means "leave unchanged"
                    allowed = {str(v).lower(): v for v in model.dimensions[dim].allowed_values}
                    filters[dim] = [allowed[v.lower()] for v in values if v.lower() in allowed]
            for key in ("date_from", "date_to"):
                if getattr(action, key) is not None:
                    filters[key] = getattr(action, key).isoformat()
            if filters:
                cleaned.append({"type": "set_filters", "filters": filters})
    return cleaned


async def supervisor_node(state: SystemState) -> dict:
    messages = trim_messages(
        state.get("messages", []),
        max_tokens=20,
        strategy="last",
        token_counter=len,
        start_on="human",
    )
    system = SYSTEM_PROMPT.format(
        widgets=render_widget_catalog(),
        filters=_filter_catalog(),
        dashboard_context=json.dumps(state.get("dashboard_context") or {}),
    )
    decision: SupervisorDecision = await structured(SupervisorDecision).ainvoke(
        [SystemMessage(content=system)] + messages
    )

    update: dict = {
        "intent": decision.intent,
        "requires_sql_data": decision.requires_sql_data,
        # Every analytics question gets document context (glossary, rules).
        "requires_rag_context": decision.requires_rag_context or decision.intent == "analytics",
        "output_mode": decision.output_mode,
        "dashboard_actions": _clean_actions(decision.dashboard_actions),
    }

    # Terminal intents answer here: no agent call needed.
    if decision.intent == "off_topic":
        update["final_response"] = OFF_TOPIC_REPLY
    elif decision.intent == "dashboard_control":
        update["final_response"] = decision.reply or "Done — the dashboard is updated."
    if decision.intent != "analytics":
        update["output_mode"] = "concise_text"
        update["messages"] = [AIMessage(content=update["final_response"])]
    return update


def route(state: SystemState) -> str:
    return "qa_rag" if state.get("intent") == "analytics" else END

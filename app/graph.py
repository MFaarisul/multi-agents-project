from __future__ import annotations

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, StateGraph

from app.agents import (
    insight,
    qa_rag,
    supervisor,
    supervisor_evaluator,
    synthesis,
    text_to_sql,
    visualization,
)
from app.core.state import SystemState
from app.db.session import get_checkpoint_pool

NODES = (
    "supervisor",
    "qa_rag",
    "supervisor_evaluator",
    "text_to_sql",
    "insight",
    "visualization",
    "synthesis",
)


def build_builder() -> StateGraph:
    """
    supervisor ─┬─ off_topic / dashboard_control ─► END
                └─ analytics ─► qa_rag ─► supervisor_evaluator ─┬─► text_to_sql ─┬─► insight ──────┐
                                                                │                └─► visualization ┴─► synthesis ─► END
                                                                └───────────────────────────────────► synthesis
    """
    builder = StateGraph(SystemState)
    builder.add_node("supervisor", supervisor.supervisor_node)
    builder.add_node("qa_rag", qa_rag.node)
    builder.add_node("supervisor_evaluator", supervisor_evaluator.node)
    builder.add_node("text_to_sql", text_to_sql.node)
    builder.add_node("insight", insight.node)
    builder.add_node("visualization", visualization.node)
    builder.add_node("synthesis", synthesis.node)

    builder.set_entry_point("supervisor")
    builder.add_conditional_edges("supervisor", supervisor.route, ["qa_rag", END])
    builder.add_edge("qa_rag", "supervisor_evaluator")
    builder.add_conditional_edges(
        "supervisor_evaluator", supervisor_evaluator.route, ["text_to_sql", "synthesis"]
    )
    # Fan-out: insight and visualization run in parallel on the SQL result;
    # synthesis waits for both (fan-in) before writing the answer.
    builder.add_conditional_edges(
        "text_to_sql", text_to_sql.route, ["insight", "visualization", "synthesis"]
    )
    builder.add_edge(["insight", "visualization"], "synthesis")
    builder.add_edge("synthesis", END)
    return builder


async def build_agent_graph():
    # AsyncPostgresSaver: the FastAPI endpoints drive the graph via
    # ainvoke / astream_events, which need async checkpoint methods.
    pool = get_checkpoint_pool()
    # Pool is created unopened (open=False, see app.db.session) — open it
    # explicitly; wait=True fails fast if the DB is unreachable.
    await pool.open(wait=True, timeout=30.0)
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    return build_builder().compile(checkpointer=checkpointer)


# Lazily built so importing the module doesn't require a live database.
app_graph = None


async def get_app_graph():
    global app_graph
    if app_graph is None:
        app_graph = await build_agent_graph()
    return app_graph

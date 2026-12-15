import os
import uuid

import pytest
from langchain_core.messages import HumanMessage

pytestmark = pytest.mark.skipif(
    not os.getenv("RUN_LIVE_TESTS"),
    reason="live test: needs Postgres + the LLM endpoint (set RUN_LIVE_TESTS=1)",
)


def _turn(text: str, thread_id: str) -> dict:
    from app.main import MessageRequest, _initial_state

    return _initial_state(MessageRequest(message=text, thread_id=thread_id))


async def test_second_turn_remembers_first_turn():
    from app.graph import get_app_graph

    graph = await get_app_graph()
    thread_id = f"test-{uuid.uuid4()}"
    config = {"configurable": {"thread_id": thread_id}}

    await graph.ainvoke(_turn("What is our total revenue?", thread_id), config=config)
    await graph.ainvoke(_turn("And for Germany only?", thread_id), config=config)

    state = await graph.aget_state(config)
    human = [m.content for m in state.values["messages"] if isinstance(m, HumanMessage)]
    assert human == ["What is our total revenue?", "And for Germany only?"]

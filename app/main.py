import json
import logging
import os
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from langchain_core.messages import HumanMessage

from app.api.dashboard import router as dashboard_router
from app.core.trace import LLMTraceHandler
from app.graph import NODES, get_app_graph
from app.schemas import MessageRequest, MessageResponse
from app.tools.pdf_tools import OUTPUT_DIR

# App loggers propagate to the root logger, which uvicorn does not configure —
# without basicConfig only WARNING+ would surface via Python's last-resort
# handler. Guarded so a custom logging setup is never clobbered.
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

logger = logging.getLogger(__name__)

app = FastAPI(title="Apex Dynamics — Multi-Agent Analytics")
app.include_router(dashboard_router)

# Ingested document images, mounted read-only into this container (mimics an
# S3 bucket prefix). Images are SERVED from here — never copied.
RAG_IMAGES_DIR = os.getenv("IMAGES_DIR", "/app/temp_storage/rag_images")


def _image_urls(names: list[str]) -> list[str]:
    return [f"/api/v1/rag-images/{os.path.basename(n)}" for n in names or []]


def _initial_state(payload: MessageRequest) -> dict:
    """New turn: append the message and reset every per-turn field, so stale
    values from earlier turns on this thread never leak into this answer."""
    return {
        "messages": [HumanMessage(content=payload.message)],
        "user_query": payload.message,
        "thread_id": payload.thread_id,
        "dashboard_context": payload.dashboard_context.model_dump(mode="json")
        if payload.dashboard_context
        else None,
        "intent": "analytics",
        "output_mode": "concise_text",
        "requires_sql_data": False,
        "requires_rag_context": False,
        "dashboard_actions": [],
        "business_rules": None,
        "retrieved_docs": None,
        "retrieved_images": [],
        "sql_strategy": None,
        "semantic_query": None,
        "ignored_filters": [],
        "executed_sql": None,
        "retrieved_data": None,
        "sql_error_count": 0,
        "insights": None,
        "follow_up_questions": [],
        "chart_spec": None,
        "final_response": None,
        "pdf_file_path": None,
    }


def _response(thread_id: str, state: dict) -> MessageResponse:
    return MessageResponse(
        status="completed",
        thread_id=thread_id,
        intent=state.get("intent"),
        final_response=state.get("final_response"),
        output_mode=state.get("output_mode"),
        pdf_file_path=state.get("pdf_file_path"),
        executed_sql=state.get("executed_sql"),
        sql_strategy=state.get("sql_strategy"),
        semantic_query=state.get("semantic_query"),
        ignored_filters=state.get("ignored_filters") or [],
        data=(state.get("retrieved_data") or [])[:100] or None,
        chart_spec=state.get("chart_spec"),
        insights=state.get("insights"),
        follow_up_questions=state.get("follow_up_questions") or [],
        dashboard_actions=state.get("dashboard_actions") or [],
        images=_image_urls(state.get("retrieved_images") or []) or None,
    )


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


@app.get("/api/v1/health")
async def health():
    return {"status": "ok"}


@app.get("/api/v1/rag-images/{filename}")
async def get_rag_image(filename: str):
    """Serve an ingested document image straight from the rag_images folder."""
    safe = os.path.basename(filename)
    if not safe.endswith(".png"):
        raise HTTPException(status_code=400, detail="Only PNG images can be served.")
    path = os.path.join(RAG_IMAGES_DIR, safe)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(path, media_type="image/png", filename=safe)


@app.get("/api/v1/reports/{filename}")
async def download_report(filename: str):
    """Download a generated PDF report (persisted on the host volume)."""
    safe = os.path.basename(filename)  # path-traversal guard
    if not safe.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF reports can be downloaded.")
    path = os.path.join(OUTPUT_DIR, safe)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Report not found.")
    return FileResponse(path, media_type="application/pdf", filename=safe)


@app.post("/api/v1/chat/stream")
async def stream_query(payload: MessageRequest):
    """SSE stream: node lifecycle events (live agent trace), early
    dashboard_actions / images events, then the full 'completed' result."""
    thread_id = payload.thread_id
    trace = LLMTraceHandler()
    t0 = time.perf_counter()
    config = {"configurable": {"thread_id": thread_id}, "callbacks": [trace]}
    graph = await get_app_graph()

    async def event_generator():
        try:
            async for event in graph.astream_events(
                _initial_state(payload), config=config, version="v2"
            ):
                kind, name = event.get("event"), event.get("name")
                if name not in NODES or kind not in ("on_chain_start", "on_chain_end"):
                    continue
                if kind == "on_chain_start":
                    yield _sse({"status": "node_started", "node": name})
                    continue
                yield _sse({"status": "node_completed", "node": name})
                output = event.get("data", {}).get("output") or {}
                if not isinstance(output, dict):
                    continue
                if name == "supervisor" and output.get("dashboard_actions"):
                    yield _sse({"status": "dashboard_actions", "actions": output["dashboard_actions"]})
                elif name == "qa_rag" and output.get("retrieved_images"):
                    yield _sse({"status": "images", "images": _image_urls(output["retrieved_images"])})

            final = await graph.aget_state(config)
            yield _sse({"status": "completed", "result": _response(thread_id, final.values).model_dump()})
            trace.log_summary(time.perf_counter() - t0)
        except Exception as e:
            logger.exception("SSE stream failed")
            yield _sse({"status": "error", "message": str(e)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/v1/chat/invoke", response_model=MessageResponse)
async def invoke_query(payload: MessageRequest):
    """Non-streaming endpoint that returns the final state."""
    trace = LLMTraceHandler()
    t0 = time.perf_counter()
    config = {"configurable": {"thread_id": payload.thread_id}, "callbacks": [trace]}
    graph = await get_app_graph()
    try:
        result = await graph.ainvoke(_initial_state(payload), config=config)
        trace.log_summary(time.perf_counter() - t0)
        return _response(payload.thread_id, result)
    except Exception:
        logger.exception("invoke_query failed")
        return JSONResponse(
            {"status": "error", "message": "Internal error - see server logs"},
            status_code=500,
        )

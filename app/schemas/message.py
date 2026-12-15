from typing import Any, Optional

from pydantic import BaseModel, Field

from app.schemas.decisions import DashboardFilters


class DashboardContext(BaseModel):
    """What the user is currently looking at on the dashboard."""

    filters: DashboardFilters = DashboardFilters()
    focused_widget: Optional[str] = None


class MessageRequest(BaseModel):
    """Body for the chat endpoints."""

    message: str = Field(min_length=1, description="The user's chat message")
    thread_id: str = Field(
        default="default_session",
        description="Conversation thread id — reuse it across calls to keep context",
    )
    dashboard_context: Optional[DashboardContext] = Field(
        default=None, description="Current dashboard state, so the assistant can refer to it"
    )


class MessageResponse(BaseModel):
    """Final result returned by /api/v1/chat/invoke (and the SSE 'completed' event)."""

    status: str
    thread_id: str
    intent: Optional[str] = None
    final_response: Optional[str] = None
    output_mode: Optional[str] = None
    pdf_file_path: Optional[str] = None
    executed_sql: Optional[str] = None
    sql_strategy: Optional[str] = None
    semantic_query: Optional[dict[str, Any]] = None
    ignored_filters: list[str] = []
    data: Optional[list[dict[str, Any]]] = None
    chart_spec: Optional[dict[str, Any]] = None
    insights: Optional[dict[str, Any]] = None
    follow_up_questions: list[str] = []
    dashboard_actions: list[dict[str, Any]] = []
    images: Optional[list[str]] = Field(
        default=None, description="URLs of retrieved RAG images relevant to the query"
    )

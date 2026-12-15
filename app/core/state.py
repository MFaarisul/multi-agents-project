from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class SystemState(TypedDict):
    # Persistent conversation memory across turns (add_messages appends history)
    messages: Annotated[List[BaseMessage], add_messages]

    # Request context
    user_query: str
    thread_id: str
    dashboard_context: Optional[Dict[str, Any]]  # current dashboard filters

    # Supervisor routing
    intent: Literal["analytics", "dashboard_control", "off_topic"]
    output_mode: Literal["concise_text", "markdown_table", "pdf_report"]
    requires_sql_data: bool
    requires_rag_context: bool
    dashboard_actions: List[Dict[str, Any]]

    # Retrieval (qa_rag)
    business_rules: Optional[str]
    retrieved_docs: Optional[List[str]]
    retrieved_images: Optional[List[str]]   # candidate figures from retrieval
    image_captions: Dict[str, str]          # filename -> VLM caption
    shown_images: List[str]                 # figures synthesis embedded in the answer

    # Text-to-SQL
    sql_strategy: Optional[Literal["semantic", "freeform"]]
    semantic_query: Optional[Dict[str, Any]]
    ignored_filters: List[str]
    executed_sql: Optional[str]
    retrieved_data: Optional[List[Dict[str, Any]]]
    sql_error_count: int

    # Insight & visualization (run in parallel)
    insights: Optional[Dict[str, Any]]
    follow_up_questions: List[str]
    chart_spec: Optional[Dict[str, Any]]

    # Generated artifacts
    final_response: Optional[str]
    pdf_file_path: Optional[str]

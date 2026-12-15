from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import List

from langchain_core.messages import AIMessage

from app.core.history import format_history
from app.core.llm import get_llm
from app.core.state import SystemState
from app.tools.pdf_tools import render_chart, render_pdf

MAX_ROWS_IN_PROMPT = 50

_CONTEXT = """Retrieved SQL data (JSON, {row_count} rows):
{sql_data}

Analyst findings from the Insight agent (grounded statistics):
{insights}

Filters that could not be applied to this data: {ignored}

RAG / business-rule context:
{rag_context}

Candidate figures (filename: what the figure shows):
{images}

Recent conversation:
{history}

User query:
{query}
"""

_COMMON_RULES = """Answer exactly what the user asked — do not pad with background context.
If the SQL data is an empty list ([]), do NOT mention missing database records —
answer from the RAG context alone. If filters could not be applied, say so in one short clause.
Figures: by default show NO figure. Show one only when the user asks to see a chart,
diagram or figure, or asks what something looks like (e.g. an org chart or process),
AND a candidate's description matches that exact subject. Never show a figure for a
question answered by a number, a definition or a policy statement. To show one, place
the marker [figure: filename.png] where it belongs (ONLY filenames from the candidates),
at most one figure. When you show a figure, also describe its key content in words
using its description — never say the context lacks detail the description provides.
Never invent numbers that are not in the data or findings.
"""

SYNTHESIS_PROMPT_TEXT = (
    "You are the Synthesis agent of the Apex Dynamics analytics assistant. Answer the user.\n\n"
    + _CONTEXT
    + """
Respond in markdown, 1 to 4 sentences: **bold** the key number(s); use a short bullet
list only when the answer has 2+ distinct facts. A chart of the data is shown
automatically under your answer — do not describe it. No headings, no tables.
"""
    + _COMMON_RULES
)

SYNTHESIS_PROMPT_TABLE = (
    "You are the Synthesis agent of the Apex Dynamics analytics assistant. Summarize the findings.\n\n"
    + _CONTEXT
    + """
Write a 1 to 2 sentence summary in markdown with the key number(s) in **bold**.
Do NOT add a markdown table — the data table is appended automatically. No headings.
"""
    + _COMMON_RULES
)

REPORT_PROMPT = (
    "You are the Report Writer for Apex Dynamics. Write a professional analytics report.\n\n"
    + _CONTEXT
    + """
Your reply must contain exactly two parts and nothing else:
1. A summary paragraph of 2 to 4 sentences stating the headline result and what it means.
2. The key findings as 3 to 6 short factual lines (one insight per line, with numbers).

Do NOT write headings, section titles, bullet symbols or pipe tables — structure, the
data table and the chart are added automatically. You may **bold** key numbers.
Do not characterize the data beyond what it shows.
"""
    + _COMMON_RULES
)

_PROMPTS = {
    "concise_text": SYNTHESIS_PROMPT_TEXT,
    "markdown_table": SYNTHESIS_PROMPT_TABLE,
    "pdf_report": REPORT_PROMPT,
}

_IMAGE_LINK_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")


MAX_FIGURES = 1


def _embed_figure_links(text: str, image_files: List[str]) -> tuple[str, List[str]]:
    """Replace [figure: name] markers with markdown image links and return the
    figures actually shown. Markers for unknown files (hallucinated) and any
    beyond MAX_FIGURES are stripped."""
    cleaned, shown = text or "", []
    for name in image_files or []:
        marker = f"[figure: {name}]"
        if marker in cleaned and len(shown) < MAX_FIGURES:
            cleaned = cleaned.replace(marker, f"![Figure](/api/v1/rag-images/{name})", 1)
            shown.append(name)
    return re.sub(r"\[figure:\s*[^\]]+\]\s*", "", cleaned).strip(), shown


def _figures_text(captions: dict[str, str]) -> str:
    if not captions:
        return "none"
    return "\n".join(f"- {name}: {' '.join(cap.split())[:400]}" for name, cap in captions.items())


def _markdown_to_plain(text: str) -> str:
    """Plain-text view of a markdown answer, for the PDF body."""
    cleaned = _IMAGE_LINK_RE.sub("the figure", text or "")
    cleaned = cleaned.replace("**", "")
    return re.sub(r"^\s*#{1,6}\s*", "", cleaned, flags=re.MULTILINE)


def _data_to_markdown(data: List[dict]) -> str:
    columns = list(data[0].keys())
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = ["| " + " | ".join(str(row.get(c, "")) for c in columns) + " |" for row in data]
    return "\n".join([header, separator, *rows])


def _insights_text(insights: dict | None) -> str:
    if not insights:
        return "None"
    lines = [insights.get("headline", "")] + insights.get("insights", []) + insights.get("anomalies", [])
    return "\n".join(f"- {line}" for line in lines if line)


async def node(state: SystemState) -> dict:
    """Write the final answer and attach table / PDF according to output_mode."""
    query = state["user_query"]
    data = state.get("retrieved_data") or []
    output_mode = state.get("output_mode") or "concise_text"
    captions = state.get("image_captions") or {
        name: "" for name in state.get("retrieved_images") or []
    }
    images = list(captions)

    prompt = _PROMPTS.get(output_mode, SYNTHESIS_PROMPT_TEXT).format(
        row_count=len(data),
        sql_data=json.dumps(data[:MAX_ROWS_IN_PROMPT], default=str),
        insights=_insights_text(state.get("insights")),
        ignored=", ".join(state.get("ignored_filters") or []) or "none",
        rag_context=state.get("business_rules") or "None",
        images=_figures_text(captions),
        history=format_history(state.get("messages", [])),
        query=query,
    )
    ai_response = await get_llm().ainvoke([{"role": "user", "content": prompt}])
    answer, shown = _embed_figure_links(ai_response.content, images)
    update: dict = {"final_response": answer, "shown_images": shown}

    if output_mode == "markdown_table" and data:
        update["final_response"] = f"{answer}\n\n{_data_to_markdown(data)}"

    elif output_mode == "pdf_report":
        chart_paths: List[str] = []
        if data and state.get("chart_spec"):
            try:
                path = render_chart(state["chart_spec"], data)
                if path:
                    chart_paths.append(path)
            except Exception:
                chart_paths = []
        subtitle = (
            f"Generated {datetime.now(timezone.utc).strftime('%d %b %Y, %H:%M UTC')}"
            f" · Query: {query}"
        )
        try:
            pdf_path = render_pdf(
                title="Apex Dynamics — Analytics Report",
                subtitle=subtitle,
                body_text=_markdown_to_plain(answer),
                data=data or None,
                chart_paths=chart_paths,
            )
            update["pdf_file_path"] = pdf_path
            update["final_response"] = f"{answer}\n\nPDF report generated: {os.path.basename(pdf_path)}"
        except Exception as e:
            update["final_response"] = f"{answer}\n\n[PDF generation failed: {e}]"

    # Store the full reply as the conversation turn so follow-ups keep context.
    update["messages"] = [AIMessage(content=update["final_response"])]
    return update

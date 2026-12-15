from __future__ import annotations

import json
import os

from app.core.state import SystemState
from app.tools.rag_tools import query_vector_store


IMAGE_MAX = 3
IMAGE_DISTANCE_MARGIN = 0.2


def _select_images(image_hits: list[dict]) -> dict[str, str]:
    """Pick candidate figures from the dense image channel as {filename: caption}.

    These are candidates only: the synthesis agent decides which (if any) the
    answer actually shows, using the captions to judge relevance."""
    hits = []
    for r in image_hits:
        meta = r.get("metadata") or {}
        name = meta.get("image_file")
        if name:
            distance = (meta.get("retrieval") or {}).get("cosine_distance")
            hits.append((os.path.basename(name), (r.get("content") or "").strip(),
                         distance if distance is not None else 2.0))
    if not hits:
        return {}
    best = min(d for _, _, d in hits)
    kept = [h for h in hits if h[2] <= best + IMAGE_DISTANCE_MARGIN][:IMAGE_MAX] or hits[:1]
    return {name: caption for name, caption, _ in kept}


async def node(state: SystemState) -> dict:
    """Retrieve unstructured documents + images from ChromaDB and store as
    context.

    This node does NOT generate a final answer — it retrieves RAG context and
    semantic image matches. The supervisor_evaluator decides whether to
    continue to text_to_sql or synthesis.
    """
    user_query = state["user_query"]

    # Text channel: over-fetch so the image records that still ride in the
    # hybrid ranking can't displace text chunks (3 kept). Image matches come
    # from a dedicated dense channel on captions.
    # ainvoke runs the blocking retrieval (model inference, HTTP) in a worker
    # thread, so concurrent requests (e.g. dashboard queries) are not stalled.
    raw = await query_vector_store.ainvoke({"query": user_query, "n_results": 6})
    payload = json.loads(raw)

    results = payload.get("results", []) if payload.get("status") == "success" else []
    retrieved_docs = [
        r["content"] for r in results
        if (r.get("metadata") or {}).get("type") != "image"
    ][:3]
    image_captions = _select_images(
        payload.get("images", []) if payload.get("status") == "success" else []
    )

    combined_context = "\n\n---\n\n".join(retrieved_docs) if retrieved_docs else "None"

    return {
        "retrieved_docs": retrieved_docs,
        "retrieved_images": list(image_captions),
        "image_captions": image_captions,
        "business_rules": combined_context,
    }

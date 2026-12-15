from langchain_core.messages import BaseMessage

_MAX_CHARS = 600


def format_history(messages: list[BaseMessage], turns: int = 6) -> str:
    """Compact transcript of the turns before the current user message, so
    agents can resolve follow-ups like "and for Canada?"."""
    previous = messages[:-1][-turns:]
    if not previous:
        return "(no earlier conversation)"
    lines = []
    for m in previous:
        role = "User" if m.type == "human" else "Assistant"
        text = str(m.content)
        if len(text) > _MAX_CHARS:
            text = text[:_MAX_CHARS] + "…"
        lines.append(f"{role}: {text}")
    return "\n".join(lines)

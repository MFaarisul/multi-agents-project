from functools import lru_cache

from langchain_openai import ChatOpenAI

from app.core.config import settings


@lru_cache
def get_llm() -> ChatOpenAI:
    """Shared chat model for every agent (any OpenAI-compatible endpoint)."""
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=0,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
    )


def structured(schema):
    """Chat model bound to a Pydantic output schema via tool calling."""
    return get_llm().with_structured_output(schema, method="function_calling")

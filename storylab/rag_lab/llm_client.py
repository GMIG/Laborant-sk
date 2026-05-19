from __future__ import annotations

from typing import Any

from pydantic import SecretStr

from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import LLMSettings


def build_chat_openai_kwargs(
    *,
    settings: Settings,
    llm_settings: LLMSettings,
) -> dict[str, Any]:
    if not settings.openrouter_api_key:
        raise RuntimeError("OpenRouter API key unavailable")
    if not llm_settings.model:
        raise RuntimeError("LLM model unavailable")

    kwargs: dict[str, Any] = {
        "model": llm_settings.model,
        "api_key": SecretStr(settings.openrouter_api_key),
        "base_url": settings.openrouter_base_url,
        "temperature": llm_settings.temperature,
        "max_completion_tokens": llm_settings.max_tokens,
    }
    if llm_settings.reasoning is not None:
        kwargs["reasoning"] = llm_settings.reasoning
    return kwargs

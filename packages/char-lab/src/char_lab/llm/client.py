from __future__ import annotations

from typing import Any

from lab_core.llm import client as _core_client
from lab_core.llm.client import (
    build_chat_ollama_kwargs,
    build_chat_openai_kwargs,
    close_cached_async_clients_for_current_loop,
)
from lab_core.models import LLMSettings

_DirectOllamaChatModel = _core_client._DirectOllamaChatModel


def build_chat_model(
    *,
    settings: Any,
    llm_settings: LLMSettings,
) -> Any:
    if (llm_settings.provider or "openrouter") == "ollama":
        return _DirectOllamaChatModel(
            **build_chat_ollama_kwargs(
                settings=settings,
                llm_settings=llm_settings,
            )
        )
    return _core_client.build_chat_model(
        settings=settings,
        llm_settings=llm_settings,
    )

__all__ = [
    "build_chat_model",
    "build_chat_ollama_kwargs",
    "build_chat_openai_kwargs",
    "close_cached_async_clients_for_current_loop",
]

from __future__ import annotations

from typing import Any

from pydantic import SecretStr

from storylab.rag_lab.config import Settings
from storylab.rag_lab.models import LLMSettings


def _effective_provider(llm_settings: LLMSettings) -> str:
    return llm_settings.provider or "openrouter"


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


def build_chat_ollama_kwargs(
    *,
    settings: Settings,
    llm_settings: LLMSettings,
) -> dict[str, Any]:
    if not llm_settings.model:
        raise RuntimeError("LLM model unavailable")

    kwargs: dict[str, Any] = {
        "model": llm_settings.model,
        "base_url": settings.ollama_base_url,
    }
    if llm_settings.temperature is not None:
        kwargs["temperature"] = llm_settings.temperature
    if llm_settings.max_tokens is not None:
        kwargs["num_predict"] = llm_settings.max_tokens
    return kwargs


def build_actor_chat_model(
    *,
    settings: Settings,
    llm_settings: LLMSettings,
) -> Any:
    provider = _effective_provider(llm_settings)
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            **build_chat_openai_kwargs(
                settings=settings,
                llm_settings=llm_settings,
            )
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            **build_chat_ollama_kwargs(
                settings=settings,
                llm_settings=llm_settings,
            )
        )

    raise RuntimeError(f"unsupported actor LLM provider: {provider}")

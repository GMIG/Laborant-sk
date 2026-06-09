from __future__ import annotations

import asyncio
import hashlib
import inspect
import threading
import weakref
from dataclasses import dataclass, field
from typing import Any

from pydantic import SecretStr

from char_lab.config import Settings
from char_lab.models import LLMSettings


def _effective_provider(llm_settings: LLMSettings) -> str:
    return llm_settings.provider or "openrouter"


@dataclass(frozen=True)
class _OpenRouterConnectionKey:
    provider: str
    base_url: str
    api_key_fingerprint: str


@dataclass
class _LoopScopedAsyncClient:
    loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop]
    client: Any


@dataclass
class _OpenRouterConnectionResources:
    http_client: Any
    http_async_clients: dict[int, _LoopScopedAsyncClient] = field(default_factory=dict)


_OPENROUTER_CONNECTIONS_LOCK = threading.Lock()
_OPENROUTER_CONNECTIONS: dict[
    _OpenRouterConnectionKey,
    _OpenRouterConnectionResources,
] = {}


def _api_key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _openrouter_connection_key(settings: Settings) -> _OpenRouterConnectionKey:
    if not settings.openrouter_api_key:
        raise RuntimeError("OpenRouter API key unavailable")
    return _OpenRouterConnectionKey(
        provider="openrouter",
        base_url=settings.openrouter_base_url,
        api_key_fingerprint=_api_key_fingerprint(settings.openrouter_api_key),
    )


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _build_sync_http_client() -> Any:
    import httpx

    return httpx.Client()


def _build_async_http_client() -> Any:
    import httpx

    return httpx.AsyncClient()


def _cached_openrouter_http_clients(settings: Settings) -> dict[str, Any]:
    key = _openrouter_connection_key(settings)
    loop = _running_loop()
    with _OPENROUTER_CONNECTIONS_LOCK:
        resources = _OPENROUTER_CONNECTIONS.get(key)
        if resources is None:
            resources = _OpenRouterConnectionResources(
                http_client=_build_sync_http_client()
            )
            _OPENROUTER_CONNECTIONS[key] = resources

        clients: dict[str, Any] = {"http_client": resources.http_client}
        if loop is None:
            return clients

        loop_id = id(loop)
        scoped_client = resources.http_async_clients.get(loop_id)
        if scoped_client is None or scoped_client.loop_ref() is not loop:
            scoped_client = _LoopScopedAsyncClient(
                loop_ref=weakref.ref(loop),
                client=_build_async_http_client(),
            )
            resources.http_async_clients[loop_id] = scoped_client
        clients["http_async_client"] = scoped_client.client
        return clients


async def close_cached_async_clients_for_current_loop() -> None:
    loop = asyncio.get_running_loop()
    clients: list[Any] = []
    with _OPENROUTER_CONNECTIONS_LOCK:
        for resources in _OPENROUTER_CONNECTIONS.values():
            loop_ids = [
                loop_id
                for loop_id, scoped_client in resources.http_async_clients.items()
                if scoped_client.loop_ref() is loop
            ]
            for loop_id in loop_ids:
                clients.append(resources.http_async_clients.pop(loop_id).client)

    for client in clients:
        close = getattr(client, "aclose", None)
        if close is None:
            continue
        result = close()
        if inspect.isawaitable(result):
            await result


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


def build_chat_model(
    *,
    settings: Settings,
    llm_settings: LLMSettings,
) -> Any:
    provider = _effective_provider(llm_settings)
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        kwargs = build_chat_openai_kwargs(
            settings=settings,
            llm_settings=llm_settings,
        )
        kwargs.update(_cached_openrouter_http_clients(settings))
        return ChatOpenAI(**kwargs)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            **build_chat_ollama_kwargs(
                settings=settings,
                llm_settings=llm_settings,
            )
        )

    raise RuntimeError(f"unsupported LLM provider: {provider}")

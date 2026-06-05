from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import SecretStr

from char_lab.config import Settings
from char_lab.llm import client as client_module
from char_lab.llm.client import (
    build_actor_chat_model,
    build_chat_model,
    build_chat_ollama_kwargs,
    build_chat_openai_kwargs,
)
from char_lab.models import LLMSettings


def _settings(tmp_path: Path, *, api_key: str | None) -> Settings:
    return Settings(
        project_root=tmp_path,
        openrouter_api_key=api_key,
        openrouter_base_url="https://example.invalid/v1",
        ollama_base_url="http://ollama.example:11434",
    )


def _clear_client_cache() -> None:
    with client_module._OPENROUTER_CONNECTIONS_LOCK:
        client_module._OPENROUTER_CONNECTIONS.clear()


def test_build_chat_openai_kwargs_maps_shared_fields(tmp_path: Path) -> None:
    kwargs = build_chat_openai_kwargs(
        settings=_settings(tmp_path, api_key="test-key"),
        llm_settings=LLMSettings(
            model="model-a",
            temperature=0.3,
            max_tokens=222,
        ),
    )

    assert kwargs["model"] == "model-a"
    assert kwargs["base_url"] == "https://example.invalid/v1"
    assert kwargs["temperature"] == 0.3
    assert kwargs["max_completion_tokens"] == 222
    assert isinstance(kwargs["api_key"], SecretStr)
    assert kwargs["api_key"].get_secret_value() == "test-key"


def test_build_chat_openai_kwargs_includes_reasoning_only_when_configured(
    tmp_path: Path,
) -> None:
    with_reasoning = build_chat_openai_kwargs(
        settings=_settings(tmp_path, api_key="test-key"),
        llm_settings=LLMSettings(
            model="model-a",
            reasoning={"effort": "low"},
        ),
    )
    without_reasoning = build_chat_openai_kwargs(
        settings=_settings(tmp_path, api_key="test-key"),
        llm_settings=LLMSettings(model="model-a"),
    )

    assert with_reasoning["reasoning"] == {"effort": "low"}
    assert "reasoning" not in without_reasoning


def test_build_chat_model_defaults_to_openrouter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_client_cache()
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(client_module, "_build_sync_http_client", lambda: object())

    chat = build_chat_model(
        settings=_settings(tmp_path, api_key="test-key"),
        llm_settings=LLMSettings(model="model-a"),
    )

    assert isinstance(chat, FakeChatOpenAI)
    assert captured["kwargs"]["model"] == "model-a"
    assert captured["kwargs"]["base_url"] == "https://example.invalid/v1"
    assert "http_client" in captured["kwargs"]


def test_build_chat_model_reuses_openrouter_clients_for_generation_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_client_cache()
    captured: list[dict[str, object]] = []
    sync_clients: list[object] = []
    async_clients: list[object] = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.append(dict(kwargs))

    def fake_sync_client() -> object:
        client = object()
        sync_clients.append(client)
        return client

    def fake_async_client() -> object:
        client = object()
        async_clients.append(client)
        return client

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(client_module, "_build_sync_http_client", fake_sync_client)
    monkeypatch.setattr(client_module, "_build_async_http_client", fake_async_client)

    async def scenario() -> None:
        settings = _settings(tmp_path, api_key="test-key")
        build_chat_model(
            settings=settings,
            llm_settings=LLMSettings(
                model="model-a",
                temperature=0.1,
                max_tokens=111,
            ),
        )
        build_chat_model(
            settings=settings,
            llm_settings=LLMSettings(
                model="model-b",
                temperature=0.7,
                max_tokens=222,
                reasoning={"effort": "low"},
            ),
        )

    asyncio.run(scenario())

    assert len(sync_clients) == 1
    assert len(async_clients) == 1
    assert captured[0]["http_client"] is sync_clients[0]
    assert captured[1]["http_client"] is sync_clients[0]
    assert captured[0]["http_async_client"] is async_clients[0]
    assert captured[1]["http_async_client"] is async_clients[0]
    assert captured[0]["model"] == "model-a"
    assert captured[1]["model"] == "model-b"
    assert captured[0]["temperature"] == 0.1
    assert captured[1]["temperature"] == 0.7
    assert captured[0]["max_completion_tokens"] == 111
    assert captured[1]["max_completion_tokens"] == 222
    assert "reasoning" not in captured[0]
    assert captured[1]["reasoning"] == {"effort": "low"}


def test_build_chat_model_separates_openrouter_clients_by_connection_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_client_cache()
    captured: list[dict[str, object]] = []
    sync_clients: list[object] = []
    async_clients: list[object] = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.append(dict(kwargs))

    def fake_sync_client() -> object:
        client = object()
        sync_clients.append(client)
        return client

    def fake_async_client() -> object:
        client = object()
        async_clients.append(client)
        return client

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(client_module, "_build_sync_http_client", fake_sync_client)
    monkeypatch.setattr(client_module, "_build_async_http_client", fake_async_client)

    async def scenario() -> None:
        settings_a = _settings(tmp_path, api_key="test-key-a")
        settings_b = Settings(
            project_root=tmp_path,
            openrouter_api_key="test-key-b",
            openrouter_base_url="https://example.invalid/v1",
            ollama_base_url="http://ollama.example:11434",
        )
        settings_c = Settings(
            project_root=tmp_path,
            openrouter_api_key="test-key-a",
            openrouter_base_url="https://other.example.invalid/v1",
            ollama_base_url="http://ollama.example:11434",
        )
        for settings in [settings_a, settings_b, settings_c]:
            build_chat_model(
                settings=settings,
                llm_settings=LLMSettings(model="model-a"),
            )

    asyncio.run(scenario())

    assert len(sync_clients) == 3
    assert len(async_clients) == 3
    assert [entry["http_client"] for entry in captured] == sync_clients
    assert [entry["http_async_client"] for entry in captured] == async_clients


def test_build_chat_model_uses_separate_async_clients_for_separate_event_loops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_client_cache()
    captured: list[dict[str, object]] = []
    sync_clients: list[object] = []
    async_clients: list[object] = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.append(dict(kwargs))

    def fake_sync_client() -> object:
        client = object()
        sync_clients.append(client)
        return client

    def fake_async_client() -> object:
        client = object()
        async_clients.append(client)
        return client

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(client_module, "_build_sync_http_client", fake_sync_client)
    monkeypatch.setattr(client_module, "_build_async_http_client", fake_async_client)

    async def build_once() -> None:
        build_chat_model(
            settings=_settings(tmp_path, api_key="test-key"),
            llm_settings=LLMSettings(model="model-a"),
        )

    asyncio.run(build_once())
    asyncio.run(build_once())

    assert len(sync_clients) == 1
    assert len(async_clients) == 2
    assert captured[0]["http_client"] is sync_clients[0]
    assert captured[1]["http_client"] is sync_clients[0]
    assert captured[0]["http_async_client"] is async_clients[0]
    assert captured[1]["http_async_client"] is async_clients[1]


def test_build_chat_ollama_kwargs_maps_shared_fields_without_api_key(
    tmp_path: Path,
) -> None:
    kwargs = build_chat_ollama_kwargs(
        settings=_settings(tmp_path, api_key=None),
        llm_settings=LLMSettings(
            provider="ollama",
            model="llama3.1",
            temperature=0.3,
            max_tokens=222,
            reasoning={"effort": "low"},
        ),
    )

    assert kwargs == {
        "model": "llama3.1",
        "base_url": "http://ollama.example:11434",
        "temperature": 0.3,
        "num_predict": 222,
    }


def test_build_actor_chat_model_delegates_to_generic_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    sentinel_chat = object()

    def fake_build_chat_model(
        *,
        settings: Settings,
        llm_settings: LLMSettings,
    ) -> object:
        captured["settings"] = settings
        captured["llm_settings"] = llm_settings
        return sentinel_chat

    monkeypatch.setattr(client_module, "build_chat_model", fake_build_chat_model)
    settings = _settings(tmp_path, api_key="test-key")
    llm_settings = LLMSettings(model="model-a")

    chat = build_actor_chat_model(settings=settings, llm_settings=llm_settings)

    assert chat is sentinel_chat
    assert captured == {"settings": settings, "llm_settings": llm_settings}


def test_build_actor_chat_model_defaults_to_openrouter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)

    chat = build_actor_chat_model(
        settings=_settings(tmp_path, api_key="test-key"),
        llm_settings=LLMSettings(model="model-a"),
    )

    assert isinstance(chat, FakeChatOpenAI)
    assert captured["kwargs"]["model"] == "model-a"


def test_build_actor_chat_model_uses_ollama_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}
    fake_module = types.ModuleType("langchain_ollama")

    class FakeChatOllama:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

    setattr(fake_module, "ChatOllama", FakeChatOllama)
    monkeypatch.setitem(sys.modules, "langchain_ollama", fake_module)

    chat = build_actor_chat_model(
        settings=_settings(tmp_path, api_key=None),
        llm_settings=LLMSettings(
            provider="ollama",
            model="llama3.1",
            temperature=0.1,
            max_tokens=123,
        ),
    )

    assert isinstance(chat, FakeChatOllama)
    assert captured["kwargs"] == {
        "model": "llama3.1",
        "base_url": "http://ollama.example:11434",
        "temperature": 0.1,
        "num_predict": 123,
    }


def test_build_chat_model_uses_ollama_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}
    fake_module = types.ModuleType("langchain_ollama")

    class FakeChatOllama:
        def __init__(self, **kwargs: object) -> None:
            captured["kwargs"] = kwargs

    setattr(fake_module, "ChatOllama", FakeChatOllama)
    monkeypatch.setitem(sys.modules, "langchain_ollama", fake_module)

    chat = build_chat_model(
        settings=_settings(tmp_path, api_key=None),
        llm_settings=LLMSettings(
            provider="ollama",
            model="llama3.1",
            temperature=0.1,
            max_tokens=123,
        ),
    )

    assert isinstance(chat, FakeChatOllama)
    assert captured["kwargs"] == {
        "model": "llama3.1",
        "base_url": "http://ollama.example:11434",
        "temperature": 0.1,
        "num_predict": 123,
    }


def test_build_chat_model_rejects_unknown_provider(tmp_path: Path) -> None:
    llm_settings = LLMSettings.model_construct(
        provider=cast(Any, "unknown"),
        model="model-a",
    )

    with pytest.raises(RuntimeError, match="unsupported LLM provider: unknown"):
        build_chat_model(
            settings=_settings(tmp_path, api_key=None),
            llm_settings=llm_settings,
        )


@pytest.mark.parametrize(
    "settings_kwargs,llm_settings,error_message",
    [
        (
            {"api_key": None},
            LLMSettings(model="model-a"),
            "OpenRouter API key unavailable",
        ),
        (
            {"api_key": "test-key"},
            LLMSettings(model=None),
            "LLM model unavailable",
        ),
    ],
)
def test_build_chat_openai_kwargs_validates_required_inputs(
    tmp_path: Path,
    settings_kwargs: dict[str, Any],
    llm_settings: LLMSettings,
    error_message: str,
) -> None:
    with pytest.raises(RuntimeError, match=error_message):
        build_chat_openai_kwargs(
            settings=_settings(tmp_path, **settings_kwargs),
            llm_settings=llm_settings,
        )

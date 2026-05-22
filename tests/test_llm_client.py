from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import SecretStr

from storylab.rag_lab.config import Settings
from storylab.rag_lab.llm_client import (
    build_actor_chat_model,
    build_chat_ollama_kwargs,
    build_chat_openai_kwargs,
)
from storylab.rag_lab.models import LLMSettings


def _settings(tmp_path: Path, *, api_key: str | None) -> Settings:
    return Settings(
        project_root=tmp_path,
        openrouter_api_key=api_key,
        openrouter_base_url="https://example.invalid/v1",
        ollama_base_url="http://ollama.example:11434",
    )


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


def test_build_actor_chat_model_rejects_unknown_provider(tmp_path: Path) -> None:
    llm_settings = LLMSettings.model_construct(
        provider=cast(Any, "unknown"),
        model="model-a",
    )

    with pytest.raises(RuntimeError, match="unsupported actor LLM provider: unknown"):
        build_actor_chat_model(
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

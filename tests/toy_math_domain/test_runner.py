from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lab_core.config import ProviderSettings
from lab_core.models import LLMSettings
from toy_math_domain import ArithmeticOperation, ProblemPresentation, run_math_model


def _settings(tmp_path: Path) -> ProviderSettings:
    return ProviderSettings(
        project_root=tmp_path,
        openrouter_api_key="test-key",
        openrouter_base_url="https://openrouter.example.invalid/v1",
        ollama_base_url="http://ollama.example.invalid:11434",
    )


@dataclass
class FakeResponse:
    content: str


def test_run_math_model_invokes_provider_dispatcher(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeChat:
        async def ainvoke(
            self, messages: object, config: object = None
        ) -> FakeResponse:
            captured["messages"] = messages
            captured["config"] = config
            return FakeResponse("5")

    def fake_build_chat_model(
        *,
        settings: ProviderSettings,
        llm_settings: LLMSettings,
    ) -> FakeChat:
        captured["settings"] = settings
        captured["llm_settings"] = llm_settings
        return FakeChat()

    monkeypatch.setattr(
        "toy_math_domain.runner.load_provider_settings", lambda: _settings(tmp_path)
    )
    monkeypatch.setattr(
        "toy_math_domain.runner.build_chat_model", fake_build_chat_model
    )

    result = run_math_model(
        ArithmeticOperation(a=2, b=3, operation="add"),
        ProblemPresentation(wording="plain", answer_format="integer_only"),
        model="openai/test-model",
        provider="openrouter",
    )

    assert result.success is True
    assert result.raw_output == "5"
    assert result.error is None
    assert result.model == "openai/test-model"
    assert result.metadata["provider"] == "openrouter"
    assert result.metadata["duration_ms"] >= 0
    assert captured["llm_settings"].provider == "openrouter"
    assert captured["llm_settings"].model == "openai/test-model"
    assert captured["llm_settings"].temperature == 0
    assert captured["llm_settings"].max_tokens == 64
    assert captured["llm_settings"].timeout_seconds == 30.0
    assert captured["messages"][0].content == result.prompt


def test_run_math_model_uses_dispatcher_for_default_ollama_provider(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeChat:
        async def ainvoke(
            self, messages: object, config: object = None
        ) -> FakeResponse:
            del messages, config
            return FakeResponse("5")

    def fake_build_chat_model(
        *,
        settings: ProviderSettings,
        llm_settings: LLMSettings,
    ) -> FakeChat:
        del settings
        captured["llm_settings"] = llm_settings
        return FakeChat()

    monkeypatch.setattr(
        "toy_math_domain.runner.load_provider_settings", lambda: _settings(tmp_path)
    )
    monkeypatch.setattr(
        "toy_math_domain.runner.build_chat_model", fake_build_chat_model
    )

    result = run_math_model(
        ArithmeticOperation(a=2, b=3, operation="add"),
        ProblemPresentation(wording="plain", answer_format="integer_only"),
        timeout_seconds=0.25,
    )

    assert result.success is True
    assert result.raw_output == "5"
    assert captured["llm_settings"].provider == "ollama"
    assert captured["llm_settings"].model == "llama3.2:3b"
    assert captured["llm_settings"].timeout_seconds == 0.25


def test_run_math_model_returns_failed_result_when_model_build_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def raise_build_error(
        *, settings: ProviderSettings, llm_settings: LLMSettings
    ) -> object:
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(
        "toy_math_domain.runner.load_provider_settings", lambda: _settings(tmp_path)
    )
    monkeypatch.setattr("toy_math_domain.runner.build_chat_model", raise_build_error)

    result = run_math_model(
        ArithmeticOperation(a=2, b=3, operation="add"),
        ProblemPresentation(wording="plain", answer_format="integer_only"),
        provider="openrouter",
        model="openai/test-model",
    )

    assert result.success is False
    assert result.raw_output == ""
    assert result.error == "RuntimeError: provider unavailable"
    assert result.metadata["provider"] == "openrouter"


def test_run_math_model_returns_failed_result_on_timeout(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class SlowChat:
        async def ainvoke(
            self, messages: object, config: object = None
        ) -> FakeResponse:
            await asyncio.sleep(0.05)
            return FakeResponse("5")

    monkeypatch.setattr(
        "toy_math_domain.runner.load_provider_settings", lambda: _settings(tmp_path)
    )
    monkeypatch.setattr(
        "toy_math_domain.runner.build_chat_model",
        lambda *, settings, llm_settings: SlowChat(),
    )

    result = run_math_model(
        ArithmeticOperation(a=2, b=3, operation="add"),
        ProblemPresentation(wording="plain", answer_format="integer_only"),
        provider="openrouter",
        model="openai/test-model",
        timeout_seconds=0.001,
    )

    assert result.success is False
    assert result.raw_output == ""
    assert result.error == "TimeoutError"

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from storylab.rag_lab.config import Settings
from storylab.rag_lab.llm_client import build_chat_openai_kwargs
from storylab.rag_lab.models import LLMSettings


def _settings(tmp_path: Path, *, api_key: str | None) -> Settings:
    return Settings(
        project_root=tmp_path,
        openrouter_api_key=api_key,
        openrouter_base_url="https://example.invalid/v1",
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

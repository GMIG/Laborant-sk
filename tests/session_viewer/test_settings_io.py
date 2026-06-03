from __future__ import annotations

import json
from pathlib import Path

import pytest

from char_lab.config import Settings
from char_lab_session_viewer.settings_io import (
    SettingsJsonError,
    effective_settings_json,
    load_raw_settings_payload,
    payload_to_settings,
    sanitize_settings_payload,
    settings_payload_to_json_text,
    write_settings_payload,
)


def _payload() -> dict[str, object]:
    return {
        "paths": {"corpora_dir": "corpora", "runs_dir": "runs"},
        "provider": {
            "openrouter_base_url": "https://example.invalid/v1",
            "ollama_base_url": "http://localhost:11434",
        },
        "embeddings": {
            "model": "text-embedding-3-small",
            "fallback_model": "deterministic-hash-v1",
        },
        "llm": {
            "rehearsal_pre_read": {
                "model": "openai/gpt-4.1-mini",
                "temperature": 0,
                "max_tokens": 800,
                "prompt_path": "prompts/rehearsal_pre_read_query.md",
                "reasoning": None,
            },
            "rehearsal_post_read": {
                "model": "openai/gpt-4.1-mini",
                "temperature": 0.2,
                "max_tokens": 800,
                "prompt_path": "prompts/rehearsal_post_read_json.md",
                "reasoning": None,
            },
            "actor_turn": {
                "model": "openai/gpt-4.1-mini",
                "temperature": 0.2,
                "max_tokens": 800,
                "prompt_path": "prompts/take_actor_prompt.md",
                "reasoning": None,
            },
            "producer_agent": {
                "model": "openai/gpt-4.1-mini",
                "temperature": 0,
                "max_tokens": 800,
                "prompt_path": "prompts/producer_agent_prompt.md",
                "reasoning": None,
            },
        },
        "rehearsal": {"pre_read_query_count": 3, "retrieval_top_k": 3},
        "async_limits": {
            "max_concurrent_actor_rehearsals": 2,
            "max_concurrent_retrievals": 3,
            "max_concurrent_ingestions": 1,
        },
    }


def test_load_raw_settings_payload_returns_empty_object_when_missing(
    tmp_path: Path,
) -> None:
    assert load_raw_settings_payload(tmp_path) == {}


def test_load_raw_settings_payload_reads_json_object(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(_payload()),
        encoding="utf-8",
    )

    assert load_raw_settings_payload(tmp_path)["paths"] == {
        "corpora_dir": "corpora",
        "runs_dir": "runs",
    }


def test_load_raw_settings_payload_rejects_non_object(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text("[]", encoding="utf-8")

    with pytest.raises(
        SettingsJsonError,
        match="settings.json must contain a JSON object",
    ):
        load_raw_settings_payload(tmp_path)


def test_payload_to_settings_matches_sectioned_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)

    settings = payload_to_settings(tmp_path, _payload())

    assert settings.project_root == tmp_path.resolve()
    assert settings.openrouter_api_key == "secret-key"
    assert settings.openrouter_base_url == "https://example.invalid/v1"
    assert settings.actor_turn.model == "openai/gpt-4.1-mini"
    assert settings.actor_turn.prompt_path == (
        tmp_path / "prompts" / "take_actor_prompt.md"
    )
    assert settings.rehearsal_pre_read_query_count == 3


def test_payload_to_settings_rejects_invalid_section_shape(tmp_path: Path) -> None:
    payload = _payload()
    payload["llm"] = []

    with pytest.raises(
        SettingsJsonError,
        match="settings.json section 'llm' must be an object",
    ):
        payload_to_settings(tmp_path, payload)


def test_sanitize_settings_payload_removes_secrets_and_unknown_sections(
    tmp_path: Path,
) -> None:
    payload = _payload()
    payload["openrouter_api_key"] = "secret"
    payload["unexpected"] = {"value": True}
    provider = payload["provider"]
    assert isinstance(provider, dict)
    provider["openrouter_api_key"] = "secret"

    sanitized = sanitize_settings_payload(tmp_path, payload)

    assert "openrouter_api_key" not in sanitized
    assert "unexpected" not in sanitized
    assert "openrouter_api_key" not in sanitized["provider"]


def test_write_settings_payload_writes_sanitized_sectioned_file(
    tmp_path: Path,
) -> None:
    payload = _payload()
    payload["openrouter_api_key"] = "secret"

    path = write_settings_payload(tmp_path, payload)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert path == tmp_path / "settings.json"
    assert "openrouter_api_key" not in saved
    assert saved["paths"]["runs_dir"] == "runs"


def test_effective_settings_json_redacts_api_key(tmp_path: Path) -> None:
    settings = Settings(project_root=tmp_path, openrouter_api_key="secret-key")

    text = effective_settings_json(settings)
    payload = json.loads(text)

    assert payload["openrouter_api_key"] == "[present]"
    assert "secret-key" not in text


def test_settings_payload_to_json_text_is_pretty_and_ascii() -> None:
    text = settings_payload_to_json_text({"provider": {"ollama_base_url": "http://x"}})

    assert text == ('{\n  "provider": {\n    "ollama_base_url": "http://x"\n  }\n}\n')

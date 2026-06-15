from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from char_lab.config import Settings, load_settings, merge_llm_settings
from char_lab.models import ActorConfig, DirectorConfig
from lab_core.models import LLMSettings


def test_load_settings_reads_json_defaults_and_env_key(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "paths": {
                    "corpora_dir": "story-corpora",
                    "runs_dir": "story-runs",
                },
                "provider": {
                    "openrouter_base_url": "https://example.invalid/v1",
                    "ollama_base_url": "http://ollama.example:11434",
                },
                "embeddings": {
                    "model": "embed-model",
                    "fallback_model": "fallback-model",
                },
                "llm": {
                    "rehearsal_pre_read": {
                        "model": "pre-model",
                        "temperature": 0,
                        "max_tokens": 111,
                        "prompt_path": "prompts/pre.md",
                        "reasoning": {"effort": "low"},
                    },
                    "rehearsal_post_read": {
                        "model": "post-model",
                        "temperature": 0.25,
                        "max_tokens": 222,
                        "prompt_path": "prompts/post.md",
                        "reasoning": None,
                    },
                    "actor_turn": {
                        "provider": "ollama",
                        "model": "actor-model",
                        "temperature": 0.7,
                        "max_tokens": 333,
                        "prompt_path": "prompts/actor.md",
                        "reasoning": {"effort": "medium"},
                    },
                    "producer_agent": {
                        "model": "producer-model",
                        "temperature": 0,
                        "max_tokens": 444,
                        "prompt_path": "prompts/producer.md",
                        "reasoning": None,
                    },
                },
                "rehearsal": {
                    "pre_read_query_count": 4,
                    "retrieval_top_k": 5,
                },
                "async_limits": {
                    "max_concurrent_actor_rehearsals": 4,
                    "max_concurrent_retrievals": 6,
                    "max_concurrent_ingestions": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)

    settings = load_settings(project_root=tmp_path)

    assert settings.project_root == tmp_path.resolve()
    assert settings.corpora_dir == tmp_path / "story-corpora"
    assert settings.runs_dir == tmp_path / "story-runs"
    assert settings.openrouter_api_key == "secret-key"
    assert settings.openrouter_base_url == "https://example.invalid/v1"
    assert settings.ollama_base_url == "http://ollama.example:11434"
    assert settings.embedding_model == "embed-model"
    assert settings.fallback_embedding_model == "fallback-model"
    assert settings.rehearsal_pre_read == LLMSettings(
        model="pre-model",
        temperature=0,
        max_tokens=111,
        prompt_path=tmp_path / "prompts" / "pre.md",
        reasoning={"effort": "low"},
    )
    assert settings.rehearsal_post_read.prompt_path == (
        tmp_path / "prompts" / "post.md"
    )
    assert settings.actor_turn.prompt_path == tmp_path / "prompts" / "actor.md"
    assert settings.actor_turn.provider == "ollama"
    assert settings.producer_agent == LLMSettings(
        model="producer-model",
        temperature=0,
        max_tokens=444,
        prompt_path=tmp_path / "prompts" / "producer.md",
        reasoning=None,
    )
    assert settings.rehearsal_pre_read_query_count == 4
    assert settings.rehearsal_retrieval_top_k == 5
    assert settings.max_concurrent_actor_rehearsals == 4
    assert settings.max_concurrent_retrievals == 6
    assert settings.max_concurrent_ingestions == 2


def test_load_settings_uses_safe_defaults_without_settings_json(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)

    settings = load_settings(project_root=tmp_path)

    assert settings.openrouter_api_key is None
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.corpora_dir == tmp_path / "corpora"
    assert settings.runs_dir == tmp_path / "runs"
    assert settings.rag_runs_dir == tmp_path / "runs" / "rag_lab"
    assert settings.rehearsal_pre_read.prompt_path == (
        tmp_path / "prompts" / "rehearsal_pre_read_query.md"
    )
    assert settings.rehearsal_post_read.prompt_path == (
        tmp_path / "prompts" / "rehearsal_post_read_json.md"
    )
    assert settings.actor_turn.prompt_path == (
        tmp_path / "prompts" / "take_actor_prompt.md"
    )
    assert settings.producer_agent.prompt_path == (
        tmp_path / "prompts" / "producer_agent_prompt.md"
    )
    assert settings.rehearsal_pre_read.max_tokens == 800
    assert settings.rehearsal_post_read.temperature == 0.2
    assert settings.actor_turn.temperature == 0.2
    assert settings.max_concurrent_actor_rehearsals == 2
    assert settings.max_concurrent_retrievals == 3
    assert settings.max_concurrent_ingestions == 1


def test_openrouter_base_url_env_overrides_json(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "provider": {
                    "openrouter_base_url": "https://json.example/v1",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://env.example/v1")

    settings = load_settings(project_root=tmp_path)

    assert settings.openrouter_base_url == "https://env.example/v1"


def test_ollama_base_url_env_overrides_json(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "provider": {
                    "ollama_base_url": "http://json.example:11434",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://env.example:11434")

    settings = load_settings(project_root=tmp_path)

    assert settings.ollama_base_url == "http://env.example:11434"


def test_merge_llm_settings_applies_partial_overrides_field_by_field(
    tmp_path: Path,
) -> None:
    base = LLMSettings(
        model="base-model",
        provider="openrouter",
        temperature=0.2,
        max_tokens=800,
        prompt_path=tmp_path / "base.md",
        reasoning={"effort": "low"},
    )
    actor_override = LLMSettings(temperature=0.5)
    call_override = LLMSettings(
        provider="ollama",
        model="call-model",
        prompt_path=tmp_path / "call.md",
    )

    merged = merge_llm_settings(base, actor_override, call_override)

    assert merged == LLMSettings(
        provider="ollama",
        model="call-model",
        temperature=0.5,
        max_tokens=800,
        prompt_path=tmp_path / "call.md",
        reasoning={"effort": "low"},
    )


def test_llm_settings_rejects_unknown_provider() -> None:
    with pytest.raises(ValidationError):
        LLMSettings.model_validate({"provider": "unknown", "model": "model-a"})


def test_settings_constructor_resolves_relative_paths(tmp_path: Path) -> None:
    settings = Settings(
        project_root=tmp_path,
        corpora_dir=Path("local-corpora"),
        runs_dir=Path("local-runs"),
        rehearsal_pre_read=LLMSettings(prompt_path=Path("prompts/pre.md")),
        rehearsal_post_read=LLMSettings(prompt_path=Path("prompts/post.md")),
        actor_turn=LLMSettings(prompt_path=Path("prompts/actor.md")),
        producer_agent=LLMSettings(prompt_path=Path("prompts/producer.md")),
    )

    assert settings.corpora_dir == tmp_path / "local-corpora"
    assert settings.runs_dir == tmp_path / "local-runs"
    assert settings.rehearsal_pre_read.prompt_path == tmp_path / "prompts" / "pre.md"
    assert settings.rehearsal_post_read.prompt_path == tmp_path / "prompts" / "post.md"
    assert settings.actor_turn.prompt_path == tmp_path / "prompts" / "actor.md"
    assert settings.producer_agent.prompt_path == tmp_path / "prompts" / "producer.md"


def test_actor_config_rejects_removed_legacy_llm_fields() -> None:
    with pytest.raises(ValidationError):
        ActorConfig.model_validate(
            {
                "actor_id": "actor",
                "character_name": "Actor",
                "based_on_character": "Character",
                "source_corpus_id": "corpus",
                "model_name": "legacy-model",
                "temperature": 0.6,
            }
        )


def test_settings_constructor_translates_legacy_rag_runs_dir(
    tmp_path: Path,
) -> None:
    settings = cast(Any, Settings)(
        project_root=tmp_path,
        rag_runs_dir=tmp_path / "custom" / "rag_lab",
    )

    assert settings.rag_runs_dir == tmp_path / "custom" / "rag_lab"
    assert settings.runs_dir == tmp_path / "custom"


def test_settings_constructor_preserves_arbitrary_legacy_rag_runs_dir(
    tmp_path: Path,
) -> None:
    settings = cast(Any, Settings)(
        project_root=tmp_path,
        rag_runs_dir=tmp_path / "custom_runs",
    )

    assert settings.rag_runs_dir == tmp_path / "custom_runs"


def test_actor_config_rejects_removed_current_prompt_id() -> None:
    with pytest.raises(ValidationError):
        ActorConfig.model_validate(
            {
                "actor_id": "actor",
                "character_name": "Actor",
                "based_on_character": "Character",
                "source_corpus_id": "corpus",
                "current_prompt_id": "removed",
            }
        )


def test_director_config_rejects_removed_current_prompt_id() -> None:
    with pytest.raises(ValidationError):
        DirectorConfig.model_validate(
            {
                "director_id": "director",
                "current_prompt_id": "removed",
            }
        )


def test_load_settings_rejects_zero_pre_read_query_count(
    tmp_path: Path,
) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps({"rehearsal": {"pre_read_query_count": 0}}),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_settings(project_root=tmp_path)


def test_load_settings_rejects_zero_retrieval_top_k(
    tmp_path: Path,
) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps({"rehearsal": {"retrieval_top_k": 0}}),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_settings(project_root=tmp_path)


def test_load_settings_rejects_zero_async_limit(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps({"async_limits": {"max_concurrent_retrievals": 0}}),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_settings(project_root=tmp_path)


def test_active_embedding_model_uses_fallback_without_remote_credentials(
    tmp_path: Path,
) -> None:
    settings = Settings(
        project_root=tmp_path,
        openrouter_api_key=None,
        embedding_model="remote-embedding",
        fallback_embedding_model="deterministic-hash-v1",
    )

    assert settings.active_embedding_model == "deterministic-hash-v1"

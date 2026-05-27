from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from storylab.rag_lab.models import LLMSettings

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - only used before dependencies are installed.
    load_dotenv = None


DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for path in [current, *current.parents]:
        if (path / "AGENTS.MD").exists() or (path / "AGENTS.md").exists():
            return path
    return current


def _resolve_path(project_root: Path, value: Path | str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _resolve_llm_paths(project_root: Path, settings: LLMSettings) -> LLMSettings:
    return settings.model_copy(
        update={"prompt_path": _resolve_path(project_root, settings.prompt_path)}
    )


def _section(payload: dict[str, Any], name: str) -> dict[str, Any]:
    section = payload.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"settings.json section {name!r} must be an object")
    return section


def _load_settings_payload(root: Path) -> dict[str, Any]:
    settings_path = root / "settings.json"
    if not settings_path.exists():
        return {}
    payload = json.loads(settings_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("settings.json must contain a JSON object")
    return payload


def _llm_settings(
    llm_section: dict[str, Any],
    phase_name: str,
    default: LLMSettings,
) -> LLMSettings:
    value = llm_section.get(phase_name, {})
    if not isinstance(value, dict):
        raise ValueError(f"settings.json llm.{phase_name} must be an object")
    return merge_llm_settings(default, LLMSettings.model_validate(value))


def merge_llm_settings(
    base: LLMSettings,
    *overrides: LLMSettings | None,
) -> LLMSettings:
    data = base.model_dump()
    for override in overrides:
        if override is None:
            continue
        for key, value in override.model_dump(exclude_none=True).items():
            data[key] = value
    return LLMSettings.model_validate(data)


class Settings(BaseModel):
    project_root: Path = Field(default_factory=find_project_root)
    corpora_dir: Path = Path("corpora")
    runs_dir: Path = Path("runs")
    rag_runs_dir_override: Path | None = Field(default=None, exclude=True)
    openrouter_api_key: str | None = None
    openrouter_base_url: str = DEFAULT_OPENROUTER_BASE_URL
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    embedding_model: str | None = None
    fallback_embedding_model: str = "deterministic-hash-v1"
    rehearsal_pre_read: LLMSettings = Field(
        default_factory=lambda: LLMSettings(
            temperature=0,
            max_tokens=800,
            prompt_path=Path("prompts") / "rehearsal_pre_read_query.md",
        )
    )
    rehearsal_post_read: LLMSettings = Field(
        default_factory=lambda: LLMSettings(
            temperature=0.2,
            max_tokens=800,
            prompt_path=Path("prompts") / "rehearsal_post_read_json.md",
        )
    )
    actor_turn: LLMSettings = Field(
        default_factory=lambda: LLMSettings(
            temperature=0.2,
            max_tokens=800,
            prompt_path=Path("prompts") / "take_actor_prompt.md",
        )
    )
    producer_agent: LLMSettings = Field(
        default_factory=lambda: LLMSettings(
            temperature=0,
            max_tokens=800,
            prompt_path=Path("prompts") / "producer_agent_prompt.md",
        )
    )
    rehearsal_pre_read_query_count: int = Field(default=3, ge=1, le=12)
    rehearsal_retrieval_top_k: int = Field(default=3, ge=1)
    max_concurrent_actor_rehearsals: int = Field(default=2, ge=1)
    max_concurrent_retrievals: int = Field(default=3, ge=1)
    max_concurrent_ingestions: int = Field(default=1, ge=1)

    @model_validator(mode="before")
    @classmethod
    def _translate_legacy_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        values = dict(data)

        if values.get("rag_runs_dir") is not None:
            legacy_rag_runs_dir = Path(values["rag_runs_dir"])
            values["rag_runs_dir_override"] = legacy_rag_runs_dir
            if values.get("runs_dir") is None:
                values["runs_dir"] = legacy_rag_runs_dir.parent

        def update_llm_settings(
            field_name: str,
            updates: dict[str, Any],
        ) -> None:
            current = values.get(field_name, {})
            if isinstance(current, LLMSettings):
                current_data = current.model_dump()
            elif isinstance(current, dict):
                current_data = dict(current)
            else:
                current_data = {}
            current_data.update(updates)
            values[field_name] = current_data

        if values.get("chat_model") is not None:
            update_llm_settings("actor_turn", {"model": values["chat_model"]})
        if values.get("rehearsal_pre_read_query_model") is not None:
            update_llm_settings(
                "rehearsal_pre_read",
                {"model": values["rehearsal_pre_read_query_model"]},
            )
        if values.get("rehearsal_post_read_model") is not None:
            update_llm_settings(
                "rehearsal_post_read",
                {"model": values["rehearsal_post_read_model"]},
            )
        if values.get("max_tokens") is not None:
            update_llm_settings("actor_turn", {"max_tokens": values["max_tokens"]})
        if values.get("temperature") is not None:
            update_llm_settings("actor_turn", {"temperature": values["temperature"]})

        return values

    def model_post_init(self, __context: object) -> None:
        self.project_root = self.project_root.resolve()
        resolved_corpora = _resolve_path(self.project_root, self.corpora_dir)
        resolved_runs = _resolve_path(self.project_root, self.runs_dir)
        if resolved_corpora is not None:
            self.corpora_dir = resolved_corpora
        if resolved_runs is not None:
            self.runs_dir = resolved_runs
        self.rag_runs_dir_override = _resolve_path(
            self.project_root, self.rag_runs_dir_override
        )
        self.rehearsal_pre_read = _resolve_llm_paths(
            self.project_root, self.rehearsal_pre_read
        )
        self.rehearsal_post_read = _resolve_llm_paths(
            self.project_root, self.rehearsal_post_read
        )
        self.actor_turn = _resolve_llm_paths(self.project_root, self.actor_turn)
        self.producer_agent = _resolve_llm_paths(
            self.project_root, self.producer_agent
        )

    @property
    def rag_runs_dir(self) -> Path:
        if self.rag_runs_dir_override is not None:
            return self.rag_runs_dir_override
        return self.runs_dir / "rag_lab"

    @property
    def chat_model(self) -> str | None:
        return self.actor_turn.model

    @chat_model.setter
    def chat_model(self, value: str | None) -> None:
        self.actor_turn = self.actor_turn.model_copy(update={"model": value})

    @property
    def rehearsal_pre_read_query_model(self) -> str | None:
        return self.rehearsal_pre_read.model

    @rehearsal_pre_read_query_model.setter
    def rehearsal_pre_read_query_model(self, value: str | None) -> None:
        self.rehearsal_pre_read = self.rehearsal_pre_read.model_copy(
            update={"model": value}
        )

    @property
    def rehearsal_post_read_model(self) -> str | None:
        return self.rehearsal_post_read.model

    @rehearsal_post_read_model.setter
    def rehearsal_post_read_model(self, value: str | None) -> None:
        self.rehearsal_post_read = self.rehearsal_post_read.model_copy(
            update={"model": value}
        )

    @property
    def max_tokens(self) -> int | None:
        return self.actor_turn.max_tokens

    @max_tokens.setter
    def max_tokens(self, value: int | None) -> None:
        self.actor_turn = self.actor_turn.model_copy(update={"max_tokens": value})

    @property
    def temperature(self) -> float | None:
        return self.actor_turn.temperature

    @temperature.setter
    def temperature(self, value: float | None) -> None:
        self.actor_turn = self.actor_turn.model_copy(update={"temperature": value})

    @property
    def has_rehearsal_pre_read_query_model(self) -> bool:
        return bool(self.openrouter_api_key and self.rehearsal_pre_read.model)

    @property
    def has_rehearsal_post_read_model(self) -> bool:
        return bool(self.openrouter_api_key and self.rehearsal_post_read.model)

    @property
    def has_chat_model(self) -> bool:
        if self.actor_turn.provider == "ollama":
            return bool(self.actor_turn.model)
        return bool(self.openrouter_api_key and self.actor_turn.model)

    @property
    def has_remote_embedding_model(self) -> bool:
        return bool(self.openrouter_api_key and self.embedding_model)

    @property
    def active_embedding_model(self) -> str:
        if self.has_remote_embedding_model:
            return self.embedding_model or self.fallback_embedding_model
        return self.fallback_embedding_model


def load_settings(project_root: Path | None = None) -> Settings:
    root = (project_root or find_project_root()).resolve()
    if load_dotenv is not None:
        load_dotenv(root / ".env", override=False)

    payload = _load_settings_payload(root)
    paths = _section(payload, "paths")
    provider = _section(payload, "provider")
    embeddings = _section(payload, "embeddings")
    llm = _section(payload, "llm")
    rehearsal = _section(payload, "rehearsal")
    async_limits = _section(payload, "async_limits")

    defaults = Settings(project_root=root)

    return Settings(
        project_root=root,
        corpora_dir=Path(paths.get("corpora_dir", defaults.corpora_dir)),
        runs_dir=Path(paths.get("runs_dir", defaults.runs_dir)),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        openrouter_base_url=(
            os.getenv("OPENROUTER_BASE_URL")
            or provider.get("openrouter_base_url")
            or DEFAULT_OPENROUTER_BASE_URL
        ),
        ollama_base_url=(
            os.getenv("OLLAMA_BASE_URL")
            or provider.get("ollama_base_url")
            or DEFAULT_OLLAMA_BASE_URL
        ),
        embedding_model=embeddings.get("model"),
        fallback_embedding_model=(
            embeddings.get("fallback_model") or defaults.fallback_embedding_model
        ),
        rehearsal_pre_read=_llm_settings(
            llm, "rehearsal_pre_read", defaults.rehearsal_pre_read
        ),
        rehearsal_post_read=_llm_settings(
            llm, "rehearsal_post_read", defaults.rehearsal_post_read
        ),
        actor_turn=_llm_settings(llm, "actor_turn", defaults.actor_turn),
        producer_agent=_llm_settings(
            llm, "producer_agent", defaults.producer_agent
        ),
        rehearsal_pre_read_query_count=(
            rehearsal["pre_read_query_count"]
            if "pre_read_query_count" in rehearsal
            else defaults.rehearsal_pre_read_query_count
        ),
        rehearsal_retrieval_top_k=(
            rehearsal["retrieval_top_k"]
            if "retrieval_top_k" in rehearsal
            else defaults.rehearsal_retrieval_top_k
        ),
        max_concurrent_actor_rehearsals=async_limits.get(
            "max_concurrent_actor_rehearsals",
            defaults.max_concurrent_actor_rehearsals,
        ),
        max_concurrent_retrievals=async_limits.get(
            "max_concurrent_retrievals",
            defaults.max_concurrent_retrievals,
        ),
        max_concurrent_ingestions=async_limits.get(
            "max_concurrent_ingestions",
            defaults.max_concurrent_ingestions,
        ),
    )

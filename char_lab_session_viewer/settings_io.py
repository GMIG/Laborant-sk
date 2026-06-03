from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from char_lab.config import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENROUTER_BASE_URL,
    Settings,
    merge_llm_settings,
)
from char_lab.models import LLMSettings


SETTINGS_SECTIONS = (
    "paths",
    "provider",
    "embeddings",
    "llm",
    "rehearsal",
    "async_limits",
)


class SettingsJsonError(ValueError):
    """Raised when settings JSON cannot become sanitized runtime settings."""


def settings_payload_to_json_text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=True) + "\n"


def load_raw_settings_payload(project_root: Path | str) -> dict[str, Any]:
    settings_path = Path(project_root) / "settings.json"
    if not settings_path.exists():
        return {}
    try:
        payload = json.loads(settings_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SettingsJsonError(f"settings.json must be valid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise SettingsJsonError("settings.json must contain a JSON object")
    return payload


def _section(payload: dict[str, Any], name: str) -> dict[str, Any]:
    section = payload.get(name, {})
    if not isinstance(section, dict):
        raise SettingsJsonError(f"settings.json section {name!r} must be an object")
    return section


def _llm_settings(
    llm_section: dict[str, Any],
    phase_name: str,
    default: LLMSettings,
) -> LLMSettings:
    value = llm_section.get(phase_name, {})
    if not isinstance(value, dict):
        raise SettingsJsonError(f"settings.json llm.{phase_name} must be an object")
    return merge_llm_settings(default, LLMSettings.model_validate(value))


def payload_to_settings(project_root: Path | str, payload: dict[str, Any]) -> Settings:
    root = Path(project_root).resolve()
    paths = _section(payload, "paths")
    provider = _section(payload, "provider")
    embeddings = _section(payload, "embeddings")
    llm = _section(payload, "llm")
    rehearsal = _section(payload, "rehearsal")
    async_limits = _section(payload, "async_limits")
    defaults = Settings(project_root=root)
    try:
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
                llm,
                "rehearsal_pre_read",
                defaults.rehearsal_pre_read,
            ),
            rehearsal_post_read=_llm_settings(
                llm,
                "rehearsal_post_read",
                defaults.rehearsal_post_read,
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
    except (ValidationError, ValueError) as exc:
        raise SettingsJsonError(str(exc)) from exc


def sanitize_settings_payload(
    project_root: Path | str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for section_name in SETTINGS_SECTIONS:
        section = _section(payload, section_name)
        clean_section = dict(section)
        clean_section.pop("openrouter_api_key", None)
        sanitized[section_name] = clean_section
    sanitized.pop("openrouter_api_key", None)
    payload_to_settings(Path(project_root), sanitized)
    return sanitized


def write_settings_payload(
    project_root: Path | str,
    payload: dict[str, Any],
) -> Path:
    root = Path(project_root)
    sanitized = sanitize_settings_payload(root, payload)
    settings_path = root / "settings.json"
    settings_path.write_text(settings_payload_to_json_text(sanitized), encoding="utf-8")
    return settings_path


def effective_settings_json(settings: Settings) -> str:
    payload = settings.model_dump(mode="json")
    payload["openrouter_api_key"] = (
        "[present]" if settings.openrouter_api_key else "[missing]"
    )
    return settings_payload_to_json_text(payload)

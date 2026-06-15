from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from lab_core.config import find_project_root, merge_llm_settings
from lab_core.models import LLMSettings


def _resolve_path(project_root: Path, value: Path | str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _resolve_llm_paths(project_root: Path, settings: LLMSettings) -> LLMSettings:
    return settings.model_copy(
        update={"prompt_path": _resolve_path(project_root, settings.prompt_path)}
    )


def _load_settings_payload(root: Path) -> dict[str, Any]:
    settings_path = root / "settings.json"
    if not settings_path.exists():
        return {}
    payload = json.loads(settings_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("settings.json must contain a JSON object")
    return payload


def _section(payload: dict[str, Any], name: str) -> dict[str, Any]:
    section = payload.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"settings.json section {name!r} must be an object")
    return section


class LabratSettings(BaseModel):
    project_root: Path = Field(default_factory=find_project_root)
    planner_llm: LLMSettings = Field(
        default_factory=lambda: LLMSettings(
            provider="openrouter",
            model="openai/gpt-5.4",
            temperature=0,
            max_tokens=2000,
            prompt_path=Path("prompts") / "labrat_planner_stage3.md",
        )
    )
    analyser_llm: LLMSettings = Field(
        default_factory=lambda: LLMSettings(
            provider="openrouter",
            model="openai/gpt-5.4",
            temperature=0,
            max_tokens=1200,
            prompt_path=Path("prompts") / "labrat_analyser.md",
        )
    )
    max_graph_loop_iterations: int = Field(default=12, ge=1)
    max_probe_calls: int = Field(default=20, ge=1)
    max_script_save_attempts: int = Field(default=20, ge=1)
    script_execution_timeout_seconds: float = Field(default=120.0, gt=0)
    langsmith_enabled: bool = False
    langsmith_project_name: str = "labrat-sk"
    langsmith_run_name_prefix: str = "labrat"
    langsmith_include_payloads: bool = False

    def model_post_init(self, __context: object) -> None:
        self.project_root = self.project_root.resolve()
        self.planner_llm = _resolve_llm_paths(self.project_root, self.planner_llm)
        self.analyser_llm = _resolve_llm_paths(self.project_root, self.analyser_llm)

    @model_validator(mode="after")
    def _validate_planner_provider(self) -> LabratSettings:
        if self.planner_llm.provider == "ollama":
            raise ValueError("Planner provider must support tools")
        return self


def load_labrat_settings(project_root: Path | None = None) -> LabratSettings:
    root = (project_root or find_project_root()).resolve()
    payload = _load_settings_payload(root)
    labrat = _section(payload, "labrat")
    planner = _section(labrat, "planner")
    analyser = _section(labrat, "analyser")
    limits = _section(labrat, "limits")
    langsmith = _section(labrat, "langsmith")
    defaults = LabratSettings(project_root=root)

    return LabratSettings(
        project_root=root,
        planner_llm=merge_llm_settings(
            defaults.planner_llm,
            LLMSettings.model_validate(planner),
        ),
        analyser_llm=merge_llm_settings(
            defaults.analyser_llm,
            LLMSettings.model_validate(analyser),
        ),
        max_graph_loop_iterations=limits.get(
            "max_graph_loop_iterations",
            defaults.max_graph_loop_iterations,
        ),
        max_probe_calls=limits.get("max_probe_calls", defaults.max_probe_calls),
        max_script_save_attempts=limits.get(
            "max_script_save_attempts",
            defaults.max_script_save_attempts,
        ),
        script_execution_timeout_seconds=limits.get(
            "script_execution_timeout_seconds",
            defaults.script_execution_timeout_seconds,
        ),
        langsmith_enabled=langsmith.get("enabled", defaults.langsmith_enabled),
        langsmith_project_name=langsmith.get(
            "project_name",
            defaults.langsmith_project_name,
        ),
        langsmith_run_name_prefix=langsmith.get(
            "run_name_prefix",
            defaults.langsmith_run_name_prefix,
        ),
        langsmith_include_payloads=langsmith.get(
            "include_payloads",
            defaults.langsmith_include_payloads,
        ),
    )

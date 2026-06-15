from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from lab_core.models import LLMSettings
from labrat_sk.settings import LabratSettings, load_labrat_settings


def test_labrat_settings_defaults_are_stage3_safe(tmp_path: Path) -> None:
    settings = LabratSettings(project_root=tmp_path)

    assert settings.project_root == tmp_path.resolve()
    assert settings.planner_llm == LLMSettings(
        provider="openrouter",
        model="openai/gpt-5.4",
        temperature=0,
        max_tokens=2000,
        prompt_path=tmp_path / "prompts" / "labrat_planner_stage3.md",
    )
    assert settings.analyser_llm == LLMSettings(
        provider="openrouter",
        model="openai/gpt-5.4",
        temperature=0,
        max_tokens=1200,
        prompt_path=tmp_path / "prompts" / "labrat_analyser.md",
    )
    assert settings.max_graph_loop_iterations == 12
    assert settings.max_probe_calls == 20
    assert settings.max_script_save_attempts == 20
    assert settings.script_execution_timeout_seconds == 120.0
    assert settings.langsmith_enabled is False
    assert settings.langsmith_project_name == "labrat-sk"
    assert settings.langsmith_run_name_prefix == "labrat"


def test_load_labrat_settings_reads_own_settings_section(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "labrat": {
                    "planner": {
                        "provider": "openrouter",
                        "model": "planner-model",
                        "temperature": 0.1,
                        "max_tokens": 1234,
                        "prompt_path": "prompts/custom_planner.md",
                    },
                    "analyser": {
                        "provider": "openrouter",
                        "model": "analyser-model",
                        "temperature": 0.0,
                        "max_tokens": 777,
                        "prompt_path": "prompts/custom_analyser.md",
                    },
                    "limits": {
                        "max_graph_loop_iterations": 8,
                        "max_probe_calls": 4,
                        "max_script_save_attempts": 2,
                        "script_execution_timeout_seconds": 12.5,
                    },
                    "langsmith": {
                        "enabled": True,
                        "project_name": "labrat-local",
                        "run_name_prefix": "labrat-dev",
                        "include_payloads": True,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    settings = load_labrat_settings(project_root=tmp_path)

    assert settings.planner_llm == LLMSettings(
        provider="openrouter",
        model="planner-model",
        temperature=0.1,
        max_tokens=1234,
        prompt_path=tmp_path / "prompts" / "custom_planner.md",
    )
    assert settings.analyser_llm == LLMSettings(
        provider="openrouter",
        model="analyser-model",
        temperature=0.0,
        max_tokens=777,
        prompt_path=tmp_path / "prompts" / "custom_analyser.md",
    )
    assert settings.max_graph_loop_iterations == 8
    assert settings.max_probe_calls == 4
    assert settings.max_script_save_attempts == 2
    assert settings.script_execution_timeout_seconds == 12.5
    assert settings.langsmith_enabled is True
    assert settings.langsmith_project_name == "labrat-local"
    assert settings.langsmith_run_name_prefix == "labrat-dev"
    assert settings.langsmith_include_payloads is True


def test_labrat_settings_rejects_ollama_planner_provider(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="Planner provider must support tools"):
        LabratSettings(
            project_root=tmp_path,
            planner_llm=LLMSettings(provider="ollama", model="planner-model"),
        )


def test_load_labrat_settings_rejects_zero_limits(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "labrat": {
                    "limits": {
                        "max_probe_calls": 0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_labrat_settings(project_root=tmp_path)


def test_load_labrat_settings_rejects_non_object_section(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps({"labrat": []}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="settings.json section 'labrat'"):
        load_labrat_settings(project_root=tmp_path)

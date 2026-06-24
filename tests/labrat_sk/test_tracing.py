from __future__ import annotations

import os

from labrat_sk.settings import LabratSettings
from labrat_sk.tracing import (
    configure_langsmith_environment,
    langsmith_runnable_config,
    sanitize_langsmith_payload,
)


def test_configure_langsmith_environment_sets_standard_env_vars(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    monkeypatch.delenv("LANGCHAIN_PROJECT", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_ENDPOINT", raising=False)
    monkeypatch.setenv("LANGSMITH_API_KEY", "local-secret")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://eu.api.smith.langchain.com")
    settings = LabratSettings(
        project_root=tmp_path,
        langsmith_enabled=True,
        langsmith_project_name="labrat-dev",
    )

    assert configure_langsmith_environment(settings) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "labrat-dev"
    assert os.environ["LANGCHAIN_PROJECT"] == "labrat-dev"
    assert os.environ["LANGSMITH_API_KEY"] == "local-secret"
    assert os.environ["LANGCHAIN_API_KEY"] == "local-secret"
    assert os.environ["LANGCHAIN_ENDPOINT"] == "https://eu.api.smith.langchain.com"


def test_configure_langsmith_environment_disabled_does_not_change_env(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    monkeypatch.delenv("LANGCHAIN_PROJECT", raising=False)
    settings = LabratSettings(project_root=tmp_path, langsmith_enabled=False)

    assert configure_langsmith_environment(settings) is False
    assert os.environ.get("LANGSMITH_TRACING") is None
    assert os.environ.get("LANGCHAIN_TRACING_V2") is None
    assert os.environ.get("LANGSMITH_PROJECT") is None
    assert os.environ.get("LANGCHAIN_PROJECT") is None


def test_langsmith_config_disabled_returns_none(tmp_path) -> None:
    settings = LabratSettings(project_root=tmp_path, langsmith_enabled=False)

    assert langsmith_runnable_config(settings, session_id="abc") is None


def test_langsmith_config_enabled_adds_project_session_tags_and_metadata(
    tmp_path,
) -> None:
    settings = LabratSettings(
        project_root=tmp_path,
        langsmith_enabled=True,
        langsmith_project_name="labrat-dev",
        langsmith_run_name_prefix="labrat-test",
    )

    config = langsmith_runnable_config(
        settings,
        session_id="session-1",
        run_name="planner",
        tags=["run_probe_runner"],
        metadata={"phase": "design_ready", "script": "trial_results = []"},
    )

    assert config == {
        "run_name": "labrat-test.planner",
        "tags": [
            "labrat-sk",
            "labrat.session.session-1",
            "run_probe_runner",
        ],
        "metadata": {
            "project_name": "labrat-dev",
            "session_id": "session-1",
            "phase": "design_ready",
            "script": "[redacted script]",
        },
    }


def test_sanitize_payload_redacts_scripts_and_long_strings_by_default() -> None:
    payload = {
        "script": "trial_results = []",
        "nested": {
            "current_script": {"script": "statistics = {}"},
            "probe_output": "x" * 160,
        },
    }

    assert sanitize_langsmith_payload(payload, max_string_length=20) == {
        "script": "[redacted script]",
        "nested": {
            "current_script": {"script": "[redacted script]"},
            "probe_output": "xxxxxxxxxxxxxxxxxxxx...[truncated]",
        },
    }


def test_sanitize_payload_can_include_scripts_when_requested() -> None:
    payload = {"script": "trial_results = []"}

    assert sanitize_langsmith_payload(payload, include_scripts=True) == payload

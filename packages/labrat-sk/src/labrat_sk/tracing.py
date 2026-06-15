from __future__ import annotations

import os
from typing import Any

from langchain_core.runnables import RunnableConfig

from labrat_sk.settings import LabratSettings


_SCRIPT_KEYS = {"script"}


def configure_langsmith_environment(settings: LabratSettings) -> bool:
    if not settings.langsmith_enabled:
        return False

    _copy_env_if_missing("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
    _copy_env_if_missing("LANGCHAIN_API_KEY", "LANGSMITH_API_KEY")
    _copy_env_if_missing("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT")
    _copy_env_if_missing("LANGCHAIN_ENDPOINT", "LANGSMITH_ENDPOINT")
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project_name
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project_name
    return True


def _copy_env_if_missing(source: str, target: str) -> None:
    if os.environ.get(target):
        return
    value = os.environ.get(source)
    if value:
        os.environ[target] = value


def sanitize_langsmith_payload(
    payload: Any,
    *,
    include_scripts: bool = False,
    max_string_length: int = 500,
) -> Any:
    if isinstance(payload, dict):
        return {
            str(key): _sanitize_value(
                str(key),
                value,
                include_scripts=include_scripts,
                max_string_length=max_string_length,
            )
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [
            sanitize_langsmith_payload(
                item,
                include_scripts=include_scripts,
                max_string_length=max_string_length,
            )
            for item in payload
        ]
    if isinstance(payload, str):
        return _truncate_string(payload, max_string_length)
    return payload


def langsmith_runnable_config(
    settings: LabratSettings,
    *,
    session_id: str,
    run_name: str = "workflow",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> RunnableConfig | None:
    if not settings.langsmith_enabled:
        return None

    return {
        "run_name": f"{settings.langsmith_run_name_prefix}.{run_name}",
        "tags": [
            "labrat-sk",
            f"labrat.session.{session_id}",
            *(tags or []),
        ],
        "metadata": {
            "project_name": settings.langsmith_project_name,
            "session_id": session_id,
            **sanitize_langsmith_payload(
                metadata or {},
                include_scripts=settings.langsmith_include_payloads,
            ),
        },
    }


def _sanitize_value(
    key: str,
    value: Any,
    *,
    include_scripts: bool,
    max_string_length: int,
) -> Any:
    if key in _SCRIPT_KEYS and not include_scripts:
        return "[redacted script]"
    return sanitize_langsmith_payload(
        value,
        include_scripts=include_scripts,
        max_string_length=max_string_length,
    )


def _truncate_string(value: str, max_string_length: int) -> str:
    if len(value) <= max_string_length:
        return value
    return f"{value[:max_string_length]}...[truncated]"

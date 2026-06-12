from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from labrat_sk.models import (
    CheckerIssue,
    LabratChatMessage,
    LabratSessionState,
    ToolEvent,
)


STYLE_PATH = Path(__file__).with_name("styles.css")

ACTION_BUTTONS: list[tuple[str, str]] = [
    ("generate_script", "Generate script"),
    ("execute", "Execute"),
    ("generate_report", "Generate report"),
]

_BLOCKING_LABELS: dict[str, str] = {
    "chat": "Thinking...",
    "generate_script": "Generating and checking script...",
    "execute": "Executing checked script...",
    "generate_report": "Generating report...",
}


def styles_html() -> str:
    return f"<style>\n{STYLE_PATH.read_text(encoding='utf-8')}\n</style>"


def status_items(
    *,
    domain_status: str,
    script_status: str,
    execution_status: str,
    report_status: str,
) -> list[tuple[str, str]]:
    return [
        ("Domain", domain_status),
        ("Script", script_status),
        ("Execution", execution_status),
        ("Report", report_status),
    ]


def status_items_for_session(session: LabratSessionState) -> list[tuple[str, str]]:
    domain_status = "connected" if session.domain_manifest is not None else "not connected"
    script_status = "none"
    if session.current_script is not None:
        script_status = "saved"
    if session.latest_script_check is not None:
        script_status = "ready" if session.latest_script_check.passed else "check failed"
    execution_status = "not run"
    if session.latest_execution_result is not None:
        execution_status = (
            "completed" if session.latest_execution_result.success else "failed"
        )
    return status_items(
        domain_status=domain_status,
        script_status=script_status,
        execution_status=execution_status,
        report_status="not generated",
    )


def blocking_label_for_action(action: str) -> str:
    try:
        return _BLOCKING_LABELS[action]
    except KeyError as exc:
        raise ValueError(f"unknown blocking action: {action}") from exc


def chat_message_markdown(message: LabratChatMessage | dict[str, Any]) -> str:
    data = _message_data(message)
    role = _escape_text(str(data.get("role", "assistant")).title())
    kind = str(data.get("kind", "text"))
    content = _escape_text(str(data.get("content", "")))
    if kind == "text":
        return f"**{role}**\n\n{content}"
    return f"**{role}** `{kind}`\n\n{content}"


def tool_event_markdown(event: ToolEvent) -> str:
    return (
        f"**{_escape_text(event.tool_name)}** `{event.phase}`\n\n"
        f"{_escape_text(event.summary)}"
    )


def checker_issue_markdown(issue: CheckerIssue) -> str:
    location = ""
    if issue.line is not None and issue.column is not None:
        location = f" line {issue.line}, column {issue.column}"
    return f"**{_escape_text(issue.code)}**{location}\n\n{_escape_text(issue.message)}"


def _message_data(message: LabratChatMessage | dict[str, Any]) -> dict[str, Any]:
    if isinstance(message, LabratChatMessage):
        return message.model_dump(mode="json")
    return message


def _escape_text(value: str) -> str:
    return escape(value, quote=False)

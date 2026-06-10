from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any


STYLE_PATH = Path(__file__).with_name("styles.css")

ACTION_BUTTONS: list[tuple[str, str]] = [
    ("generate_script", "Generate script"),
    ("execute", "Execute"),
    ("calculate_statistics", "Calculate statistics"),
    ("generate_report", "Generate report"),
]

_BLOCKING_LABELS: dict[str, str] = {
    "chat": "Thinking...",
    "generate_script": "Generating and checking script...",
    "execute": "Executing checked script...",
    "calculate_statistics": "Calculating statistics...",
    "generate_report": "Generating report...",
}


def styles_html() -> str:
    return f"<style>\n{STYLE_PATH.read_text(encoding='utf-8')}\n</style>"


def status_items(
    *,
    domain_status: str,
    script_status: str,
    execution_status: str,
    statistics_status: str,
    report_status: str,
) -> list[tuple[str, str]]:
    return [
        ("Domain", domain_status),
        ("Script", script_status),
        ("Execution", execution_status),
        ("Statistics", statistics_status),
        ("Report", report_status),
    ]


def blocking_label_for_action(action: str) -> str:
    try:
        return _BLOCKING_LABELS[action]
    except KeyError as exc:
        raise ValueError(f"unknown blocking action: {action}") from exc


def chat_message_markdown(message: dict[str, Any]) -> str:
    role = str(message.get("role", "assistant")).title()
    kind = str(message.get("kind", "text"))
    content = escape(str(message.get("content", "")))
    if kind == "text":
        return f"**{role}**\n\n{content}"
    return f"**{role}** `{kind}`\n\n{content}"

from __future__ import annotations

from typing import Any, Literal, cast


CHAT_MESSAGES_KEY = "labrat_chat_messages"
DOMAIN_STATUS_KEY = "labrat_domain_status"
SCRIPT_STATUS_KEY = "labrat_script_status"
EXECUTION_STATUS_KEY = "labrat_execution_status"
STATISTICS_STATUS_KEY = "labrat_statistics_status"
REPORT_STATUS_KEY = "labrat_report_status"
OPERATION_IN_PROGRESS_KEY = "labrat_operation_in_progress"
LAST_ERROR_KEY = "labrat_last_error"
DOMAIN_MANIFEST_KEY = "labrat_domain_manifest"

ShellAction = Literal[
    "generate_script",
    "execute",
    "calculate_statistics",
    "generate_report",
]

ACTION_LABELS: dict[ShellAction, str] = {
    "generate_script": "Generate script",
    "execute": "Execute",
    "calculate_statistics": "Calculate statistics",
    "generate_report": "Generate report",
}


def initialize_state(session_state: dict[str, Any]) -> None:
    session_state.setdefault(
        CHAT_MESSAGES_KEY,
        [
            {
                "role": "assistant",
                "kind": "text",
                "content": "Labrat shell is ready. Backend is not connected yet.",
            }
        ],
    )
    session_state.setdefault(DOMAIN_STATUS_KEY, "not connected")
    session_state.setdefault(SCRIPT_STATUS_KEY, "none")
    session_state.setdefault(EXECUTION_STATUS_KEY, "not run")
    session_state.setdefault(STATISTICS_STATUS_KEY, "not calculated")
    session_state.setdefault(REPORT_STATUS_KEY, "not generated")
    session_state.setdefault(DOMAIN_MANIFEST_KEY, {})
    session_state.setdefault(OPERATION_IN_PROGRESS_KEY, False)
    session_state.setdefault(LAST_ERROR_KEY, "")


def append_chat_message(
    session_state: dict[str, Any],
    *,
    role: str,
    kind: str,
    content: str,
) -> None:
    messages = session_state.setdefault(CHAT_MESSAGES_KEY, [])
    if not isinstance(messages, list):
        session_state[CHAT_MESSAGES_KEY] = []
        messages = session_state[CHAT_MESSAGES_KEY]
    messages.append({"role": role, "kind": kind, "content": content})


def handle_shell_chat_input(session_state: dict[str, Any], prompt: str) -> None:
    append_chat_message(
        session_state,
        role="user",
        kind="text",
        content=prompt,
    )
    append_chat_message(
        session_state,
        role="assistant",
        kind="text",
        content="Planner backend is not connected yet.",
    )


def handle_shell_action(session_state: dict[str, Any], action: str) -> None:
    if action not in ACTION_LABELS:
        raise ValueError(f"unknown shell action: {action}")
    resolved_action = cast(ShellAction, action)
    label = ACTION_LABELS[resolved_action]
    append_chat_message(
        session_state,
        role="user",
        kind="text",
        content=label,
    )
    append_chat_message(
        session_state,
        role="assistant",
        kind="error",
        content="Backend not connected yet. This shell only verifies the UI.",
    )

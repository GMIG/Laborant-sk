from __future__ import annotations

from typing import Any, Literal, cast

from labrat_sk.models import LabratChatMessage, LabratSessionState, WorkflowCommand
from labrat_sk.workflow import (
    create_initial_labrat_session,
    handle_labrat_command as run_labrat_workflow,
)

LABRAT_SESSION_KEY = "labrat_session"
OPERATION_IN_PROGRESS_KEY = "labrat_operation_in_progress"
LAST_ERROR_KEY = "labrat_last_error"

ShellAction = Literal[
    "generate_script",
    "execute",
    "generate_report",
]

ACTION_LABELS: dict[ShellAction, str] = {
    "generate_script": "Generate script",
    "execute": "Execute",
    "generate_report": "Generate report",
}


def initialize_state(session_state: dict[str, Any]) -> None:
    if not isinstance(session_state.get(LABRAT_SESSION_KEY), LabratSessionState):
        session = create_initial_labrat_session()
        session.chat_messages.append(
            LabratChatMessage(
                role="assistant",
                content="Labrat workflow is ready.",
            )
        )
        session_state[LABRAT_SESSION_KEY] = session
    session_state.setdefault(OPERATION_IN_PROGRESS_KEY, False)
    session_state.setdefault(LAST_ERROR_KEY, "")


def active_labrat_session(session_state: dict[str, Any]) -> LabratSessionState:
    session = session_state.get(LABRAT_SESSION_KEY)
    if isinstance(session, LabratSessionState):
        return session
    replacement = create_initial_labrat_session()
    session_state[LABRAT_SESSION_KEY] = replacement
    return replacement


def handle_labrat_chat_input(session_state: dict[str, Any], prompt: str) -> None:
    session_state[LABRAT_SESSION_KEY] = run_labrat_workflow(
        active_labrat_session(session_state),
        WorkflowCommand(kind="chat", content=prompt),
    )


def handle_labrat_action(session_state: dict[str, Any], action: str) -> None:
    if action not in ACTION_LABELS:
        raise ValueError(f"unknown Labrat action: {action}")
    resolved_action = cast(ShellAction, action)
    session_state[LABRAT_SESSION_KEY] = run_labrat_workflow(
        active_labrat_session(session_state),
        WorkflowCommand(kind=resolved_action),
    )

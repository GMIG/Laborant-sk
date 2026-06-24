from __future__ import annotations

from typing import Any, Literal, cast

from labrat_sk.models import LabratChatMessage, LabratSessionState, WorkflowCommand
from labrat_sk.workflow import (
    create_initial_labrat_session,
    handle_labrat_command as run_labrat_workflow,
    record_user_command,
)

LABRAT_SESSION_KEY = "labrat_session"
OPERATION_IN_PROGRESS_KEY = "labrat_operation_in_progress"
LAST_ERROR_KEY = "labrat_last_error"
PENDING_COMMAND_KEY = "labrat_pending_command"

ShellAction = Literal[
    "load_domain",
    "generate_script",
    "execute",
    "generate_report",
]

ACTION_LABELS: dict[ShellAction, str] = {
    "load_domain": "Load domain",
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
    session_state.setdefault(PENDING_COMMAND_KEY, None)


def active_labrat_session(session_state: dict[str, Any]) -> LabratSessionState:
    session = session_state.get(LABRAT_SESSION_KEY)
    if isinstance(session, LabratSessionState):
        return session
    replacement = create_initial_labrat_session()
    session_state[LABRAT_SESSION_KEY] = replacement
    return replacement


def pending_labrat_command(session_state: dict[str, Any]) -> WorkflowCommand | None:
    command = session_state.get(PENDING_COMMAND_KEY)
    return command if isinstance(command, WorkflowCommand) else None


def queue_labrat_command(
    session_state: dict[str, Any],
    command: WorkflowCommand,
) -> None:
    session = active_labrat_session(session_state)
    record_user_command(session, command)
    session_state[LABRAT_SESSION_KEY] = session
    session_state[PENDING_COMMAND_KEY] = command


def process_pending_labrat_command(session_state: dict[str, Any]) -> bool:
    command = pending_labrat_command(session_state)
    if command is None:
        return False
    session_state[LABRAT_SESSION_KEY] = run_labrat_workflow(
        active_labrat_session(session_state),
        command,
        record_user_message=False,
    )
    session_state[PENDING_COMMAND_KEY] = None
    return True


def handle_labrat_chat_input(session_state: dict[str, Any], prompt: str) -> None:
    queue_labrat_command(
        session_state,
        WorkflowCommand(kind="chat", content=prompt),
    )


def handle_labrat_action(session_state: dict[str, Any], action: str) -> None:
    if action not in ACTION_LABELS:
        raise ValueError(f"unknown Labrat action: {action}")
    resolved_action = cast(ShellAction, action)
    queue_labrat_command(session_state, WorkflowCommand(kind=resolved_action))

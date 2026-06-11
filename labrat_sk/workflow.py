from __future__ import annotations

from typing import Any, cast
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.graph import PlannerClient, build_labrat_planner_graph
from labrat_sk.models import (
    DomainRuntime,
    LabratChatMessage,
    LabratSessionState,
    WorkflowCommand,
)
from labrat_sk.planner import build_planner_client
from labrat_sk.script_runner import execute_checked_script
from labrat_sk.settings import LabratSettings, load_labrat_settings


_COMMAND_LABELS = {
    "chat": "",
    "generate_script": "Generate script",
    "execute": "Execute",
    "generate_report": "Generate report",
}


def create_initial_labrat_session(session_id: str | None = None) -> LabratSessionState:
    return LabratSessionState(session_id=session_id or str(uuid4()))


def handle_labrat_command(
    session: LabratSessionState,
    command: WorkflowCommand,
    *,
    planner_client: PlannerClient | None = None,
    domain_runtime: DomainRuntime | None = None,
    labrat_settings: LabratSettings | None = None,
) -> LabratSessionState:
    user_content = _user_content_for_command(command)
    if user_content:
        session.chat_messages.append(
            LabratChatMessage(role="user", content=user_content)
        )

    if command.kind == "execute":
        settings = labrat_settings or load_labrat_settings()
        result = execute_checked_script(
            session,
            domain_runtime or load_toy_math_domain_runtime(),
            timeout_seconds=settings.script_execution_timeout_seconds,
        )
        if result.success:
            session.chat_messages.append(
                LabratChatMessage(
                    role="assistant",
                    content="Checked script executed.",
                    kind="json",
                    payload=result.model_dump(mode="json"),
                )
            )
        else:
            _append_error(session, result.error or "Script execution failed.")
        return session
    if command.kind == "generate_report":
        _append_error(session, "Report generation is not implemented in Stage 3.")
        return session

    settings = labrat_settings or load_labrat_settings()
    graph = build_labrat_planner_graph(
        planner_client=planner_client or build_planner_client(labrat_settings=settings),
        domain_runtime=domain_runtime or load_toy_math_domain_runtime(),
        labrat_settings=settings,
    )
    output = graph.invoke(
        {
            "messages": [HumanMessage(content=user_content)],
            "session": session,
            "command": command,
            "latest_tool_results": [],
        }
    )
    updated_session = cast(LabratSessionState, output["session"])
    _append_final_assistant_messages(updated_session, output["messages"])
    return updated_session


def _user_content_for_command(command: WorkflowCommand) -> str:
    if command.kind == "chat":
        return command.content
    return _COMMAND_LABELS[command.kind]


def _append_final_assistant_messages(
    session: LabratSessionState,
    messages: list[Any],
) -> None:
    for message in messages:
        if (
            isinstance(message, AIMessage)
            and message.content
            and not message.tool_calls
        ):
            session.chat_messages.append(
                LabratChatMessage(role="assistant", content=str(message.content))
            )


def _append_error(session: LabratSessionState, content: str) -> None:
    session.chat_messages.append(
        LabratChatMessage(role="assistant", kind="error", content=content)
    )

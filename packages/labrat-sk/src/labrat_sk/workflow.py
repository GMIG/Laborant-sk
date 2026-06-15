from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from lab_core.llm.content import message_content_text
from labrat_sk.analyser import generate_analyser_report
from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.graph import PlannerClient, build_labrat_planner_graph
from labrat_sk.models import (
    DomainRuntime,
    LabratChatMessage,
    LabratSessionState,
    ReportResult,
    WorkflowCommand,
)
from labrat_sk.planner import build_planner_client
from labrat_sk.script_runner import execute_checked_script
from labrat_sk.settings import LabratSettings, load_labrat_settings


_COMMAND_LABELS = {
    "chat": "",
    "load_domain": "Load domain",
    "generate_script": "Generate script",
    "execute": "Execute",
    "generate_report": "Generate report",
    "repair_script_after_execution_failure": "Repair failed script after execution failure",
}


AnalyserClient = Callable[[LabratSessionState], ReportResult]


def create_initial_labrat_session(session_id: str | None = None) -> LabratSessionState:
    return LabratSessionState(session_id=session_id or str(uuid4()))


def record_user_command(
    session: LabratSessionState,
    command: WorkflowCommand,
) -> None:
    user_content = _user_content_for_command(command)
    if user_content:
        session.chat_messages.append(
            LabratChatMessage(role="user", content=user_content)
        )


def handle_labrat_command(
    session: LabratSessionState,
    command: WorkflowCommand,
    *,
    planner_client: PlannerClient | None = None,
    analyser_client: AnalyserClient | None = None,
    domain_runtime: DomainRuntime | None = None,
    labrat_settings: LabratSettings | None = None,
    record_user_message: bool = True,
) -> LabratSessionState:
    if record_user_message:
        record_user_command(session, command)

    if command.kind == "execute":
        settings = labrat_settings or load_labrat_settings()
        runtime = domain_runtime or load_toy_math_domain_runtime()
        result = execute_checked_script(
            session,
            runtime,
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
            error_description = "Script execution failed."
            if result.error:
                error_description += f"\n\nError reason: {result.error}"
            if session.current_script is not None:
                error_description += "\n\nSending failure to planner for script repair."
            _append_error(session, error_description)
            if session.current_script is not None:
                return _run_planner_command(
                    session,
                    WorkflowCommand(
                        kind="repair_script_after_execution_failure",
                        content="Repair failed script after execution failure",
                    ),
                    planner_client=planner_client,
                    domain_runtime=runtime,
                    labrat_settings=settings,
                )
        return session
    if command.kind == "generate_report":
        return _handle_generate_report_command(
            session,
            analyser_client=analyser_client,
            labrat_settings=labrat_settings,
        )

    return _run_planner_command(
        session,
        command,
        planner_client=planner_client,
        domain_runtime=domain_runtime,
        labrat_settings=labrat_settings,
    )


def _handle_generate_report_command(
    session: LabratSessionState,
    *,
    analyser_client: AnalyserClient | None,
    labrat_settings: LabratSettings | None,
) -> LabratSessionState:
    if (
        session.latest_execution_result is None
        or not session.latest_execution_result.success
    ):
        _append_error(
            session,
            "Run a checked script successfully before generating a report.",
        )
        return session
    if session.experiment_design is None:
        _append_error(
            session,
            "Experiment design is required before generating a report.",
        )
        return session

    settings = labrat_settings or load_labrat_settings()
    result = (
        analyser_client(session)
        if analyser_client is not None
        else generate_analyser_report(session, labrat_settings=settings)
    )
    if result.success:
        session.latest_report = result
        session.chat_messages.append(
            LabratChatMessage(
                role="assistant",
                kind="report",
                content=result.content,
                payload=result.model_dump(mode="json"),
            )
        )
    else:
        error_description = "Report generation failed."
        if result.error:
            error_description += f"\n\nError reason: {result.error}"
        _append_error(session, error_description)
    return session


def _run_planner_command(
    session: LabratSessionState,
    command: WorkflowCommand,
    *,
    planner_client: PlannerClient | None,
    domain_runtime: DomainRuntime | None,
    labrat_settings: LabratSettings | None,
) -> LabratSessionState:
    settings = labrat_settings or load_labrat_settings()
    graph = build_labrat_planner_graph(
        planner_client=planner_client or build_planner_client(labrat_settings=settings),
        domain_runtime=domain_runtime or load_toy_math_domain_runtime(),
        labrat_settings=settings,
    )
    output = graph.invoke(
        {
            "messages": [HumanMessage(content=_user_content_for_command(command))],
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
                LabratChatMessage(
                    role="assistant",
                    content=message_content_text(message.content),
                )
            )


def _append_error(session: LabratSessionState, content: str) -> None:
    session.chat_messages.append(
        LabratChatMessage(role="assistant", kind="error", content=content)
    )

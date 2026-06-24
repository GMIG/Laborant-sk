from __future__ import annotations

import json
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypedDict, cast

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.models import (
    DomainRuntime,
    LabratSessionState,
    ToolEvent,
    WorkflowCommand,
)
from labrat_sk.planner import (
    PLANNER_TOOL_SCHEMAS,
    ReadDomainArgs,
    ResolveExperimentDesignArgs,
    RunProbeEvaluatorArgs,
    RunProbeRunnerArgs,
    SaveScriptArgs,
)
from labrat_sk.planner_tools import (
    read_domain,
    resolve_experiment_design,
    run_probe_evaluator,
    run_probe_runner,
    save_script,
)
from labrat_sk.settings import LabratSettings


class PlannerGraphState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    session: LabratSessionState
    command: WorkflowCommand | None
    latest_tool_results: list[dict[str, Any]]


PlannerClient = Callable[[PlannerGraphState], AIMessage]


def build_labrat_planner_graph(
    *,
    planner_client: PlannerClient,
    domain_runtime: DomainRuntime | None = None,
    labrat_settings: LabratSettings | None = None,
) -> Any:
    runtime = domain_runtime or load_toy_math_domain_runtime()
    settings = labrat_settings or LabratSettings()
    graph = StateGraph(PlannerGraphState)
    graph.add_node("initialize", initialize_node)
    graph.add_node(
        "planner",
        lambda state: planner_node(
            cast(PlannerGraphState, state),
            planner_client=planner_client,
            labrat_settings=settings,
        ),
    )
    graph.add_node(
        "tools",
        lambda state: tools_node(
            cast(PlannerGraphState, state),
            domain_runtime=runtime,
            labrat_settings=settings,
        ),
    )
    graph.add_edge(START, "initialize")
    graph.add_edge("initialize", "planner")
    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {"tools": "tools", "__end__": END},
    )
    graph.add_conditional_edges(
        "tools",
        route_after_tools,
        {"planner": "planner"},
    )
    return graph.compile()


def initialize_node(state: PlannerGraphState) -> dict[str, Any]:
    session = state["session"]
    session.status.loop_iteration_count = 0
    return {"session": session}


def planner_node(
    state: PlannerGraphState,
    *,
    planner_client: PlannerClient,
    labrat_settings: LabratSettings | None = None,
) -> dict[str, Any]:
    settings = labrat_settings or LabratSettings()
    session = state["session"]
    if session.status.loop_iteration_count >= settings.max_graph_loop_iterations:
        session.status.phase = "blocked"
        session.status.last_error = "max graph loop iterations reached"
        return {
            "messages": [AIMessage(content="Max graph loop iterations reached.")],
            "session": session,
        }
    session.status.loop_iteration_count += 1
    message = planner_client(state)
    return {"messages": [message], "session": session}


def tools_node(
    state: PlannerGraphState,
    *,
    domain_runtime: DomainRuntime,
    labrat_settings: LabratSettings | None = None,
) -> dict[str, Any]:
    settings = labrat_settings or LabratSettings()
    session = state["session"]
    latest_message = state["messages"][-1]
    if not isinstance(latest_message, AIMessage):
        return {"messages": [], "session": session, "latest_tool_results": []}

    tool_messages: list[ToolMessage] = []
    tool_results: list[dict[str, Any]] = []
    for tool_call in latest_message.tool_calls:
        tool_name = str(tool_call["name"])
        tool_call_id = str(tool_call["id"])
        args = cast(dict[str, Any], tool_call.get("args") or {})
        payload = _dispatch_tool_call(
            session=session,
            domain_runtime=domain_runtime,
            labrat_settings=settings,
            tool_name=tool_name,
            args=args,
        )
        tool_results.append(payload)
        tool_messages.append(
            ToolMessage(
                content=json.dumps(payload, default=str),
                tool_call_id=tool_call_id,
            )
        )
    return {
        "messages": tool_messages,
        "session": session,
        "latest_tool_results": tool_results,
    }


def route_after_planner(
    state: PlannerGraphState,
) -> Literal["tools", "__end__"]:
    latest_message = state["messages"][-1]
    if isinstance(latest_message, AIMessage) and latest_message.tool_calls:
        return "tools"
    return "__end__"


def route_after_tools(_state: PlannerGraphState) -> Literal["planner"]:
    return "planner"


def _dispatch_tool_call(
    *,
    session: LabratSessionState,
    domain_runtime: DomainRuntime,
    labrat_settings: LabratSettings,
    tool_name: str,
    args: dict[str, Any],
) -> dict[str, Any]:
    if tool_name not in PLANNER_TOOL_SCHEMAS:
        payload = {"success": False, "error": f"unknown tool: {tool_name}"}
        _append_tool_event(session, tool_name, "blocked", payload["error"], payload)
        return payload

    limit_payload = _limit_payload_for_tool(
        session=session,
        labrat_settings=labrat_settings,
        tool_name=tool_name,
    )
    if limit_payload is not None:
        _append_tool_event(
            session,
            tool_name,
            "blocked",
            str(limit_payload["error"]),
            limit_payload,
        )
        return limit_payload

    _append_tool_event(session, tool_name, "started", f"Started {tool_name}.", args)
    try:
        payload = _execute_known_tool(
            session=session,
            domain_runtime=domain_runtime,
            tool_name=tool_name,
            args=args,
        )
    except Exception as error:
        payload = {"success": False, "error": str(error)}
        _append_tool_event(session, tool_name, "error", str(error), payload)
        return payload

    summary = f"Completed {tool_name}."
    if payload.get("success") is False:
        summary = str(payload.get("error") or payload.get("issues") or summary)
    _append_tool_event(session, tool_name, "completed", summary, payload)
    return payload


def _execute_known_tool(
    *,
    session: LabratSessionState,
    domain_runtime: DomainRuntime,
    tool_name: str,
    args: dict[str, Any],
) -> dict[str, Any]:
    if tool_name == "read_domain":
        return read_domain(session, domain_runtime, ReadDomainArgs.model_validate(args))
    if tool_name == "resolve_experiment_design":
        return resolve_experiment_design(
            session,
            domain_runtime,
            ResolveExperimentDesignArgs.model_validate(args),
        )
    if tool_name == "run_probe_runner":
        result = run_probe_runner(
            session,
            domain_runtime,
            RunProbeRunnerArgs.model_validate(args),
        )
        return result.model_dump(mode="json")
    if tool_name == "run_probe_evaluator":
        result = run_probe_evaluator(
            session,
            domain_runtime,
            RunProbeEvaluatorArgs.model_validate(args),
        )
        return result.model_dump(mode="json")
    if tool_name == "save_script":
        return save_script(session, domain_runtime, SaveScriptArgs.model_validate(args))
    raise ValueError(f"unknown tool: {tool_name}")


def _limit_payload_for_tool(
    *,
    session: LabratSessionState,
    labrat_settings: LabratSettings,
    tool_name: str,
) -> dict[str, Any] | None:
    if (
        tool_name in {"run_probe_runner", "run_probe_evaluator"}
        and session.status.probe_call_count >= labrat_settings.max_probe_calls
    ):
        return {
            "success": False,
            "error": "max probe calls exceeded",
            "limit": labrat_settings.max_probe_calls,
        }
    if (
        tool_name == "save_script"
        and session.status.script_save_attempts
        >= labrat_settings.max_script_save_attempts
    ):
        return {
            "success": False,
            "error": "max script save attempts exceeded",
            "limit": labrat_settings.max_script_save_attempts,
        }
    return None


def _append_tool_event(
    session: LabratSessionState,
    tool_name: str,
    phase: Literal["started", "completed", "blocked", "error"],
    summary: str,
    payload: dict[str, Any] | None = None,
) -> None:
    session.visible_tool_events.append(
        ToolEvent(
            tool_name=tool_name,
            phase=phase,
            summary=summary,
            payload=payload,
        )
    )

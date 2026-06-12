from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.graph import (
    PlannerGraphState,
    build_labrat_planner_graph,
    route_after_planner,
    route_after_tools,
    tools_node,
)
from labrat_sk.models import DomainRuntime, LabratSessionState, WorkflowCommand
from labrat_sk.settings import LabratSettings
from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    ProblemPresentation,
)


def _fake_runner(
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
    model: str,
    *,
    provider: ModelProvider,
    timeout_seconds: float,
) -> MathModelResult:
    del timeout_seconds
    return MathModelResult(
        operation=operation,
        presentation=presentation,
        model=model,
        prompt="prompt",
        raw_output=str(operation.a + operation.b),
        success=True,
        error=None,
        metadata={"provider": provider},
    )


def _runtime_with_fake_runner() -> DomainRuntime:
    runtime = load_toy_math_domain_runtime()
    functions: dict[str, Callable[..., object]] = dict(runtime.function_registry)
    functions["run_math_model"] = _fake_runner
    return runtime.model_copy(update={"function_registry": functions})


def _runner_inputs() -> dict[str, object]:
    return {
        "operation": {"a": 2, "b": 3, "operation": "add"},
        "presentation": {
            "wording": "plain",
            "answer_format": "integer_only",
            "include_distractor": False,
        },
        "model": "fake-model",
        "provider": "ollama",
        "timeout_seconds": 1.0,
    }


def _state_with_message(message: AIMessage) -> PlannerGraphState:
    return {
        "messages": [message],
        "session": LabratSessionState(session_id="session-1"),
        "command": None,
        "latest_tool_results": [],
    }


def test_route_after_planner_routes_to_tools_for_tool_calls() -> None:
    state = _state_with_message(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "read_domain", "args": {}, "id": "call-read"},
            ],
        )
    )

    assert route_after_planner(state) == "tools"


def test_route_after_planner_routes_to_end_without_tool_calls() -> None:
    state = _state_with_message(AIMessage(content="Done."))

    assert route_after_planner(state) == "__end__"


def test_route_after_tools_returns_planner() -> None:
    assert route_after_tools(_state_with_message(AIMessage(content=""))) == "planner"


def test_tools_node_dispatches_known_tools_and_records_events() -> None:
    session = LabratSessionState(session_id="session-1")
    state: PlannerGraphState = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "read_domain", "args": {}, "id": "call-read"},
                ],
            )
        ],
        "session": session,
        "command": None,
        "latest_tool_results": [],
    }

    output = tools_node(state, domain_runtime=load_toy_math_domain_runtime())

    assert output["session"].status.phase == "domain_loaded"
    assert [event.phase for event in output["session"].visible_tool_events] == [
        "started",
        "completed",
    ]
    assert isinstance(output["messages"][0], ToolMessage)
    assert output["messages"][0].tool_call_id == "call-read"
    assert output["latest_tool_results"][0]["success"] is True


def test_tools_node_blocks_unknown_tools() -> None:
    session = LabratSessionState(session_id="session-1")
    state: PlannerGraphState = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "missing_tool", "args": {}, "id": "call-missing"},
                ],
            )
        ],
        "session": session,
        "command": None,
        "latest_tool_results": [],
    }

    output = tools_node(state, domain_runtime=load_toy_math_domain_runtime())

    assert output["session"].visible_tool_events[-1].phase == "blocked"
    assert output["latest_tool_results"][0]["success"] is False
    assert output["latest_tool_results"][0]["error"] == "unknown tool: missing_tool"


def test_tools_node_blocks_probe_calls_beyond_limit_without_changing_phase() -> None:
    session = LabratSessionState(session_id="session-1")
    session.status.phase = "design_ready"
    session.status.probe_call_count = 1
    state: PlannerGraphState = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "run_probe_runner",
                        "args": {
                            "runner_name": "run_math_model",
                            "inputs": _runner_inputs(),
                        },
                        "id": "call-runner",
                    },
                ],
            )
        ],
        "session": session,
        "command": None,
        "latest_tool_results": [],
    }

    output = tools_node(
        state,
        domain_runtime=_runtime_with_fake_runner(),
        labrat_settings=LabratSettings(project_root=Path.cwd(), max_probe_calls=1),
    )

    assert output["session"].status.phase == "design_ready"
    assert output["session"].status.probe_call_count == 1
    assert output["session"].latest_runner_probe is None
    assert output["session"].visible_tool_events[-1].phase == "blocked"
    assert output["latest_tool_results"][0] == {
        "success": False,
        "error": "max probe calls exceeded",
        "limit": 1,
    }


def test_tools_node_blocks_script_saves_beyond_limit_without_changing_phase() -> None:
    session = LabratSessionState(session_id="session-1")
    session.status.phase = "design_ready"
    session.status.script_save_attempts = 1
    state: PlannerGraphState = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "save_script",
                        "args": {"script": "trial_results = []"},
                        "id": "call-save",
                    },
                ],
            )
        ],
        "session": session,
        "command": None,
        "latest_tool_results": [],
    }

    output = tools_node(
        state,
        domain_runtime=_runtime_with_fake_runner(),
        labrat_settings=LabratSettings(
            project_root=Path.cwd(),
            max_script_save_attempts=1,
        ),
    )

    assert output["session"].status.phase == "design_ready"
    assert output["session"].status.script_save_attempts == 1
    assert output["session"].current_script is None
    assert output["session"].latest_script_check is None
    assert output["session"].visible_tool_events[-1].phase == "blocked"
    assert output["latest_tool_results"][0] == {
        "success": False,
        "error": "max script save attempts exceeded",
        "limit": 1,
    }


def test_graph_blocks_when_loop_limit_is_reached() -> None:
    calls = 0

    def planner_client(_state: PlannerGraphState) -> AIMessage:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise AssertionError("planner should not be called after loop limit")
        return AIMessage(
            content="",
            tool_calls=[
                {"name": "read_domain", "args": {}, "id": "call-read"},
            ],
        )

    graph = build_labrat_planner_graph(
        planner_client=planner_client,
        domain_runtime=_runtime_with_fake_runner(),
        labrat_settings=LabratSettings(
            project_root=Path.cwd(),
            max_graph_loop_iterations=1,
        ),
    )
    output = graph.invoke(
        {
            "messages": [HumanMessage(content="Read the domain.")],
            "session": LabratSessionState(session_id="session-1"),
            "command": WorkflowCommand(kind="chat", content="Read the domain."),
            "latest_tool_results": [],
        }
    )

    assert calls == 1
    assert output["session"].status.phase == "blocked"
    assert output["session"].status.loop_iteration_count == 1
    assert output["session"].status.last_error == "max graph loop iterations reached"
    assert output["messages"][-1].content == "Max graph loop iterations reached."


def test_graph_resets_loop_iteration_count_for_new_invocation() -> None:
    calls = 0
    session = LabratSessionState(session_id="session-1")
    session.status.loop_iteration_count = 1

    def planner_client(_state: PlannerGraphState) -> AIMessage:
        nonlocal calls
        calls += 1
        return AIMessage(content="Fresh invocation.")

    graph = build_labrat_planner_graph(
        planner_client=planner_client,
        domain_runtime=_runtime_with_fake_runner(),
        labrat_settings=LabratSettings(
            project_root=Path.cwd(),
            max_graph_loop_iterations=1,
        ),
    )
    output = graph.invoke(
        {
            "messages": [HumanMessage(content="Hello again.")],
            "session": session,
            "command": WorkflowCommand(kind="chat", content="Hello again."),
            "latest_tool_results": [],
        }
    )

    assert calls == 1
    assert output["session"].status.loop_iteration_count == 1
    assert output["session"].status.last_error is None
    assert output["messages"][-1].content == "Fresh invocation."


def test_graph_runs_direct_probe_flow_with_fake_planner() -> None:
    responses = iter(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "read_domain", "args": {}, "id": "call-read"},
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "run_probe_runner",
                        "args": {
                            "runner_name": "run_math_model",
                            "inputs": _runner_inputs(),
                        },
                        "id": "call-runner",
                    },
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "run_probe_evaluator",
                        "args": {"evaluator_name": "evaluate_exact_answer"},
                        "id": "call-evaluator",
                    },
                ],
            ),
            AIMessage(content="Probe exact answer is True."),
        ]
    )

    graph = build_labrat_planner_graph(
        planner_client=lambda _state: next(responses),
        domain_runtime=_runtime_with_fake_runner(),
    )
    output = graph.invoke(
        {
            "messages": [HumanMessage(content="Run a probe.")],
            "session": LabratSessionState(session_id="session-1"),
            "command": WorkflowCommand(kind="chat", content="Run a probe."),
            "latest_tool_results": [],
        }
    )

    assert output["session"].latest_runner_probe.success is True
    assert output["session"].latest_evaluator_probe.adapted_observation is True
    assert output["messages"][-1].content == "Probe exact answer is True."
    assert [event.tool_name for event in output["session"].visible_tool_events] == [
        "read_domain",
        "read_domain",
        "run_probe_runner",
        "run_probe_runner",
        "run_probe_evaluator",
        "run_probe_evaluator",
    ]


def test_graph_loops_checker_feedback_back_to_planner() -> None:
    responses = iter(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "save_script",
                        "args": {"script": "import os", "rationale": "first"},
                        "id": "call-unsafe",
                    },
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "save_script",
                        "args": {
                            "script": (
                                "trial_results = []\n"
                                "observations = {}\n"
                                "statistics = {}"
                            ),
                            "rationale": "fixed",
                        },
                        "id": "call-safe",
                    },
                ],
            ),
            AIMessage(content="Script is checked. Press Execute."),
        ]
    )

    graph = build_labrat_planner_graph(
        planner_client=lambda _state: next(responses),
        domain_runtime=_runtime_with_fake_runner(),
    )
    output = graph.invoke(
        {
            "messages": [HumanMessage(content="Generate a script.")],
            "session": LabratSessionState(session_id="session-1"),
            "command": WorkflowCommand(kind="generate_script"),
            "latest_tool_results": [],
        }
    )

    assert output["session"].status.phase == "script_ready"
    assert output["session"].status.script_save_attempts == 2
    assert output["session"].latest_script_check.passed is True
    assert output["messages"][-1].content == "Script is checked. Press Execute."

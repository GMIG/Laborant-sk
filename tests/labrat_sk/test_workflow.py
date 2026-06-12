from __future__ import annotations

from collections.abc import Callable

from langchain_core.messages import AIMessage

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.graph import PlannerGraphState
from labrat_sk.models import (
    LabratChatMessage,
    SavedScript,
    ScriptCheckResult,
    WorkflowCommand,
)
from labrat_sk.workflow import (
    create_initial_labrat_session,
    handle_labrat_command,
)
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


def _runtime_with_fake_runner():
    runtime = load_toy_math_domain_runtime()
    functions: dict[str, Callable[..., object]] = dict(runtime.function_registry)
    functions["run_math_model"] = _fake_runner
    return runtime.model_copy(update={"function_registry": functions})


def test_create_initial_labrat_session_uses_given_or_generated_id() -> None:
    explicit = create_initial_labrat_session("session-1")
    generated = create_initial_labrat_session()

    assert explicit.session_id == "session-1"
    assert generated.session_id
    assert generated.status.phase == "new"


def test_handle_chat_command_appends_user_message_and_runs_graph() -> None:
    session = create_initial_labrat_session("session-1")

    updated = handle_labrat_command(
        session,
        WorkflowCommand(kind="chat", content="Hello"),
        planner_client=lambda _state: AIMessage(content="Hello from planner."),
        domain_runtime=_runtime_with_fake_runner(),
    )

    assert updated is session
    assert [message.role for message in updated.chat_messages] == [
        "user",
        "assistant",
    ]
    assert updated.chat_messages[0].content == "Hello"
    assert updated.chat_messages[1].content == "Hello from planner."


def test_handle_chat_command_can_skip_user_message_recording() -> None:
    session = create_initial_labrat_session("session-1")
    session.chat_messages.append(LabratChatMessage(role="user", content="Hello"))

    updated = handle_labrat_command(
        session,
        WorkflowCommand(kind="chat", content="Hello"),
        planner_client=lambda _state: AIMessage(content="Hello from planner."),
        domain_runtime=_runtime_with_fake_runner(),
        record_user_message=False,
    )

    assert [message.role for message in updated.chat_messages] == [
        "user",
        "assistant",
    ]
    assert updated.chat_messages[0].content == "Hello"
    assert updated.chat_messages[1].content == "Hello from planner."


def test_handle_generate_script_command_runs_planner_with_command_context() -> None:
    responses = iter(
        [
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
                            "rationale": "safe",
                        },
                        "id": "call-save",
                    }
                ],
            ),
            AIMessage(content="Script is ready. Press Execute."),
        ]
    )
    session = create_initial_labrat_session("session-1")

    updated = handle_labrat_command(
        session,
        WorkflowCommand(kind="generate_script"),
        planner_client=lambda _state: next(responses),
        domain_runtime=_runtime_with_fake_runner(),
    )

    assert updated.status.phase == "script_ready"
    assert updated.current_script is not None
    assert updated.chat_messages[0].content == "Generate script"
    assert updated.chat_messages[-1].content == "Script is ready. Press Execute."


def test_handle_execute_command_runs_checked_script() -> None:
    session = create_initial_labrat_session("session-1")
    session.current_script = SavedScript(
        script=(
            "trial_results = []\n"
            "observations = {'plain': [True]}\n"
            "statistics = boolean_rate_by_condition(observations)"
        )
    )
    session.latest_script_check = ScriptCheckResult(passed=True)

    updated = handle_labrat_command(
        session,
        WorkflowCommand(kind="execute"),
        domain_runtime=_runtime_with_fake_runner(),
    )

    assert updated.latest_execution_result is not None
    assert updated.latest_execution_result.success is True
    assert updated.latest_execution_result.statistics == {"plain": 1.0}
    assert updated.chat_messages[-1].content == "Checked script executed."


def test_handle_execute_command_reports_missing_checked_script() -> None:
    session = create_initial_labrat_session("session-1")

    updated = handle_labrat_command(
        session,
        WorkflowCommand(kind="execute"),
        domain_runtime=_runtime_with_fake_runner(),
    )

    assert updated.latest_execution_result is not None
    assert updated.latest_execution_result.success is False
    assert updated.chat_messages[-1].kind == "error"
    assert updated.chat_messages[-1].content == (
        "Script execution failed.\n\n"
        "Error reason: no checked script is ready to execute"
    )


def test_handle_execute_command_sends_failure_to_planner_for_repair() -> None:
    planner_states: list[PlannerGraphState] = []
    session = create_initial_labrat_session("session-1")
    session.current_script = SavedScript(
        script=(
            "trial_results = []\n"
            "observations = {'plain': ['bad']}\n"
            "statistics = {}"
        )
    )
    session.latest_script_check = ScriptCheckResult(passed=True)

    def planner_client(state: PlannerGraphState) -> AIMessage:
        planner_states.append(state)
        return AIMessage(content="Script repaired. Press Execute.")

    updated = handle_labrat_command(
        session,
        WorkflowCommand(kind="execute"),
        planner_client=planner_client,
        domain_runtime=_runtime_with_fake_runner(),
    )

    assert updated.latest_execution_result is not None
    assert updated.latest_execution_result.success is False
    assert updated.latest_execution_result.error == (
        "observation plain[0] must be bool, int, or float"
    )
    assert len(planner_states) == 1
    repair_command = planner_states[0]["command"]
    assert isinstance(repair_command, WorkflowCommand)
    assert repair_command.kind == "repair_script_after_execution_failure"
    assert repair_command.content == "Repair failed script after execution failure"
    repair_session = planner_states[0]["session"]
    assert repair_session is updated
    assert updated.chat_messages[-2].kind == "error"
    assert updated.chat_messages[-2].content == (
        "Script execution failed.\n\n"
        "Error reason: observation plain[0] must be bool, int, or float\n\n"
        "Sending failure to planner for script repair."
    )
    assert updated.chat_messages[-1].content == "Script repaired. Press Execute."


def test_handle_generate_report_command_returns_stage3_stub() -> None:
    session = create_initial_labrat_session("session-1")

    updated = handle_labrat_command(session, WorkflowCommand(kind="generate_report"))

    assert updated.chat_messages[-1].role == "assistant"
    assert updated.chat_messages[-1].kind == "error"
    assert updated.chat_messages[-1].content == (
        "Report generation is not implemented in Stage 3."
    )

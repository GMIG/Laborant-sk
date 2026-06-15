from __future__ import annotations

import inspect
from collections.abc import Callable

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.models import (
    ConditionDefinition,
    DomainRuntime,
    ExecutionResult,
    ExperimentDesign,
    LabratSessionState,
    SavedScript,
    ScriptCheckResult,
    ScriptLocalEvaluatorHelper,
)
from labrat_sk.script_runner import execute_checked_script
from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    ProblemPresentation,
)


_TEST_TIMEOUT_SECONDS = 5.0


def _fake_runner(
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
    model: str,
    *,
    provider: ModelProvider,
    timeout_seconds: float,
) -> MathModelResult:
    del model, provider, timeout_seconds
    return MathModelResult(
        operation=operation,
        presentation=presentation,
        model="fake-model",
        prompt="prompt",
        raw_output=str(operation.a + operation.b),
        success=True,
        error=None,
    )


def _failing_runner(
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
    model: str,
    *,
    provider: ModelProvider,
    timeout_seconds: float,
) -> MathModelResult:
    del provider, timeout_seconds
    return MathModelResult(
        operation=operation,
        presentation=presentation,
        model=model,
        prompt="prompt",
        raw_output="",
        success=False,
        error="provider unavailable",
    )


def _runtime_with_fake_runner() -> DomainRuntime:
    runtime = load_toy_math_domain_runtime()
    functions: dict[str, Callable[..., object]] = dict(runtime.function_registry)
    functions["run_math_model"] = _fake_runner
    return runtime.model_copy(update={"function_registry": functions})


def _runtime_with_failing_runner() -> DomainRuntime:
    runtime = load_toy_math_domain_runtime()
    functions: dict[str, Callable[..., object]] = dict(runtime.function_registry)
    functions["run_math_model"] = _failing_runner
    return runtime.model_copy(update={"function_registry": functions})


def _design(*, local: bool = False) -> ExperimentDesign:
    return ExperimentDesign(
        hypothesis="Plain output can be checked.",
        selected_runner_name="run_math_model",
        selected_evaluator_name="" if local else "evaluate_exact_answer",
        script_local_evaluator_rationale=(
            "Normalize raw output before comparison." if local else ""
        ),
        script_local_evaluator_helpers=(
            [
                ScriptLocalEvaluatorHelper(name="str", rationale="Convert output."),
                ScriptLocalEvaluatorHelper(name="strip", rationale="Trim output."),
                ScriptLocalEvaluatorHelper(name="len", rationale="Require output."),
            ]
            if local
            else []
        ),
        selected_independent_variable_name="presentation.wording",
        conditions=[
            ConditionDefinition(
                condition_id="plain",
                label="Plain",
                values={"presentation.wording": "plain"},
            ),
            ConditionDefinition(
                condition_id="word_problem",
                label="Word problem",
                values={"presentation.wording": "word_problem"},
            ),
        ],
        selected_statistic_function_name="boolean_rate_by_condition",
        replicates_per_condition=1,
    )


def _checked_session(script: str, *, local: bool = False) -> LabratSessionState:
    return LabratSessionState(
        session_id="session-1",
        experiment_design=_design(local=local),
        current_script=SavedScript(script=script),
        latest_script_check=ScriptCheckResult(passed=True),
    )


def test_execute_checked_script_requires_explicit_timeout() -> None:
    signature = inspect.signature(execute_checked_script)

    assert signature.parameters["timeout_seconds"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["timeout_seconds"].default is inspect.Parameter.empty


def test_execute_checked_script_runs_script_and_stores_outputs() -> None:
    session = _checked_session(
        "trial_results = [{'condition_id': 'plain', 'raw_output': '5'}]\n"
        "observations = {'plain': [True], 'word_problem': [False]}\n"
        "statistics = boolean_rate_by_condition(observations)"
    )

    result = execute_checked_script(
        session,
        _runtime_with_fake_runner(),
        timeout_seconds=_TEST_TIMEOUT_SECONDS,
    )

    assert isinstance(result, ExecutionResult)
    assert result.success is True
    assert result.observations == {"plain": [True], "word_problem": [False]}
    assert result.statistics == {"plain": 1.0, "word_problem": 0.0}
    assert session.latest_execution_result == result


def test_execute_checked_script_requires_checked_script() -> None:
    session = LabratSessionState(session_id="session-1")

    result = execute_checked_script(
        session,
        _runtime_with_fake_runner(),
        timeout_seconds=_TEST_TIMEOUT_SECONDS,
    )

    assert result.success is False
    assert result.error == "no checked script is ready to execute"
    assert session.latest_execution_result == result


def test_execute_checked_script_rejects_missing_output_variables() -> None:
    session = _checked_session("trial_results = []")

    result = execute_checked_script(
        session,
        _runtime_with_fake_runner(),
        timeout_seconds=_TEST_TIMEOUT_SECONDS,
    )

    assert result.success is False
    assert result.error == "script did not produce required output: observations"


def test_execute_checked_script_rejects_invalid_observation_shape() -> None:
    session = _checked_session(
        "trial_results = []\n"
        "observations = {'plain': ['yes']}\n"
        "statistics = {}"
    )

    result = execute_checked_script(
        session,
        _runtime_with_fake_runner(),
        timeout_seconds=_TEST_TIMEOUT_SECONDS,
    )

    assert result.success is False
    assert result.error == "observation plain[0] must be bool, int, or float"


def test_execute_checked_script_captures_runtime_errors() -> None:
    session = _checked_session(
        "trial_results = []\n"
        "observations = {'plain': [True]}\n"
        "statistics = 1 / 0"
    )

    result = execute_checked_script(
        session,
        _runtime_with_fake_runner(),
        timeout_seconds=_TEST_TIMEOUT_SECONDS,
    )

    assert result.success is False
    assert result.error == "division by zero"
    assert session.status.execution_feedback_count == 1


def test_execute_checked_script_fails_when_evaluator_receives_failed_runner_result() -> None:
    session = _checked_session(
        "trial_results = []\n"
        "observations = {'plain': []}\n"
        "result = run_math_model(\n"
        "    ArithmeticOperation(a=2, b=3, operation='add'),\n"
        "    ProblemPresentation(wording='plain', answer_format='integer_only'),\n"
        "    'fake-model',\n"
        "    provider='ollama',\n"
        "    timeout_seconds=1.0,\n"
        ")\n"
        "trial_results.append(result)\n"
        "observations['plain'].append(evaluate_exact_answer(result))\n"
        "statistics = boolean_rate_by_condition(observations)"
    )

    result = execute_checked_script(
        session,
        _runtime_with_failing_runner(),
        timeout_seconds=_TEST_TIMEOUT_SECONDS,
    )

    assert result.success is False
    assert result.error == (
        "cannot evaluate failed MathModelResult: provider unavailable"
    )
    assert session.status.execution_feedback_count == 1


def test_execute_checked_script_times_out_long_running_script() -> None:
    session = _checked_session(
        "for _ in range(10 ** 12):\n"
        "    pass\n"
        "trial_results = []\n"
        "observations = {}\n"
        "statistics = {}"
    )

    result = execute_checked_script(
        session,
        _runtime_with_fake_runner(),
        timeout_seconds=0.2,
    )

    assert result.success is False
    assert result.error == "script execution timed out after 0.2 seconds"
    assert session.status.execution_feedback_count == 1


def test_execute_checked_script_exposes_declared_local_evaluator_helpers() -> None:
    session = _checked_session(
        "trial_results = []\n"
        "normalized = str(5).strip()\n"
        "observations = {'plain': [normalized == '5']}\n"
        "has_output = len(normalized) > 0\n"
        "statistics = boolean_rate_by_condition(observations)",
        local=True,
    )

    result = execute_checked_script(
        session,
        _runtime_with_fake_runner(),
        timeout_seconds=_TEST_TIMEOUT_SECONDS,
    )

    assert result.success is True
    assert result.observations == {"plain": [True]}
    assert result.statistics == {"plain": 1.0}

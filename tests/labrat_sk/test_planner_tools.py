from __future__ import annotations

from collections.abc import Callable

from labrat_sk.domain import load_toy_math_domain_runtime
from labrat_sk.models import (
    ConditionDefinition,
    DomainRuntime,
    ExecutionResult,
    LabratSessionState,
    ScriptLocalEvaluatorHelper,
)
from labrat_sk.planner import (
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
    expected = operation.a + operation.b
    return MathModelResult(
        operation=operation,
        presentation=presentation,
        model=model,
        prompt="prompt",
        raw_output=str(expected),
        success=True,
        error=None,
        metadata={"provider": provider},
    )


def _runtime_with_fake_runner() -> DomainRuntime:
    runtime = load_toy_math_domain_runtime()
    functions: dict[str, Callable[..., object]] = dict(runtime.function_registry)
    functions["run_math_model"] = _fake_runner
    return runtime.model_copy(update={"function_registry": functions})


def _session() -> LabratSessionState:
    return LabratSessionState(session_id="test-session")


def _valid_design_args() -> ResolveExperimentDesignArgs:
    return ResolveExperimentDesignArgs(
        hypothesis="Word problems reduce exact answer rate.",
        selected_runner_name="run_math_model",
        selected_evaluator_name="evaluate_exact_answer",
        selected_independent_variable_name="presentation.wording",
        selected_control_variable_names=[
            "operation.a",
            "operation.b",
            "operation.operation",
            "presentation.answer_format",
            "presentation.include_distractor",
            "model",
            "provider",
            "timeout_seconds",
        ],
        control_values={
            "operation.a": 2,
            "operation.b": 3,
            "operation.operation": "add",
            "presentation.answer_format": "integer_only",
            "presentation.include_distractor": False,
            "model": "fake-model",
            "provider": "ollama",
            "timeout_seconds": 1.0,
        },
        conditions=[
            ConditionDefinition(
                condition_id="plain",
                label="Plain wording",
                values={"presentation.wording": "plain"},
            ),
            ConditionDefinition(
                condition_id="word_problem",
                label="Word problem wording",
                values={"presentation.wording": "word_problem"},
            ),
        ],
        selected_statistic_function_name="boolean_rate_by_condition",
        replicates_per_condition=3,
        rationale="Hold arithmetic fixed and vary wording.",
    )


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


def test_read_domain_stores_manifest_and_sets_phase() -> None:
    session = _session()
    runtime = load_toy_math_domain_runtime()

    result = read_domain(session, runtime, ReadDomainArgs(reason="start"))
    second = read_domain(session, runtime, ReadDomainArgs(reason="reload"))

    assert result["success"] is True
    assert second["success"] is True
    assert session.status.phase == "domain_loaded"
    assert session.domain_manifest is runtime.domain_manifest
    assert result["domain"]["domain_id"] == "toy_math_domain"


def test_resolve_experiment_design_stores_valid_design() -> None:
    session = _session()
    runtime = load_toy_math_domain_runtime()
    read_domain(session, runtime, ReadDomainArgs())

    result = resolve_experiment_design(session, runtime, _valid_design_args())

    assert result["success"] is True
    assert session.status.phase == "design_ready"
    assert session.experiment_design is not None
    assert session.experiment_design.selected_runner_name == "run_math_model"


def test_resolve_experiment_design_accepts_annotated_runner_parameter_as_independent_variable() -> None:
    session = _session()
    runtime = load_toy_math_domain_runtime()
    read_domain(session, runtime, ReadDomainArgs())
    data = _valid_design_args().model_dump(mode="python")
    data.update(
        {
            "hypothesis": "Model choice changes exact answer rate.",
            "selected_independent_variable_name": "model",
            "selected_control_variable_names": [
                name
                for name in data["selected_control_variable_names"]
                if name != "model"
            ],
            "control_values": {
                key: value
                for key, value in data["control_values"].items()
                if key != "model"
            },
            "conditions": [
                {
                    "condition_id": "small_model",
                    "label": "Small model",
                    "values": {"model": "llama3.2:3b"},
                },
                {
                    "condition_id": "large_model",
                    "label": "Large model",
                    "values": {"model": "llama3.1:8b"},
                },
            ],
        }
    )

    result = resolve_experiment_design(
        session,
        runtime,
        ResolveExperimentDesignArgs.model_validate(data),
    )

    assert result["success"] is True
    assert session.experiment_design is not None
    assert session.experiment_design.selected_independent_variable_name == "model"


def test_resolve_experiment_design_rejects_unannotated_runner_parameter_as_control() -> None:
    session = _session()
    runtime = load_toy_math_domain_runtime()
    read_domain(session, runtime, ReadDomainArgs())
    data = _valid_design_args().model_dump(mode="python")
    data["selected_control_variable_names"].append("operation")

    result = resolve_experiment_design(
        session,
        runtime,
        ResolveExperimentDesignArgs.model_validate(data),
    )

    assert result["success"] is False
    assert "unknown control variable: operation" in result["issues"]


def test_resolve_experiment_design_accepts_script_local_evaluator() -> None:
    session = _session()
    runtime = load_toy_math_domain_runtime()
    read_domain(session, runtime, ReadDomainArgs())
    data = _valid_design_args().model_dump(mode="python")
    data.update(
        {
            "selected_evaluator_name": "",
            "script_local_evaluator_rationale": (
                "The script compares normalized raw model output to the expected answer."
            ),
            "script_local_evaluator_helpers": [
                {
                    "name": "str",
                    "rationale": "Convert raw output before text comparison.",
                },
                {
                    "name": "strip",
                    "rationale": "Ignore surrounding whitespace in raw output.",
                },
            ],
        }
    )

    result = resolve_experiment_design(
        session,
        runtime,
        ResolveExperimentDesignArgs.model_validate(data),
    )

    assert result["success"] is True
    assert session.experiment_design is not None
    assert session.experiment_design.selected_evaluator_name == ""
    assert session.experiment_design.script_local_evaluator_helpers == [
        ScriptLocalEvaluatorHelper(
            name="str",
            rationale="Convert raw output before text comparison.",
        ),
        ScriptLocalEvaluatorHelper(
            name="strip",
            rationale="Ignore surrounding whitespace in raw output.",
        ),
    ]


def test_resolve_experiment_design_rejects_invalid_names_and_conditions() -> None:
    session = _session()
    runtime = load_toy_math_domain_runtime()
    read_domain(session, runtime, ReadDomainArgs())
    data = _valid_design_args().model_dump(mode="python")
    data.update(
        {
            "selected_runner_name": "missing_runner",
            "selected_independent_variable_name": "missing.variable",
            "conditions": [
                {
                    "condition_id": "only",
                    "label": "Only one",
                    "values": {"presentation.wording": "plain"},
                }
            ],
            "selected_statistic_function_name": "missing_statistic",
            "replicates_per_condition": 0,
        }
    )
    args = ResolveExperimentDesignArgs.model_validate(data)

    result = resolve_experiment_design(session, runtime, args)

    assert result["success"] is False
    assert session.experiment_design is None
    assert "unknown runner: missing_runner" in result["issues"]
    assert "unknown variable: missing.variable" in result["issues"]
    assert "at least two conditions are required" in result["issues"]
    assert "unknown statistic function: missing_statistic" in result["issues"]
    assert "replicates_per_condition must be positive" in result["issues"]


def test_resolve_experiment_design_rejects_invalid_script_local_evaluator_metadata() -> None:
    session = _session()
    runtime = load_toy_math_domain_runtime()
    read_domain(session, runtime, ReadDomainArgs())
    data = _valid_design_args().model_dump(mode="python")
    data.update(
        {
            "selected_evaluator_name": "",
            "script_local_evaluator_rationale": "",
            "script_local_evaluator_helpers": [
                {
                    "name": "replace",
                    "rationale": "Normalize punctuation.",
                },
                {
                    "name": "str",
                    "rationale": "",
                },
            ],
        }
    )

    result = resolve_experiment_design(
        session,
        runtime,
        ResolveExperimentDesignArgs.model_validate(data),
    )

    assert result["success"] is False
    assert "script_local_evaluator_rationale is required" in result["issues"]
    assert "unknown script-local evaluator helper: replace" in result["issues"]
    assert (
        "script-local evaluator helper rationale is required: str"
        in result["issues"]
    )


def test_run_probe_runner_constructs_domain_models_and_stores_result() -> None:
    session = _session()
    runtime = _runtime_with_fake_runner()

    result = run_probe_runner(
        session,
        runtime,
        RunProbeRunnerArgs(
            runner_name="run_math_model",
            inputs=_runner_inputs(),
            rationale="baseline",
        ),
    )

    assert result.success is True
    assert isinstance(result.output, dict)
    assert result.output["raw_output"] == "5"
    assert session.latest_runner_probe == result
    assert session.status.probe_call_count == 1


def test_run_probe_runner_rejects_unknown_runner_and_missing_inputs() -> None:
    session = _session()
    runtime = _runtime_with_fake_runner()

    unknown = run_probe_runner(
        session,
        runtime,
        RunProbeRunnerArgs(runner_name="missing", inputs=_runner_inputs()),
    )
    missing_inputs = dict(_runner_inputs())
    del missing_inputs["model"]
    missing = run_probe_runner(
        session,
        runtime,
        RunProbeRunnerArgs(
            runner_name="run_math_model",
            inputs=missing_inputs,
        ),
    )

    assert unknown.success is False
    assert unknown.error == "unknown runner: missing"
    assert missing.success is False
    assert missing.error == "missing input: model"


def test_run_probe_evaluator_uses_latest_runner_probe_and_adapts_scalar() -> None:
    session = _session()
    runtime = _runtime_with_fake_runner()
    run_probe_runner(
        session,
        runtime,
        RunProbeRunnerArgs(runner_name="run_math_model", inputs=_runner_inputs()),
    )

    result = run_probe_evaluator(
        session,
        runtime,
        RunProbeEvaluatorArgs(evaluator_name="evaluate_exact_answer"),
    )

    assert result.success is True
    assert result.output is True
    assert result.adapted_observation is True
    assert session.latest_evaluator_probe == result
    assert session.status.probe_call_count == 2


def test_run_probe_evaluator_adapts_first_observation_value() -> None:
    session = _session()
    runtime = _runtime_with_fake_runner()
    runner = run_probe_runner(
        session,
        runtime,
        RunProbeRunnerArgs(runner_name="run_math_model", inputs=_runner_inputs()),
    )

    result = run_probe_evaluator(
        session,
        runtime,
        RunProbeEvaluatorArgs(
            evaluator_name="evaluate_format_compliance",
            runner_output=runner.output,
            use_latest_runner_probe=False,
        ),
    )

    assert result.success is True
    assert isinstance(result.output, list)
    assert isinstance(result.output[0], dict)
    assert result.output[0]["metric_name"] == "format_compliance"
    assert result.adapted_observation is True


def test_run_probe_evaluator_rejects_missing_usable_runner_output() -> None:
    session = _session()
    runtime = _runtime_with_fake_runner()

    result = run_probe_evaluator(
        session,
        runtime,
        RunProbeEvaluatorArgs(evaluator_name="evaluate_exact_answer"),
    )

    assert result.success is False
    assert result.error == "no runner output available"


def test_save_script_overwrites_script_and_runs_checker() -> None:
    session = _session()
    runtime = _runtime_with_fake_runner()

    failed = save_script(
        session,
        runtime,
        SaveScriptArgs(script="import os", rationale="unsafe"),
    )
    passed = save_script(
        session,
        runtime,
        SaveScriptArgs(
            script="trial_results = []\nobservations = {}\nstatistics = {}",
            rationale="safe",
        ),
    )

    assert failed["success"] is False
    assert failed["check"]["issues"][0]["code"] == "import_not_allowed"
    assert passed["success"] is True
    assert session.current_script is not None
    assert session.current_script.rationale == "safe"
    assert session.latest_script_check is not None
    assert session.latest_script_check.passed is True
    assert session.status.phase == "script_ready"
    assert session.status.script_save_attempts == 2


def test_save_script_clears_previous_execution_result() -> None:
    session = _session()
    runtime = _runtime_with_fake_runner()
    session.latest_execution_result = ExecutionResult(
        success=True,
        trial_results=[],
        observations={"plain": [True]},
        statistics={"plain": 1.0},
    )

    result = save_script(
        session,
        runtime,
        SaveScriptArgs(script="trial_results = []\nobservations = {}\nstatistics = {}"),
    )

    assert result["success"] is True
    assert session.latest_execution_result is None


def test_save_script_allows_declared_script_local_evaluator_helpers() -> None:
    session = _session()
    runtime = _runtime_with_fake_runner()
    design = _valid_design_args().model_copy(
        update={
            "selected_evaluator_name": "",
            "script_local_evaluator_rationale": (
                "The script normalizes raw output before comparing it."
            ),
            "script_local_evaluator_helpers": [
                ScriptLocalEvaluatorHelper(
                    name="str",
                    rationale="Convert raw output before normalization.",
                ),
                ScriptLocalEvaluatorHelper(
                    name="strip",
                    rationale="Remove surrounding whitespace before comparison.",
                ),
                ScriptLocalEvaluatorHelper(
                    name="len",
                    rationale="Check that a normalized output was produced.",
                ),
            ],
        }
    )
    session.experiment_design = design

    result = save_script(
        session,
        runtime,
        SaveScriptArgs(
            script=(
                "trial_results = []\n"
                "observations = {}\n"
                "statistics = {}\n"
                "normalized_output = str(5).strip()\n"
                "observation_value = normalized_output == '5'\n"
                "has_output = len(normalized_output) > 0"
            )
        ),
    )

    assert result["success"] is True
    assert session.latest_script_check is not None
    assert session.latest_script_check.passed is True


def test_save_script_rejects_undeclared_script_local_evaluator_helpers() -> None:
    session = _session()
    runtime = _runtime_with_fake_runner()
    design = _valid_design_args().model_copy(
        update={
            "selected_evaluator_name": "",
            "script_local_evaluator_rationale": (
                "The script compares raw output directly."
            ),
            "script_local_evaluator_helpers": [],
        }
    )
    session.experiment_design = design

    result = save_script(
        session,
        runtime,
        SaveScriptArgs(
            script=(
                "trial_results = []\n"
                "observations = {}\n"
                "statistics = {}\n"
                "observation_value = len(trial_results) == 0"
            )
        ),
    )

    assert result["success"] is False
    assert result["check"]["issues"][0]["code"] == "undeclared_evaluator_helper"
    assert result["check"]["issues"][0]["message"] == (
        "Script-local evaluator helper is not declared: len"
    )


def test_save_script_rejects_empty_script_without_overwrite() -> None:
    session = _session()
    runtime = _runtime_with_fake_runner()

    result = save_script(session, runtime, SaveScriptArgs(script=""))

    assert result["success"] is False
    assert result["issues"] == ["script must be non-empty"]
    assert session.current_script is None

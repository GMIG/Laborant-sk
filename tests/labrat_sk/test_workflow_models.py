from __future__ import annotations

import pytest
from pydantic import ValidationError

from labrat_sk.models import (
    CheckerIssue,
    ConditionDefinition,
    ExperimentDesign,
    ExecutionResult,
    LabratChatMessage,
    LabratSessionState,
    LabratWorkflowStatus,
    ProbeEvaluatorResult,
    ProbeRunnerResult,
    ReportResult,
    SavedScript,
    ScriptCheckResult,
    ScriptLocalEvaluatorHelper,
    ToolEvent,
    WorkflowCommand,
)


def _conditions() -> list[ConditionDefinition]:
    return [
        ConditionDefinition(
            condition_id="plain",
            label="Plain wording",
            values={"presentation.wording": "plain"},
            rationale="Baseline wording.",
        ),
        ConditionDefinition(
            condition_id="word_problem",
            label="Word problem wording",
            values={"presentation.wording": "word_problem"},
        ),
    ]


def test_workflow_status_defaults_to_new_with_zero_counters() -> None:
    status = LabratWorkflowStatus()

    assert status.phase == "new"
    assert status.loop_iteration_count == 0
    assert status.script_save_attempts == 0
    assert status.checker_feedback_count == 0
    assert status.execution_feedback_count == 0
    assert status.probe_call_count == 0
    assert status.last_error is None


def test_workflow_status_accepts_only_coarse_phases() -> None:
    assert LabratWorkflowStatus(phase="script_ready").phase == "script_ready"

    with pytest.raises(ValidationError):
        LabratWorkflowStatus.model_validate({"phase": "probe_ready"})


def test_chat_command_and_tool_event_models_store_visible_records() -> None:
    command = WorkflowCommand(kind="chat", content="Does wording matter?")
    load_domain_command = WorkflowCommand(kind="load_domain")
    message = LabratChatMessage(
        role="assistant",
        kind="tool_event",
        content="Probe completed.",
        payload={"result": True},
    )
    event = ToolEvent(
        tool_name="run_probe_runner",
        phase="completed",
        summary="Runner probe completed.",
        payload={"raw_output": "5"},
    )

    assert command.content == "Does wording matter?"
    assert load_domain_command.content == ""
    assert message.payload == {"result": True}
    assert event.phase == "completed"

    report_message = LabratChatMessage(
        role="assistant",
        kind="report",
        content="## Verdict\nInconclusive.",
    )

    assert report_message.kind == "report"


def test_condition_definition_uses_generated_id_and_variable_name_values() -> None:
    condition = ConditionDefinition(
        condition_id="condition_1",
        label="Plain wording",
        values={"presentation.wording": "plain"},
    )

    assert condition.condition_id == "condition_1"
    assert condition.values == {"presentation.wording": "plain"}


def test_experiment_design_stores_single_function_and_variable_names() -> None:
    design = ExperimentDesign(
        hypothesis="Word problems reduce exact-answer rate.",
        selected_runner_name="run_math_model",
        selected_evaluator_name="evaluate_exact_answer",
        selected_independent_variable_name="presentation.wording",
        selected_control_variable_names=[
            "operation.a",
            "operation.b",
            "presentation.answer_format",
        ],
        control_values={
            "operation.a": 2,
            "operation.b": 3,
            "presentation.answer_format": "integer_only",
        },
        conditions=_conditions(),
        selected_statistic_function_name="boolean_rate_by_condition",
        replicates_per_condition=3,
        rationale="Compare prompt wording while holding arithmetic fixed.",
    )

    assert design.selected_runner_name == "run_math_model"
    assert design.selected_evaluator_name == "evaluate_exact_answer"
    assert design.selected_independent_variable_name == "presentation.wording"
    assert [condition.condition_id for condition in design.conditions] == [
        "plain",
        "word_problem",
    ]
    assert design.replicates_per_condition == 3


def test_experiment_design_accepts_script_local_evaluator_metadata() -> None:
    design = ExperimentDesign(
        hypothesis="Raw output can be evaluated locally.",
        selected_runner_name="run_math_model",
        selected_evaluator_name="",
        script_local_evaluator_rationale=(
            "The script compares normalized raw output with the expected answer."
        ),
        script_local_evaluator_helpers=[
            ScriptLocalEvaluatorHelper(
                name="str",
                rationale="Convert raw output to text before normalization.",
            ),
            ScriptLocalEvaluatorHelper(
                name="strip",
                rationale="Remove surrounding whitespace before comparison.",
            ),
        ],
        selected_independent_variable_name="presentation.wording",
        conditions=_conditions(),
        selected_statistic_function_name="boolean_rate_by_condition",
        replicates_per_condition=3,
    )

    assert design.selected_evaluator_name == ""
    assert design.script_local_evaluator_helpers[0].name == "str"
    assert design.script_local_evaluator_helpers[1].rationale.startswith("Remove")


def test_execution_result_records_outputs_and_session_slot() -> None:
    result = ExecutionResult(
        success=True,
        trial_results=[{"condition_id": "plain", "raw_output": "5"}],
        observations={"plain": [True, False], "word_problem": [True]},
        statistics={"plain": 0.5, "word_problem": 1.0},
    )
    session = LabratSessionState(
        session_id="session-1",
        latest_execution_result=result,
    )

    assert result.error is None
    assert session.latest_execution_result is result
    stored_result = session.latest_execution_result
    assert stored_result is not None
    assert stored_result.statistics == {
        "plain": 0.5,
        "word_problem": 1.0,
    }


def test_report_result_records_content_and_session_slot() -> None:
    result = ReportResult(
        success=True,
        content="## Verdict\nSupported, with limitations.",
        input_summary={
            "hypothesis": "Word problems reduce exact-answer rate.",
            "statistics": {"plain": 1.0, "word_problem": 0.5},
        },
    )
    session = LabratSessionState(
        session_id="session-1",
        latest_report=result,
    )

    assert result.error is None
    assert session.latest_report is result
    stored_report = session.latest_report
    assert stored_report is not None
    assert stored_report.content.startswith("## Verdict")
    assert stored_report.input_summary["hypothesis"] == (
        "Word problems reduce exact-answer rate."
    )


def test_probe_results_record_factual_success_without_lifecycle_status() -> None:
    runner_result = ProbeRunnerResult(
        runner_name="run_math_model",
        inputs={"operation": {"a": 2, "b": 3, "operation": "add"}},
        output={"raw_output": "5"},
        success=True,
        rationale="Check baseline runner output.",
    )
    evaluator_result = ProbeEvaluatorResult(
        evaluator_name="evaluate_exact_answer",
        runner_output=runner_result.output,
        output=True,
        adapted_observation=True,
        success=True,
    )

    assert runner_result.error is None
    assert evaluator_result.adapted_observation is True
    assert "status" not in runner_result.model_dump()
    assert "status" not in evaluator_result.model_dump()


def test_script_records_store_checker_result_and_issues() -> None:
    script = SavedScript(script="trial_results = []", rationale="Initial script.")
    issue = CheckerIssue(
        code="unsafe_import",
        message="Imports are not allowed.",
        line=1,
        column=0,
    )
    check = ScriptCheckResult(passed=False, issues=[issue])

    assert script.script == "trial_results = []"
    assert check.passed is False
    assert check.issues == [issue]
    assert ScriptCheckResult(passed=True).issues == []


def test_labrat_session_state_defaults_to_empty_workflow_records() -> None:
    session = LabratSessionState(session_id="session-1")

    assert session.session_id == "session-1"
    assert session.status.phase == "new"
    assert session.chat_messages == []
    assert session.visible_tool_events == []
    assert session.domain_manifest is None
    assert session.experiment_design is None
    assert session.current_script is None
    assert session.latest_script_check is None
    assert session.latest_runner_probe is None
    assert session.latest_evaluator_probe is None
    assert session.latest_execution_result is None
    assert session.latest_report is None

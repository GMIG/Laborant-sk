from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from labrat_sk.analyser import (
    AnalyserPromptInputs,
    build_analyser_input_summary,
    generate_analyser_report,
    render_analyser_prompt,
)
from labrat_sk.models import (
    ConditionDefinition,
    ExecutionResult,
    ExperimentDesign,
    LabratSessionState,
    ReportResult,
    SavedScript,
)
from labrat_sk.settings import LabratSettings


def _session() -> LabratSessionState:
    return LabratSessionState(
        session_id="session-1",
        experiment_design=ExperimentDesign(
            hypothesis="Word problems reduce exact-answer rate.",
            selected_runner_name="run_math_model",
            selected_evaluator_name="evaluate_exact_answer",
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
            replicates_per_condition=2,
        ),
        current_script=SavedScript(script="secret_script_body = True"),
        latest_execution_result=ExecutionResult(
            success=True,
            trial_results=[
                {"condition_id": "plain", "raw_output": "5"},
                {"condition_id": "word_problem", "raw_output": "4"},
            ],
            observations={"plain": [True, True], "word_problem": [False, True]},
            statistics={"plain": 1.0, "word_problem": 0.5},
        ),
    )


def test_build_analyser_input_summary_includes_results_without_script() -> None:
    summary = build_analyser_input_summary(_session())

    assert summary["hypothesis"] == "Word problems reduce exact-answer rate."
    assert summary["selected_runner_name"] == "run_math_model"
    assert summary["selected_evaluator_name"] == "evaluate_exact_answer"
    assert summary["replicates_per_condition"] == 2
    assert summary["trial_results"] == [
        {"condition_id": "plain", "raw_output": "5"},
        {"condition_id": "word_problem", "raw_output": "4"},
    ]
    assert summary["observations"] == {
        "plain": [True, True],
        "word_problem": [False, True],
    }
    assert summary["statistics"] == {"plain": 1.0, "word_problem": 0.5}
    assert "script" not in summary
    assert "secret_script_body" not in str(summary)


def test_render_analyser_prompt_contains_scientific_constraints(tmp_path: Path) -> None:
    prompt_path = tmp_path / "analyser.md"
    prompt_path.write_text(
        "INPUT={{ANALYSER_INPUT_JSON}}\n"
        "RULES={{REPORT_CONSTRAINTS}}\n",
        encoding="utf-8",
    )

    prompt = render_analyser_prompt(
        AnalyserPromptInputs(
            analyser_input_json='{"hypothesis":"H","statistics":{"a":1}}',
            report_constraints="Do not compute new statistics. Do not say proven.",
        ),
        prompt_path=prompt_path,
    )

    assert '"hypothesis":"H"' in prompt
    assert '"statistics":{"a":1}' in prompt
    assert "Do not compute new statistics" in prompt
    assert "Do not say proven" in prompt


def test_default_analyser_prompt_forbids_recomputation_and_proven_language() -> None:
    prompt = render_analyser_prompt(
        AnalyserPromptInputs(
            analyser_input_json='{"trial_results":[],"statistics":{"plain":1.0}}',
            report_constraints=(
                "Use trial_results only as raw audit context. "
                "Do not compute new statistics from it."
            ),
        )
    )

    assert "Use trial_results only as raw audit context" in prompt
    assert "Do not compute new statistics" in prompt
    assert "must not say the hypothesis is proven" in prompt
    assert "## Verdict" in prompt


class FakeChat:
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[HumanMessage] = []
        self.configs: list[Any] = []

    def invoke(self, messages: list[HumanMessage], config: Any = None) -> AIMessage:
        self.messages = messages
        self.configs.append(config)
        return AIMessage(content=self.response)


class FailingChat:
    def invoke(self, messages: list[HumanMessage], config: Any = None) -> AIMessage:
        del messages, config
        raise RuntimeError("analyser unavailable")


def test_generate_analyser_report_returns_markdown_with_fake_chat(
    tmp_path: Path,
) -> None:
    chat = FakeChat("## Verdict\nSupported\n\n## What Was Tested\nA compact test.")

    result = generate_analyser_report(
        _session(),
        labrat_settings=LabratSettings(project_root=tmp_path),
        chat_model=chat,
    )

    assert isinstance(result, ReportResult)
    assert result.success is True
    assert result.content.startswith("## Verdict")
    assert result.input_summary["statistics"] == {
        "plain": 1.0,
        "word_problem": 0.5,
    }
    assert "secret_script_body" not in chat.messages[0].content


def test_generate_analyser_report_returns_failure_on_llm_error(
    tmp_path: Path,
) -> None:
    result = generate_analyser_report(
        _session(),
        labrat_settings=LabratSettings(project_root=tmp_path),
        chat_model=FailingChat(),
    )

    assert result.success is False
    assert result.content == ""
    assert result.error == "analyser unavailable"

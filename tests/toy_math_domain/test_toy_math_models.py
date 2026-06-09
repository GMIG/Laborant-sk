from __future__ import annotations

from toy_math_domain import (
    ArithmeticOperation,
    MathModelResult,
    Observation,
    ProblemPresentation,
)


def test_problem_presentation_defaults_to_no_distractor() -> None:
    presentation = ProblemPresentation(
        wording="plain",
        answer_format="integer_only",
    )

    assert presentation.include_distractor is False


def test_math_model_result_defaults_metadata_to_empty_dict() -> None:
    operation = ArithmeticOperation(a=2, b=3, operation="add")
    presentation = ProblemPresentation(
        wording="plain",
        answer_format="integer_only",
    )

    result = MathModelResult(
        operation=operation,
        presentation=presentation,
        model="fake-model",
        prompt="prompt",
        raw_output="5",
        success=True,
        error=None,
    )

    assert result.metadata == {}


def test_observation_accepts_boolean_metric_values() -> None:
    observation = Observation(metric_name="exact_answer", value=True)

    assert observation.metric_name == "exact_answer"
    assert observation.value is True
    assert observation.details is None

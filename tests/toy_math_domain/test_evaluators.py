from __future__ import annotations

import pytest

from toy_math_domain import (
    ArithmeticOperation,
    MathModelResult,
    ProblemPresentation,
    evaluate_exact_answer,
    evaluate_format_compliance,
)
from toy_math_domain.models import AnswerFormat, ArithmeticOperationName


def _result(
    *,
    raw_output: str,
    answer_format: AnswerFormat = "integer_only",
    operation: ArithmeticOperationName = "add",
    a: int = 2,
    b: int = 3,
    success: bool = True,
    error: str | None = None,
) -> MathModelResult:
    return MathModelResult(
        operation=ArithmeticOperation(a=a, b=b, operation=operation),
        presentation=ProblemPresentation(
            wording="plain",
            answer_format=answer_format,
        ),
        model="fake-model",
        prompt="prompt",
        raw_output=raw_output,
        success=success,
        error=error,
    )


def test_evaluate_exact_answer_accepts_correct_integer_output() -> None:
    observation = evaluate_exact_answer(_result(raw_output="5"))

    assert observation is True


def test_evaluate_exact_answer_rejects_wrong_integer_output() -> None:
    observation = evaluate_exact_answer(_result(raw_output="6"))

    assert observation is False


def test_evaluate_exact_answer_parses_json_output() -> None:
    observation = evaluate_exact_answer(
        _result(
            raw_output='{"answer": 15}',
            answer_format="json",
            operation="multiply",
            a=3,
            b=5,
        )
    )

    assert observation is True


def test_evaluate_exact_answer_handles_unparseable_output() -> None:
    observation = evaluate_exact_answer(_result(raw_output="five"))

    assert observation is False


def test_integer_only_format_requires_only_an_integer() -> None:
    valid = evaluate_format_compliance(
        _result(raw_output="  -7  ", operation="subtract", a=2, b=9)
    )
    invalid = evaluate_format_compliance(
        _result(raw_output="answer: -7", operation="subtract", a=2, b=9)
    )

    assert valid is True
    assert invalid is False


def test_json_format_requires_valid_json_with_integer_answer_only() -> None:
    valid = evaluate_format_compliance(
        _result(raw_output='{"answer": 5}', answer_format="json")
    )
    extra = evaluate_format_compliance(
        _result(raw_output='{"answer": 5, "note": "ok"}', answer_format="json")
    )
    non_integer = evaluate_format_compliance(
        _result(raw_output='{"answer": true}', answer_format="json")
    )

    assert valid is True
    assert extra is False
    assert non_integer is False


def test_evaluate_exact_answer_rejects_failed_math_model_result() -> None:
    result = _result(raw_output="", success=False, error="provider unavailable")

    with pytest.raises(
        ValueError,
        match="cannot evaluate failed MathModelResult: provider unavailable",
    ):
        evaluate_exact_answer(result)


def test_evaluate_format_compliance_rejects_failed_math_model_result() -> None:
    result = _result(raw_output="", success=False, error="provider unavailable")

    with pytest.raises(
        ValueError,
        match="cannot evaluate failed MathModelResult: provider unavailable",
    ):
        evaluate_format_compliance(result)

from __future__ import annotations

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
    observations = evaluate_exact_answer(_result(raw_output="5"))

    assert observations[0].metric_name == "exact_answer"
    assert observations[0].value is True
    assert observations[0].details == "expected=5 produced=5"


def test_evaluate_exact_answer_rejects_wrong_integer_output() -> None:
    observations = evaluate_exact_answer(_result(raw_output="6"))

    assert observations[0].value is False
    assert observations[0].details == "expected=5 produced=6"


def test_evaluate_exact_answer_parses_json_output() -> None:
    observations = evaluate_exact_answer(
        _result(
            raw_output='{"answer": 15}',
            answer_format="json",
            operation="multiply",
            a=3,
            b=5,
        )
    )

    assert observations[0].value is True
    assert observations[0].details == "expected=15 produced=15"


def test_evaluate_exact_answer_handles_unparseable_output() -> None:
    observations = evaluate_exact_answer(_result(raw_output="five"))

    assert observations[0].value is False
    assert observations[0].details == "expected=5 produced=unparseable"


def test_integer_only_format_requires_only_an_integer() -> None:
    valid = evaluate_format_compliance(
        _result(raw_output="  -7  ", operation="subtract", a=2, b=9)
    )
    invalid = evaluate_format_compliance(
        _result(raw_output="answer: -7", operation="subtract", a=2, b=9)
    )

    assert valid[0].value is True
    assert invalid[0].value is False
    assert invalid[0].details == "integer_only output must contain only an integer"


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

    assert valid[0].value is True
    assert extra[0].value is False
    assert extra[0].details == 'json output must contain exactly one field: "answer"'
    assert non_integer[0].value is False
    assert non_integer[0].details == 'json field "answer" must be an integer'


def test_failed_result_is_reported_as_incorrect_and_noncompliant() -> None:
    result = _result(raw_output="", success=False, error="provider unavailable")

    exact = evaluate_exact_answer(result)
    format_observations = evaluate_format_compliance(result)

    assert exact[0].value is False
    assert exact[0].details == (
        "expected=5 produced=unparseable; error=provider unavailable"
    )
    assert format_observations[0].value is False

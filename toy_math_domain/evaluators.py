from __future__ import annotations

import json
import re
from typing import Any

from toy_math_domain.models import MathModelResult, Observation


_INTEGER_RE = re.compile(r"^[+-]?\d+$")


def _expected_answer(result: MathModelResult) -> int:
    operation = result.operation
    if operation.operation == "add":
        return operation.a + operation.b
    if operation.operation == "subtract":
        return operation.a - operation.b
    return operation.a * operation.b


def _parse_integer_only(raw_output: str) -> tuple[int | None, str | None]:
    text = raw_output.strip()
    if not _INTEGER_RE.fullmatch(text):
        return None, "integer_only output must contain only an integer"
    return int(text), None


def _parse_json(raw_output: str) -> tuple[int | None, str | None]:
    try:
        payload: Any = json.loads(raw_output)
    except json.JSONDecodeError:
        return None, "json output must be valid JSON"

    if not isinstance(payload, dict):
        return None, "json output must be an object"
    if set(payload) != {"answer"}:
        return None, 'json output must contain exactly one field: "answer"'

    answer = payload["answer"]
    if isinstance(answer, bool) or not isinstance(answer, int):
        return None, 'json field "answer" must be an integer'
    return answer, None


def _parse_answer(result: MathModelResult) -> tuple[int | None, str | None]:
    if result.presentation.answer_format == "integer_only":
        return _parse_integer_only(result.raw_output)
    return _parse_json(result.raw_output)


def evaluate_exact_answer(result: MathModelResult) -> list[Observation]:
    expected = _expected_answer(result)
    produced, error = _parse_answer(result)
    is_correct = produced == expected
    produced_text = str(produced) if produced is not None else "unparseable"
    details = f"expected={expected} produced={produced_text}"
    if error is not None and result.error is not None:
        details = f"{details}; error={result.error}"

    return [
        Observation(
            metric_name="exact_answer",
            value=is_correct,
            details=details,
        )
    ]


def evaluate_format_compliance(result: MathModelResult) -> list[Observation]:
    _produced, error = _parse_answer(result)
    return [
        Observation(
            metric_name="format_compliance",
            value=error is None,
            details=error,
        )
    ]

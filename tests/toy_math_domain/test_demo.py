from __future__ import annotations

import json

from toy_math_domain import ArithmeticOperation, MathModelResult, ProblemPresentation
from toy_math_domain import demo as demo_module


def _answer(operation: ArithmeticOperation) -> int:
    if operation.operation == "add":
        return operation.a + operation.b
    if operation.operation == "subtract":
        return operation.a - operation.b
    return operation.a * operation.b


def _fake_result(
    operation: ArithmeticOperation,
    presentation: ProblemPresentation,
    model: str,
    provider: str,
) -> MathModelResult:
    answer = _answer(operation)
    raw_output = (
        json.dumps({"answer": answer})
        if presentation.answer_format == "json"
        else str(answer)
    )
    return MathModelResult(
        operation=operation,
        presentation=presentation,
        model=model,
        prompt="prompt",
        raw_output=raw_output,
        success=True,
        error=None,
        metadata={"provider": provider},
    )


def test_run_demo_accepts_custom_problem_presentation(monkeypatch) -> None:
    captured: list[ProblemPresentation] = []

    def fake_run_math_model(
        operation: ArithmeticOperation,
        presentation: ProblemPresentation,
        model: str = "llama3.2:3b",
        *,
        provider: str = "ollama",
        timeout_seconds: float = 30.0,
    ) -> MathModelResult:
        del timeout_seconds
        captured.append(presentation)
        return _fake_result(operation, presentation, model, provider)

    monkeypatch.setattr(demo_module, "run_math_model", fake_run_math_model)
    presentation = ProblemPresentation(
        wording="word_problem",
        answer_format="json",
        include_distractor=True,
    )

    rows = demo_module.run_demo(
        provider="openrouter",
        model="openai/test-model",
        presentation=presentation,
    )

    assert len(rows) == 3
    assert captured == [presentation, presentation, presentation]
    assert all(result.presentation == presentation for result, _observations in rows)
    assert all(result.metadata["provider"] == "openrouter" for result, _ in rows)
    assert all(
        observation.value is True
        for _result, observations in rows
        for observation in observations
    )


def test_main_builds_problem_presentation_from_cli(monkeypatch, capsys) -> None:
    captured: list[tuple[ProblemPresentation, str, str, float]] = []

    def fake_run_math_model(
        operation: ArithmeticOperation,
        presentation: ProblemPresentation,
        model: str = "llama3.2:3b",
        *,
        provider: str = "ollama",
        timeout_seconds: float = 30.0,
    ) -> MathModelResult:
        captured.append((presentation, model, provider, timeout_seconds))
        return _fake_result(operation, presentation, model, provider)

    monkeypatch.setattr(demo_module, "run_math_model", fake_run_math_model)

    exit_code = demo_module.main(
        [
            "--provider",
            "openrouter",
            "--model",
            "openai/test-model",
            "--timeout-seconds",
            "0.25",
            "--wording",
            "word_problem",
            "--answer-format",
            "json",
            "--include-distractor",
        ]
    )

    assert exit_code == 0
    assert len(captured) == 3
    for presentation, model, provider, timeout_seconds in captured:
        assert presentation == ProblemPresentation(
            wording="word_problem",
            answer_format="json",
            include_distractor=True,
        )
        assert model == "openai/test-model"
        assert provider == "openrouter"
        assert timeout_seconds == 0.25

    output = capsys.readouterr().out
    assert "operation" in output
    assert "True" in output

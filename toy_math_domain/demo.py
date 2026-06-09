from __future__ import annotations

import argparse
from collections.abc import Sequence

from toy_math_domain.evaluators import (
    evaluate_exact_answer,
    evaluate_format_compliance,
)
from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    Observation,
    ProblemPresentation,
)
from toy_math_domain.runner import run_math_model


def _example_operations() -> list[ArithmeticOperation]:
    return [
        ArithmeticOperation(a=2, b=3, operation="add"),
        ArithmeticOperation(a=9, b=4, operation="subtract"),
        ArithmeticOperation(a=6, b=7, operation="multiply"),
    ]


def _metric_value(observations: list[Observation], metric_name: str) -> str:
    for observation in observations:
        if observation.metric_name == metric_name:
            return str(observation.value)
    return "missing"


def _operation_label(operation: ArithmeticOperation) -> str:
    return f"{operation.a} {operation.operation} {operation.b}"


def _format_row(result: MathModelResult, observations: list[Observation]) -> str:
    exact = _metric_value(observations, "exact_answer")
    format_ok = _metric_value(observations, "format_compliance")
    error = result.error or ""
    return (
        f"{_operation_label(result.operation):<16} "
        f"{result.raw_output[:18]:<18} "
        f"{exact:<7} "
        f"{format_ok:<9} "
        f"{str(result.success):<7} "
        f"{error[:40]}"
    )


def run_demo(
    *,
    provider: ModelProvider = "ollama",
    model: str = "llama3.2:3b",
    timeout_seconds: float = 5.0,
) -> list[tuple[MathModelResult, list[Observation]]]:
    presentation = ProblemPresentation(
        wording="plain",
        answer_format="integer_only",
    )
    rows: list[tuple[MathModelResult, list[Observation]]] = []
    for operation in _example_operations():
        result = run_math_model(
            operation,
            presentation,
            model=model,
            provider=provider,
            timeout_seconds=timeout_seconds,
        )
        observations = [
            *evaluate_exact_answer(result),
            *evaluate_format_compliance(result),
        ]
        rows.append((result, observations))
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the toy math LLM demo.")
    parser.add_argument(
        "--provider", choices=["ollama", "openrouter"], default="ollama"
    )
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    args = parser.parse_args(argv)

    rows = run_demo(
        provider=args.provider,
        model=args.model,
        timeout_seconds=args.timeout_seconds,
    )
    print("operation        raw_output         exact   format    success error")
    print("--------------------------------------------------------------------------")
    for result, observations in rows:
        print(_format_row(result, observations))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

from toy_math_domain import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    ProblemPresentation,
)
from toy_math_domain.graph import build_math_graph


def test_math_graph_runs_full_flow(monkeypatch) -> None:
    def fake_run_math_model(
        operation: ArithmeticOperation,
        presentation: ProblemPresentation,
        model: str = "llama3.2:3b",
        *,
        provider: ModelProvider = "ollama",
        timeout_seconds: float = 30.0,
    ) -> MathModelResult:
        assert provider == "openrouter"
        assert model == "openai/test-model"
        assert timeout_seconds == 30.0
        return MathModelResult(
            operation=operation,
            presentation=presentation,
            model=model,
            prompt="prompt",
            raw_output="5",
            success=True,
            error=None,
            metadata={"provider": provider},
        )

    monkeypatch.setattr("toy_math_domain.graph.run_math_model", fake_run_math_model)

    graph = build_math_graph()
    output = graph.invoke(
        {
            "operation": ArithmeticOperation(a=2, b=3, operation="add"),
            "presentation": ProblemPresentation(
                wording="plain",
                answer_format="integer_only",
            ),
            "model": "openai/test-model",
            "provider": "openrouter",
        }
    )

    assert output["result"].raw_output == "5"
    assert output["exact_observation"] is True
    assert [observation.metric_name for observation in output["observations"]] == [
        "exact_answer",
        "format_compliance",
    ]
    assert [observation.value for observation in output["observations"]] == [True, True]

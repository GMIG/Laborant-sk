from __future__ import annotations

from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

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


class MathGraphState(TypedDict):
    operation: NotRequired[ArithmeticOperation]
    presentation: NotRequired[ProblemPresentation]
    model: NotRequired[str]
    provider: NotRequired[ModelProvider]
    result: NotRequired[MathModelResult]
    exact_observation: NotRequired[bool]
    format_observation: NotRequired[bool]
    observations: NotRequired[list[Observation]]


def _require_task(
    state: MathGraphState,
) -> tuple[ArithmeticOperation, ProblemPresentation, str, ModelProvider]:
    operation = state.get("operation")
    presentation = state.get("presentation")
    model = state.get("model")
    provider = state.get("provider")
    if operation is None or presentation is None or model is None or provider is None:
        raise RuntimeError("math graph task state is incomplete")
    return operation, presentation, model, provider


def _require_result(state: MathGraphState) -> MathModelResult:
    result = state.get("result")
    if result is None:
        raise RuntimeError("math graph result is unavailable")
    return result


def prepare_task(state: MathGraphState) -> MathGraphState:
    return {
        "operation": state.get(
            "operation",
            ArithmeticOperation(a=2, b=3, operation="add"),
        ),
        "presentation": state.get(
            "presentation",
            ProblemPresentation(wording="plain", answer_format="integer_only"),
        ),
        "model": state.get("model", "llama3.2:3b"),
        "provider": state.get("provider", "ollama"),
    }


def run_model(state: MathGraphState) -> MathGraphState:
    operation, presentation, model, provider = _require_task(state)
    result = run_math_model(
        operation,
        presentation,
        model=model,
        provider=provider,
    )
    return {"result": result}


def evaluate_exact_answer_node(state: MathGraphState) -> MathGraphState:
    return {"exact_observation": evaluate_exact_answer(_require_result(state))}


def evaluate_format_compliance_node(state: MathGraphState) -> MathGraphState:
    return {"format_observation": evaluate_format_compliance(_require_result(state))}


def collect_results(state: MathGraphState) -> MathGraphState:
    observations: list[Observation] = []
    if "exact_observation" in state:
        observations.append(
            Observation(
                metric_name="exact_answer",
                value=state["exact_observation"],
            )
        )
    if "format_observation" in state:
        observations.append(
            Observation(
                metric_name="format_compliance",
                value=state["format_observation"],
            )
        )
    return {
        "observations": observations,
    }


def build_math_graph():
    graph = StateGraph(MathGraphState)
    graph.add_node("prepare_task", prepare_task)
    graph.add_node("run_model", run_model)
    graph.add_node("evaluate_exact_answer", evaluate_exact_answer_node)
    graph.add_node("evaluate_format_compliance", evaluate_format_compliance_node)
    graph.add_node("collect_results", collect_results)

    graph.add_edge(START, "prepare_task")
    graph.add_edge("prepare_task", "run_model")
    graph.add_edge("run_model", "evaluate_exact_answer")
    graph.add_edge("evaluate_exact_answer", "evaluate_format_compliance")
    graph.add_edge("evaluate_format_compliance", "collect_results")
    graph.add_edge("collect_results", END)
    return graph.compile()


math_graph = build_math_graph()

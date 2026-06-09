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
    exact_observations: NotRequired[list[Observation]]
    format_observations: NotRequired[list[Observation]]
    observations: NotRequired[list[Observation]]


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
    result = run_math_model(
        state["operation"],
        state["presentation"],
        model=state["model"],
        provider=state["provider"],
    )
    return {"result": result}


def evaluate_exact_answer_node(state: MathGraphState) -> MathGraphState:
    return {"exact_observations": evaluate_exact_answer(state["result"])}


def evaluate_format_compliance_node(state: MathGraphState) -> MathGraphState:
    return {"format_observations": evaluate_format_compliance(state["result"])}


def collect_results(state: MathGraphState) -> MathGraphState:
    return {
        "observations": [
            *state.get("exact_observations", []),
            *state.get("format_observations", []),
        ]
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

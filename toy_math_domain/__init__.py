"""Toy arithmetic domain for testing LLMs on simple arithmetic.

ArithmeticOperation defines the task. ProblemPresentation defines how the task
is shown to the model. run_math_model executes the model call. The evaluators
measure correctness and output-format compliance separately.
"""

from toy_math_domain.evaluators import (
    evaluate_exact_answer,
    evaluate_format_compliance,
)
from toy_math_domain.graph import build_math_graph, math_graph
from toy_math_domain.models import (
    ArithmeticOperation,
    MathModelResult,
    ModelProvider,
    Observation,
    ProblemPresentation,
)
from toy_math_domain.prompts import build_math_prompt
from toy_math_domain.runner import run_math_model

__all__ = [
    "ArithmeticOperation",
    "MathModelResult",
    "ModelProvider",
    "Observation",
    "ProblemPresentation",
    "build_math_graph",
    "build_math_prompt",
    "evaluate_exact_answer",
    "evaluate_format_compliance",
    "math_graph",
    "run_math_model",
]

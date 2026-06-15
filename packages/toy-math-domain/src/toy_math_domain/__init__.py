"""Toy arithmetic domain for testing LLMs on simple arithmetic.

ArithmeticOperation defines the task. ProblemPresentation defines how the task
is shown to the model. run_math_model executes the model call. The evaluators
measure correctness and output-format compliance separately.
"""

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
from toy_math_domain.prompts import build_math_prompt
from toy_math_domain.runner import run_math_model

LABRAT_MODELS = {
    "ArithmeticOperation": ArithmeticOperation,
    "ProblemPresentation": ProblemPresentation,
    "MathModelResult": MathModelResult,
}

LABRAT_FUNCTIONS = {
    "run_math_model": run_math_model,
    "evaluate_exact_answer": evaluate_exact_answer,
    "evaluate_format_compliance": evaluate_format_compliance,
}

LABRAT_DOMAIN_DESCRIPTION = (
    "Toy arithmetic domain for testing language models on simple arithmetic. "
    "ArithmeticOperation controls the task, ProblemPresentation controls how "
    "the problem is shown, run_math_model executes the model call, and the "
    "evaluators measure exact-answer accuracy and output-format compliance."
)

__all__ = [
    "ArithmeticOperation",
    "LABRAT_DOMAIN_DESCRIPTION",
    "LABRAT_FUNCTIONS",
    "LABRAT_MODELS",
    "MathModelResult",
    "ModelProvider",
    "Observation",
    "ProblemPresentation",
    "build_math_prompt",
    "evaluate_exact_answer",
    "evaluate_format_compliance",
    "run_math_model",
]

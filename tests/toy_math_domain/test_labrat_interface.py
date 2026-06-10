from __future__ import annotations

from toy_math_domain import (
    LABRAT_DOMAIN_DESCRIPTION,
    LABRAT_FUNCTIONS,
    LABRAT_MODELS,
    ArithmeticOperation,
    MathModelResult,
    ProblemPresentation,
    evaluate_exact_answer,
    evaluate_format_compliance,
    run_math_model,
)


def test_labrat_models_are_explicit_approved_constructors() -> None:
    assert LABRAT_MODELS == {
        "ArithmeticOperation": ArithmeticOperation,
        "ProblemPresentation": ProblemPresentation,
        "MathModelResult": MathModelResult,
    }


def test_labrat_functions_are_explicit_approved_callables() -> None:
    assert LABRAT_FUNCTIONS == {
        "run_math_model": run_math_model,
        "evaluate_exact_answer": evaluate_exact_answer,
        "evaluate_format_compliance": evaluate_format_compliance,
    }


def test_labrat_domain_description_is_human_readable() -> None:
    assert "arithmetic" in LABRAT_DOMAIN_DESCRIPTION.lower()
    assert "presentation" in LABRAT_DOMAIN_DESCRIPTION.lower()
    assert "evaluator" in LABRAT_DOMAIN_DESCRIPTION.lower()

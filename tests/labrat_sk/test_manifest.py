from __future__ import annotations

import pytest

from labrat_sk.manifest import build_raw_manifest
from toy_math_domain import (
    LABRAT_DOMAIN_DESCRIPTION,
    LABRAT_FUNCTIONS,
    LABRAT_MODELS,
)
from toy_math_domain.models import ArithmeticOperation


def test_build_raw_manifest_introspects_models_and_functions() -> None:
    manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        models=LABRAT_MODELS,
        functions=LABRAT_FUNCTIONS,
    )

    assert manifest.domain_id == "toy_math_domain"
    assert manifest.description == LABRAT_DOMAIN_DESCRIPTION
    assert [model.name for model in manifest.models] == [
        "ArithmeticOperation",
        "ProblemPresentation",
        "MathModelResult",
    ]
    assert [function.name for function in manifest.functions] == [
        "run_math_model",
        "evaluate_exact_answer",
        "evaluate_format_compliance",
    ]


def test_build_raw_manifest_captures_pydantic_model_fields() -> None:
    manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        models=LABRAT_MODELS,
        functions=LABRAT_FUNCTIONS,
    )

    operation = next(
        model for model in manifest.models if model.name == "ArithmeticOperation"
    )
    presentation = next(
        model for model in manifest.models if model.name == "ProblemPresentation"
    )

    assert [field.model_dump() for field in operation.fields] == [
        {
            "name": "a",
            "type_name": "int",
            "required": True,
            "default_repr": None,
        },
        {
            "name": "b",
            "type_name": "int",
            "required": True,
            "default_repr": None,
        },
        {
            "name": "operation",
            "type_name": "Literal[add, subtract, multiply]",
            "required": True,
            "default_repr": None,
        },
    ]
    assert presentation.fields[-1].model_dump() == {
        "name": "include_distractor",
        "type_name": "bool",
        "required": False,
        "default_repr": "False",
    }


def test_build_raw_manifest_captures_function_signatures() -> None:
    manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        models=LABRAT_MODELS,
        functions=LABRAT_FUNCTIONS,
    )

    runner = next(
        function for function in manifest.functions if function.name == "run_math_model"
    )
    evaluator = next(
        function
        for function in manifest.functions
        if function.name == "evaluate_exact_answer"
    )

    assert [parameter.model_dump() for parameter in runner.parameters] == [
        {
            "name": "operation",
            "type_name": "ArithmeticOperation",
            "kind": "POSITIONAL_OR_KEYWORD",
            "required": True,
            "default_repr": None,
        },
        {
            "name": "presentation",
            "type_name": "ProblemPresentation",
            "kind": "POSITIONAL_OR_KEYWORD",
            "required": True,
            "default_repr": None,
        },
        {
            "name": "model",
            "type_name": "str",
            "kind": "POSITIONAL_OR_KEYWORD",
            "required": False,
            "default_repr": "'llama3.2:3b'",
        },
        {
            "name": "provider",
            "type_name": "Literal[ollama, openrouter]",
            "kind": "KEYWORD_ONLY",
            "required": False,
            "default_repr": "'ollama'",
        },
        {
            "name": "timeout_seconds",
            "type_name": "float",
            "kind": "KEYWORD_ONLY",
            "required": False,
            "default_repr": "30.0",
        },
    ]
    assert runner.return_type == "MathModelResult"
    assert evaluator.parameters[0].type_name == "MathModelResult"
    assert evaluator.return_type == "list[Observation]"


def test_build_raw_manifest_rejects_non_pydantic_models() -> None:
    with pytest.raises(TypeError, match="LABRAT_MODELS"):
        build_raw_manifest(
            domain_id="bad",
            description="Bad domain.",
            models={"ArithmeticOperation": ArithmeticOperation, "Bad": object},
            functions=LABRAT_FUNCTIONS,
        )


def test_build_raw_manifest_rejects_non_callable_functions() -> None:
    with pytest.raises(TypeError, match="LABRAT_FUNCTIONS"):
        build_raw_manifest(
            domain_id="bad",
            description="Bad domain.",
            models=LABRAT_MODELS,
            functions={"not_callable": object()},
        )

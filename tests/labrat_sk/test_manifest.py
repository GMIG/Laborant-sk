from __future__ import annotations

from typing import Any, cast

import pytest

from labrat_sk.domain import toy_math_annotation_overlay
from labrat_sk.manifest import apply_annotation_overlay, build_raw_manifest
from labrat_sk.models import (
    AnnotationOverlay,
    FunctionAnnotation,
    FunctionParameterAnnotation,
    VariableManifest,
)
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
    assert evaluator.return_type == "bool"


def test_build_raw_manifest_rejects_non_pydantic_models() -> None:
    with pytest.raises(TypeError, match="LABRAT_MODELS"):
        build_raw_manifest(
            domain_id="bad",
            description="Bad domain.",
            models=cast(
                dict[str, Any],
                {"ArithmeticOperation": ArithmeticOperation, "Bad": object},
            ),
            functions=LABRAT_FUNCTIONS,
        )


def test_build_raw_manifest_rejects_non_callable_functions() -> None:
    with pytest.raises(TypeError, match="LABRAT_FUNCTIONS"):
        build_raw_manifest(
            domain_id="bad",
            description="Bad domain.",
            models=LABRAT_MODELS,
            functions=cast(dict[str, Any], {"not_callable": object()}),
        )


def test_apply_annotation_overlay_merges_overlay_with_raw_manifest() -> None:
    raw_manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        models=LABRAT_MODELS,
        functions=LABRAT_FUNCTIONS,
    )

    overlay = toy_math_annotation_overlay()
    overlay.function_parameters.append(
        FunctionParameterAnnotation(
            name="provider",
            function_name="run_math_model",
            parameter_name="provider",
            label="Model provider",
            description="Backend provider used for the model call.",
            type_name="Literal[ollama, openrouter]",
            role_candidates=["control"],
            allowed_values=["ollama", "openrouter"],
        )
    )
    manifest = apply_annotation_overlay(raw_manifest, overlay)

    assert manifest.domain_id == "toy_math_domain"
    assert manifest.models == raw_manifest.models
    assert manifest.functions == raw_manifest.functions
    assert [
        annotation.function_name for annotation in manifest.function_annotations
    ] == [
        "run_math_model",
        "evaluate_exact_answer",
        "evaluate_format_compliance",
    ]
    provider = next(
        annotation
        for annotation in manifest.function_parameter_annotations
        if annotation.function_name == "run_math_model"
        and annotation.parameter_name == "provider"
    )
    assert provider.label == "Model provider"
    assert provider.type_name == "Literal[ollama, openrouter]"
    assert provider.role_candidates == ["control"]
    assert provider.allowed_values == ["ollama", "openrouter"]

    wording = next(
        variable
        for variable in manifest.variables
        if variable.name == "presentation.wording"
    )
    assert wording.label == "Presentation wording"
    assert wording.domain_path == "ProblemPresentation.wording"
    assert wording.role_candidates == ["independent", "control"]
    assert wording.allowed_values == ["plain", "word_problem"]


def test_apply_annotation_overlay_rejects_domain_id_mismatch() -> None:
    raw_manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        models=LABRAT_MODELS,
        functions=LABRAT_FUNCTIONS,
    )
    overlay = AnnotationOverlay(domain_id="other_domain")

    with pytest.raises(ValueError, match="domain_id"):
        apply_annotation_overlay(raw_manifest, overlay)


def test_apply_annotation_overlay_rejects_unknown_function_annotation() -> None:
    raw_manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        models=LABRAT_MODELS,
        functions=LABRAT_FUNCTIONS,
    )
    overlay = AnnotationOverlay(
        domain_id="toy_math_domain",
        functions=[
            FunctionAnnotation(
                function_name="missing_function",
                label="Missing function",
                description="Invalid annotation.",
                role_candidates=["helper"],
            )
        ],
    )

    with pytest.raises(ValueError, match="missing_function"):
        apply_annotation_overlay(raw_manifest, overlay)


def test_apply_annotation_overlay_rejects_unknown_function_parameter_function() -> None:
    raw_manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        models=LABRAT_MODELS,
        functions=LABRAT_FUNCTIONS,
    )
    overlay = AnnotationOverlay(
        domain_id="toy_math_domain",
        function_parameters=[
            FunctionParameterAnnotation(
                name="provider",
                function_name="missing_function",
                parameter_name="provider",
                label="Provider",
                description="Invalid function.",
                type_name="str",
                role_candidates=["control"],
            )
        ],
    )

    with pytest.raises(ValueError, match="missing_function"):
        apply_annotation_overlay(raw_manifest, overlay)


def test_apply_annotation_overlay_rejects_unknown_function_parameter_name() -> None:
    raw_manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        models=LABRAT_MODELS,
        functions=LABRAT_FUNCTIONS,
    )
    overlay = AnnotationOverlay(
        domain_id="toy_math_domain",
        function_parameters=[
            FunctionParameterAnnotation(
                name="missing_parameter",
                function_name="run_math_model",
                parameter_name="missing_parameter",
                label="Missing parameter",
                description="Invalid parameter.",
                type_name="str",
                role_candidates=["control"],
            )
        ],
    )

    with pytest.raises(ValueError, match="run_math_model.missing_parameter"):
        apply_annotation_overlay(raw_manifest, overlay)


def test_apply_annotation_overlay_rejects_unknown_variable_domain_path() -> None:
    raw_manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=LABRAT_DOMAIN_DESCRIPTION,
        models=LABRAT_MODELS,
        functions=LABRAT_FUNCTIONS,
    )
    overlay = AnnotationOverlay(
        domain_id="toy_math_domain",
        variables=[
            VariableManifest(
                name="presentation.missing",
                label="Missing field",
                description="Invalid annotation.",
                domain_path="ProblemPresentation.missing",
                type_name="str",
                role_candidates=["independent"],
            )
        ],
    )

    with pytest.raises(ValueError, match="ProblemPresentation.missing"):
        apply_annotation_overlay(raw_manifest, overlay)

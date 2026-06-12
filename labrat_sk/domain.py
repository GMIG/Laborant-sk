from __future__ import annotations

import toy_math_domain

from labrat_sk.manifest import apply_annotation_overlay, build_raw_manifest
from labrat_sk.models import (
    AnnotationOverlay,
    DomainRuntime,
    FunctionAnnotation,
    FunctionParameterAnnotation,
    VariableManifest,
)


def toy_math_annotation_overlay() -> AnnotationOverlay:
    return AnnotationOverlay(
        domain_id="toy_math_domain",
        variables=[
            VariableManifest(
                name="operation.a",
                label="Left operand",
                description="Controls the left-hand integer operand.",
                domain_path="ArithmeticOperation.a",
                type_name="int",
                role_candidates=["independent", "control"],
            ),
            VariableManifest(
                name="operation.b",
                label="Right operand",
                description="Controls the right-hand integer operand.",
                domain_path="ArithmeticOperation.b",
                type_name="int",
                role_candidates=["independent", "control"],
            ),
            VariableManifest(
                name="operation.operation",
                label="Arithmetic operation",
                description="Controls which arithmetic operation.",
                domain_path="ArithmeticOperation.operation",
                type_name="Literal[add, subtract, multiply]",
                role_candidates=["independent", "control"],
                allowed_values=["add", "subtract", "multiply"],
            ),
            VariableManifest(
                name="presentation.wording",
                label="Presentation wording",
                description="Controls whether the arithmetic prompt is plain or a word problem.",
                domain_path="ProblemPresentation.wording",
                type_name="Literal[plain, word_problem]",
                role_candidates=["independent", "control"],
                allowed_values=["plain", "word_problem"],
            ),
            VariableManifest(
                name="presentation.answer_format",
                label="Answer format",
                description="Controls whether the model should answer as an integer or JSON.",
                domain_path="ProblemPresentation.answer_format",
                type_name="Literal[integer_only, json]",
                role_candidates=["independent", "control"],
                allowed_values=["integer_only", "json"],
            ),
            VariableManifest(
                name="presentation.include_distractor",
                label="Distractor sentence",
                description="Controls whether the prompt includes an irrelevant distractor sentence.",
                domain_path="ProblemPresentation.include_distractor",
                type_name="bool",
                role_candidates=["independent", "control"],
                allowed_values=[False, True],
            ),
        ],
        functions=[
            FunctionAnnotation(
                function_name="run_math_model",
                label="Run math model",
                description="Calls the selected model with the arithmetic prompt.",
                role_candidates=["runner"],
            ),
            FunctionAnnotation(
                function_name="evaluate_exact_answer",
                label="Evaluate exact answer",
                description="Checks whether the parsed model output equals the expected answer.",
                role_candidates=["evaluator"],
            ),
            FunctionAnnotation(
                function_name="evaluate_format_compliance",
                label="Evaluate format compliance",
                description="Checks whether the model output follows the requested answer format.",
                role_candidates=["evaluator"],
            ),
        ],
        function_parameters=[
            FunctionParameterAnnotation(
                name="model",
                label="Model name",
                description="Model identifier passed to the selected provider.",
                function_name="run_math_model",
                parameter_name="model",
                type_name="str",
                role_candidates=["independent", "control"],
            ),
            FunctionParameterAnnotation(
                name="provider",
                label="Model provider",
                description="Backend provider used for the model call.",
                function_name="run_math_model",
                parameter_name="provider",
                type_name="Literal[ollama, openrouter]",
                role_candidates=["control"],
                allowed_values=["ollama", "openrouter"],
            ),
            FunctionParameterAnnotation(
                name="timeout_seconds",
                label="Runner timeout seconds",
                description="Maximum seconds allowed for one model call.",
                function_name="run_math_model",
                parameter_name="timeout_seconds",
                type_name="float",
                role_candidates=["control"],
            ),
        ],
    )


def load_toy_math_domain_runtime() -> DomainRuntime:
    raw_manifest = build_raw_manifest(
        domain_id="toy_math_domain",
        description=toy_math_domain.LABRAT_DOMAIN_DESCRIPTION,
        models=toy_math_domain.LABRAT_MODELS,
        functions=toy_math_domain.LABRAT_FUNCTIONS,
    )
    domain_manifest = apply_annotation_overlay(
        raw_manifest,
        toy_math_annotation_overlay(),
    )
    return DomainRuntime(
        domain_manifest=domain_manifest,
        model_registry=toy_math_domain.LABRAT_MODELS,
        function_registry=toy_math_domain.LABRAT_FUNCTIONS,
    )
